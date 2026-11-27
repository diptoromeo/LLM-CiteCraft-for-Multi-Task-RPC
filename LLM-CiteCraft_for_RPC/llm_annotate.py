"""Offline LLM annotation stage (core of the method):
  facets   : structured summary per paper (problem/method/task/contribution) + normalised key concepts (concept nodes)
  intent   : citation-intent labels + self-consistency (k samples) -> soft distribution and agreement (confidence)
  desc     : topic definitions (for text-anchored prototypes; withheld topics get their name only = zero-shot)
  ontology : parent groups of topics (hierarchy) -> combined with DLOG into the hybrid ontology
  topic    : pseudo-labels for unlabelled (citing) papers + zero-shot baseline on seed papers
Output: <data_dir>/llm_<tag>/*.json
"""
import argparse
import hashlib
import json
import os
import pickle
import re
from collections import Counter

import numpy as np

from llm_client import LLMClient

INTENT_DEF = {
    "background": "B is cited as general background / related work.",
    "method_use": "A uses or adopts a method, tool, dataset or model from B.",
    "result_comparison": "A compares its results against B (e.g., as a baseline).",
    "extension": "A directly extends, improves or builds upon B.",
    "motivation": "B is cited to motivate a problem, limitation or gap that A addresses.",
}
SYS = "You are an expert scientific literature annotator. Answer with strict JSON only."


def short(t, n=1500):
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    return t[:n]


# ----------------------------------------------------------------------------- rule-based labels (keyword heuristics used for intent in earlier work)
RULES = [("result_comparison", r"\b(outperform\w*|compar\w*|baseline\w*|state of the art)\b"),
         ("extension", r"\b(extend\w*|build\w* (up)?on|improv\w* upon|generaliz\w*)\b"),
         ("method_use", r"\b(we use|using|adopt\w*|based on|employ\w*|leverag\w*)\b"),
         ("motivation", r"\b(however|challenge\w*|limitation\w*|gap|remains)\b")]


def heuristic_intent(citing_text):
    t = str(citing_text).lower()
    for lab, pat in RULES:
        if re.search(pat, t):
            return lab
    return "background"


# ----------------------------------------------------------------------------- prompts
def p_facets(p):
    return (f"Title: {short(p['title'], 300)}\nAbstract: {short(p['abstract'])}\n\n"
            "Extract a structured summary of this paper. Return JSON with keys:\n"
            '{"problem": "<=20 words", "method": "<=20 words", "task": "<=8 words", '
            '"contribution": "one sentence", "concepts": ["3-6 canonical lowercase noun phrases, e.g. '
            "'graph neural network', 'drug-target interaction'\"]}")


def p_intent(citing, cited, ctx=None):
    defs = "\n".join(f"- {k}: {v}" for k, v in INTENT_DEF.items())
    c = f"\nCitation sentence in A: {short(ctx, 500)}" if ctx else \
        "\n(Only abstracts are available; infer the most plausible function.)"
    return (f"Paper A (citing, {citing['year']}):\nTitle: {short(citing['title'], 300)}\n"
            f"Abstract: {short(citing['abstract'], 1200)}\n\n"
            f"Paper B (cited, {cited['year']}):\nTitle: {short(cited['title'], 300)}\n"
            f"Abstract: {short(cited['abstract'], 800)}\n{c}\n\n"
            f"Why does A cite B? Choose exactly one intent:\n{defs}\n\n"
            '{"intent": "<one of the labels>", "confidence": <0..1>, "rationale": "<=20 words"}')


def p_desc(label, examples):
    ex = "\n".join(f"- {short(t, 160)}" for t in examples) if examples else "(no examples available)"
    return (f"Research topic label: '{label}'.\nExample paper titles:\n{ex}\n\n"
            'Write a precise 1-2 sentence definition of this research area. '
            'Return {"description": "..."}')


def p_ontology(labels, descs):
    lst = "\n".join(f"- {l}: {descs.get(l, '')}" for l in labels)
    return (f"Here is a flat list of research topic labels with definitions:\n{lst}\n\n"
            "Organize them into a 2-level taxonomy: group semantically related labels under broader parent "
            "areas (2 to 8 parents). Every label must appear in exactly one group; parent names must be new "
            'broader concepts. Return {"groups": [{"name": "...", "children": ["label", ...]}, ...]}')


def p_topic(p, labels, descs):
    lst = "\n".join(f"- {l}: {descs.get(l, '')}" for l in labels)
    return (f"Title: {short(p['title'], 300)}\nAbstract: {short(p['abstract'], 1200)}\n\n"
            f"Assign the single best topic label from this list:\n{lst}\n\n"
            '{"label": "<exact label>", "confidence": <0..1>}')


# ----------------------------------------------------------------------------- mock handlers (for testing the pipeline offline)
def _words(t):
    return re.findall(r"[a-z]{3,}", str(t).lower())


def mock_facets(meta, k, temp):
    w = [x for x, _ in Counter(_words(meta["text"])).most_common(12)]
    return {"problem": " ".join(w[:5]), "method": " ".join(w[5:9]), "task": " ".join(w[:2]),
            "contribution": " ".join(w[:8]), "concepts": [" ".join(w[i:i + 1]) for i in range(5)]}


def mock_intent(meta, k, temp):
    rng = np.random.default_rng(int(hashlib.md5(f"{meta['key']}_{k}".encode()).hexdigest()[:8], 16))
    lab = heuristic_intent(meta["text"])
    if lab == "background" and "prior work" not in meta["text"]:  # no cue -> uncertain
        lab = rng.choice(list(INTENT_DEF), p=[.4, .25, .15, .1, .1])
    elif rng.random() < (0.25 if temp > 0 else 0.1):
        lab = rng.choice(list(INTENT_DEF))
    return {"intent": str(lab), "confidence": 0.7, "rationale": "mock"}


def mock_desc(meta, k, temp):
    w = [x for x, _ in Counter(sum((_words(t) for t in meta["examples"]), [])).most_common(8)
         if x not in ("paper", "seed", "on")]
    return {"description": f"Research on {meta['label'].replace('_', ' ')} " + " ".join(w)}


def mock_ontology(meta, k, temp):
    gold = meta.get("gold")
    if gold:
        groups = {}
        for l in meta["labels"]:
            groups.setdefault("area_" + gold.get(l, "misc"), []).append(l)
    else:
        groups = {"all_topics": list(meta["labels"])}
    return {"groups": [{"name": n, "children": c} for n, c in groups.items()]}


def mock_topic(meta, k, temp):
    tw = set(_words(meta["text"]))
    sc = [(len(tw & set(_words(l + " " + meta["descs"].get(l, "")))), l) for l in meta["labels"]]
    best = max(sc)
    tot = sum(s for s, _ in sc) + 1e-9
    return {"label": best[1], "confidence": round(min(0.99, best[0] / tot * 2), 2)}


MOCKS = dict(facets=mock_facets, intent=mock_intent, desc=mock_desc, ontology=mock_ontology, topic=mock_topic)


# ----------------------------------------------------------------------------- tasks
def run_facets(llm, g, max_papers):
    P = g["papers"]
    ids = list(range(len(P)))[:max_papers] if max_papers else list(range(len(P)))
    reqs = [dict(system=SYS, user=p_facets(P[i]), temperature=0.0, max_tokens=400, task="facets",
                 meta={"text": P[i]["title"] + " " + P[i]["abstract"]}) for i in ids]
    out = llm.batch_json(reqs, "facets")
    return {str(i): o for i, o in zip(ids, out) if isinstance(o, dict)}


def run_intent(llm, g, k_sc, max_edges, seed):
    P, E = g["papers"], g["edges"]
    order = np.arange(len(E))
    if max_edges and max_edges < len(E):  # sampling that keeps the split proportions
        order = np.random.default_rng(seed).choice(len(E), max_edges, replace=False)
    reqs, keys = [], []
    for e in order:
        i, j = map(int, E[e])
        ctx = g["contexts"].get((i, j))
        user = p_intent(P[i], P[j], ctx)
        meta = {"key": f"{i}_{j}", "text": P[i]["abstract"]}
        for s in range(k_sc + 1):  # s=0: greedy, s>=1: samples at T=0.7
            reqs.append(dict(system=SYS, user=user, temperature=0.0 if s == 0 else 0.7, max_tokens=150,
                             task="intent", meta=meta, sample_idx=s))
            keys.append((f"{i}_{j}", s))
    out = llm.batch_json(reqs, "intent")
    labs = list(INTENT_DEF)
    res = {}
    for (key, s), o in zip(keys, out):
        r = res.setdefault(key, {"votes": np.zeros(len(labs)), "greedy": None, "samples": []})
        lab = (o or {}).get("intent") if isinstance(o, dict) else None
        if lab not in labs:
            continue
        if s == 0:
            r["greedy"] = lab
        if s >= 1 or k_sc == 0:
            conf = float(np.clip((o or {}).get("confidence", 1.0) or 1.0, 0.05, 1.0))
            r["votes"][labs.index(lab)] += conf
            r["samples"].append([lab, round(conf, 3)])
    final = {}
    for key, r in res.items():
        tot = r["votes"].sum()
        if tot == 0 and r["greedy"] is None:
            continue
        dist = r["votes"] / tot if tot > 0 else np.eye(len(labs))[labs.index(r["greedy"])]
        final[key] = {"dist": dist.round(4).tolist(), "agree": float(dist.max()),
                      "greedy": r["greedy"] or labs[int(dist.argmax())], "samples": r["samples"]}
    return final


def label_examples(g, n=8):
    ex = {l: [] for l in g["label_names"]}
    for i, p in enumerate(g["papers"]):
        ls = g["paper_labels"][i]
        if ls and g["node_split"][i] == 0 and ls[0] not in g["ood_classes"]:
            ex[g["label_names"][ls[0]]].append(p["title"])
    return {l: v[:n] for l, v in ex.items()}


def run_desc(llm, g):
    ex = label_examples(g)
    reqs = [dict(system=SYS, user=p_desc(l, ex[l]), temperature=0.0, max_tokens=200, task="desc",
                 meta={"label": l, "examples": ex[l]}) for l in g["label_names"]]
    out = llm.batch_json(reqs, "desc")
    return {l: (o or {}).get("description", l.replace("_", " ")) if isinstance(o, dict) else l
            for l, o in zip(g["label_names"], out)}


def run_ontology(llm, g, descs):
    labels = g["label_names"]
    o = llm.complete_json(SYS, p_ontology(labels, descs), temperature=0.0, max_tokens=1500, task="ontology",
                          meta={"labels": labels, "gold": g.get("gold_label_groups")})
    assigned, groups = set(), []
    for grp in (o or {}).get("groups", []):
        ch = [c for c in grp.get("children", []) if c in labels and c not in assigned]
        assigned |= set(ch)
        if ch:
            groups.append({"name": str(grp.get("name", f"group{len(groups)}")), "children": ch})
    rest = [l for l in labels if l not in assigned]
    if rest:
        groups.append({"name": "misc", "children": rest})
    return {"groups": groups}


def run_topic(llm, g, descs, max_papers):
    labels, P = g["label_names"], g["papers"]
    ids = list(range(len(P)))[:max_papers] if max_papers else list(range(len(P)))
    reqs = [dict(system=SYS, user=p_topic(P[i], labels, descs), temperature=0.0, max_tokens=80, task="topic",
                 meta={"text": P[i]["title"] + " " + P[i]["abstract"], "labels": labels, "descs": descs})
            for i in ids]
    out = llm.batch_json(reqs, "topic")
    res = {}
    for i, o in zip(ids, out):
        if isinstance(o, dict) and o.get("label") in labels:
            res[str(i)] = {"label": o["label"], "confidence": float(o.get("confidence", 0.5) or 0.5)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/synthetic")
    ap.add_argument("--tag", default="main", help="output folder llm_<tag> (use --tag eval for the separate evaluation LLM)")
    ap.add_argument("--backend", default="anthropic", choices=["anthropic", "openai", "mock"])
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--tasks", default="facets,intent,desc,ontology,topic")
    ap.add_argument("--k_sc", type=int, default=4, help="number of self-consistency samples")
    ap.add_argument("--max_edges", type=int, default=0)
    ap.add_argument("--max_papers", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--price_in", type=float, default=0.0, help="USD per 1M input tokens (enter the official price)")
    ap.add_argument("--price_out", type=float, default=0.0, help="USD per 1M output tokens")
    args = ap.parse_args()

    g = pickle.load(open(os.path.join(args.data, "graph.pkl"), "rb"))
    out_dir = os.path.join(args.data, f"llm_{args.tag}")
    os.makedirs(out_dir, exist_ok=True)
    llm = LLMClient(args.backend, args.model, os.path.join(args.data, "cache", "llm.sqlite"),
                    args.workers, args.base_url, mock_handlers=MOCKS)
    tasks = args.tasks.split(",")
    import time as _t
    timing = {}

    def timed(name, fn):
        u0, t0 = dict(llm.usage), _t.perf_counter()
        out = fn()
        timing[name] = {"sec": round(_t.perf_counter() - t0, 2),
                        "calls": llm.usage["calls"] - u0["calls"], "cached": llm.usage["cached"] - u0["cached"],
                        "in_tokens≈": (llm.usage["in_chars"] - u0["in_chars"]) // 4,
                        "out_tokens≈": (llm.usage["out_chars"] - u0["out_chars"]) // 4}
        print(f"[{name}] {timing[name]}")
        return out
    save = lambda name, obj: json.dump(obj, open(os.path.join(out_dir, f"{name}.json"), "w"), ensure_ascii=False,
                                       indent=1)
    if "facets" in tasks:
        save("facets", timed("facets", lambda: run_facets(llm, g, args.max_papers)))
    if "intent" in tasks:
        save("intents", timed("intent", lambda: run_intent(llm, g, args.k_sc, args.max_edges, args.seed)))
    descs = None
    if "desc" in tasks:
        descs = timed("desc", lambda: run_desc(llm, g))
        save("label_desc", descs)
    if descs is None and os.path.exists(os.path.join(out_dir, "label_desc.json")):
        descs = json.load(open(os.path.join(out_dir, "label_desc.json")))
    descs = descs or {l: l.replace("_", " ") for l in g["label_names"]}
    if "ontology" in tasks:
        save("ontology", timed("ontology", lambda: run_ontology(llm, g, descs)))
    if "topic" in tasks:
        save("topics", timed("topic", lambda: run_topic(llm, g, descs, args.max_papers)))
    rep = llm.cost_report()
    cost = (rep["approx_in_tokens"] * args.price_in + rep["approx_out_tokens"] * args.price_out) / 1e6
    save("usage", {**rep, "model": args.model, "backend": args.backend, "per_task": timing,
                   "est_cost_usd": round(cost, 4) if (args.price_in or args.price_out) else None,
                   "k_sc": args.k_sc})
    print("done. usage:", rep)


if __name__ == "__main__":
    main()
