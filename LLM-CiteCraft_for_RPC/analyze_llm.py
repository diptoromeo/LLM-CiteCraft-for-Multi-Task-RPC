"""Quality analysis of LLM annotations (RQ2/RQ5):
 - citation intent: accuracy / macro-F1 of greedy vs self-consistency majority labels against gold, accuracy per
   agreement bin (calibration), Cohen's kappa between the main LLM and the evaluation LLM
 - topic pseudo-labels: accuracy / coverage per confidence threshold (against seed labels or synthetic gold)
 - writes a gold-annotation template CSV for human annotators (--make_gold_template N)"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from llm_annotate import heuristic_intent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/synthetic")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--eval_tag", default="eval")
    ap.add_argument("--make_gold_template", type=int, default=0)
    a = ap.parse_args()
    g = pickle.load(open(os.path.join(a.data, "graph.pkl"), "rb"))
    jl = lambda t, n: json.load(open(p)) if os.path.exists(p := os.path.join(a.data, f"llm_{t}", n)) else {}
    it, it_e, tp = jl(a.tag, "intents.json"), jl(a.eval_tag, "intents.json"), jl(a.tag, "topics.json")
    labs = g["intents"]
    rep = {}

    gold = {f"{i}_{j}": v for (i, j), v in g.get("gold_intent", {}).items()}
    if gold and it:
        keys = [k for k in it if k in gold]
        y = [gold[k] for k in keys]
        gr = [it[k]["greedy"] for k in keys]
        sc = [labs[int(np.argmax(it[k]["dist"]))] for k in keys]
        ag = np.array([it[k]["agree"] for k in keys])
        rep["intent_greedy_acc"] = float(np.mean(np.array(gr) == np.array(y)))
        rep["intent_sc_acc"] = float(np.mean(np.array(sc) == np.array(y)))
        rep["intent_greedy_f1"] = float(f1_score(y, gr, average="macro"))
        rep["intent_sc_f1"] = float(f1_score(y, sc, average="macro"))
        bins = [0, .3, .4, .5, .6, .7, .8, .9, 1.01]
        P = g["papers"]
        hz = [heuristic_intent(P[int(k.split("_")[0])]["abstract"]) for k in keys]
        rep["intent_heuristic_acc"] = float(np.mean(np.array(hz) == np.array(y)))
        rep["intent_heuristic_f1"] = float(f1_score(y, hz, average="macro"))
        kmax = max(len(it[k].get("samples", [])) for k in keys)
        curve = {}
        for kk in range(1, kmax + 1):
            pred = []
            for k in keys:
                v = np.zeros(len(labs))
                for lab, conf in it[k].get("samples", [])[:kk]:
                    v[labs.index(lab)] += conf
                pred.append(labs[int(v.argmax())] if v.sum() else it[k]["greedy"])
            curve[kk] = {"acc": float(np.mean(np.array(pred) == np.array(y))),
                         "f1": float(f1_score(y, pred, average="macro"))}
        rep["sc_k_curve"] = curve
        rep["acc_by_agreement"] = {f"{lo:.1f}-{hi:.1f}": [float(np.mean((np.array(sc) == np.array(y))[m])), int(m.sum())]
                                   for lo, hi in zip(bins[:-1], bins[1:]) if (m := (ag >= lo) & (ag < hi)).any()}
    if it and it_e:
        keys = [k for k in it if k in it_e]
        rep["kappa_main_vs_eval_llm"] = float(cohen_kappa_score([it[k]["greedy"] for k in keys],
                                                                [it_e[k]["greedy"] for k in keys]))
    if tp:
        P = g["papers"]
        lid = {l: k for k, l in enumerate(g["label_names"])}
        rows = []
        for k, r in tp.items():
            i = int(k)
            if P[i]["is_seed"] and g["paper_labels"][i]:
                rows.append((r["confidence"], lid[r["label"]] in g["paper_labels"][i], "seed"))
            elif P[i].get("gold_label"):
                rows.append((r["confidence"], r["label"] == P[i]["gold_label"], "unlabeled_gold"))
        if rows:
            df = pd.DataFrame(rows, columns=["conf", "correct", "kind"])
            rep["topic_pseudo"] = {f"thr{t}": {"acc": float(df[df.conf >= t].correct.mean()) if (df.conf >= t).any()
                                               else None, "coverage": float((df.conf >= t).mean())}
                                   for t in (0.0, 0.5, 0.7, 0.9)}
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    json.dump(rep, open(os.path.join(a.data, f"llm_{a.tag}", "quality_report.json"), "w"), indent=1)

    if a.make_gold_template:
        E = g["edges"][g["edge_split"] == 2]
        rng = np.random.default_rng(0)
        # stratified sampling by LLM-predicted intent (guarantees rare classes are included)
        by = {}
        for i, j in E:
            r = it.get(f"{i}_{j}")
            by.setdefault(r["greedy"] if r else "na", []).append((i, j))
        per = max(1, a.make_gold_template // max(len(by), 1))
        pick = [v[t] for v in by.values() for t in rng.permutation(len(v))[:per]]
        P = g["papers"]
        out = pd.DataFrame([{"citing_title": P[i]["title"], "citing_abstract": P[i]["abstract"],
                             "cited_title": P[j]["title"], "cited_abstract": P[j]["abstract"],
                             "intent": ""} for i, j in pick])
        path = os.path.join(a.data, "intent_gold_template.csv")
        out.to_csv(path, index=False)
        print(f"gold template ({len(out)} rows, fill the 'intent' column with one of {labs}) -> {path}")


if __name__ == "__main__":
    main()
