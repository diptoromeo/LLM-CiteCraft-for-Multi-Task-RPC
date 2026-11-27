"""CiteCraft-format CSV/JSON (or synthetic data) -> heterogeneous temporal citation graph (graph.pkl).

Default columns: original_csv_title, original_csv_abstract, scraped_main_authors, citation_articles
 + (optional) year, labels.  citation_articles is a JSON/Python list of [{title, abstract, authors, year, (context)}...].
"""
import argparse
import ast
import json
import os
import pickle
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

INTENTS = ["background", "method_use", "result_comparison", "extension", "motivation"]


# ----------------------------------------------------------------------------- parsing
def norm_title(t):
    t = re.sub(r"^\s*title:\s*", "", str(t), flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def is_missing(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def parse_list(x):
    if isinstance(x, list):
        return x
    if is_missing(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    for f in (json.loads, ast.literal_eval):
        try:
            v = f(s)
            return v if isinstance(v, list) else [v]
        except Exception:
            pass
    return [p.strip() for p in re.split(r"\s*[;|]\s*", s) if p.strip()]


def is_na(x):
    return is_missing(x) or str(x).strip().upper().startswith("N/A")


def parse_authors(x):
    if is_na(x):
        return []
    lst = parse_list(x)
    if len(lst) == 1 and isinstance(lst[0], str) and "," in lst[0]:
        lst = lst[0].split(",")
    return [str(a).strip() for a in lst if str(a).strip()]


def parse_year(x):
    if is_missing(x):
        return None
    m = re.search(r"(19|20)\d{2}", str(x))
    return int(m.group(0)) if m else None


def pick(d, keys, default=None):
    for k in keys:
        if k in d and not is_missing(d[k]) and d[k] != "":
            return d[k]
    return default


# ----------------------------------------------------------------------------- synthetic
def make_synthetic(n_seeds=600, seed=0):
    """Synthetic data in the same format, with hidden ground truth (_gold_intent, _gold_label, gold hierarchy) for testing."""
    rng = np.random.default_rng(seed)
    groups = {"machine_learning": ["graph_neural_networks", "reinforcement_learning", "generative_models"],
              "biomedicine": ["genomics", "clinical_trials", "drug_discovery"],
              "data_systems": ["databases", "distributed_computing"]}
    labels = [l for g in groups.values() for l in g]
    lab2grp = {l: g for g, ls in groups.items() for l in ls}
    syl = ["ka", "lo", "mi", "ne", "ru", "ta", "vo", "si", "pe", "du", "ga", "zo"]
    word = lambda: "".join(rng.choice(syl, 3))
    lab_vocab = {l: l.split("_") + [word() for _ in range(15)] for l in labels}
    grp_vocab = {g: g.split("_") + [word() for _ in range(15)] for g in groups}
    gen_vocab = [word() for _ in range(150)] + ["method", "model", "analysis", "results", "approach", "data"]
    cues = {"background": "prior work has studied this", "method_use": "we use the approach of",
            "result_comparison": "we compare against and outperform", "extension": "we extend and build upon",
            "motivation": "however a key challenge remains"}
    authors = {l: [f"{l[:4]}_author_{i}" for i in range(40)] for l in labels}

    def abstract(lab, n=45):
        g = lab2grp[lab]
        ws = [rng.choice(lab_vocab[lab]) if r < .12 else rng.choice(grp_vocab[g]) if r < .27 else rng.choice(gen_vocab)
              for r in rng.random(n)]
        return " ".join(ws)

    def other_label(lab):
        r = rng.random()
        if r < .6:
            return lab
        if r < .9:
            return rng.choice(groups[lab2grp[lab]])
        return rng.choice(labels)

    pool, rows = [], []
    for s in range(n_seeds):
        lab = rng.choice(labels, p=np.array([3, 2, 2, 2, 1.5, 1, 1.5, 1]) / 14)
        labs = [lab]
        if rng.random() < .35:  # the first label of a group often co-occurs as a 'broad' label -> DLOG signal
            broad = groups[lab2grp[lab]][0]
            if broad != lab:
                labs.append(broad)
        year = int(rng.integers(2010, 2025))
        q = rng.beta(2, 5)
        n_cite = int(min(20, rng.poisson(2 + 14 * q)))
        cits = []
        for _ in range(n_cite):
            intent = rng.choice(INTENTS, p=[.4, .25, .15, .1, .1])
            reuse = [p for p in pool if lab2grp[p["_gold_label"]] == lab2grp[lab] and p["year"] >= year]
            if reuse and rng.random() < .35:
                c = dict(reuse[rng.integers(len(reuse))])
            else:
                cl = other_label(lab)
                c = {"title": f"paper {len(pool)} on {rng.choice(lab_vocab[cl])} {' '.join(rng.choice(gen_vocab, 3))}",
                     "abstract": abstract(cl), "authors": list(rng.choice(authors[cl], int(rng.integers(1, 4)))),
                     "year": int(rng.integers(max(year, 2014), 2026)), "_gold_label": cl}
                pool.append(c)
                c = dict(c)
            if rng.random() < .6:
                c["abstract"] = c["abstract"] + " . " + cues[intent]
            c["_gold_intent"] = intent
            cits.append(c)
        rows.append({"original_csv_title": f"seed {s} {rng.choice(lab_vocab[lab])} {' '.join(rng.choice(gen_vocab, 4))}",
                     "original_csv_abstract": abstract(lab),
                     "scraped_main_authors": ", ".join(rng.choice(authors[lab], int(rng.integers(2, 5)))),
                     "citation_articles": json.dumps(cits), "year": year, "labels": json.dumps(labs)})
    return pd.DataFrame(rows), {l: lab2grp[l] for l in labels}


# ----------------------------------------------------------------------------- splits
def year_masks(years, train_max, val_year, min_frac):
    y = np.asarray(years)
    tr, va, te = y <= train_max, y == val_year, y >= val_year + 1
    ok = all(m.mean() >= min_frac for m in (tr, va, te)) if len(y) else False
    return ok, tr, va, te


def ordered_masks(years, rng, fr=(0.7, 0.1, 0.2)):
    """Fallback when a year split is impossible: sort by (year, random) and split 70/10/20 in order."""
    n = len(years)
    order = np.lexsort((rng.random(n), np.asarray(years)))
    a, b = int(fr[0] * n), int((fr[0] + fr[1]) * n)
    m = [np.zeros(n, bool) for _ in range(3)]
    m[0][order[:a]], m[1][order[a:b]], m[2][order[b:]] = True, True, True
    return m


# ----------------------------------------------------------------------------- main
def build(df, args, gold_groups=None):
    papers, idx, edges, gold_intent, contexts = [], {}, {}, {}, {}

    def add(title, abstract, authors, year, labels, is_seed, gold_label=None):
        k = norm_title(title)
        if not k:
            return None
        if k in idx:
            p = papers[idx[k]]
            if is_seed:
                p["is_seed"] = True
                p["labels"] = p["labels"] or labels
            p["abstract"] = p["abstract"] or abstract
            p["year"] = p["year"] or year
            p["authors"] = p["authors"] or authors
            return idx[k]
        idx[k] = len(papers)
        papers.append(dict(title=str(title), abstract=str(abstract or ""), authors=authors, year=year,
                           labels=labels, is_seed=is_seed, gold_label=gold_label))
        return idx[k]

    for _, r in df.iterrows():
        raw = r.get(args.label_col)
        if is_na(raw):
            labels = []
        elif args.label_sep:
            labels = [l for l in re.split(args.label_sep, str(raw)) if l.strip()]
        else:
            labels = [str(l).strip() for l in parse_list(raw) if str(l).strip()]
        s = add(r.get(args.title_col), r.get(args.abstract_col), parse_authors(r.get(args.authors_col)),
                parse_year(r.get(args.year_col)), labels, True)
        if s is None:
            continue
        for c in parse_list(r.get(args.citing_col)):
            if isinstance(c, str):
                c = {"title": c}
            if not isinstance(c, dict):
                continue
            j = add(pick(c, ["title", "Title", "name"]), pick(c, ["abstract", "snippet", "summary"], ""),
                    parse_authors(pick(c, ["authors", "author"], [])),
                    parse_year(pick(c, ["year", "pub_year", "publication_year", "date"])), [], False,
                    c.get("_gold_label"))
            if j is None or j == s:
                continue
            edges[(j, s)] = 1
            if "_gold_intent" in c:
                gold_intent[(j, s)] = c["_gold_intent"]
            ctx = pick(c, ["context", "citation_context", "cite_sentence"])
            if ctx:
                contexts[(j, s)] = str(ctx)

    seed_years = [p["year"] for p in papers if p["is_seed"] and p["year"]]
    med = int(np.median(seed_years)) if seed_years else 2020
    for p in papers:
        if p["year"] is None:
            p["year"] = med if p["is_seed"] else args.default_citing_year
    years = np.array([p["year"] for p in papers])
    E = np.array(list(edges.keys()), dtype=np.int64).reshape(-1, 2)
    keep = years[E[:, 0]] >= years[E[:, 1]]  # causality constraint: year(cited) <= year(citing)
    print(f"papers={len(papers)} seeds={sum(p['is_seed'] for p in papers)} edges={len(E)} "
          f"(drop {int((~keep).sum())} causality-violating)")
    E = E[keep]

    # ---- labels
    label_names = sorted({l for p in papers for l in p["labels"]})
    lid = {l: i for i, l in enumerate(label_names)}
    paper_labels = [[lid[l] for l in p["labels"] if l in lid] for p in papers]

    # ---- TF-IDF keywords (keyword nodes)
    texts = [f"{p['title']} {p['abstract']}" for p in papers]
    vec = TfidfVectorizer(stop_words="english", max_features=5000, min_df=2, sublinear_tf=True,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b")
    T = vec.fit_transform(texts).tocsr()
    vocab = np.array(vec.get_feature_names_out())
    kw_edges = []
    for i in range(T.shape[0]):
        row = T.getrow(i)
        if row.nnz == 0:
            continue
        top = np.argsort(-row.data)[:args.kw_per_paper]
        kw_edges += [(i, int(row.indices[t]), float(row.data[t])) for t in top]
    used = sorted({k for _, k, _ in kw_edges})
    remap = {k: n for n, k in enumerate(used)}
    kw_names = vocab[used].tolist()
    kw_edges = [(i, remap[k], w) for i, k, w in kw_edges]

    # ---- authors
    a_names = sorted({a for p in papers for a in p["authors"]})
    aid = {a: i for i, a in enumerate(a_names)}
    author_edges = [(aid[a], i) for i, p in enumerate(papers) for a in set(p["authors"])]

    # ---- temporal split (edges by citing-paper year, seed nodes by year)
    rng = np.random.default_rng(args.seed)
    ok, tr, va, te = year_masks(years[E[:, 0]], args.train_max_year, args.val_year, args.min_split_frac)
    edge_split_mode = "year"
    if not ok:
        edge_split_mode = "ordered_fallback"
        tr, va, te = ordered_masks(years[E[:, 0]], rng)
    edge_split = np.where(tr, 0, np.where(va, 1, 2))
    seeds = np.array([i for i, p in enumerate(papers) if p["is_seed"]])
    ok, ntr, nva, nte = year_masks(years[seeds], args.train_max_year, args.val_year, args.min_split_frac)
    node_split_mode = "year"
    if not ok:
        node_split_mode = "ordered_fallback"
        ntr, nva, nte = ordered_masks(years[seeds], rng)
    node_split = -np.ones(len(papers), dtype=np.int64)
    node_split[seeds] = np.where(ntr, 0, np.where(nva, 1, 2))
    print(f"edge split ({edge_split_mode}): {np.bincount(edge_split, minlength=3)} | "
          f"seed split ({node_split_mode}): {np.bincount(node_split[seeds], minlength=3)}")

    # ---- withheld (OOD) topics, excluded from all training signals
    counts = np.bincount([ls[0] for ls in paper_labels if ls], minlength=len(label_names))
    if args.ood_classes == "none" or not label_names:
        ood = []
    elif args.ood_classes == "auto":
        cand = [c for c in np.argsort(counts) if counts[c] >= 10]
        ood = [int(cand[1] if len(cand) > 1 else cand[0])] if cand else []
    else:
        ood = [lid[c] for c in args.ood_classes.split(",") if c in lid]
    print("labels:", dict(zip(label_names, counts.tolist())), "| OOD:", [label_names[c] for c in ood])

    # ---- T4 target: citations received from non-training (future) edges
    future = np.zeros(len(papers))
    np.add.at(future, E[edge_split > 0, 1], 1)

    return dict(papers=papers, years=years, edges=E, edge_split=edge_split, edge_split_mode=edge_split_mode,
                node_split=node_split, node_split_mode=node_split_mode, label_names=label_names,
                paper_labels=paper_labels, ood_classes=ood, kw_names=kw_names, kw_edges=kw_edges,
                author_names=a_names, author_edges=author_edges, influence_target=future,
                gold_intent={k: v for k, v in gold_intent.items()}, contexts=contexts,
                gold_label_groups=gold_groups, intents=INTENTS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--synthetic", type=int, default=0, help="number of synthetic seed papers (0 = use the CSV/JSON input)")
    ap.add_argument("--out", default="data/processed/synthetic")
    ap.add_argument("--title_col", default="original_csv_title")
    ap.add_argument("--abstract_col", default="original_csv_abstract")
    ap.add_argument("--authors_col", default="scraped_main_authors")
    ap.add_argument("--citing_col", default="citation_articles")
    ap.add_argument("--year_col", default="year")
    ap.add_argument("--label_col", default="labels")
    ap.add_argument("--json", nargs="*", default=[], help="CiteCraft JSON list files")
    ap.add_argument("--label_sep", default=None, help="regex to split a label string, e.g. '\\s+' for arXiv")
    ap.add_argument("--max_seeds", type=int, default=0)
    ap.add_argument("--label_hierarchy", default=None, help="(optional) gold hierarchy JSON {label: parent_group}")
    ap.add_argument("--default_citing_year", type=int, default=2023)
    ap.add_argument("--train_max_year", type=int, default=2021)
    ap.add_argument("--val_year", type=int, default=2022)
    ap.add_argument("--min_split_frac", type=float, default=0.05)
    ap.add_argument("--kw_per_paper", type=int, default=8)
    ap.add_argument("--ood_classes", default="auto", help="'auto' | 'none' | comma-separated label names")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gold = None
    if args.synthetic:
        df, gold = make_synthetic(args.synthetic, args.seed)
    elif args.json:
        import json as _json
        recs = [r for p in args.json for r in _json.load(open(p))]
        for r in recs:  # keep nested list as JSON text for the generic parser
            r[args.citing_col] = _json.dumps(r.get(args.citing_col) or [])
        df = pd.DataFrame(recs)
    else:
        df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    if args.max_seeds:
        df = df.iloc[:args.max_seeds]
    if args.label_hierarchy:
        gold = json.load(open(args.label_hierarchy))
    import time as _t
    t0 = _t.perf_counter()
    g = build(df, args, gold)
    g["build_sec"] = _t.perf_counter() - t0
    print(f"graph construction: {g['build_sec']:.2f}s  (O(|E| + N log N))")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "graph.pkl"), "wb") as f:
        pickle.dump(g, f)
    print("saved ->", os.path.join(args.out, "graph.pkl"))


if __name__ == "__main__":
    main()
