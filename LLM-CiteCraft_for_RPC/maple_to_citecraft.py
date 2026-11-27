"""Convert a MAPLE field folder (Zhang et al., WWW 2023; https://doi.org/10.5281/zenodo.7611544) into the
CiteCraft JSON format read by prepare_data.py --json.

MAPLE folder: papers.json (one JSON per line: paper, venue, year, title, label[], author[], reference[],
abstract, title_raw, abstract_raw), labels.txt (id, name, depth 1..5), authors.txt (id, norm name, name).

Output: a JSON list of seed records
  {original_csv_title, original_csv_abstract, scraped_main_authors, year, labels, citing_articles:[
      {title, abstract, authors, year}]}
plus label_hierarchy.json  {label: parent_group}  (depth-2 label -> its most frequent co-occurring depth-1 label).

Sampling keeps citation density high: start from random papers in the year window and grow by
breadth-first search over references and citers until --max_papers.
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict, deque


def read_tsv(path, ncol):
    out = {}
    for line in open(path, encoding="utf8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= ncol:
            out[p[0]] = p[1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maple_dir", required=True, help="e.g. MAPLE/CSRankings")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--year_min", type=int, default=2010)
    ap.add_argument("--year_max", type=int, default=2021)
    ap.add_argument("--max_papers", type=int, default=50000)
    ap.add_argument("--start_papers", type=int, default=200)
    ap.add_argument("--label_depth", type=int, default=2, help="keep labels with depth <= this")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    labels = read_tsv(os.path.join(a.maple_dir, "labels.txt"), 3)          # id -> [name, depth]
    authors = read_tsv(os.path.join(a.maple_dir, "authors.txt"), 3)        # id -> [norm, raw]
    papers = {}
    for line in open(os.path.join(a.maple_dir, "papers.json"), encoding="utf8"):
        r = json.loads(line)
        y = int(r.get("year") or 0)
        if a.year_min <= y <= a.year_max:
            papers[r["paper"]] = r
    print(f"papers in {a.year_min}-{a.year_max}: {len(papers)}")
    cited_by = defaultdict(list)
    for pid, r in papers.items():
        for ref in r.get("reference", []):
            if ref in papers:
                cited_by[ref].append(pid)

    # BFS sampling over the citation graph (both directions)
    ids = list(papers)
    random.shuffle(ids)
    keep, q = set(), deque(ids[:a.start_papers])
    while q and len(keep) < a.max_papers:
        p = q.popleft()
        if p in keep:
            continue
        keep.add(p)
        nb = [x for x in papers[p].get("reference", []) if x in papers] + cited_by.get(p, [])
        random.shuffle(nb)
        q.extend(x for x in nb if x not in keep)
        if not q and len(keep) < a.max_papers:  # restart in a new component
            q.extend(x for x in ids if x not in keep)
    print(f"sampled papers: {len(keep)}")

    def lab_names(r):
        return [labels[l][0] for l in r.get("label", []) if l in labels and int(labels[l][1]) <= a.label_depth]

    def auth(r):
        return ", ".join(authors[x][1] for x in r.get("author", []) if x in authors)

    out, n_edges = [], 0
    co = defaultdict(Counter)
    for pid in keep:
        r = papers[pid]
        ls = [l for l in r.get("label", []) if l in labels]
        d1 = [labels[l][0] for l in ls if labels[l][1] == "1"]
        for l in ls:
            if labels[l][1] == "2":
                co[labels[l][0]].update(d1)
        citers = [c for c in cited_by.get(pid, []) if c in keep]
        n_edges += len(citers)
        out.append({"original_csv_title": r.get("title_raw") or r.get("title", ""),
                    "original_csv_abstract": r.get("abstract_raw") or r.get("abstract", ""),
                    "scraped_main_authors": auth(r), "year": int(r["year"]), "labels": lab_names(r),
                    "citing_articles": [{"title": papers[c].get("title_raw") or papers[c].get("title", ""),
                                         "abstract": papers[c].get("abstract_raw") or papers[c].get("abstract", ""),
                                         "authors": auth(papers[c]), "year": int(papers[c]["year"])}
                                        for c in citers]})
    hier = {l: c.most_common(1)[0][0] for l, c in co.items() if c}
    for l, d in labels.values():
        if d == "1":
            hier.setdefault(l, l)
    json.dump(out, open(a.out, "w"))
    json.dump(hier, open(os.path.splitext(a.out)[0] + "_label_hierarchy.json", "w"), indent=1)
    print(f"wrote {a.out}: {len(out)} papers, {n_edges} in-sample citations, "
          f"{len(hier)} labels in hierarchy (depth<={a.label_depth})")


if __name__ == "__main__":
    main()
