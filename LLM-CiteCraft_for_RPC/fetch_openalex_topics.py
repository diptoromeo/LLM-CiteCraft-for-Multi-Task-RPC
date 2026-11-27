"""Add OpenAlex topic labels (domain > field > subfield > topic) and publication years to a CiteCraft JSON file,
by matching each paper title against OpenAlex. Enables T3 (topic classification) on DBLP, Elsevier and PubMed,
and a real temporal split / decay analysis (T4) once years are present.

Run where api.openalex.org is reachable (no key needed; please give your e-mail for the polite pool):
  python fetch_openalex_topics.py --in dblp_citation_dataset_3000.json --out dblp_openalex.json \
         --mailto you@univ.ac.kr [--include_citing]
Then:
  python prepare_data.py --json dblp_openalex.json --out data/processed/dblp_oa --citing_col citing_articles \
         --year_col openalex_year --label_col openalex_subfield \
         --label_hierarchy dblp_openalex_label_hierarchy.json
Output fields added to every matched seed (and citing article with --include_citing):
  openalex_id, openalex_title, openalex_match (title similarity), openalex_year (also written to 'year'),
  openalex_topic, openalex_subfield, openalex_field, openalex_domain
A label-hierarchy JSON {subfield: field} is written next to the output for the gold evaluation tree.
Responses are cached (re-runs are free); unmatched titles (similarity < --min_sim) are left unlabelled.
"""
import argparse
import difflib
import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request

API = "https://api.openalex.org/works"
SELECT = "id,display_name,publication_year,primary_topic,doi"


def norm(t):
    t = re.sub(r"^\s*title:\s*", "", str(t), flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


class Cache:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, k):
        r = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    def put(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, json.dumps(v)))
        self.db.commit()


def query(title, mailto, cache, mock=False, retries=5):
    q = norm(title)[:250]
    if not q:
        return []
    hit = cache.get(q)
    if hit is not None:
        return hit
    if mock:
        res = mock_response(title)
    else:
        params = {"filter": f"title.search:{q}", "per-page": 5, "select": SELECT}
        if mailto:
            params["mailto"] = mailto
        url = API + "?" + urllib.parse.urlencode(params)
        delay = 1.0
        for k in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    res = json.loads(r.read().decode()).get("results", [])
                break
            except Exception as e:  # 429 / transient errors -> back off
                if k == retries - 1:
                    print(f"  [fail] {q[:60]}: {e}")
                    return []
                time.sleep(delay)
                delay *= 2
        time.sleep(0.12)  # stay under ~10 requests/second
    cache.put(q, res)
    return res


def mock_response(title):
    """Offline test only: a response in OpenAlex's format."""
    return [{"id": "https://openalex.org/W1", "display_name": title, "publication_year": 2019, "doi": None,
             "primary_topic": {"display_name": "Graph Neural Networks",
                               "subfield": {"display_name": "Artificial Intelligence"},
                               "field": {"display_name": "Computer Science"},
                               "domain": {"display_name": "Physical Sciences"}}}]


def best_match(title, results, min_sim):
    t = norm(title)
    best, sim = None, 0.0
    for r in results:
        s = difflib.SequenceMatcher(None, t, norm(r.get("display_name") or "")).ratio()
        if s > sim:
            best, sim = r, s
    return (best, sim) if best is not None and sim >= min_sim else (None, sim)


def annotate(rec, title_key, results, min_sim):
    w, sim = best_match(rec.get(title_key, ""), results, min_sim)
    rec["openalex_match"] = round(sim, 3)
    if w is None:
        return False
    pt = w.get("primary_topic") or {}
    rec.update({"openalex_id": w.get("id"), "openalex_title": w.get("display_name"),
                "openalex_year": w.get("publication_year"), "year": w.get("publication_year"),
                "openalex_topic": pt.get("display_name"),
                "openalex_subfield": (pt.get("subfield") or {}).get("display_name"),
                "openalex_field": (pt.get("field") or {}).get("display_name"),
                "openalex_domain": (pt.get("domain") or {}).get("display_name")})
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mailto", default=os.environ.get("OPENALEX_MAILTO", ""))
    ap.add_argument("--include_citing", action="store_true", help="also match citing articles (about 10x calls)")
    ap.add_argument("--min_sim", type=float, default=0.90)
    ap.add_argument("--max_seeds", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="offline self-test with fake OpenAlex responses")
    a = ap.parse_args()
    data = json.load(open(a.inp))
    if a.max_seeds:
        data = data[:a.max_seeds]
    cache = Cache(os.path.splitext(a.out)[0] + "_cache.sqlite")
    n_seed = n_cit = m_seed = m_cit = 0
    hier = {}
    for k, r in enumerate(data, 1):
        n_seed += 1
        if annotate(r, "original_csv_title", query(r.get("original_csv_title", ""), a.mailto, cache, a.mock), a.min_sim):
            m_seed += 1
            if r.get("openalex_subfield") and r.get("openalex_field"):
                hier[r["openalex_subfield"]] = r["openalex_field"]
        if a.include_citing:
            for c in r.get("citing_articles") or []:
                n_cit += 1
                m_cit += annotate(c, "title", query(c.get("title", ""), a.mailto, cache, a.mock), a.min_sim)
        if k % 100 == 0:
            print(f"  {k}/{len(data)} seeds; matched {m_seed}")
    json.dump(data, open(a.out, "w"), ensure_ascii=False)
    hp = os.path.splitext(a.out)[0] + "_label_hierarchy.json"
    json.dump(hier, open(hp, "w"), indent=1, ensure_ascii=False)
    print(f"seeds matched: {m_seed}/{n_seed} ({100 * m_seed / max(n_seed, 1):.1f}%)"
          + (f"; citing matched: {m_cit}/{n_cit}" if a.include_citing else ""))
    print(f"wrote {a.out} and {hp} ({len(hier)} subfields)")


if __name__ == "__main__":
    main()
