"""Node features: (1) PLM text embedding, (2) LLM facet-summary embedding, (3) 512-d TF-IDF (CiteCraft reproduction),
(4) keyword / LLM concept node embeddings, (5) label-description embeddings (text-anchored prototypes). -> features.pkl"""
import argparse
import json
import os
import pickle
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from profiling import Profiler


class Embedder:
    def __init__(self, name, corpus, dim=256, seed=0):
        self.name, self.st = name, None
        if name != "tfidf-svd":
            try:
                from sentence_transformers import SentenceTransformer
                self.st = SentenceTransformer(name)
                print(f"[emb] sentence-transformers: {name}")
            except Exception as e:
                print(f"[emb] '{name}' failed to load ({type(e).__name__}) -> falling back to tfidf-svd")
        if self.st is None:
            self.vec = TfidfVectorizer(stop_words="english", max_features=20000, sublinear_tf=True, min_df=1)
            X = self.vec.fit_transform(corpus)
            self.svd = TruncatedSVD(min(dim, X.shape[1] - 1), random_state=seed).fit(X)

    def encode(self, texts, bs=64):
        texts = [t if t.strip() else "empty" for t in texts]
        if self.st is not None:
            return np.asarray(self.st.encode(texts, batch_size=bs, normalize_embeddings=True,
                                             show_progress_bar=len(texts) > 2000), dtype=np.float32)
        Z = self.svd.transform(self.vec.transform(texts)).astype(np.float32)
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


def facet_text(f):
    if not f:
        return ""
    c = f.get("concepts") or []
    return (f"Problem: {f.get('problem', '')}. Method: {f.get('method', '')}. Task: {f.get('task', '')}. "
            f"Contribution: {f.get('contribution', '')}. Concepts: {', '.join(map(str, c))}")


def norm_concept(c):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\- ]", " ", str(c).lower())).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/synthetic")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--encoder", default="sentence-transformers/allenai-specter",
                    help="sentence-transformers model name or 'tfidf-svd'")
    ap.add_argument("--concept_min_count", type=int, default=2)
    args = ap.parse_args()

    g = pickle.load(open(os.path.join(args.data, "graph.pkl"), "rb"))
    P = g["papers"]
    texts = [f"{p['title']}. {p['abstract']}" for p in P]
    llm_dir = os.path.join(args.data, f"llm_{args.tag}")
    load = lambda n: json.load(open(os.path.join(llm_dir, n))) if os.path.exists(os.path.join(llm_dir, n)) else {}
    facets, descs = load("facets.json"), load("label_desc.json")

    prof = Profiler("cpu")
    ftexts = [facet_text(facets.get(str(i))) for i in range(len(P))]
    with prof.stage("encoder_fit"):
        emb = Embedder(args.encoder, texts + [t for t in ftexts if t])
    with prof.stage("paper_text_encoding  O(N·T·d_e)"):
        X_text = emb.encode(texts)
    has_llm = np.array([bool(t) for t in ftexts])
    X_llm = np.zeros_like(X_text)
    with prof.stage("facet_encoding  O(N·T_f·d_e)"):
        if has_llm.any():
            X_llm[has_llm] = emb.encode([t for t in ftexts if t])

    with prof.stage("tfidf512  O(N·T)"):
        tf = TfidfVectorizer(stop_words="english", max_features=512, sublinear_tf=True)
        X_tfidf = tf.fit_transform(texts).toarray().astype(np.float32)

    with prof.stage("keyword_encoding  O(K·d_e)"):
        K_tfidf = emb.encode(g["kw_names"]) if g["kw_names"] else np.zeros((0, X_text.shape[1]), np.float32)

    # LLM concept nodes: normalised concepts that occur at least min_count times
    pc = {i: sorted({norm_concept(c) for c in (facets.get(str(i)) or {}).get("concepts", []) if norm_concept(c)})
          for i in range(len(P))}
    cnt = Counter(c for v in pc.values() for c in v)
    cnames = sorted(c for c, n in cnt.items() if n >= args.concept_min_count)
    cid = {c: k for k, c in enumerate(cnames)}
    concept_edges = [(i, cid[c]) for i, v in pc.items() for c in v if c in cid]
    with prof.stage("concept_encoding  O(Cc·d_e)"):
        K_llm = emb.encode(cnames) if cnames else np.zeros((0, X_text.shape[1]), np.float32)

    ldesc = [descs.get(l, l.replace("_", " ").replace(".", " ")) for l in g["label_names"]]
    L_desc = emb.encode(ldesc) if ldesc else np.zeros((0, X_text.shape[1]), np.float32)
    L_name = emb.encode([l.replace("_", " ").replace(".", " ") for l in g["label_names"]]) if ldesc else L_desc

    out = dict(X_text=X_text, X_llm=X_llm, has_llm=has_llm, X_tfidf=X_tfidf, K_tfidf=K_tfidf,
               concept_names=cnames, concept_edges=concept_edges, K_llm=K_llm, L_desc=L_desc, L_name=L_name,
               encoder=emb.name if emb.st is not None else "tfidf-svd", tag=args.tag)
    path = os.path.join(args.data, f"features_{args.tag}.pkl")
    prof_out = {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in r.items()}
                for k, r in prof.summary().items()}
    json.dump(prof_out, open(os.path.join(args.data, f"features_{args.tag}_profile.json"), "w"), indent=1)
    for k, r in prof_out.items():
        print(f"  [profile] {k:<36} {r['sec_total']:8.2f}s  py_peak={r['py_peak_mb']:.1f}MB  rss={r['rss_mb']:.1f}MB")
    pickle.dump(out, open(path, "wb"))
    print(f"saved {path}: X_text{X_text.shape} llm_coverage={has_llm.mean():.2f} "
          f"kw={len(g['kw_names'])} concepts={len(cnames)} concept_edges={len(concept_edges)}")


if __name__ == "__main__":
    main()
