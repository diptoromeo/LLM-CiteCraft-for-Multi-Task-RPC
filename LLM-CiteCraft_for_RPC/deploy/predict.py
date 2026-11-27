"""Batch inference with a trained LLM-CiteCraft model. No LLM is called.

Given a deployable checkpoint (train.py --save_model) and a processed corpus (prepare_data.py + build_features.py,
which may contain newly added papers), this script encodes the whole graph once and writes:

  papers.csv          every paper: top-k topics with probabilities, parent field, influence score
  citations.csv       every citation in the graph: link probability, predicted intent and intent probabilities
  recommendations.csv for each query paper: top-k papers it is likely to cite (existing citations excluded)
  embeddings.npy      final paper embeddings (used by deploy/serve.py for fast online queries)
  meta.json           paper index, titles, label and intent names, run information

Usage
  python deploy/predict.py --model models/arxiv.pt --data data/processed/arxiv --out predictions/arxiv \
         [--topk 3] [--recommend seeds|all|none|<comma-separated paper indices>] [--k 10] [--device cpu]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import train as T  # noqa: E402
from model import CiteModel  # noqa: E402


def load(model_path, data_dir, device):
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    if ck.get("format") != "llm-citecraft/1":
        raise ValueError(f"{model_path} is not an LLM-CiteCraft checkpoint")
    a = argparse.Namespace(**ck["args"])
    a.data, a.device, a.quiet, a.trace_mem, a.checkpoint = data_dir, device, 1, 0, 0
    d = T.Data(a)
    if list(d.g["label_names"]) != ck["label_names"]:
        raise ValueError("the corpus has a different topic set from the one the model was trained on; "
                         "rebuild the corpus with the same label inventory (same --label_col/--ood_classes)")
    if d.in_dims() != ck["model_kwargs"]["in_dims"]:
        raise ValueError(f"feature dimensions differ: corpus {d.in_dims()} vs model {ck['model_kwargs']['in_dims']}; "
                         "use the same text encoder in build_features.py")
    model = CiteModel(**ck["model_kwargs"])
    model.load_state_dict(ck["state_dict"])
    model.eval().to(device)
    return ck, a, d, model


def parent_name(label):
    return label.split(".")[0] if "." in label else label


@torch.no_grad()
def run(model_path, data_dir, out, topk=3, recommend="seeds", k=10, device="cpu", batch=4096):
    t0 = time.time()
    ck, a, d, model = load(model_path, data_dir, device)
    dev = torch.device(device)
    Tt = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
    E_all = np.concatenate([d.E[s] for s in (0, 1, 2) if len(d.E[s])])
    # message passing over every known citation (deployment: all observed links are available)
    feats, graph = d.tensors(E_all, dev)
    h = model.enc(feats, graph)["P"]
    t_enc = time.time() - t0
    papers = [dict(p, title=" ".join(str(p["title"]).split())) for p in d.g["papers"]]  # normalise whitespace
    N = len(papers)
    os.makedirs(out, exist_ok=True)

    # ---- topics and influence for every paper
    labels = ck["label_names"]
    rows = []
    for s in range(0, N, batch):
        idx = np.arange(s, min(N, s + batch))
        hb = h[Tt(idx)]
        infl = model.rank(hb).squeeze(-1).cpu().numpy()
        if labels:
            pr = F.softmax(model.topic(hb), -1).cpu().numpy()
            top = np.argsort(-pr, 1)[:, :topk]
        for r, i in enumerate(idx):
            row = {"paper_idx": int(i), "title": papers[i]["title"], "is_seed": bool(papers[i]["is_seed"]),
                   "year": papers[i].get("year"), "influence_score": float(infl[r])}
            if labels:
                for j in range(topk):
                    row[f"topic_{j + 1}"] = labels[top[r, j]]
                    row[f"prob_{j + 1}"] = round(float(pr[r, top[r, j]]), 4)
                row["parent_field"] = parent_name(labels[top[r, 0]])
            rows.append(row)
    P = pd.DataFrame(rows)
    P["influence_rank"] = P.influence_score.rank(ascending=False, method="min").astype(int)
    P.to_csv(os.path.join(out, "papers.csv"), index=False)

    # ---- every citation: link probability and intent
    intents = ck["intents"]
    crow = []
    for s in range(0, len(E_all), batch):
        E = E_all[s:s + batch]
        i, j = Tt(E[:, 0]), Tt(E[:, 1])
        lp = torch.sigmoid(model.link_logit(h, i, j)).cpu().numpy()
        dy = Tt(np.abs(d.years[E[:, 0]] - d.years[E[:, 1]]), torch.float)
        ip = F.softmax(model.intent_logit(h, i, j, dy), -1).cpu().numpy()
        for r, (a_, b_) in enumerate(E):
            row = {"citing_idx": int(a_), "cited_idx": int(b_), "citing_title": papers[a_]["title"],
                   "cited_title": papers[b_]["title"], "link_prob": round(float(lp[r]), 4),
                   "intent": intents[int(ip[r].argmax())]}
            row.update({f"p_{n}": round(float(ip[r, c]), 4) for c, n in enumerate(intents)})
            crow.append(row)
    pd.DataFrame(crow).to_csv(os.path.join(out, "citations.csv"), index=False)

    # ---- citation recommendations
    cand = np.array([i for i, p in enumerate(papers) if p["is_seed"]])
    if recommend == "none":
        queries = np.array([], dtype=int)
    elif recommend == "seeds":
        queries = cand
    elif recommend == "all":
        queries = np.arange(N)
    else:
        queries = np.array([int(x) for x in recommend.split(",")])
    known = {}
    for a_, b_ in E_all:
        known.setdefault(int(a_), set()).add(int(b_))
    rrow = []
    for q in queries:
        qq = np.full(len(cand), q)
        sc = torch.sigmoid(model.link_logit(h, Tt(qq), Tt(cand))).cpu().numpy()
        mask = np.array([c != q and c not in known.get(int(q), set()) for c in cand])
        order = np.argsort(-np.where(mask, sc, -1))[:k]
        for rank, o in enumerate(order, 1):
            if mask[o]:
                rrow.append({"query_idx": int(q), "query_title": papers[q]["title"], "rank": rank,
                             "recommended_idx": int(cand[o]), "recommended_title": papers[cand[o]]["title"],
                             "link_prob": round(float(sc[o]), 4)})
    pd.DataFrame(rrow).to_csv(os.path.join(out, "recommendations.csv"), index=False)

    np.save(os.path.join(out, "embeddings.npy"), h.cpu().numpy().astype(np.float32))
    meta = {"model": os.path.abspath(model_path), "data": os.path.abspath(data_dir), "n_papers": N,
            "n_citations": int(len(E_all)), "label_names": labels, "intents": intents,
            "titles": [p["title"] for p in papers], "is_seed": [bool(p["is_seed"]) for p in papers],
            "years": [float(y) for y in d.years],
            "encode_seconds": round(t_enc, 2), "total_seconds": round(time.time() - t0, 2)}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    print(f"encoded {N:,} papers / {len(E_all):,} citations in {t_enc:.1f}s; wrote papers.csv, citations.csv, "
          f"recommendations.csv ({len(rrow):,} rows), embeddings.npy to {out} ({meta['total_seconds']}s total)")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--recommend", default="seeds")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run(a.model, a.data, a.out, a.topk, a.recommend, a.k, a.device)


if __name__ == "__main__":
    main()
