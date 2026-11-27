"""Online serving of a trained LLM-CiteCraft model (standard library HTTP server; no LLM, no graph re-encoding).

It loads the checkpoint and the outputs of deploy/predict.py (embeddings.npy, meta.json, papers.csv) and answers
queries by applying the trained task heads to the cached paper embeddings.

  python deploy/serve.py --model models/arxiv.pt --pred predictions/arxiv --host 0.0.0.0 --port 8000

Endpoints (GET, JSON responses)
  /health                                   status, number of papers, model file
  /paper?id=<idx>                           topics, parent field, influence score and rank of one paper
  /search?q=<text>&limit=10                 papers whose title contains the text
  /link?src=<idx>&dst=<idx>                 probability that paper src cites paper dst
  /intent?src=<idx>&dst=<idx>               predicted citation intent with class probabilities
  /recommend?id=<idx>&k=10                  papers that <idx> is most likely to cite (candidate set: seed papers)
  /influence?k=10                           top-k papers by predicted influence
After adding new papers, rerun deploy/predict.py on the updated corpus and restart the server.
"""
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import CiteModel  # noqa: E402


class Service:
    def __init__(self, model_path, pred_dir):
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model = CiteModel(**ck["model_kwargs"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.h = torch.tensor(np.load(os.path.join(pred_dir, "embeddings.npy")))
        self.meta = json.load(open(os.path.join(pred_dir, "meta.json")))
        self.papers = pd.read_csv(os.path.join(pred_dir, "papers.csv")).set_index("paper_idx")
        self.cand = torch.tensor([i for i, s in enumerate(self.meta["is_seed"]) if s])
        self.model_path = model_path
        cit = os.path.join(pred_dir, "citations.csv")
        self.known = {}
        if os.path.exists(cit):
            for a, b in pd.read_csv(cit, usecols=["citing_idx", "cited_idx"]).itertuples(index=False):
                self.known.setdefault(int(a), set()).add(int(b))

    def _idx(self, q, key):
        i = int(q[key][0])
        if not 0 <= i < len(self.h):
            raise KeyError(f"{key} out of range (0..{len(self.h) - 1})")
        return i

    @torch.no_grad()
    def handle(self, path, q):
        if path == "/health":
            return {"status": "ok", "papers": len(self.h), "model": os.path.basename(self.model_path)}
        if path == "/paper":
            i = self._idx(q, "id")
            r = self.papers.loc[i].to_dict()
            return {"paper_idx": i, **{k: (None if pd.isna(v) else v) for k, v in r.items()}}
        if path == "/search":
            text, lim = q["q"][0].lower(), int(q.get("limit", [10])[0])
            hits = [i for i, t in enumerate(self.meta["titles"]) if text in str(t).lower()][:lim]
            return {"results": [{"paper_idx": i, "title": self.meta["titles"][i]} for i in hits]}
        if path in ("/link", "/intent"):
            i, j = self._idx(q, "src"), self._idx(q, "dst")
            ti, tj = torch.tensor([i]), torch.tensor([j])
            if path == "/link":
                return {"src": i, "dst": j, "link_prob": float(torch.sigmoid(self.model.link_logit(self.h, ti, tj)))}
            yr = self.meta["years"]
            dy = torch.tensor([abs(yr[i] - yr[j])], dtype=torch.float)  # citation age gap, as in training
            p = F.softmax(self.model.intent_logit(self.h, ti, tj, dy), -1)[0].numpy()
            names = self.meta["intents"]
            return {"src": i, "dst": j, "intent": names[int(p.argmax())],
                    "probabilities": {n: round(float(x), 4) for n, x in zip(names, p)}}
        if path == "/recommend":
            i, k = self._idx(q, "id"), int(q.get("k", [10])[0])
            sc = torch.sigmoid(self.model.link_logit(self.h, torch.full((len(self.cand),), i), self.cand)).numpy()
            out = []
            for o in np.argsort(-sc):
                c = int(self.cand[o])
                if c != i and c not in self.known.get(i, set()):
                    out.append({"paper_idx": c, "title": self.meta["titles"][c], "link_prob": round(float(sc[o]), 4)})
                if len(out) == k:
                    break
            return {"query": i, "recommendations": out}
        if path == "/influence":
            k = int(q.get("k", [10])[0])
            top = self.papers.sort_values("influence_score", ascending=False).head(k)
            return {"top": [{"paper_idx": int(i), "title": r.title, "influence_score": round(float(r.influence_score), 4)}
                            for i, r in top.iterrows()]}
        raise FileNotFoundError(path)


def make_handler(svc):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urlparse(self.path)
            try:
                body, code = svc.handle(u.path, parse_qs(u.query)), 200
            except FileNotFoundError:
                body, code = {"error": f"unknown endpoint {u.path}"}, 404
            except (KeyError, ValueError, IndexError) as e:
                body, code = {"error": f"bad request: {e}"}, 400
            data = json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            sys.stderr.write("[serve] " + fmt % args + "\n")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pred", required=True, help="output folder of deploy/predict.py")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    svc = Service(a.model, a.pred)
    print(f"LLM-CiteCraft API on http://{a.host}:{a.port}  ({len(svc.h):,} papers)")
    ThreadingHTTPServer((a.host, a.port), make_handler(svc)).serve_forever()


if __name__ == "__main__":
    main()
