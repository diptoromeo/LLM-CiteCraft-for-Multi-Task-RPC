"""Baseline encoders evaluated with exactly the same data, splits, features, negatives, task heads, losses and
metrics as LLM-CiteCraft: only the graph encoder is swapped (train.py Runner is reused unchanged).

Homogeneous baselines run on the paper citation graph (both directions); heterogeneous baselines run on the
full paper-author-keyword graph with relation types.

  --model  mlp | gcn | sage | gat | gatv2 | gin | appnp | sgc | gcnii | unimp | rgcn | simplehgn
(Simple-HGN is implemented in its core form: GAT attention with learnable edge-type embeddings + residual;
 the attention-residual term of the original paper is omitted.)
Usage: python baselines.py --model gatv2 [all train.py arguments]
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (APPNP, GATConv, GATv2Conv, GCN2Conv, GCNConv, GINConv, RGCNConv, SAGEConv,
                                SGConv, TransformerConv)

import train as T

BASELINES = {
    # name: (reference, year, kind)
    "mlp": ("Multi-layer perceptron on node features (no graph)", 2000, "homo"),
    "gcn": ("GCN, Kipf & Welling, ICLR", 2017, "homo"),
    "sage": ("GraphSAGE, Hamilton et al., NeurIPS", 2017, "homo"),
    "gat": ("GAT, Velickovic et al., ICLR", 2018, "homo"),
    "rgcn": ("R-GCN, Schlichtkrull et al., ESWC", 2018, "hetero"),
    "gin": ("GIN, Xu et al., ICLR", 2019, "homo"),
    "appnp": ("APPNP, Gasteiger et al., ICLR", 2019, "homo"),
    "sgc": ("SGC, Wu et al., ICML", 2019, "homo"),
    "simplehgn": ("Simple-HGN (edge-type-aware GAT), Lv et al., KDD", 2021, "hetero"),
    "gcnii": ("GCNII, Chen et al., ICML", 2020, "homo"),
    "unimp": ("UniMP / graph transformer, Shi et al., IJCAI", 2021, "homo"),
    "gatv2": ("GATv2, Brody et al., ICLR", 2022, "homo"),
}


class _NoLam(nn.Module):
    """Placeholder so profiling/report code that inspects layer.lam keeps working."""

    def __init__(self):
        super().__init__()
        self.lam = nn.ParameterDict()


class BaselineEncoder(nn.Module):
    use_checkpoint = False

    def __init__(self, kind, in_dims, rel_keys, dim=128, layers=2, heads=4, dropout=0.2):
        super().__init__()
        self.kind, self.L, self.drop = kind, layers, dropout
        self.hetero = BASELINES[kind][2] == "hetero"
        types = list(in_dims) if self.hetero else ["P"]
        self.inp = nn.ModuleDict({t: nn.Sequential(nn.LayerNorm(in_dims[t]), nn.Linear(in_dims[t], dim)) for t in types})
        self.rel_keys = list(rel_keys)
        R = len(self.rel_keys)
        conv = []
        for i in range(layers):
            if kind == "gcn":
                conv.append(GCNConv(dim, dim))
            elif kind == "sage":
                conv.append(SAGEConv(dim, dim))
            elif kind == "gat":
                conv.append(GATConv(dim, dim // heads, heads=heads, dropout=dropout))
            elif kind == "gatv2":
                conv.append(GATv2Conv(dim, dim // heads, heads=heads, dropout=dropout))
            elif kind == "gin":
                conv.append(GINConv(nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)), train_eps=True))
            elif kind == "gcnii":
                conv.append(GCN2Conv(dim, alpha=0.1, theta=0.5, layer=i + 1))
            elif kind == "unimp":
                conv.append(TransformerConv(dim, dim // heads, heads=heads, dropout=dropout, beta=True))
            elif kind == "rgcn":
                conv.append(RGCNConv(dim, dim, R, num_bases=min(R, 4)))
            elif kind == "simplehgn":
                conv.append(GATConv(dim, dim // heads, heads=heads, dropout=dropout, edge_dim=32))
            elif kind in ("mlp", "appnp"):
                conv.append(nn.Linear(dim, dim))
        if kind == "sgc":
            conv = [SGConv(dim, dim, K=2)]
        self.convs = nn.ModuleList(conv)
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in self.convs])
        self.prop = APPNP(K=10, alpha=0.1) if kind == "appnp" else None
        self.etype_emb = nn.Embedding(max(R, 1), 32) if kind == "simplehgn" else None
        self.layers = nn.ModuleList([_NoLam()])  # for report/param_breakdown compatibility

    def _homo_edges(self, graph):
        e1, e2 = graph["P__cites__P"], graph["P__citedby__P"]
        return torch.stack([torch.cat([e1["src"], e2["src"]]), torch.cat([e1["dst"], e2["dst"]])])

    def forward(self, feats, graph):
        if not self.hetero:
            x = self.inp["P"](feats["P"])
            ei = self._homo_edges(graph)
            x0 = x
            for conv, norm in zip(self.convs, self.norms):
                if self.kind in ("mlp", "appnp"):
                    h = conv(x)
                elif self.kind == "gcnii":
                    h = conv(x, x0, ei)
                else:
                    h = conv(x, ei)
                x = norm(F.gelu(h) + (x if h.shape == x.shape and self.kind != "sgc" else 0))
                x = F.dropout(x, self.drop, self.training)
            if self.prop is not None:
                x = self.prop(x, ei)
            return {"P": x}
        # heterogeneous: stack all node types into one index space with relation ids
        order = list(self.inp)
        xs, off, o = [], {}, 0
        for t in order:
            h = self.inp[t](feats[t])
            off[t] = o
            o += h.size(0)
            xs.append(h)
        x = torch.cat(xs)
        src, dst, et = [], [], []
        for r, key in enumerate(self.rel_keys):
            st, _, dt = key.split("__")
            e = graph[key]
            src.append(e["src"] + off[st])
            dst.append(e["dst"] + off[dt])
            et.append(torch.full_like(e["src"], r))
        ei = torch.stack([torch.cat(src), torch.cat(dst)])
        et = torch.cat(et)
        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, ei, edge_attr=self.etype_emb(et)) if self.etype_emb is not None else conv(x, ei, et)
            x = norm(F.gelu(h) + x)
            x = F.dropout(x, self.drop, self.training)
        return {"P": x[off["P"]:off["P"] + feats["P"].size(0)]}


def main():
    argv = sys.argv[1:]
    kind = argv[argv.index("--model") + 1]
    del argv[argv.index("--model"):argv.index("--model") + 2]
    sys.argv = [sys.argv[0]] + argv
    a = T.get_args()
    a.temporal = "none"  # baselines have no temporal decay parameters
    r = T.Runner(a)
    r.model.enc = BaselineEncoder(kind, r.d.in_dims(), r.d.rel_keys, a.dim, a.layers, a.heads, a.dropout).to(r.dev)
    test, info = r.fit()
    info["baseline"] = {"model": kind, "reference": BASELINES[kind][0], "year": BASELINES[kind][1],
                        "graph": BASELINES[kind][2]}
    T.print_report(f"{a.name} [{kind}] seed={a.seed}", test, info)
    import json
    import os

    import numpy as np
    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"{a.name}_seed{a.seed}")
    json.dump({"config": vars(a) | {"model": kind}, "test": test, "info": info}, open(stem + ".json", "w"), indent=1,
              default=str)
    pd.DataFrame([{k: v for k, v in h.items() if k != "task_w"} for h in r.history]).to_csv(stem + "_history.csv",
                                                                                               index=False)
    np.savez_compressed(stem + "_preds.npz", **{k: np.asarray(v) for k, v in r.preds.items()})


if __name__ == "__main__":
    main()
