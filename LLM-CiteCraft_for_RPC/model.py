"""HGT encoder with learnable relation-wise citation-age decay + four task heads (pure PyTorch, no PyG dependency)."""
import math

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F


def scatter_softmax(score, index, n):
    H = score.size(1)
    idx = index[:, None].expand(-1, H)
    mx = torch.full((n, H), -1e30, device=score.device, dtype=score.dtype)
    mx = mx.scatter_reduce(0, idx, score, reduce="amax", include_self=True)
    ex = (score - mx[index]).exp()
    den = torch.zeros(n, H, device=score.device, dtype=score.dtype).index_add_(0, index, ex)
    return ex / (den[index] + 1e-16)


class HGTLayer(nn.Module):
    """Relation-specific K/Q/V attention (Hu et al., 2020) + citation-age decay.
    temporal='fixed'  : CiteCraft decay w=exp(-0.1|Δy|)  (attention ∝ w·exp(score), i.e. log w added to the score)
    temporal='learned': λ_r,h = softplus(θ) learned per relation and head (proposed)
    temporal='none'   : no decay"""

    def __init__(self, dim, node_types, rel_keys, heads=4, dropout=0.2, temporal="learned", lam0=0.1):
        super().__init__()
        self.h, self.dk, self.temporal, self.lam0 = heads, dim // heads, temporal, lam0
        mk = lambda: nn.ModuleDict({t: nn.Linear(dim, dim) for t in node_types})
        self.k, self.q, self.v, self.o = mk(), mk(), mk(), mk()
        self.ratt, self.rmsg = nn.ParameterDict(), nn.ParameterDict()
        self.rpri, self.lam = nn.ParameterDict(), nn.ParameterDict()
        for key in rel_keys:
            self.ratt[key] = nn.Parameter(torch.eye(self.dk).repeat(heads, 1, 1))
            self.rmsg[key] = nn.Parameter(torch.eye(self.dk).repeat(heads, 1, 1))
            self.rpri[key] = nn.Parameter(torch.ones(heads))
            self.lam[key] = nn.Parameter(torch.full((heads,), math.log(math.exp(lam0) - 1)))
        self.skip = nn.ParameterDict({t: nn.Parameter(torch.tensor(1.0)) for t in node_types})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in node_types})
        self.drop = nn.Dropout(dropout)

    def forward(self, x, graph):
        H, dk = self.h, self.dk
        K = {t: self.k[t](x[t]).view(-1, H, dk) for t in x}
        Q = {t: self.q[t](x[t]).view(-1, H, dk) for t in x}
        V = {t: self.v[t](x[t]).view(-1, H, dk) for t in x}
        buf = {t: ([], [], []) for t in x}
        for key, e in graph.items():
            st, _, dt_ = key.split("__")
            if e["src"].numel() == 0:
                continue
            # relation transform applied per source NODE, then gathered per edge (identical result, O(|V|) not O(|E|))
            ks = torch.einsum("nhd,hdf->nhf", K[st], self.ratt[key])[e["src"]]
            sc = (ks * Q[dt_][e["dst"]]).sum(-1) * self.rpri[key] / math.sqrt(dk)
            if e.get("dt") is not None and self.temporal != "none":
                lam = F.softplus(self.lam[key]) if self.temporal == "learned" else \
                    torch.full_like(self.lam[key], self.lam0)
                sc = sc - e["dt"][:, None] * lam[None, :]
            if e.get("w") is not None:
                sc = sc + torch.log(e["w"].clamp_min(1e-6))[:, None]
            msg = torch.einsum("nhd,hdf->nhf", V[st], self.rmsg[key])[e["src"]]
            buf[dt_][0].append(sc)
            buf[dt_][1].append(msg)
            buf[dt_][2].append(e["dst"])
        out = {}
        for t in x:
            n = x[t].size(0)
            if not buf[t][0]:
                out[t] = x[t]
                continue
            sc, m, idx = torch.cat(buf[t][0]), torch.cat(buf[t][1]), torch.cat(buf[t][2])
            a = self.drop(scatter_softmax(sc, idx, n))
            agg = torch.zeros(n, H, dk, device=sc.device).index_add_(0, idx, a[..., None] * m).view(n, -1)
            hnew = self.drop(self.o[t](F.gelu(agg)))
            gate = torch.sigmoid(self.skip[t])
            out[t] = self.norm[t](gate * hnew + (1 - gate) * x[t])
        return out


class Encoder(nn.Module):
    def __init__(self, in_dims, dim=128, layers=3, heads=4, dropout=0.2, temporal="learned", rel_keys=()):
        super().__init__()
        self.inp = nn.ModuleDict()
        for t, d in in_dims.items():
            if t == "P":  # feature-fusion MLP: LayerNorm -> MLP
                self.inp[t] = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim), nn.GELU(), nn.Dropout(dropout),
                                            nn.Linear(dim, dim))
            else:
                self.inp[t] = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim))
        self.layers = nn.ModuleList([HGTLayer(dim, list(in_dims), rel_keys, heads, dropout, temporal)
                                     for _ in range(layers)])

    use_checkpoint = False  # gradient checkpointing: recompute each layer in backward (memory O(1 layer))

    def forward(self, feats, graph):
        x = {t: self.inp[t](f) for t, f in feats.items()}
        for layer in self.layers:
            if self.use_checkpoint and self.training:
                keys = list(x)

                def run(*vals, layer=layer, keys=keys):
                    out = layer(dict(zip(keys, vals)), graph)
                    return tuple(out[k] for k in keys)
                x = dict(zip(keys, torch.utils.checkpoint.checkpoint(run, *[x[k] for k in keys],
                                                                     use_reentrant=False)))
            else:
                x = layer(x, graph)
        return x


def mlp(i, h, o, p=0.2):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))


class ProtoHead(nn.Module):
    """Prototype head. text mode: P = W_d·e_desc + Δ (Δ only for classes seen in training); unseen classes use the text anchor only (zero-shot)."""

    def __init__(self, dim, C, desc_emb=None, tau=0.1, seen_mask=None, kind="proto"):
        super().__init__()
        self.kind, self.tau = kind, tau
        self.proj = nn.Linear(dim, dim)
        if kind == "linear":
            self.lin = nn.Linear(dim, C)
            return
        if desc_emb is not None:
            self.register_buffer("desc", desc_emb)
            self.wd = nn.Linear(desc_emb.size(1), dim)
            self.delta = nn.Parameter(torch.zeros(C, dim))
        else:
            self.desc = None
            self.proto = nn.Parameter(torch.randn(C, dim) * 0.1)
        self.register_buffer("seen", seen_mask.float() if seen_mask is not None else torch.ones(C))

    def prototypes(self):
        if self.kind == "linear":
            return None
        if self.desc is not None:
            return self.wd(self.desc) + self.delta * self.seen[:, None]
        return self.proto

    def forward(self, h):
        if self.kind == "linear":
            return self.lin(h)
        z = F.normalize(self.proj(h), dim=-1)
        return z @ F.normalize(self.prototypes(), dim=-1).T / self.tau


class CiteModel(nn.Module):
    def __init__(self, in_dims, rel_keys, n_intent, n_cls, n_buckets, dim=128, layers=3, heads=4, dropout=0.2,
                 temporal="learned", desc_emb=None, seen_mask=None, t3_head="proto", tau=0.1):
        super().__init__()
        self.enc = Encoder(in_dims, dim, layers, heads, dropout, temporal, rel_keys)
        self.link = mlp(3 * dim, dim, 1, dropout)
        self.intent = mlp(3 * dim + 1, dim, n_intent, dropout)
        self.topic = ProtoHead(dim, n_cls, desc_emb, tau, seen_mask, t3_head)
        self.rank = mlp(dim, dim, 1, dropout)
        self.bucket = mlp(dim, dim, n_buckets, dropout)
        self.log_vars = nn.Parameter(torch.zeros(4))  # uncertainty weighting (Kendall et al., 2018)

    @staticmethod
    def pair(h, i, j):
        return torch.cat([h[i], h[j], h[i] * h[j]], -1)

    def link_logit(self, h, i, j):
        return self.link(self.pair(h, i, j)).squeeze(-1)

    def intent_logit(self, h, i, j, dy):
        return self.intent(torch.cat([self.pair(h, i, j), dy[:, None] / 10.0], -1))
