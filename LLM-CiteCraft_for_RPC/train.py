"""LLM-CiteCraft training and evaluation. Every component is switched on/off by flags, so the backbone, the full model and all ablations run from this one script."""
import argparse
import copy
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import metrics as M
from profiling import Profiler, param_breakdown, theoretical_ops
from sklearn.metrics import confusion_matrix, f1_score
from llm_annotate import heuristic_intent
from model import CiteModel
from ontology import build_tree, soft_targets
from prepare_data import norm_title


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/synthetic")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--eval_tag", default="", help="tag of a second LLM's annotation folder -> stand-in intent gold")
    ap.add_argument("--intent_gold", default="", help="human-annotation CSV: citing_title,cited_title,intent")
    # --- component flags
    ap.add_argument("--feat", default="plm_llm", choices=["tfidf", "plm", "plm_llm"])
    ap.add_argument("--ctx", type=int, default=1, help="citation-context feature: mean embedding of citing papers")
    ap.add_argument("--kw", default="both", choices=["none", "tfidf", "llm", "both"])
    ap.add_argument("--intent_labels", default="llm_sc", choices=["heuristic", "llm_single", "llm_sc"])
    ap.add_argument("--ontology", default="hybrid", choices=["none", "dlog", "llm", "hybrid", "prefix"])
    ap.add_argument("--eval_ontology", default="auto", choices=["auto", "gold", "prefix", "llm", "dlog"])
    ap.add_argument("--soft", type=int, default=1, help="SHLA soft target")
    ap.add_argument("--t3_head", default="proto", choices=["proto", "linear"])
    ap.add_argument("--proto_init", default="text", choices=["random", "text", "name"])
    ap.add_argument("--pseudo", type=int, default=1, help="semi-supervised T3 on unlabelled papers with LLM pseudo-labels")
    ap.add_argument("--pl_thr", type=float, default=0.7)
    ap.add_argument("--pl_weight", type=float, default=0.5)
    ap.add_argument("--temporal", default="learned", choices=["none", "fixed", "learned"])
    ap.add_argument("--loss_w", default="uncertainty", choices=["sum", "uncertainty"])
    # --- model / training
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--T_s", type=float, default=0.25)
    ap.add_argument("--lam_hier", type=float, default=0.5)
    ap.add_argument("--lam_reg", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--sup_frac", type=float, default=0.3, help="share of training citations hidden from message passing each epoch (T1 supervision)")
    ap.add_argument("--n_neg_mrr", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="run")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--k_use", type=int, default=-1, help="use only the first k self-consistency samples (cost curve); -1 = all")
    ap.add_argument("--save_preds", type=int, default=1, help="save test predictions (.npz) for bootstrap tests and figures")
    ap.add_argument("--save_emb", type=int, default=1, help="save test-paper embeddings (for t-SNE)")
    ap.add_argument("--quiet", type=int, default=0)
    ap.add_argument("--save_model", default="", help="path of a deployable checkpoint (.pt) written after training")
    ap.add_argument("--save_all_emb", type=int, default=0, help="save embeddings of all paper nodes (for t-SNE)")
    ap.add_argument("--checkpoint", type=int, default=0, help="gradient checkpointing per HGT layer (saves memory)")
    ap.add_argument("--min_author_papers", type=int, default=1, help="drop authors with fewer papers (memory)")
    ap.add_argument("--trace_mem", type=int, default=1, help="Python-heap tracing (tracemalloc); 0 for large graphs")
    ap.add_argument("--lam_lr_mult", type=float, default=1.0,
                    help="learning-rate multiplier for decay rates λ (λ barely moves at 1.0; try 10-50)")
    return ap.parse_args()


class Data:
    def __init__(self, a):
        self.a = a
        g = pickle.load(open(os.path.join(a.data, "graph.pkl"), "rb"))
        f = pickle.load(open(os.path.join(a.data, f"features_{a.tag}.pkl"), "rb"))
        ldir = os.path.join(a.data, f"llm_{a.tag}")
        jl = lambda d, n: json.load(open(os.path.join(d, n))) if os.path.exists(os.path.join(d, n)) else None
        self.g, self.f = g, f
        self.llm = {n: jl(ldir, n + ".json") for n in ["intents", "topics", "ontology", "label_desc"]}
        self.rng = np.random.default_rng(a.seed)
        P = g["papers"]
        self.N = len(P)
        self.years = g["years"].astype(np.float32)
        E, sp = g["edges"], g["edge_split"]
        self.E = {0: E[sp == 0], 1: E[sp == 1], 2: E[sp == 2]}
        self.pos_codes = np.unique(E[:, 0].astype(np.int64) * self.N + E[:, 1])
        indeg_full = np.bincount(E[:, 1], minlength=self.N)
        self.cand = np.array([i for i in range(self.N) if P[i]["is_seed"] or indeg_full[i] > 0])
        deg_tr = np.bincount(self.E[0][:, 1], minlength=self.N)[self.cand]
        self.neg_prob = (deg_tr + 1.0) ** 0.75
        self.neg_prob /= self.neg_prob.sum()
        self.uni_prob = np.ones(len(self.cand)) / len(self.cand)
        self._features()
        self._intents()
        self._topics()
        self._influence()

    # ------------------------------------------------------------------ features / graph
    def _features(self):
        a, f, g = self.a, self.f, self.g
        base = f["X_tfidf"] if a.feat == "tfidf" else f["X_text"]
        Xp = base if a.feat != "plm_llm" else np.concatenate([f["X_text"], f["X_llm"]], 1)
        self.Xbase, self.Xp = base.astype(np.float32), Xp.astype(np.float32)
        ae = np.array(g["author_edges"], dtype=np.int64).reshape(-1, 2)
        if a.min_author_papers > 1 and len(ae):  # keep authors that bridge >= k papers (memory)
            cnt_a = np.bincount(ae[:, 0])
            keep_ids = np.where(cnt_a >= a.min_author_papers)[0]
            remap = -np.ones(len(cnt_a), np.int64)
            remap[keep_ids] = np.arange(len(keep_ids))
            ae = ae[remap[ae[:, 0]] >= 0]
            ae[:, 0] = remap[ae[:, 0]]
        A = int(ae[:, 0].max()) + 1 if len(ae) else 0
        self.n_auth = A
        Xa = np.zeros((max(A, 1), base.shape[1]), np.float32)
        cnt = np.zeros(max(A, 1), np.float32)
        np.add.at(Xa, ae[:, 0], base[ae[:, 1]])
        np.add.at(cnt, ae[:, 0], 1)
        self.Xa = Xa / np.maximum(cnt, 1)[:, None]
        self.ae = ae
        self.types = {"P": None, "A": None}
        self.static = {"A__writes__P": (ae[:, 0], ae[:, 1], None), "P__writtenby__A": (ae[:, 1], ae[:, 0], None)}
        if a.kw in ("tfidf", "both") and len(g["kw_names"]):
            ke = np.array([(i, k) for i, k, _ in g["kw_edges"]], dtype=np.int64)
            w = np.array([x for _, _, x in g["kw_edges"]], np.float32)
            w = w / w.max()
            self.Xk = f["K_tfidf"].astype(np.float32)
            self.static["P__has__K"] = (ke[:, 0], ke[:, 1], w)
            self.static["K__in__P"] = (ke[:, 1], ke[:, 0], w)
            self.types["K"] = None
        if a.kw in ("llm", "both") and len(f["concept_names"]):
            ce = np.array(f["concept_edges"], dtype=np.int64)
            self.Xc = f["K_llm"].astype(np.float32)
            self.static["P__hasc__C"] = (ce[:, 0], ce[:, 1], None)
            self.static["C__inc__P"] = (ce[:, 1], ce[:, 0], None)
            self.types["C"] = None
        self.rel_keys = ["P__cites__P", "P__citedby__P"] + list(self.static)

    def in_dims(self):
        d = {"P": self.Xp.shape[1] + (self.Xbase.shape[1] if self.a.ctx else 0), "A": self.Xa.shape[1]}
        if "K" in self.types:
            d["K"] = self.Xk.shape[1]
        if "C" in self.types:
            d["C"] = self.Xc.shape[1]
        return d

    def tensors(self, msg_edges, dev):
        T = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
        s, d = msg_edges[:, 0], msg_edges[:, 1]
        dt = np.abs(self.years[s] - self.years[d])
        graph = {"P__cites__P": dict(src=T(s), dst=T(d), dt=T(dt, torch.float)),
                 "P__citedby__P": dict(src=T(d), dst=T(s), dt=T(dt, torch.float))}
        for k, (src, dst, w) in self.static.items():
            graph[k] = dict(src=T(src), dst=T(dst), dt=None, w=None if w is None else T(w, torch.float))
        Xp = self.Xp
        if self.a.ctx:  # recomputed from message edges only (prevents leakage of supervision edges)
            ctx = np.zeros_like(self.Xbase)
            c = np.zeros(self.N, np.float32)
            np.add.at(ctx, d, self.Xbase[s])
            np.add.at(c, d, 1)
            Xp = np.concatenate([Xp, ctx / np.maximum(c, 1)[:, None]], 1)
        feats = {"P": T(Xp, torch.float), "A": T(self.Xa, torch.float)}
        if "K" in self.types:
            feats["K"] = T(self.Xk, torch.float)
        if "C" in self.types:
            feats["C"] = T(self.Xc, torch.float)
        return feats, graph

    def sample_negs(self, src, k, prob):
        out = self.cand[self.rng.choice(len(self.cand), size=(len(src), k), p=prob)]
        for _ in range(10):
            bad = (self.years[out] > self.years[src][:, None]) | \
                  np.isin(src[:, None].astype(np.int64) * self.N + out, self.pos_codes) | (out == src[:, None])
            if not bad.any():
                break
            out[bad] = self.cand[self.rng.choice(len(self.cand), size=int(bad.sum()), p=prob)]
        return out

    # ------------------------------------------------------------------ T2 intent
    def _intents(self):
        a, g = self.a, self.g
        labs = g["intents"]
        L = len(labs)
        self.n_intent = L
        P = g["papers"]
        llm = self.llm["intents"] or {}
        if a.intent_labels != "heuristic" and not llm:
            print("[warn] no LLM intent annotations -> using rule-based labels")
        self.int_y, self.int_w = {}, {}
        for sp, E in self.E.items():
            Y = np.zeros((len(E), L), np.float32)
            W = np.zeros(len(E), np.float32)
            for n, (i, j) in enumerate(E):
                r = llm.get(f"{i}_{j}")
                if a.intent_labels == "heuristic" or not llm:
                    Y[n, labs.index(heuristic_intent(P[i]["abstract"]))] = 1
                    W[n] = 1
                elif r is not None:
                    if a.intent_labels == "llm_single":
                        Y[n, labs.index(r["greedy"])] = 1
                        W[n] = 1
                    elif a.k_use > 0 and r.get("samples"):
                        v = np.zeros(L, np.float32)
                        for lab, conf in r["samples"][:a.k_use]:
                            v[labs.index(lab)] += conf
                        if v.sum() == 0:
                            v[labs.index(r["greedy"])] = 1
                        Y[n] = v / v.sum()
                        W[n] = Y[n].max()
                    else:
                        Y[n] = r["dist"]
                        W[n] = r["agree"]
            self.int_y[sp], self.int_w[sp] = Y, W
        # ---- test gold: human labels > synthetic gold > evaluation LLM > (circular) training LLM
        E = self.E[2]
        gold = -np.ones(len(E), np.int64)
        self.intent_gold_src = "none"
        if a.intent_gold and os.path.exists(a.intent_gold):
            df = pd.read_csv(a.intent_gold)
            mp = {(norm_title(r.citing_title), norm_title(r.cited_title)): r.intent for r in df.itertuples()}
            for n, (i, j) in enumerate(E):
                v = mp.get((norm_title(P[i]["title"]), norm_title(P[j]["title"])))
                if v in labs:
                    gold[n] = labs.index(v)
            self.intent_gold_src = "human"
        elif g.get("gold_intent"):
            for n, (i, j) in enumerate(E):
                v = g["gold_intent"].get((int(i), int(j)))
                if v in labs:
                    gold[n] = labs.index(v)
            self.intent_gold_src = "synthetic_gold"
        else:
            p = os.path.join(a.data, f"llm_{a.eval_tag}", "intents.json") if a.eval_tag else ""
            src = json.load(open(p)) if p and os.path.exists(p) else llm
            self.intent_gold_src = "eval_llm" if src is not llm else "train_llm(circular!)"
            for n, (i, j) in enumerate(E):
                r = src.get(f"{i}_{j}")
                if r is not None and r["agree"] >= 0.6:
                    gold[n] = labs.index(r["greedy"])
        self.int_gold = gold

    # ------------------------------------------------------------------ T3 topic + ontology
    def _topics(self):
        a, g, f = self.a, self.g, self.f
        C = len(g["label_names"])
        self.C = C
        ood = set(g["ood_classes"])
        self.ood = sorted(ood)
        ls = g["paper_labels"]
        ns = g["node_split"]
        id_lab = lambda i: [l for l in ls[i] if l not in ood]
        self.t3 = {sp: np.array([i for i in range(self.N) if ns[i] == sp and ls[i] and ls[i][0] not in ood])
                   for sp in (0, 1, 2)}
        self.t3_ood = np.array([i for i in range(self.N) if ls[i] and ls[i][0] in ood])
        Ytr = np.zeros((len(self.t3[0]), C), np.float32)
        for n, i in enumerate(self.t3[0]):
            Ytr[n, id_lab(i)] = 1
        groups = self.llm["ontology"]
        mode = a.ontology
        if mode in ("llm", "hybrid") and not groups:
            print("[warn] no LLM ontology -> using dlog")
            mode = "dlog"
        self.tree = build_tree(mode, g["label_names"], Ytr, groups)
        self.D = self.tree.distance_matrix()
        em = a.eval_ontology
        if em == "auto":
            em = "gold" if g.get("gold_label_groups") else \
                "prefix" if any("." in l for l in g["label_names"]) else "llm" if groups else "dlog"
        egroups = groups
        if a.eval_tag and os.path.exists(os.path.join(a.data, f"llm_{a.eval_tag}", "ontology.json")):
            egroups = json.load(open(os.path.join(a.data, f"llm_{a.eval_tag}", "ontology.json")))
        self.etree = build_tree(em, g["label_names"], Ytr, egroups, g.get("gold_label_groups"))
        self.eval_ontology = em
        self.De = self.etree.distance_matrix()
        self.top_anc = [self.etree.top_ancestor(c) for c in range(C)]
        # training set (+ LLM pseudo-labels)
        tr_nodes, tr_sets, tr_w = list(self.t3[0]), [id_lab(i) for i in self.t3[0]], [1.0] * len(self.t3[0])
        self.n_pseudo = 0
        if a.pseudo and self.llm["topics"]:
            lid = {l: k for k, l in enumerate(g["label_names"])}
            for k, r in self.llm["topics"].items():
                i = int(k)
                if g["papers"][i]["is_seed"] or r["confidence"] < a.pl_thr or lid[r["label"]] in ood:
                    continue
                tr_nodes.append(i)
                tr_sets.append([lid[r["label"]]])
                tr_w.append(a.pl_weight * r["confidence"])
                self.n_pseudo += 1
        self.t3_train = np.array(tr_nodes)
        self.t3_soft = soft_targets(tr_sets, self.D, a.T_s, hard=not a.soft, exclude=self.ood)
        df = Ytr.sum(0)
        spec = 1 - df / max(len(Ytr), 1)
        self.t3_w = np.array(tr_w, np.float32) * np.array([spec[s[0]] for s in tr_sets], np.float32)
        self.seen = np.array([c not in ood for c in range(C)])
        self.desc = (f["L_desc"].astype(np.float32) if a.proto_init == "text" else
                     f["L_name"].astype(np.float32) if a.proto_init == "name" else None)
        if self.desc is not None and len(self.desc) == 0:
            self.desc = None
        self.sets = lambda nodes: [list(ls[i]) for i in nodes]
        # soft targets from the evaluation ontology (SLC)
        self.soft_eval = lambda nodes: soft_targets(self.sets(nodes), self.De, a.T_s)

    # ------------------------------------------------------------------ T4 influence
    def _influence(self):
        ns, y = self.g["node_split"], self.g["influence_target"].astype(np.float32)
        self.t4 = {sp: np.where(ns == sp)[0] for sp in (0, 1, 2)}
        self.t4_y = y
        tr = y[self.t4[0]]
        qs = np.unique(np.quantile(tr, [1 / 3, 2 / 3])) if len(tr) else np.array([0.5])
        self.bucket_edges = qs
        self.bucket = np.digitize(y, qs, right=True)
        self.n_buckets = len(qs) + 1


def soft_focal(logits, y, w, gamma):
    logp = F.log_softmax(logits, -1)
    loss = -(y * (1 - logp.exp()) ** gamma * logp).sum(-1)
    return (loss * w).sum() / w.sum().clamp_min(1e-8)


class Runner:
    def __init__(self, a):
        self.a = a
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        self.dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                                ("cpu" if a.device == "auto" else a.device))
        self.prof = Profiler(self.dev, trace_python=bool(a.trace_mem))
        with self.prof.stage("data_and_features_load"):
            self.d = d = Data(a)
        self.model_kwargs = dict(in_dims=d.in_dims(), rel_keys=list(d.rel_keys), n_intent=d.n_intent, n_cls=d.C,
                                 n_buckets=d.n_buckets, dim=a.dim, layers=a.layers, heads=a.heads,
                                 dropout=a.dropout, temporal=a.temporal,
                                 desc_emb=None if d.desc is None else torch.tensor(d.desc),
                                 seen_mask=torch.tensor(d.seen), t3_head=a.t3_head, tau=a.tau)
        self.model = CiteModel(**self.model_kwargs).to(self.dev)
        self.model.enc.use_checkpoint = bool(a.checkpoint)
        self.T = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), dtype=dt, device=self.dev)
        # fixed evaluation negatives
        self.eval_negs = {sp: d.sample_negs(d.E[sp][:, 0], a.n_neg_mrr, d.uni_prob) for sp in (1, 2)}
        self.D_t = self.T(d.D, torch.float)
        self.seen_t = self.T(d.seen, torch.bool)
        ont_pairs = [(i, j, 1 - d.D[i, j]) for i in range(d.C) for j in range(i + 1, d.C)
                     if d.D[i, j] < 1 and d.seen[i] and d.seen[j]]
        self.ont_pairs = ont_pairs

    def topic_logits(self, h, nodes, train=False):
        lg = self.model.topic(h[self.T(nodes)])
        if train:
            lg = lg.masked_fill(~self.seen_t[None, :], -1e4)
        return lg

    def losses(self, h, sup):
        a, d, T = self.a, self.d, self.T
        L = {}
        # T1 link (degree-aware negative)
        neg = d.sample_negs(sup[:, 0], 1, d.neg_prob)[:, 0]
        lp = self.model.link_logit(h, T(sup[:, 0]), T(sup[:, 1]))
        ln = self.model.link_logit(h, T(sup[:, 0]), T(neg))
        L["t1"] = F.binary_cross_entropy_with_logits(torch.cat([lp, ln]),
                                                     torch.cat([torch.ones_like(lp), torch.zeros_like(ln)]))
        # T2 intent (soft focal loss, weighted by agreement)
        E = d.E[0]
        dy = T(np.abs(d.years[E[:, 0]] - d.years[E[:, 1]]), torch.float)
        li = self.model.intent_logit(h, T(E[:, 0]), T(E[:, 1]), dy)
        L["t2"] = soft_focal(li, T(d.int_y[0], torch.float), T(d.int_w[0], torch.float), a.gamma)
        # T3 topic: ontology-aware loss (soft CE + λ_hier·y_softᵀ D ŷ) + λ_reg·prototype regulariser
        if len(d.t3_train) == 0:
            L["t3"] = h.sum() * 0
            lg = None
        else:
            lg = self.topic_logits(h, d.t3_train, train=True)
        if lg is not None:
            self._t3_loss(lg, L)
        nodes = d.t4[0]
        s = self.model.rank(h[T(nodes)]).squeeze(-1)
        tgt = T(np.log1p(d.t4_y[nodes]), torch.float)
        L["t4"] = -(F.softmax(tgt, 0) * F.log_softmax(s, 0)).sum() + \
            F.cross_entropy(self.model.bucket(h[T(nodes)]), T(d.bucket[nodes]))
        lv = self.model.log_vars
        if a.loss_w == "uncertainty":
            total = sum(torch.exp(-lv[k]) * L[n] + lv[k] for k, n in enumerate(["t1", "t2", "t3", "t4"]))
        else:
            total = sum(L.values())
        return total, {k: round(v.item(), 4) for k, v in L.items()}

    def _t3_loss(self, lg, L):
        a, d, T = self.a, self.d, self.T
        ys, w = T(d.t3_soft, torch.float), T(d.t3_w, torch.float)
        logp = F.log_softmax(lg, -1)
        ce = (-(ys * logp).sum(-1) * w).sum() / w.sum()
        hier = ((ys @ self.D_t) * logp.exp()).sum(-1).mean()
        L["t3"] = ce + a.lam_hier * hier
        protos = self.model.topic.prototypes()
        if protos is not None and self.ont_pairs and a.lam_reg > 0:
            pn = F.normalize(protos, dim=-1)
            reg = sum(wt * (pn[i] - pn[j]).pow(2).sum() for i, j, wt in self.ont_pairs) / len(self.ont_pairs)
            L["t3"] = L["t3"] + a.lam_reg * reg

    @torch.no_grad()
    def evaluate(self, sp, keep=False):
        a, d, T = self.a, self.d, self.T
        self.model.eval()
        feats, graph = d.tensors(d.E[0], self.dev)
        h = self.model.enc(feats, graph)["P"]
        r, P = {}, {}
        E = d.E[sp]
        if len(E):
            negs = self.eval_negs[sp]
            ps = self.model.link_logit(h, T(E[:, 0]), T(E[:, 1])).cpu().numpy()
            src = np.repeat(E[:, 0], negs.shape[1])
            ns = self.model.link_logit(h, T(src), T(negs.reshape(-1))).cpu().numpy().reshape(negs.shape)
            r["auc"] = M.auc(ps, ns[:, 0]) * 100
            r["mrr"] = M.mrr(ps, ns)
            r["hits10"] = float(np.mean(1 + (ns > ps[:, None]).sum(1) <= 10))
            P.update(link_pos=ps, link_neg=ns)
            dy = T(np.abs(d.years[E[:, 0]] - d.years[E[:, 1]]), torch.float)
            pred = self.model.intent_logit(h, T(E[:, 0]), T(E[:, 1]), dy).argmax(-1).cpu().numpy()
            if sp == 2:
                m = d.int_gold >= 0
                r["intent_f1"] = M.macro_f1(d.int_gold[m], pred[m])
                r["intent_acc"] = float(np.mean(d.int_gold[m] == pred[m])) if m.any() else float("nan")
                r["intent_n_gold"] = int(m.sum())
                P.update(intent_pred=pred[m], intent_gold=d.int_gold[m])
            else:
                m = d.int_w[sp] > 0
                r["intent_f1"] = M.macro_f1(d.int_y[sp][m].argmax(1), pred[m])
        nodes = d.t3[sp]
        if len(nodes):
            pr = F.softmax(self.topic_logits(h, nodes), -1).cpu().numpy()
            r.update(M.topic_metrics(pr, d.sets(nodes), 1 - d.De, d.soft_eval(nodes)))
            prim = np.array([d.g["paper_labels"][i][0] for i in nodes])
            P.update(topic_prob=pr, topic_true=prim, topic_nodes=nodes,
                     topic_top_anc=np.array(d.top_anc), topic_sim=1 - d.De)
            if keep and a.save_emb:
                P.update(emb=h[T(nodes)].cpu().numpy())
        if sp == 2 and len(d.t3_ood):
            pr = F.softmax(self.topic_logits(h, d.t3_ood), -1).cpu().numpy()
            r.update(M.ood_ar(pr, d.sets(d.t3_ood), d.top_anc))
            P.update(ood_prob=pr, ood_true=np.array([d.g["paper_labels"][i][0] for i in d.t3_ood]))
        nodes = d.t4[sp]
        if len(nodes):
            sc = self.model.rank(h[T(nodes)]).squeeze(-1).cpu().numpy()
            r.update(M.ranking(sc, d.t4_y[nodes]))
            P.update(rank_score=sc, rank_true=d.t4_y[nodes])
        keys = [("auc", 100), ("mrr", 1), ("intent_f1", 1), ("acc", 100), ("hier_f1", 1), ("slc", 1),
                ("ood_ar", 1), ("ndcg10", 1)]
        vals = [r[k] / s for k, s in keys if k in r and not np.isnan(r[k])]
        r["M_bar"] = float(np.mean(vals)) if vals else float("nan")
        return (r, P) if keep else r

    def llm_zeroshot(self):
        d, g = self.d, self.d.g
        tp = d.llm["topics"]
        if not tp:
            return {}
        lid = {l: k for k, l in enumerate(g["label_names"])}
        out = {}
        te = [i for i in d.t3[2] if str(i) in tp]
        if te:
            pred = [lid[tp[str(i)]["label"]] for i in te]
            out["llm_zs_acc"] = float(np.mean([p in g["paper_labels"][i] for p, i in zip(pred, te)]) * 100)
            sim = 1 - d.De
            out["llm_zs_hier_f1"] = float(np.mean(
                [2 * max(sim[p, l] for l in g["paper_labels"][i]) * np.mean([sim[l, p] for l in g["paper_labels"][i]])
                 / max(max(sim[p, l] for l in g["paper_labels"][i]) + np.mean(
                     [sim[l, p] for l in g["paper_labels"][i]]), 1e-9) for p, i in zip(pred, te)]))
        oo = [i for i in d.t3_ood if str(i) in tp]
        if oo:
            pred = [lid[tp[str(i)]["label"]] for i in oo]
            out["llm_zs_ood_ar"] = float(np.mean([d.top_anc[p] == d.top_anc[g["paper_labels"][i][0]]
                                                  for p, i in zip(pred, oo)]))
        return out

    def fit(self):
        a, d = self.a, self.d
        lam_p = [p for n, p in self.model.named_parameters() if ".lam." in n]
        lam_ids = {id(p) for p in lam_p}
        rest = [p for p in self.model.parameters() if id(p) not in lam_ids]
        opt = torch.optim.AdamW([{"params": rest}, {"params": lam_p, "lr": a.lr * a.lam_lr_mult, "weight_decay": 0}],
                                lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=1e-6)
        best, best_state, bad, best_ep, t0 = -1e9, None, 0, 0, time.time()
        E0 = d.E[0]
        self.history = []
        for ep in range(1, a.epochs + 1):
            te = time.perf_counter()
            with self.prof.stage("train_epoch(fwd+bwd)"):
                self.model.train()
                perm = d.rng.permutation(len(E0))
                nsup = max(1, int(a.sup_frac * len(E0)))
                sup, msg = E0[perm[:nsup]], E0[perm[nsup:]]
                feats, graph = d.tensors(msg, self.dev)
                h = self.model.enc(feats, graph)["P"]
                loss, parts = self.losses(h, sup)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
            self._last_sup = len(sup)
            with self.prof.stage("validation"):
                v = self.evaluate(1)
            score = np.nanmean([v.get("auc", np.nan) / 100, v.get("acc", np.nan) / 100,
                                v.get("intent_f1", np.nan), v.get("ndcg10", np.nan)])
            self.history.append(dict(epoch=ep, loss=loss.item(), **{f"loss_{k}": x for k, x in parts.items()},
                                     **{f"val_{k}": x for k, x in v.items()}, val_score=float(score),
                                     sec=time.perf_counter() - te,
                                     task_w={k: float(torch.exp(-x)) for k, x in
                                             zip(["t1", "t2", "t3", "t4"], self.model.log_vars.detach())}))
            if score > best:
                best, bad, best_ep, best_state = score, 0, ep, copy.deepcopy(self.model.state_dict())
            else:
                bad += 1
            if not a.quiet and (ep % 10 == 0 or ep == 1):
                print(f"ep{ep:3d} loss={loss.item():.3f} {parts} val={score:.4f} ({self.history[-1]['sec']:.2f}s)")
            if bad >= a.patience:
                print(f"early stop @ {ep} (best epoch {best_ep})")
                break
        train_sec = time.time() - t0
        self.model.load_state_dict(best_state)
        with self.prof.stage("test_inference(full graph)"):
            test, preds = self.evaluate(2, keep=True)
        test.update(self.llm_zeroshot())
        self.preds = preds
        if a.save_all_emb:
            with torch.no_grad():
                self.model.eval()
                feats, graph = d.tensors(d.E[0], self.dev)
                self.all_emb = self.model.enc(feats, graph)["P"].cpu().numpy()
        info = self.report(best, best_ep, train_sec)
        return test, info

    def report(self, best, best_ep, train_sec):
        a, d, m = self.a, self.d, self.model
        lam = {}
        if a.layers and a.temporal != "none":
            for li, layer in enumerate(m.enc.layers):
                for k, v in layer.lam.items():
                    if "cite" in k:
                        val = F.softplus(v) if a.temporal == "learned" else torch.full_like(v, layer.lam0)
                        lam[f"layer{li + 1}:{k}"] = [round(float(x), 4) for x in val.detach().cpu()]
        per_class, cm = {}, None
        if "intent_pred" in self.preds and len(self.preds["intent_gold"]):
            y, p = self.preds["intent_gold"], self.preds["intent_pred"]
            f = f1_score(y, p, labels=list(range(d.n_intent)), average=None, zero_division=0)
            per_class = dict(zip(d.g["intents"], [float(x) for x in f]))
            cm = confusion_matrix(y, p, labels=list(range(d.n_intent))).tolist()
        n_enc_edges = sum(len(x[0]) for x in d.static.values()) + 2 * len(d.E[0])
        stats = dict(N=d.N, A=d.n_auth, K=len(getattr(d, "Xk", [])),
                     Cc=len(getattr(d, "Xc", [])), V=d.N + d.n_auth + len(getattr(d, "Xk", []))
                     + len(getattr(d, "Xc", [])), E_enc=n_enc_edges, E_cite=len(d.E[0]),
                     S=getattr(self, "_last_sup", 0), N3=len(d.t3_train), N4=len(d.t4[0]), C=d.C, I=d.n_intent,
                     d=a.dim, H=a.heads, L=a.layers, d_in=d.in_dims()["P"], d_e=d.Xbase.shape[1],
                     N_lab=len(d.t3[0]),
                     Vsrc_rel=sum({"P": d.N, "A": d.n_auth, "K": len(getattr(d, "Xk", [])),
                                   "C": len(getattr(d, "Xc", []))}[k.split("__")[0]] for k in d.rel_keys))
        return dict(intent_gold_src=d.intent_gold_src, eval_ontology=d.eval_ontology, n_pseudo=d.n_pseudo,
                    edge_split_mode=d.g["edge_split_mode"], node_split_mode=d.g["node_split_mode"],
                    best_val=float(best), best_epoch=best_ep, epochs_run=len(self.history), train_sec=train_sec,
                    params=param_breakdown(m), profile=self.prof.summary(), graph_stats=stats,
                    complexity=theoretical_ops(stats), learned_lambda=lam, intent_per_class_f1=per_class,
                    intent_confusion=cm, intent_classes=d.g["intents"], label_names=d.g["label_names"],
                    ood_labels=[d.g["label_names"][c] for c in d.ood],
                    task_weights_final=self.history[-1]["task_w"] if self.history else {})


def print_report(name, test, info):
    bar = "=" * 78
    print(f"\n{bar}\nRESULT  {name}\n{bar}")
    groups = [("T1 link", ["auc", "mrr", "hits10"]), ("T2 intent", ["intent_f1", "intent_acc", "intent_n_gold"]),
              ("T3 topic", ["acc", "hier_f1", "slc", "kl", "ece"]),
              ("T3 OOD", ["ood_ar", "ood_zeroshot_acc"]), ("T4 influence", ["ndcg10", "spearman"]),
              ("LLM zero-shot", ["llm_zs_acc", "llm_zs_hier_f1", "llm_zs_ood_ar"]), ("Aggregate", ["M_bar"])]
    for g, ks in groups:
        vals = [f"{k}={test[k]:.4f}" if isinstance(test.get(k), float) else f"{k}={test[k]}" for k in ks if k in test]
        if vals:
            print(f"  {g:<14}: " + "  ".join(vals))
    if info["intent_per_class_f1"]:
        print("  intent per-class F1: " + "  ".join(f"{k}={v:.3f}" for k, v in info["intent_per_class_f1"].items()))
    print(f"  setup         : gold={info['intent_gold_src']} eval_ontology={info['eval_ontology']} "
          f"pseudo={info['n_pseudo']} split={info['edge_split_mode']}/{info['node_split_mode']}")
    print(f"  training      : epochs={info['epochs_run']} best_epoch={info['best_epoch']} "
          f"best_val={info['best_val']:.4f} wall={info['train_sec']:.1f}s")
    print("  parameters    : " + "  ".join(f"{k}={v:,}" if isinstance(v, int) else f"{k}={v:.2f}"
                                          for k, v in info["params"].items()))
    print("  profile (measured):")
    for k, r in info["profile"].items():
        print(f"    {k:<28} calls={r['calls']:<4} mean={r['sec_mean'] * 1000:9.1f} ms  total={r['sec_total']:8.2f} s"
              f"  py_peak={r['py_peak_mb']:8.1f} MB  rss={r['rss_mb']:8.1f} MB  cuda_peak={r['cuda_peak_mb']:.1f} MB")
    print("  complexity (theoretical MACs per epoch):")
    for k, v in info["complexity"]["ops_MACs"].items():
        print(f"    {k:<32} {v:14,.0f}")
    print("  memory estimate: " + "  ".join(f"{k}={v:.2f}" for k, v in info["complexity"]["memory_estimate"].items()))
    print("  graph stats   : " + "  ".join(f"{k}={v}" for k, v in info["graph_stats"].items()))
    if info["learned_lambda"]:
        print("  temporal decay λ (per head): " + "; ".join(f"{k}={v}" for k, v in info["learned_lambda"].items()))
    print("  final task weights exp(-η): " + "  ".join(f"{k}={v:.3f}" for k, v in info["task_weights_final"].items()))
    print(bar)


def main():
    a = get_args()
    r = Runner(a)
    test, info = r.fit()
    print_report(f"{a.name} seed={a.seed}", test, info)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"{a.name}_seed{a.seed}")
    json.dump({"config": vars(a), "test": test, "info": info}, open(stem + ".json", "w"), indent=1, default=str)
    pd.DataFrame([{k: v for k, v in h.items() if k != "task_w"} | {f"w_{k}": v for k, v in h["task_w"].items()}
                  for h in r.history]).to_csv(stem + "_history.csv", index=False)
    if a.save_preds:
        np.savez_compressed(stem + "_preds.npz", **{k: np.asarray(v) for k, v in r.preds.items()})
    if a.save_all_emb:
        np.save(stem + "_allemb.npy", r.all_emb.astype(np.float32))
    if a.save_model:
        save_checkpoint(r, a.save_model)
        print(f"saved deployable model -> {a.save_model}")
    print(f"saved -> {stem}.json / _history.csv / _preds.npz")


def save_checkpoint(r, path):
    """Everything needed to rebuild the trained model for inference (no LLM, no training data required)."""
    d = r.d
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"format": "llm-citecraft/1", "state_dict": r.model.state_dict(), "model_kwargs": r.model_kwargs,
                "args": vars(r.a), "label_names": list(d.g["label_names"]), "intents": list(d.g["intents"]),
                "top_anc": list(map(int, d.top_anc)), "ood_classes": list(map(int, d.g.get("ood_classes", []))),
                "n_buckets": int(d.n_buckets)}, path)


if __name__ == "__main__":
    main()
