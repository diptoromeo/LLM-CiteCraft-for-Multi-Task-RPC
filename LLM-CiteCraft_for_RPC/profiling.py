"""Time / memory profiling and theoretical complexity for LLM-CiteCraft.

Notation (as in the Method document)
  N   = #papers, A = #authors, K = #TF-IDF keywords, Cc = #LLM concepts, |V| = N + A + K + Cc
  |E| = #directed edges seen by the encoder (all relations incl. reverses), |E_cite| = #train citations
  d   = hidden size (128), H = heads (4), d_k = d/H, L = #HGT layers (3)
  C   = #topic labels, |I| = #intent classes (5), k = self-consistency samples
  d_in = input feature width of paper nodes, d_e = text-encoder width, T = tokens per abstract

Theoretical TIME complexity (multiply-accumulate operations, MACs)
  Offline
    LLM annotation       : O(N + N + |E_cite|(k+1) + C + 1) API calls        (facets, topics, intent, desc, taxonomy)
    Text encoding        : O(N · T · d_e)  (+ transformer cost O(N·T²·d_e) if a PLM is used)
    Graph construction   : O(|E| + N·log N)                                  (edge lists, TF-IDF top-k per paper)
    DLOG statistics      : O(N_lab · C²)                                     (Yᵀ Y co-occurrence)
    Tree distances       : O(C² · depth)
  Online, per epoch (forward; backward ≈ 2× forward)
    Input projection     : O(N·d_in·d + (A+K+Cc)·d_e·d)
    HGT, per layer       : O(4·|V|·d²  +  2·Σ_r|V_src(r)|·d²/H  +  2·|E|·d)
                           (type-wise K,Q,V,O projections) + (relation matrices W_att, W_msg applied once per
                           source node of each relation, then gathered) + (dot products and weighted aggregation)
    Context feature      : O(|E_cite| · d_e)                                 (recomputed on message edges)
    T1 link head         : O(|S| · (3d·d + d))  for positives and negatives
    T2 intent head       : O(|E_cite| · ((3d+1)·d + d·|I|))
    T3 prototype head    : O(N3·d² + N3·C·d + C·d_e·d) + O(C²·d) regulariser
    T4 ranking head      : O(N4 · 2d²)
  => total per epoch     : O(L·(|V|·d² + |E|·d²/H)) — linear in graph size; HALO-style heads add O(N·C·d) ≪ HGT.

Theoretical MEMORY complexity
  Parameters             : O(Σ_types d_in·d + L·(4·T_V·d² + R·2·H·d_k²) + C·d + C·d_e·d)
  Activations (training) : O(L·(|V|·d + |E|·H·d_k)) = O(L·(|V| + |E|)·d)    (attention messages dominate)
  Features (cached)      : O(N·d_in + (A+K+Cc)·d_e)
  Ontology               : O(C²)
"""
import contextlib
import os
import time
import tracemalloc

import numpy as np
import torch

try:
    import psutil
except Exception:  # psutil is optional
    psutil = None


def rss_mb():
    if psutil is None:
        return float("nan")
    return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20


class Profiler:
    """Records wall time and peak memory (Python heap via tracemalloc, process RSS, CUDA) per named stage."""

    def __init__(self, device="cpu", trace_python=True):
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.records = {}
        self.trace_python = trace_python  # tracemalloc costs memory; switch off for large graphs

    @contextlib.contextmanager
    def stage(self, name):
        cuda = self.device.type == "cuda" and torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = tracemalloc.is_tracing()
        if self.trace_python and not started:
            tracemalloc.start()
        if self.trace_python:
            tracemalloc.reset_peak()
        rss0, t0 = rss_mb(), time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak = tracemalloc.get_traced_memory()[1] if self.trace_python else float("nan")
            if self.trace_python and not started:
                tracemalloc.stop()
            r = self.records.setdefault(name, {"calls": 0, "sec_total": 0.0, "py_peak_mb": 0.0,
                                               "rss_mb": 0.0, "rss_delta_mb": 0.0, "cuda_peak_mb": 0.0})
            r["calls"] += 1
            r["sec_total"] += dt
            r["py_peak_mb"] = max(r["py_peak_mb"], peak / 2 ** 20)
            r["rss_mb"] = max(r["rss_mb"], rss_mb())
            r["rss_delta_mb"] = max(r["rss_delta_mb"], rss_mb() - rss0)
            if cuda:
                r["cuda_peak_mb"] = max(r["cuda_peak_mb"], torch.cuda.max_memory_allocated() / 2 ** 20)

    def summary(self):
        out = {}
        for k, r in self.records.items():
            out[k] = dict(r, sec_mean=r["sec_total"] / max(r["calls"], 1))
        return out


def param_breakdown(model):
    groups = {"input_projection": model.enc.inp, "hgt_layers": model.enc.layers, "t1_link_head": model.link,
              "t2_intent_head": model.intent, "t3_topic_head": model.topic, "t4_rank_head": model.rank,
              "t4_bucket_head": model.bucket}
    out = {k: int(sum(p.numel() for p in m.parameters())) for k, m in groups.items()}
    out["task_weights"] = int(model.log_vars.numel())
    out["temporal_decay_params"] = int(sum(p.numel() for l in model.enc.layers for p in l.lam.values()))
    out["total"] = int(sum(p.numel() for p in model.parameters()))
    out["total_mb_fp32"] = out["total"] * 4 / 2 ** 20
    return out


def theoretical_ops(stats):
    """Analytical MAC counts per stage (formulas in the module docstring).
    stats keys: N, A, K, Cc, V, E_enc, E_cite, S, N3, N4, C, I, d, H, L, d_in, d_e, N_lab"""
    s = {k: float(v) for k, v in stats.items()}
    d, H, L = s["d"], s["H"], s["L"]
    ops = {
        "graph_construction": s["E_enc"] + s["N"] * np.log2(max(s["N"], 2)),
        "dlog_cooccurrence": s["N_lab"] * s["C"] ** 2,
        "input_projection": s["N"] * s["d_in"] * d + (s["A"] + s["K"] + s["Cc"]) * s["d_e"] * d,
        "context_feature": s["E_cite"] * s["d_e"],
        "hgt_encoder": L * (4 * s["V"] * d ** 2 + 2 * s.get("Vsrc_rel", s["E_enc"]) * d ** 2 / H
                            + 2 * s["E_enc"] * d),
        "t1_link_head": 2 * s["S"] * (3 * d * d + d),
        "t2_intent_head": s["E_cite"] * ((3 * d + 1) * d + d * s["I"]),
        "t3_topic_head": s["N3"] * d ** 2 + s["N3"] * s["C"] * d + s["C"] * s["d_e"] * d + s["C"] ** 2 * d,
        "t4_rank_head": s["N4"] * 2 * d ** 2,
    }
    ops["heads_total"] = ops["t1_link_head"] + ops["t2_intent_head"] + ops["t3_topic_head"] + ops["t4_rank_head"]
    ops["forward_per_epoch"] = (ops["input_projection"] + ops["context_feature"] + ops["hgt_encoder"]
                                + ops["heads_total"])
    ops["train_step_per_epoch(≈3x fwd)"] = 3 * ops["forward_per_epoch"]
    mem = {
        "activations_floats": L * (s["V"] * d + s["E_enc"] * d),
        "features_floats": s["N"] * s["d_in"] + (s["A"] + s["K"] + s["Cc"]) * s["d_e"],
        "ontology_floats": s["C"] ** 2,
    }
    mem = {k: v for k, v in mem.items()}
    mem_mb = {k.replace("_floats", "_mb_fp32"): v * 4 / 2 ** 20 for k, v in mem.items()}
    return {"ops_MACs": ops, "memory_estimate": mem_mb}
