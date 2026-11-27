"""Ontology construction: DLOG (co-occurrence), LLM-induced hierarchy, hybrid (LLM skeleton + DLOG refinement), gold/prefix (evaluation).
The tree is a parent array: node 0 = root, then group nodes, then the C label nodes (not necessarily leaves)."""
import numpy as np


class Tree:
    def __init__(self, n_labels, groups=None, label_parent=None, group_names=None):
        """groups: label idx -> group idx (0..G-1) or None (directly under the root)
        label_parent: label idx -> parent label idx (DLOG refinement) or None"""
        self.C = n_labels
        G = (max([x for x in (groups or []) if x is not None], default=-1) + 1) if groups else 0
        self.G, self.group_names = G, group_names or [f"g{k}" for k in range(G)]
        self.parent = [-1] + [0] * G + [0] * n_labels
        for c in range(n_labels):
            node = 1 + G + c
            if label_parent is not None and label_parent[c] is not None:
                self.parent[node] = 1 + G + label_parent[c]
            elif groups is not None and groups[c] is not None:
                self.parent[node] = 1 + groups[c]
        self._depth = [self._d(n) for n in range(len(self.parent))]

    def _d(self, n):
        d, seen = 0, set()
        while self.parent[n] != -1:
            assert n not in seen, "cycle in ontology"
            seen.add(n)
            n, d = self.parent[n], d + 1
        return d

    def path(self, n):
        p = [n]
        while self.parent[n] != -1:
            n = self.parent[n]
            p.append(n)
        return p

    def lnode(self, c):
        return 1 + self.G + c

    def distance_matrix(self):
        """Eq.11: d(i,j) = 1 - 2 depth(LCA) / (depth(i)+depth(j)), root depth=0."""
        C = self.C
        D = np.zeros((C, C), np.float32)
        paths = [set(self.path(self.lnode(c))) for c in range(C)]
        for i in range(C):
            for j in range(C):
                if i == j:
                    continue
                common = paths[i] & paths[j]
                lca_d = max(self._depth[n] for n in common)
                di, dj = self._depth[self.lnode(i)], self._depth[self.lnode(j)]
                D[i, j] = 1 - 2 * lca_d / max(di + dj, 1)
        return D

    def top_ancestor(self, c):
        """id of the ancestor directly below the root (used for OOD-AR)."""
        p = self.path(self.lnode(c))
        return p[-2] if len(p) >= 2 else p[0]


def dlog_parents(Y, tau_hyp=0.5, min_support=3):
    """j is a parent (hypernym) of i if P(j|i) > tau and P(j|i) > P(i|j); parent(i) = argmax P(j|i)."""
    Y = np.asarray(Y, np.float32)
    co = Y.T @ Y
    df = np.diag(co).copy()
    C = len(df)
    parents, edges = [None] * C, []
    for i in range(C):
        best, bp = None, tau_hyp
        for j in range(C):
            if i == j or df[i] < min_support or co[i, j] < min_support:
                continue
            pji, pij = co[i, j] / df[i], co[i, j] / max(df[j], 1)
            if pji > tau_hyp and pji > pij:
                edges.append((i, j, float(pji)))
                if pji > bp:
                    best, bp = j, pji
        parents[i] = best
    return parents, edges


def build_tree(mode, label_names, Y_train=None, llm_groups=None, gold_groups=None, tau_hyp=0.5):
    C = len(label_names)
    lid = {l: i for i, l in enumerate(label_names)}

    def from_groups(groups_dict_list):
        names, gidx = [], [None] * C
        for k, grp in enumerate(groups_dict_list):
            names.append(grp["name"])
            for ch in grp["children"]:
                if ch in lid:
                    gidx[lid[ch]] = k
        return gidx, names

    if mode == "none":
        return Tree(C)
    if mode == "dlog":
        par, _ = dlog_parents(Y_train, tau_hyp)
        return Tree(C, label_parent=par)
    if mode in ("llm", "hybrid"):
        if not llm_groups:
            raise ValueError("no LLM ontology found (run llm_annotate.py --tasks ontology)")
        gidx, names = from_groups(llm_groups["groups"])
        par = None
        if mode == "hybrid" and Y_train is not None:
            dpar, _ = dlog_parents(Y_train, tau_hyp)
            # keep DLOG parent links only within the same LLM group (links across groups are ignored)
            par = [p if (p is not None and gidx[i] is not None and gidx[i] == gidx[p]) else None
                   for i, p in enumerate(dpar)]
            # chained parents stay within one group, so no cycles (document frequency increases monotonically)
        return Tree(C, groups=gidx, label_parent=par, group_names=names)
    if mode == "gold":
        names = sorted(set(gold_groups.values()))
        gidx = [names.index(gold_groups[l]) if l in gold_groups else None for l in label_names]
        return Tree(C, groups=gidx, group_names=names)
    if mode == "prefix":
        pre = [l.split(".")[0] for l in label_names]  # arXiv-style archive; dot-less labels form their own group
        names = sorted({p for p in pre if p})
        return Tree(C, groups=[names.index(p) if p else None for p in pre], group_names=names)
    raise ValueError(mode)


def soft_targets(label_sets, D, T_s=0.25, hard=False, exclude=None):
    """Soft hierarchical targets: y_soft(c) ∝ mean_{l in Y_p} exp(-d_ont(l,c)/T_s); excluded classes get zero mass."""
    C = D.shape[0]
    Ys = np.zeros((len(label_sets), C), np.float32)
    for n, ls in enumerate(label_sets):
        if not ls:
            continue
        if hard:
            Ys[n, ls[0]] = 1.0
        else:
            Ys[n] = np.mean([np.exp(-D[l] / T_s) for l in ls], axis=0)
    if exclude:
        Ys[:, exclude] = 0
    s = Ys.sum(1, keepdims=True)
    return np.where(s > 0, Ys / np.maximum(s, 1e-12), 0)
