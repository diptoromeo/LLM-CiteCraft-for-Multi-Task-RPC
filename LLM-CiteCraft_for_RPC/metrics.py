"""Evaluation metrics: AUC, MRR, macro-F1, accuracy, Hier-F1 (Wu-Palmer), SLC, ECE, OOD-AR, NDCG@10, Spearman."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, ndcg_score, roc_auc_score


def auc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg])) if len(pos) and len(neg) else float("nan")


def mrr(pos, neg_mat):
    """pos: (n,), neg_mat: (n,K). Ties receive half-rank credit."""
    if len(pos) == 0:
        return float("nan")
    rank = 1 + (neg_mat > pos[:, None]).sum(1) + 0.5 * (neg_mat == pos[:, None]).sum(1)
    return float(np.mean(1.0 / rank))


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro")) if len(y_true) else float("nan")


def topic_metrics(probs, label_sets, sim, soft_eval):
    """probs: (n,C) / label_sets: true label sets / sim = 1 - D_eval / soft_eval: soft targets from the evaluation ontology."""
    if len(label_sets) == 0:
        return {}
    pred = probs.argmax(1)
    acc = np.mean([p in ls for p, ls in zip(pred, label_sets)])
    hf = []
    for p, ls in zip(pred, label_sets):
        hp = max(sim[p, l] for l in ls)                       # |Ŷ|=1
        hr = np.mean([sim[l, p] for l in ls])
        hf.append(0 if hp + hr == 0 else 2 * hp * hr / (hp + hr))
    kl = np.sum(soft_eval * (np.log(soft_eval + 1e-12) - np.log(probs + 1e-12)), 1).mean()
    conf = probs.max(1)
    correct = np.array([p in ls for p, ls in zip(pred, label_sets)], float)
    ece, bins = 0.0, np.linspace(0, 1, 11)
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {"acc": float(acc) * 100, "hier_f1": float(np.mean(hf)), "slc": float(max(0.0, 1 - kl)),
            "kl": float(kl), "ece": float(ece)}


def ood_ar(probs, label_sets, top_anc):
    if len(label_sets) == 0:
        return {}
    pred = probs.argmax(1)
    ar = np.mean([top_anc[p] == top_anc[ls[0]] for p, ls in zip(pred, label_sets)])
    zs = np.mean([p == ls[0] for p, ls in zip(pred, label_sets)])
    return {"ood_ar": float(ar), "ood_zeroshot_acc": float(zs)}


def ranking(scores, target, k=10):
    if len(target) < 2:
        return {}
    return {"ndcg10": float(ndcg_score(target[None, :], scores[None, :], k=k)),
            "spearman": float(spearmanr(scores, target).correlation)}
