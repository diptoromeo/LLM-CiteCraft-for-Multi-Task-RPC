"""Merge two annotators' sheets into a gold intent file for train.py --intent_gold.

Reads <dataset>_intent_annotation.xlsx, reports agreement (Cohen's kappa, per-label counts), and writes
  <dataset>_intent_gold.csv          agreed items (citing_title, cited_title, intent) -- 'unrelated' and
                                     'cannot_tell' are kept out of the 5-class gold file but counted
  <dataset>_to_adjudicate.csv        disagreements, for a third annotator; re-run with --adjudicated to add them
Usage: python merge_annotations.py results/annotation/arxiv_intent_annotation.xlsx [--adjudicated adj.csv]
"""
import argparse
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

CLASSES = ["background", "method_use", "result_comparison", "extension", "motivation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx")
    ap.add_argument("--adjudicated", default=None, help="CSV with item_id, intent (final label for disagreements)")
    a = ap.parse_args()
    A = pd.read_excel(a.xlsx, sheet_name="Annotator_A")
    B = pd.read_excel(a.xlsx, sheet_name="Annotator_B")
    df = A[["item_id", "citing_title (A)", "cited_title (B)", "intent"]].rename(
        columns={"citing_title (A)": "citing_title", "cited_title (B)": "cited_title", "intent": "intent_A"})
    df["intent_B"] = B["intent"]
    both = df.dropna(subset=["intent_A", "intent_B"])
    print(f"{a.xlsx}: labelled by both = {len(both)}")
    if len(both):
        print(f"  observed agreement = {(both.intent_A == both.intent_B).mean():.3f}")
        print(f"  Cohen's kappa (all 7 labels) = {cohen_kappa_score(both.intent_A, both.intent_B):.3f}")
        rel = both[both.intent_A.isin(CLASSES) & both.intent_B.isin(CLASSES)]
        if len(rel) > 1:
            print(f"  Cohen's kappa (5 intent classes, n={len(rel)}) = {cohen_kappa_score(rel.intent_A, rel.intent_B):.3f}")
        print("  label counts A:", both.intent_A.value_counts().to_dict())
        print("  share 'unrelated' (A, B):", round((both.intent_A == "unrelated").mean(), 3),
              round((both.intent_B == "unrelated").mean(), 3))
    agreed = both[both.intent_A == both.intent_B].assign(intent=lambda d: d.intent_A)
    dis = both[both.intent_A != both.intent_B]
    if a.adjudicated and os.path.exists(a.adjudicated):
        adj = pd.read_csv(a.adjudicated)[["item_id", "intent"]]
        agreed = pd.concat([agreed, dis.drop(columns=[c for c in ["intent"] if c in dis]).merge(adj, on="item_id")])
        dis = dis[~dis.item_id.isin(adj.item_id)]
    stem = a.xlsx.replace("_intent_annotation.xlsx", "")
    gold = agreed[agreed.intent.isin(CLASSES)][["citing_title", "cited_title", "intent"]]
    gold.to_csv(stem + "_intent_gold.csv", index=False)
    dis[["item_id", "citing_title", "cited_title", "intent_A", "intent_B"]].to_csv(stem + "_to_adjudicate.csv",
                                                                                 index=False)
    print(f"  gold items (5 classes): {len(gold)} -> {stem}_intent_gold.csv ; to adjudicate: {len(dis)}")
    print(f"  then: python train.py --data data/processed/<dataset> --intent_gold {stem}_intent_gold.csv ...")


if __name__ == "__main__":
    main()
