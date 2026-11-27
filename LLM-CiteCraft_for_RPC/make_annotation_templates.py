"""Create T2 (citation-intent) annotation workbooks for human gold labels.

For each dataset, samples N test-split citations (stratified by the keyword-rule label so rare intents appear),
and writes <dataset>_intent_annotation.xlsx with sheets:
  Instructions  - task, label definitions, legend, worked example
  Annotator_A   - one row per citation; yellow cells to fill (intent, confidence, notes)
  Annotator_B   - identical copy for the second annotator
  Agreement     - live formulas: items labelled by both, observed agreement, chance agreement, Cohen's kappa,
                  per-label counts
After annotation, run merge_annotations.py to compute kappa and write the gold CSV that train.py reads
(--intent_gold), with disagreements listed for adjudication.
"""
import argparse
import os
import pickle

import numpy as np
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from llm_annotate import heuristic_intent

LABELS = ["background", "method_use", "result_comparison", "extension", "motivation", "unrelated", "cannot_tell"]
DEFS = {
    "background": "B is cited as general background or related work.",
    "method_use": "A uses or adopts a method, tool, dataset or model from B.",
    "result_comparison": "A compares its results or findings with B (e.g. B is a baseline).",
    "extension": "A directly extends, improves or builds on B.",
    "motivation": "B is cited to motivate a problem, limitation or gap that A addresses.",
    "unrelated": "A and B are about unrelated topics; A would very likely not cite B.",
    "cannot_tell": "Related, but the abstracts give too little information to decide the intent.",
}
F = "Arial"
HDR = PatternFill("solid", start_color="1F4E78")
INPUT = PatternFill("solid", start_color="FFFF00")
THIN = Side(style="thin", color="BFBFBF")


def sample(g, n, seed):
    rng = np.random.default_rng(seed)
    E = g["edges"][g["edge_split"] == 2]
    P = g["papers"]
    by = {}
    for i, j in E:
        by.setdefault(heuristic_intent(P[i]["abstract"]), []).append((int(i), int(j)))
    per = n // (2 * len(by)) if by else 0          # up to half of the sample spread over rule classes
    pick = []
    for lab, v in by.items():
        idx = rng.permutation(len(v))[:per]
        pick += [v[k] for k in idx]
    rest = [e for v in by.values() for e in v if e not in set(pick)]
    idx = rng.permutation(len(rest))[:max(0, n - len(pick))]
    pick += [rest[k] for k in idx]
    rng.shuffle(pick)
    return pick[:n]


def annotator_sheet(ws, P, pairs, name):
    hdr = ["item_id", "citing_title (A)", "citing_abstract (A)", "cited_title (B)", "cited_abstract (B)",
           "intent", "confidence (1-3)", "notes"]
    ws.append(hdr)
    for c in ws[1]:
        c.font = Font(name=F, bold=True, color="FFFFFF")
        c.fill = HDR
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for k, (i, j) in enumerate(pairs, 1):
        ws.append([k, P[i]["title"], P[i]["abstract"], P[j]["title"], P[j]["abstract"], None, None, None])
    widths = [8, 32, 70, 32, 70, 20, 12, 30]
    for col, w in zip("ABCDEFGH", widths):
        ws.column_dimensions[col].width = w
    last = len(pairs) + 1
    for row in ws.iter_rows(min_row=2, max_row=last):
        for c in row:
            c.font = Font(name=F, size=9)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)
        for c in row[5:8]:
            c.fill = INPUT
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True,
                        errorTitle="Invalid label", error="Choose a label from the list.")
    dv2 = DataValidation(type="list", formula1='"1,2,3"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(dv2)
    dv.add(f"F2:F{last}")
    dv2.add(f"G2:G{last}")
    ws.freeze_panes = "B2"
    ws["F1"].comment = Comment("Fill in: choose one label per row (see Instructions).", name)


def build(ds, nm, n, seed, out):
    g = pickle.load(open(f"data/processed/{ds}/graph.pkl", "rb"))
    pairs = sample(g, n, seed)
    P = g["papers"]
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    lines = [
        (f"Citation-intent annotation: {nm} ({len(pairs)} citations)", True),
        ("", False),
        ("Task: each row is a citation from paper A (citing) to paper B (cited). Read both titles and abstracts "
         "and choose the single most plausible reason why A cites B.", False),
        ("Two annotators label independently: annotator 1 uses sheet Annotator_A, annotator 2 uses Annotator_B. "
         "Do not look at the other sheet.", False),
        ("Legend: fill only the yellow cells (columns F-H). Column F intent is required; G confidence "
         "(1 = guess, 2 = fairly sure, 3 = certain) and H notes are optional. All other cells are fixed.", False),
        ("Sheet Agreement updates automatically and shows Cohen's kappa between the two annotators.", False),
        ("", False), ("Labels", True)]
    for t, b in lines:
        ins.append([t])
        ins.cell(ins.max_row, 1).font = Font(name=F, bold=b, size=12 if b else 10)
    for lab in LABELS:
        ins.append([lab, DEFS[lab]])
        ins.cell(ins.max_row, 1).font = Font(name=F, bold=True)
        ins.cell(ins.max_row, 2).font = Font(name=F)
    ins.append([])
    ins.append(["Worked example (illustrative only; not one of the items)"])
    ins.cell(ins.max_row, 1).font = Font(name=F, bold=True)
    ex = [["citing_title (A)", "A graph transformer for molecular property prediction"],
          ["cited_title (B)", "Attention is all you need"],
          ["intent", "method_use"], ["confidence (1-3)", "3"],
          ["notes", "A builds its encoder on the Transformer architecture introduced in B."]]
    for r in ex:
        ins.append(r)
        ins.cell(ins.max_row, 1).font = Font(name=F, italic=True)
        ins.cell(ins.max_row, 2).font = Font(name=F, italic=True)
    ins.append([])
    ins.append(["Note: the scraped citation lists in this dataset were found to be largely unrelated to the seed "
                "papers, so expect many 'unrelated' labels. Use 'unrelated' whenever A would very likely not cite B."])
    ins.cell(ins.max_row, 1).font = Font(name=F, color="C00000")
    ins.column_dimensions["A"].width = 26
    ins.column_dimensions["B"].width = 100
    for row in ins.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")

    for name in ("Annotator_A", "Annotator_B"):
        annotator_sheet(wb.create_sheet(name), P, pairs, name)

    ag = wb.create_sheet("Agreement")
    last = len(pairs) + 1
    A, B = f"Annotator_A!$F$2:$F${last}", f"Annotator_B!$F$2:$F${last}"
    ag.append(["Measure", "Value", "Formula meaning"])
    rows = [
        ("Items labelled by annotator A", f"=COUNTA({A})", "non-empty intent cells in Annotator_A"),
        ("Items labelled by annotator B", f"=COUNTA({B})", "non-empty intent cells in Annotator_B"),
        ("Items labelled by both (n)", f'=SUMPRODUCT(({A}<>"")*({B}<>""))', "rows where both chose a label"),
        ("Observed agreement p_o", f'=IF(B4=0,"",SUMPRODUCT(({A}={B})*({A}<>""))/B4)', "share of identical labels"),
        ("Chance agreement p_e", f'=IF(B4=0,"",SUMPRODUCT(F2:F{1 + len(LABELS)},G2:G{1 + len(LABELS)})/B4^2)',
         "sum over labels of (A count x B count) / n^2"),
        ("Cohen's kappa", '=IF(OR(B4=0,B6=1),"",(B5-B6)/(1-B6))', "(p_o - p_e) / (1 - p_e)"),
    ]
    for r in rows:
        ag.append(list(r))
    ag["E1"], ag["F1"], ag["G1"] = "Label", "Count A (both labelled)", "Count B (both labelled)"
    for k, lab in enumerate(LABELS, 2):
        ag[f"E{k}"] = lab
        ag[f"F{k}"] = f'=SUMPRODUCT(({A}="{lab}")*({B}<>""))'
        ag[f"G{k}"] = f'=SUMPRODUCT(({B}="{lab}")*({A}<>""))'
    for row in ag.iter_rows():
        for c in row:
            c.font = Font(name=F)
    for c in list(ag[1]):
        if c.value:
            c.font = Font(name=F, bold=True, color="FFFFFF")
            c.fill = HDR
    ag["B5"].number_format = ag["B6"].number_format = ag["B7"].number_format = "0.000"
    for col, w in zip("ABCDEFG", [30, 12, 42, 3, 20, 24, 24]):
        ag.column_dimensions[col].width = w
    path = os.path.join(out, f"{nm.lower()}_intent_annotation.xlsx")
    wb.save(path)
    return path, len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/annotation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for ds, nm in (("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"),
                   ("pubmed_1000", "PubMed")):
        p, k = build(ds, nm, a.n, a.seed, a.out)
        print(f"wrote {p} ({k} citations)")


if __name__ == "__main__":
    main()
