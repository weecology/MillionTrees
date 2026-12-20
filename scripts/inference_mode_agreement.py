"""Compare two saved prediction dumps of the SAME weights run through different inference pipelines.

Per source, at one score threshold: plain recall / precision against labels (IoU 0.4), predictions per
image, and agreement = F1 of one run's boxes matched to the other's, which needs no labels and so is
not affected by incomplete annotation.
"""
import argparse
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd


def n_match(a, sa, b, thr):
    if not len(a) or not len(b):
        return 0
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    iou = inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)
    n = 0
    for i in np.argsort(-sa):
        j = iou[i].argmax()
        if iou[i, j] >= thr:
            n += 1
            iou[:, j] = -1
    return n


def load(path, score):
    out = {}
    for r in pickle.load(open(path, "rb"))["images"]:
        g, s = np.asarray(r["pred"]["geometry"]).reshape(-1, 4), np.asarray(r["pred"]["scores"])
        out[r["filename"]] = (g[s >= score], s[s >= score],
                              np.asarray(r["true"]["geometry"]).reshape(-1, 4), r["source"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("other")
    p.add_argument("--score", type=float, required=True)
    p.add_argument("--iou", type=float, default=0.4)
    p.add_argument("--native-sizes", help="native_sizes.csv from image_size_sweep.py")
    a = p.parse_args()
    A, B = load(a.reference, a.score), load(a.other, a.score)
    assert A.keys() == B.keys(), "dumps cover different images"
    c = defaultdict(lambda: np.zeros(7))
    for f, (pa, sa, gt, src) in A.items():
        pb, sb, _, _ = B[f]
        c[src] += [1, len(gt), len(pa), len(pb), n_match(pa, sa, gt, a.iou),
                   n_match(pb, sb, gt, a.iou), n_match(pa, sa, pb, a.iou)]
    d = pd.DataFrame(c, index=["n", "labels", "pa", "pb", "ta", "tb", "ab"]).T
    o = pd.DataFrame({"images": d.n.astype(int), "recall_ref": d.ta / d.labels, "recall_other": d.tb / d.labels,
                      "prec_ref": d.ta / d.pa, "prec_other": d.tb / d.pb, "preds_ref": d.pa / d.n,
                      "preds_other": d.pb / d.n, "count_ratio": d.pb / d.pa, "agreement": 2 * d.ab / (d.pa + d.pb)})
    if a.native_sizes:
        o.insert(0, "native_w", pd.read_csv(a.native_sizes, index_col=0).native_w)
        o = o.sort_values("native_w")
    print(o.round(2).to_string())


if __name__ == "__main__":
    main()
