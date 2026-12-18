"""Create the canonical PubMedQA PQA-L split and save PMID lists.

PQA-L has exactly 1,000 expert-labelled items. The official test set is the
500 PMIDs in test_ground_truth.json; the remaining 500 are for train/dev.
We use 450 train / 50 dev (same ratio as the official 10-fold setup, fold 0
style), fixed seed. These PMID files are released with the code so reviewers
can verify that no test item was used for training, distillation, retrieval,
or quantisation calibration.

Usage:
    python make_splits.py --data-dir data --out splits --dev-size 50 --seed 0
"""
import argparse
import collections
import os
import random

import re

import json

def load_json(p):
    return json.load(open(p))

def save_json(o, p):
    json.dump(o, open(p, "w"), indent=1)


CARDIO_RE = re.compile(r"cardi|heart|coronary|myocard|arrhythm|atrial|ventric|hypertens|"
                       r"aort|vascular|stroke|atheroscl|angina|valv", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--dev-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    pqal = load_json(os.path.join(a.data_dir, "ori_pqal.json"))
    test_gt = load_json(os.path.join(a.data_dir, "test_ground_truth.json"))

    test = sorted(test_gt)
    missing = [p for p in test if p not in pqal]
    assert not missing, "test PMIDs missing from ori_pqal.json: %s" % missing[:5]
    for p in test:
        assert pqal[p]["final_decision"] == test_gt[p], "label mismatch for " + p

    rest = sorted(p for p in pqal if p not in test_gt)
    rng = random.Random(a.seed)
    rng.shuffle(rest)
    dev, train = sorted(rest[: a.dev_size]), sorted(rest[a.dev_size:])

    assert not (set(train) & set(dev)) and not (set(train) & set(test)) and not (set(dev) & set(test))

    # Cardiovascular subset of the official test set, selected by MeSH terms only
    # (never by model output), so teacher and student can be compared on the
    # same questions.
    test_cardio = sorted(p for p in test if any(CARDIO_RE.search(m) for m in pqal[p]["MESHES"]))

    for name, ids in (("train", train), ("dev", dev), ("test", test), ("test_cardio", test_cardio)):
        save_json(ids, os.path.join(a.out, name + "_pmids.json"))

    def dist(ids):
        return dict(collections.Counter(pqal[p]["final_decision"] for p in ids))

    report = {
        "pqal_total": len(pqal),
        "train": {"n": len(train), "labels": dist(train)},
        "dev": {"n": len(dev), "labels": dist(dev)},
        "test": {"n": len(test), "labels": dist(test)},
        "test_cardio": {"n": len(test_cardio), "labels": dist(test_cardio),
                        "mesh_regex": CARDIO_RE.pattern},
        "seed": a.seed,
        "note": "test = official PubMedQA test_ground_truth.json; pairwise disjoint (asserted)",
    }
    save_json(report, os.path.join(a.out, "split_report.json"))
    print(report)


if __name__ == "__main__":
    main()
