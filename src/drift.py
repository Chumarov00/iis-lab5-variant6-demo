import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import FEATURES, save_json


def psi(reference, current, n_bins=10):
    cut_points = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1))[1:-1])
    edges = np.r_[-np.inf, cut_points, np.inf]
    ref = np.maximum(np.histogram(reference, bins=edges)[0] / len(reference), 1e-5)
    live = np.maximum(np.histogram(current, bins=edges)[0] / len(current), 1e-5)
    return float(np.sum((live - ref) * np.log(live / ref)))


def detect(reference, frame):
    return {f: psi(reference[f], frame[f]) for f in FEATURES}


def experiment(shifted, out):
    train = pd.read_csv("data/prepared/train.csv")
    baseline = detect(train, pd.read_csv("data/prepared/test.csv"))
    drift = detect(train, pd.read_csv(shifted))
    assert baseline["days_left"] < .1 and drift["days_left"] > .25, (baseline, drift)
    result = {"threshold": .25, "no_shift": baseline, "shift": drift}
    print(result)
    save_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shift", type=Path, default=Path("data/shift.csv"))
    parser.add_argument("--out", default="artifacts/drift.json")
    args = parser.parse_args()
    experiment(args.shift, args.out)
