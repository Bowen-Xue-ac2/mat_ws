"""Measure ranking sensitivity to nearly tied frozen-model predictions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from validate_external import BACKENDS, FREQ, RESULTS, SPECS, cohort, frozen, score, soft_risk


def run(release, matlab_root):
    sys.path.insert(0, str(release))
    import matlab_backend
    matlab_backend.start(matlab_root)
    src = pd.read_pickle(RESULTS / "source_landmarks.pkl")
    tgt = pd.read_pickle(RESULTS / "target_landmark.pkl")
    rows = []
    for spec in SPECS:
        train, test = cohort(src, spec), cohort(tgt, spec)
        y = test.bought_again.to_numpy()
        for backend in BACKENDS:
            model, _ = frozen(release, backend, spec)
            p0, _ = score(model, train, backend)
            p1, _ = score(model, test, backend)
            q = soft_risk(p0, train.bought_again.to_numpy())
            p = p1 @ q
            for name, pred in [
                ("raw_probability", p), ("round_8_decimals", np.round(p, 8)),
                ("round_6_decimals", np.round(p, 6)), ("hard_component_risk", q[p1.argmax(1)]),
                ("single_vs_multiple_invoices", test[FREQ].gt(1).astype(float).to_numpy()),
            ]:
                rows.append({"representation": spec, "backend": backend, "resolution": name,
                             "unique_scores": len(np.unique(pred)), "auc": roc_auc_score(y, pred)})
    pd.DataFrame(rows).to_csv(RESULTS / "ranking_resolution.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--matlab-root", type=Path, required=True)
    args = p.parse_args()
    run(args.release.resolve(), args.matlab_root.resolve())
