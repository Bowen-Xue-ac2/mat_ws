"""Run the matched empirical experiment with independent MATLAB EM fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import data_pipeline as data
import matlab_backend
import model_pipeline as study


def fit(x, covariance, k, seed=study.SEED, starts=study.GRID_STARTS, iterations=300):
    return matlab_backend.MatlabMixture(x, covariance, k, seed, starts, iterations, study.REG)


def use_matlab(root):
    matlab_backend.start(root)
    study.fit_gmm = fit
    study.BACKEND_NAME = "MATLAB"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matlab-root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=data.RESULTS / "prepared")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    root = options.matlab_root.resolve()
    prepared = options.prepared.resolve()
    study.PREPARED = prepared
    data.RESULTS = data.RESULTS / "matlab"
    data.TABLES = data.RESULTS / "tables"
    study.RESULTS = data.RESULTS
    with threadpool_limits(limits=1):
        use_matlab(root)
        frame = pd.read_pickle(prepared / "customers.pkl")
        x = study.scaler_for(study.PRIMARY).fit_transform(study.values(frame, study.FOUR, study.PRIMARY))
        for kind in study.COVARIANCES:
            model = fit(x[:180], kind, 2)
            p = model.predict_proba(x[:20])
            assert p.shape == (20, 2) and np.allclose(p.sum(1), 1, atol=1e-12)
        print("MATLAB Engine smoke test passed for all covariance types", flush=True)
        if not options.smoke:
            study.run(options.workers, initializer=use_matlab, initargs=(root,))
            study.run_temporal()


if __name__ == "__main__":
    main()
