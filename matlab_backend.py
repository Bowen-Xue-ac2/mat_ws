"""Connect the study's model protocol to MATLAB without installing Engine globally."""
import atexit
from pathlib import Path
import sys

import numpy as np

_engine = None


def start(root):
    global _engine
    dist = Path(root) / "extern/engines/python/dist"
    if not dist.is_dir():
        raise FileNotFoundError(f"MATLAB Engine distribution not found: {dist}")
    sys.path.insert(0, str(dist))
    import matlab.engine
    _engine = matlab.engine.start_matlab("-nodesktop -nosplash -singleCompThread")
    atexit.register(_engine.quit)
    _engine.addpath(str(Path(__file__).resolve().parent / "matlab"), nargout=0)


def matrix(x):
    from matlab import double
    x = np.ascontiguousarray(x, dtype=float)
    return double(x)


class MatlabMixture:
    def __init__(self, x, covariance, k, seed, starts, iterations, regularization):
        import matlab.engine
        try:
            model = _engine.feval("retailgmm.fit", matrix(x), float(k),
                                  "CovarianceType", covariance, "NumStarts", float(starts),
                                  "MaxIterations", float(iterations), "Tolerance", 1e-4,
                                  "Regularization", regularization, "Seed", float(seed))
        except matlab.engine.MatlabExecutionError as exc:
            raise ValueError(str(exc)) from exc
        self.covariance_type, self.n_components = covariance, k
        self.converged_ = bool(model["Converged"])
        self.n_iter_ = int(model["NumIterations"])
        self.lower_bounds_ = np.asarray(model["LowerBoundHistory"]).ravel()
        self.weights_ = np.asarray(model["Weights"]).ravel()
        self.means_ = np.asarray(model["Means"])
        self._parameters = (model["Weights"], model["Means"], model["Covariances"])
        cov = np.asarray(model["Covariances"])
        if covariance == "full":
            cov = np.moveaxis(cov.reshape(x.shape[1], x.shape[1], k), -1, 0)
        elif covariance == "spherical":
            cov = cov.ravel()
        self.covariances_ = cov
        self._cache = []

    def _evaluate(self, x):
        for original, result in self._cache:
            if original is x:
                return result
        p, density = _engine.feval("predict_retail_gmm", matrix(x), self.covariance_type,
                                   *self._parameters, nargout=2)
        result = (np.asarray(p), np.asarray(density).ravel())
        self._cache = (self._cache + [(x, result)])[-2:]
        return result

    def predict_proba(self, x):
        return self._evaluate(x)[0]

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

    def score_samples(self, x):
        return self._evaluate(x)[1]

    def score(self, x):
        return self.score_samples(x).mean()

    def _size(self):
        k, d = self.means_.shape
        cov = {"full": k*d*(d+1)//2, "tied": d*(d+1)//2,
               "diag": k*d, "spherical": k}
        return cov[self.covariance_type] + k*d + k - 1

    def aic(self, x):
        return 2*self._size() - 2*self.score_samples(x).sum()

    def bic(self, x):
        return np.log(len(x))*self._size() - 2*self.score_samples(x).sum()
