"""Distribution-matching metrics for RQ1 (predicted vs real post-treatment cells).

Shared by every model so numbers in Table 1 are comparable:
  * sinkhorn_w2   - entropic OT (geomloss), same settings as scNODE's optim/evaluation.py::_ot,
                    so our numbers line up with the numbers in their paper.
  * exact_w2      - exact 2-Wasserstein via POT on a fixed-seed subsample (no blur bias).
  * mmd_rbf       - unbiased MMD^2 with a multi-bandwidth RBF kernel (median heuristic).
Compute them in BOTH a shared PCA space (fit on training cells only) and HVG gene space.
"""
import numpy as np

try:
    import torch
    from geomloss import SamplesLoss
    _HAS_GEOMLOSS = True
except ImportError:  # pragma: no cover
    _HAS_GEOMLOSS = False

try:
    import ot as pot
    _HAS_POT = True
except ImportError:  # pragma: no cover
    _HAS_POT = False


def _subsample(x, n, rng):
    x = np.asarray(x, dtype=np.float64)
    if n is None or x.shape[0] <= n:
        return x
    return x[rng.choice(x.shape[0], n, replace=False)]


def sinkhorn_w2(true, pred, max_cells=5000, seed=0):
    if not _HAS_GEOMLOSS:
        return np.nan
    rng = np.random.default_rng(seed)
    a, b = _subsample(true, max_cells, rng), _subsample(pred, max_cells, rng)
    solver = SamplesLoss("sinkhorn", p=2, blur=0.05, scaling=0.5, debias=True, backend="tensorized")
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # GPU makes this ~50x faster on Bridges-2
    return float(solver(torch.as_tensor(a, device=dev), torch.as_tensor(b, device=dev)).item())


def exact_w2(true, pred, max_cells=3000, seed=0):
    if not _HAS_POT:
        return np.nan
    rng = np.random.default_rng(seed)
    a, b = _subsample(true, max_cells, rng), _subsample(pred, max_cells, rng)
    M = pot.dist(a, b, metric="sqeuclidean")
    w = pot.emd2(np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b)), M, numItermax=int(1e7))
    return float(np.sqrt(max(w, 0.0)))


def mmd_rbf(true, pred, max_cells=3000, seed=0, scales=(0.5, 1.0, 2.0)):
    rng = np.random.default_rng(seed)
    x, y = _subsample(true, max_cells, rng), _subsample(pred, max_cells, rng)
    z = np.vstack([x, y])
    sq = np.sum(z ** 2, 1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0)
    med = np.median(D[np.triu_indices_from(D, k=1)])
    med = med if med > 0 else 1.0
    K = sum(np.exp(-D / (s * med)) for s in scales) / len(scales)
    n, m = len(x), len(y)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    mmd2 = ((Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
            + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
            - 2 * Kxy.mean())
    return float(mmd2)


def evaluate(true, pred, seed=0, prefix=""):
    return {
        f"{prefix}sinkhorn_w2": sinkhorn_w2(true, pred, seed=seed),
        f"{prefix}exact_w2": exact_w2(true, pred, seed=seed),
        f"{prefix}mmd": mmd_rbf(true, pred, seed=seed),
    }
