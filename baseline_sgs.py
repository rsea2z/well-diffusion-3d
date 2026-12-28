"""Ordinary-kriging sequential Gaussian simulation on a random voxel path.

The empirical normal-score transform and exponential variogram are fit
separately per channel, once per case, using only observed values. The
inverse is linearly interpolated in score space, with constant end tails.
This is a local SGS approximation using the nearest 12 informed voxels.
"""

import numpy as np
from scipy.spatial import cKDTree, distance
from scipy.stats import norm, rankdata

from variogram import fit_variogram_model

NEIGHBORS = 12


def _predecessors(xyz, batch_start, batch_end, k=NEIGHBORS):
    """Find nearest earlier path points, including those inside this batch."""
    prev = xyz[:batch_start]
    batch = xyz[batch_start:batch_end]
    d, idx = cKDTree(prev).query(batch, k=k)
    within = distance.cdist(batch, batch, metric="sqeuclidean")
    within[np.triu_indices(len(batch))] = np.inf
    # A candidate must be among the k nearest in the prefix or in this batch.
    order = np.argpartition(np.concatenate([d * d, within], axis=1), k - 1, axis=1)[
        :, :k
    ]
    return np.where(
        order < k,
        np.take_along_axis(idx, np.minimum(order, k - 1), axis=1),
        batch_start + order - k,
    )


def _weights(nodes, target, model):
    """Solve ordinary kriging with the exponential covariance plus nugget."""
    n, k, _ = nodes.shape
    sill = float(model.var + model.nugget)

    # Scaling by sill improves conditioning and does not change the weights.
    def corr(delta):
        dist = np.sqrt(np.einsum("...i,...i->...", delta, delta))
        return (model.var / sill) * np.exp(-dist / model.len_scale)

    mat = np.ones((n, k + 1, k + 1), dtype=np.float64)
    mat[:, :k, :k] = corr(nodes[:, :, None, :] - nodes[:, None, :, :])
    diag = np.arange(k)
    mat[:, diag, diag] = 1.0
    mat[:, k, k] = 0.0
    rhs = np.ones((n, k + 1))
    rhs[:, :k] = corr(nodes - target[:, None, :])
    sol = np.linalg.solve(mat, rhs[..., None])[..., 0]
    var = sill * (1.0 - np.einsum("ij,ij->i", sol, rhs))
    if np.min(var) < -1.0e-8 * sill or not np.isfinite(var).all():
        raise ValueError(f"invalid SGS variance {var.min()}")
    return sol[:, :k], np.sqrt(np.maximum(var, 0.0))


def _draw(mask, scores, model, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    path = np.concatenate(
        [np.flatnonzero(mask), rng.permutation(np.flatnonzero(~mask))]
    )
    xyz = np.column_stack(np.unravel_index(path, mask.shape)).astype(float)
    # Seeded tie-breaking for equal lattice distances. Use exact coordinates
    # in the covariance, and jitter far below the smallest distance gap.
    lookup = xyz + rng.uniform(-1.0e-6, 1.0e-6, size=xyz.shape)
    state = np.empty(mask.size)
    state[: len(scores)] = scores
    noise = rng.standard_normal(mask.size)
    # Batch the coordinate-only work. Values and residuals are sampled
    # sequentially, so even within a batch earlier draws act as hard data.
    for start in range(len(scores), len(path), 512):
        stop = min(start + 512, len(path))
        idx = _predecessors(lookup, start, stop)
        weights, std = _weights(xyz[idx], xyz[start:stop], model)
        residual = std * noise[start:stop]
        for row, (neighbors, w) in enumerate(zip(idx, weights)):
            state[start + row] = w @ state[neighbors] + residual[row]
    result = np.empty_like(state)
    result[path] = state
    return result.reshape(mask.shape)


def simulate_sgs(out, seeds, mask, observed):
    pos = list(np.argwhere(mask).T.astype(float))
    info = []
    for ch, values in enumerate(observed.astype(float)):
        if np.ptp(values) == 0:
            out[:, ch] = values[0]
            info.append({"constant": float(values[0])})
            continue
        scores = norm.ppf((rankdata(values, method="average") - 0.5) / len(values))
        xs, idx = np.unique(scores, return_index=True)
        model = fit_variogram_model(pos, scores)
        info.append(
            dict(
                family="Exponential",
                len_scale=float(model.len_scale),
                var=float(model.var),
                nugget=float(model.nugget),
                neighbors=NEIGHBORS,
                kriging="ordinary",
                transform="well midrank normal score, linear inverse, constant tails",
            )
        )
        for r, row in enumerate(seeds):
            sim = _draw(mask, scores, model, row[ch])
            out[r, ch] = np.interp(sim, xs, values[idx])
    return info
