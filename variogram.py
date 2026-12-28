"""Empirical variogram fitting for 3D geostatistical baselines."""

import gstools as gs
import numpy as np


def fit_variogram_model(cond_pos, cond_vals):
    """Fit a 3D exponential variogram with nugget, falling back on failure."""
    try:
        bin_center, gamma = gs.vario_estimate(cond_pos, cond_vals)
        model = gs.Exponential(dim=3)
        model.fit_variogram(bin_center, gamma, nugget=True)
        max_range = max(pos.max() - pos.min() for pos in cond_pos) or 10.0
        if model.len_scale < 1.0 or model.len_scale > max_range * 2:
            raise ValueError
        return model
    except Exception:
        max_range = max(pos.max() - pos.min() for pos in cond_pos) or 10.0
        return gs.Exponential(
            dim=3,
            var=float(np.var(cond_vals)),
            len_scale=max_range / 4,
            nugget=float(np.var(cond_vals)) * 0.05,
        )
