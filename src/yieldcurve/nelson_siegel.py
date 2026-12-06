"""Represent the US Treasury yield curve using three Nelson-Siegel factors"""

import numpy as np
import pandas as pd

FACTOR_NAMES = ["level", "slope", "curvature"]

def ns_loadings(maturities_months, decay):
    """Calculate the weights of the level, slope, and curvature factors"""

    tau = np.asarray(maturities_months, dtype=float)
    if np.any(tau <= 0) or decay <= 0:
        raise ValueError("Maturities and decay must be positive")
    slope = (1 - np.exp(-decay * tau)) / (decay * tau)
    curvature = slope - np.exp(-decay * tau)
    return np.column_stack([np.ones_like(tau), slope, curvature])

def estimate_factors(yields, maturities_months, decay):
    """Estimate three Nelson-Siegel factors for each monthly yield curve"""

    if yields.shape[1] != len(maturities_months):
        raise ValueError("The number of maturities does not match the data")
    loadings = ns_loadings(maturities_months, decay)
    estimated = []
    for _, curve in yields.iterrows():
        factors = np.linalg.lstsq(loadings, curve.to_numpy(), rcond=None)[0]
        estimated.append(factors)
    return pd.DataFrame(estimated, index=yields.index, columns=FACTOR_NAMES)


def reconstruct_yields(factors, maturities_months, decay):
    """Reconstruct yields from the three Nelson-Siegel factors."""

    loadings = ns_loadings(maturities_months, decay)
    return np.asarray(factors) @ loadings.T