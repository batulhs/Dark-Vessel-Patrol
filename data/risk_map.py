"""
data/risk_map.py
----------------
Builds a grid of "dark-vessel" interdiction values for a marine protected area
(MPA). Each cell value in [0, 1] approximates the probability of encountering
illegal, unreported, and unregulated (IUU) fishing activity there -- i.e. the
density of "dark events" where a vessel disables its AIS transponder.

The default generator is SYNTHETIC and fully offline so the project runs with no
credentials. It mimics the spatial structure seen in real data: activity
concentrates in a few hotspots, typically hugging an MPA boundary / EEZ line
where enforcement is thin.

Swapping in real data (v2)
--------------------------
Global Fishing Watch (GFW) publishes AIS-derived apparent-fishing-effort and
"AIS off / dark event" layers via a public API. To use it:

  1. Request a token: https://globalfishingwatch.org/our-apis/
  2. Query the 4Wings / events API over your MPA bounding box + time window.
  3. Bin the returned events into the same NxN grid and normalise to [0, 1].

Keep the OUTPUT contract identical (an NxN float array in [0, 1]) and every
downstream component -- environment, agents, API -- works unchanged.
"""
from __future__ import annotations

import numpy as np


def _gaussian_blob(grid_size: int, cx: float, cy: float, sigma: float) -> np.ndarray:
    """A single normalised 2-D Gaussian hotspot centred at (cx, cy)."""
    ys, xs = np.mgrid[0:grid_size, 0:grid_size]
    blob = np.exp(-(((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma ** 2)))
    return blob


def build_decoy_map(grid_size: int = 8) -> np.ndarray:
    """
    A deliberately bimodal map: a small "decoy" cluster near the port and a
    richer cluster in the far corner, separated by flat "dead water" with no
    interdiction value.

    This is the configuration that separates PLANNING from MYOPIA. A greedy
    dispatcher that always steps toward the highest adjacent value commits to
    the near decoy and then stalls -- the dead-water valley gives it no gradient
    to follow toward the richer cluster. A policy that plans over the whole
    budget learns to cross the valley and bank the larger reward. This is the
    marine analogue of "don't burn your shift near the harbour; the real
    activity is offshore."
    """
    m = np.zeros((grid_size, grid_size))
    m += 0.45 * _gaussian_blob(grid_size, 2, 2, 0.8)                       # decoy
    m += 1.00 * _gaussian_blob(grid_size, grid_size - 1, grid_size - 1, 1.1)  # rich
    m -= m.min()
    if m.max() > 0:
        m /= m.max()
    return m


def build_risk_map(
    grid_size: int = 8,
    n_hotspots: int = 3,
    sigma: float = 1.3,
    boundary_bias: float = 0.6,
    seed: int | None = 42,
    mode: str = "hotspots",
) -> np.ndarray:
    """
    Construct an (grid_size x grid_size) interdiction-value map in [0, 1].

    Parameters
    ----------
    grid_size      : side length of the square MPA grid.
    n_hotspots     : number of IUU activity clusters.
    sigma          : spatial spread of each hotspot (cells).
    boundary_bias  : in [0, 1]; how strongly hotspots are pulled toward the
                     MPA edge, where enforcement gaps are largest.
    seed           : RNG seed for reproducibility (set None for random maps).
    mode           : "hotspots" (random clusters) or "decoy" (bimodal map that
                     makes myopic greedy fail -- see build_decoy_map).

    Returns
    -------
    risk : np.ndarray, shape (grid_size, grid_size), values in [0, 1].
    """
    if mode == "decoy":
        return build_decoy_map(grid_size)

    rng = np.random.default_rng(seed)
    risk = np.zeros((grid_size, grid_size), dtype=float)

    for _ in range(n_hotspots):
        # Sample a hotspot centre, biased toward the boundary.
        if rng.random() < boundary_bias:
            # Place near an edge.
            edge = rng.integers(0, 4)
            pos = rng.uniform(0, grid_size - 1)
            cx, cy = {
                0: (pos, 0),
                1: (pos, grid_size - 1),
                2: (0, pos),
                3: (grid_size - 1, pos),
            }[int(edge)]
        else:
            cx = rng.uniform(0, grid_size - 1)
            cy = rng.uniform(0, grid_size - 1)
        weight = rng.uniform(0.6, 1.0)
        risk += weight * _gaussian_blob(grid_size, cx, cy, sigma)

    # Small spatial noise so the policy can't trivially memorise a clean surface.
    risk += 0.05 * rng.random((grid_size, grid_size))

    # Normalise to [0, 1].
    risk -= risk.min()
    if risk.max() > 0:
        risk /= risk.max()
    return risk


if __name__ == "__main__":
    m = build_risk_map()
    np.set_printoptions(precision=2, suppress=True)
    print("Synthetic dark-vessel risk map (8x8):")
    print(m)
    print(f"\nhotspot (argmax) at {np.unravel_index(m.argmax(), m.shape)}")
