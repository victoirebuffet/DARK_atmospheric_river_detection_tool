"""Regression test for polar spline round-off in the portable DARK code.

Run with: python dark/validation/test_polar_centerline_guard.py
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dark  # noqa: E402


def main() -> None:
    # A tiny numerical overshoot in the terminal latitude used to make geopy
    # abort only for objects whose centreline reached this row.
    lat = np.linspace(50.0, 90.000001, 81)
    lon = np.linspace(0.0, 359.0, 360)
    mask = np.zeros((lat.size, lon.size), dtype=bool)
    mask[35:, 120:126] = True
    length = dark._legacy_centerline_length(mask, lat, lon)
    assert np.isfinite(length) and length > 0
    print(f"polar centreline guard passed: {length:.3f} km")


if __name__ == "__main__":
    main()
