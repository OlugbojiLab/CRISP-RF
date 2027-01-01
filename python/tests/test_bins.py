"""Tests for the distance and slowness bin table."""

import numpy as np
import pytest
from conftest import load

from crisprf import bins


def test_distance_edges_inclusive():
    e = bins.distance_edges(30, 90, 1)
    assert e.size == 61
    assert e[0] == 30 and e[-1] == 90
    assert e.size - 1 == 60  # the saved RF files have 60 bins, 30..89


def test_distance_edges_non_integer_end():
    # MATLAB 30:2:85 stops at 84, the last value not past binmax.
    e = bins.distance_edges(30, 85, 2)
    assert e[-1] == 84
    assert np.allclose(np.diff(e), 2)


def test_distance_edges_errors():
    with pytest.raises(ValueError):
        bins.distance_edges(30, 90, 0)
    with pytest.raises(ValueError):
        bins.distance_edges(90, 30, 1)


def test_bin_counts_centre_on_right_edge():
    # edges 30,31,32 -> bin 0 centre 31, bin 1 centre 32; half-width 0.5
    edges = np.array([30.0, 31.0, 32.0])
    dist = np.array([30.4, 30.5, 30.6, 31.4, 31.6, 32.0])
    counts = bins.bin_counts(dist, edges, binwidth=1.0)
    # bin 0: [30.5, 31.5] -> 30.5, 30.6, 31.4 = 3; bin 1: [31.5, 32.5] -> 31.6, 32.0 = 2
    assert list(counts) == [3, 2]


def test_slowness_at_edges_matches_interp1():
    dist = np.array([30.0, 40.0, 50.0, 60.0])
    slow = np.array([0.08, 0.07, 0.06, 0.05])
    edges = np.array([30.0, 35.0, 45.0, 55.0, 60.0])
    got = bins.slowness_at_edges(dist, slow, edges)
    expected = np.array([0.08, 0.075, 0.065, 0.055])  # linear at left edges 30,35,45,55
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_slowness_at_edges_extrapolates():
    dist = np.array([40.0, 50.0, 60.0])
    slow = np.array([0.07, 0.06, 0.05])
    edges = np.array([30.0, 40.0, 50.0, 60.0])
    got = bins.slowness_at_edges(dist, slow, edges)
    # left edge 30 is one 10-degree step before the first sample: 0.08
    np.testing.assert_allclose(got, np.array([0.08, 0.07, 0.06]), rtol=1e-12)


def test_duplicate_distance_uses_first_slowness():
    dist = np.array([40.0, 40.0, 50.0])
    slow = np.array([0.071, 0.069, 0.060])
    edges = np.array([40.0, 50.0])
    got = bins.slowness_at_edges(dist, slow, edges)
    np.testing.assert_allclose(got, np.array([0.071]), rtol=1e-12)


def test_make_bins_table():
    rng = np.random.default_rng(7)
    dist = np.sort(rng.uniform(30, 90, 200))
    slow = 0.11 - 0.0007 * dist
    t = bins.make_bins(dist, slow, 30, 90, 1, 5)
    assert t.nbins == 60
    assert t.counts.sum() > 0
    assert t.distance_centers[0] == 31 and t.distance_centers[-1] == 90
    assert t.slowness_edges.size == 60


def test_bin_golden_against_mtcrf_block():
    """Same input as the MATLAB MTCRF_ET bin block; same edges and slowness."""
    g = load("wave_bins.mat")
    lo = float(g["binmin"].ravel()[0])
    hi = float(g["binmax"].ravel()[0])
    step = float(g["bindelta"].ravel()[0])
    edges = bins.distance_edges(lo, hi, step)
    np.testing.assert_allclose(edges, g["binedge"].ravel(), rtol=0, atol=0)
    assert edges.size - 1 == int(g["nbins"].ravel()[0])
    slow = bins.slowness_at_edges(g["dist"].ravel(), g["rayp"].ravel(), edges)
    np.testing.assert_allclose(slow, g["binvals"][:, 1], rtol=1e-12, atol=1e-15)
