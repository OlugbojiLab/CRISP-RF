"""Smoke tests for the plotting helpers.

The figures are drawn with the non-interactive Agg backend and written to a
temporary folder, so the tests never touch the package folder and never need a
display. They check that each figure is produced with a plausible size; the
numbers behind the figures are tested elsewhere.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from crisprf import kdiag_mask
from crisprf.plot import radon_image, stack_panel, wiggle_plot


@pytest.fixture()
def gather():
    t = np.arange(0.0, 20.0, 0.05)
    p = np.linspace(0.042, 0.080, 24)
    d = np.zeros((p.size, t.size))
    for i, pi in enumerate(p):
        d[i] = np.exp(-(((t - 5.0 - 100.0 * pi**2) / 0.3) ** 2)) - 0.4 * np.exp(
            -(((t - 12.0 - 100.0 * pi**2) / 0.5) ** 2)
        )
    return t, p, d


def test_wiggle_plot_writes_a_figure(gather, tmp_path):
    t, p, d = gather
    ax = wiggle_plot(t, p, d, t_window=(1.0, 18.0), phase_times=[np.full(p.size, 5.0)],
                     phase_colors=["k"], title="synthetic gather")
    fig = ax.figure
    out = tmp_path / "wiggle.png"
    fig.savefig(out, dpi=80)
    assert out.stat().st_size > 1000
    assert len(ax.collections) >= 2 * p.size


def test_radon_image_with_mask_outline(tmp_path):
    t = np.arange(6.0, 31.0, 0.1)
    q = np.linspace(-800.0, 800.0, 121)
    m = np.zeros((t.size, q.size))
    qps = 100.0 * (t - 6.0)
    for it, qi in enumerate(qps):
        m[it] = np.exp(-(((q - qi) / 40.0) ** 2))
    model = dict(H=[31.0, 34.0, 0.0], Vp=[6.4, 8.1, 8.0], Vs=[3.85, 4.5, 4.3])
    mask, _ = kdiag_mask(m.T, t, q, model["H"], model["Vp"], model["Vs"], 2)
    ax = radon_image(t, q, m, t_window=(6.0, 30.0), q_window=(-800.0, 800.0), clip=0.3,
                     mask=mask.T, markers=np.array([[7.8, 100.0]]), p2=0.0036,
                     title="synthetic Radon image")
    out = tmp_path / "radon.png"
    ax.figure.savefig(out, dpi=80)
    assert out.stat().st_size > 1000


def test_stack_panel_with_pick(tmp_path):
    t = np.arange(0.0, 30.0, 0.025)
    stack = np.exp(-(((t - 7.8) / 0.4) ** 2)) - 0.5 * np.exp(-(((t - 18.0) / 1.0) ** 2))
    ax = stack_panel(t, stack, t_window=(1.0, 25.0), pick_time=7.8, title="synthetic stack")
    out = tmp_path / "stack.png"
    ax.figure.savefig(out, dpi=80)
    assert out.stat().st_size > 1000
    assert len(ax.lines) >= 3


def test_radon_image_polarity_matches_wiggles():
    """Positive is blue and negative is red, as in the published figures."""
    import inspect

    from matplotlib import colormaps

    cmap = colormaps[inspect.signature(radon_image).parameters["cmap"].default]
    low, high = cmap(0.0), cmap(1.0)
    assert low[0] > low[2]
    assert high[2] > high[0]
