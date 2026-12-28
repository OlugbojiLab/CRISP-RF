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
from crisprf.plot import gather_figure, radon_image, stack_panel, wiggle_plot


@pytest.fixture(autouse=True)
def _fresh_figure():
    """Each test starts and ends with no current axes.

    ``wiggle_plot`` draws on ``plt.gca()`` when no axes is given, so a figure
    left open by an earlier test would receive its collections.
    """
    import matplotlib.pyplot as plt

    plt.close("all")
    yield
    plt.close("all")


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


def test_waveform_section_writes_a_figure(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from crisprf import waveform_section

    t = np.linspace(0.0, 30.0, 301)
    distance = np.array([40.0, 50.0, 60.0])
    z = np.exp(-((t[:, None] - 5.0) / 0.5) ** 2) * np.ones((1, 3))
    r = np.exp(-((t[:, None] - 6.0) / 0.5) ** 2) * np.ones((1, 3))
    tt = np.exp(-((t[:, None] - 7.0) / 0.5) ** 2) * np.ones((1, 3))
    fig, axes = waveform_section(t, distance, [z, r, tt], ptime=5.0,
                                 t_window=(0, 20), title="test")
    assert len(axes) == 3
    out = tmp_path / "section.png"
    fig.savefig(out)
    assert out.stat().st_size > 0
    plt.close(fig)


def _distance_from_p(p):
    """Far distance for small p, as a real gather."""
    return 84.0 - (p - p.min()) / (p.max() - p.min()) * (84.0 - 30.0)


def _deviation(ax, trace, base):
    peak = 0.0
    for coll in ax.collections[2 * trace:2 * trace + 2]:
        v = np.asarray(coll.get_paths()[0].vertices)[:, 1]
        peak = max(peak, float(np.nanmax(np.abs(v - base))))
    return peak


def test_wiggle_distance_far_at_top(gather):
    t, p, d = gather
    distance = _distance_from_p(p)
    ax = wiggle_plot(t, p, d, distance=distance, t_window=(1.0, 18.0))
    ylim = ax.get_ylim()
    assert ylim[0] > ylim[1], "the distance axis must be inverted"
    ticks = ax.get_yticks()
    labels = [float(t.get_text()) for t in ax.get_yticklabels()]
    top = int(np.argmin(ticks))
    assert labels[top] == pytest.approx(distance.max(), abs=1.0)
    order = np.argsort(p, kind="stable")
    first = np.asarray(ax.collections[0].get_paths()[0].vertices)[:, 1]
    last = np.asarray(ax.collections[-1].get_paths()[0].vertices)[:, 1]
    assert np.median(first) == pytest.approx(0.0, abs=0.1)
    assert np.median(last) == pytest.approx(p.size - 1.0, abs=0.1)
    assert order[0] == 0


def test_wiggle_scale_trace_equalizes_amplitudes():
    t = np.arange(0.0, 10.0, 0.01)
    p = np.array([0.050, 0.070])
    d = np.zeros((2, t.size))
    d[0, 100:200] = 1.0
    d[1, 100:200] = 100.0
    import matplotlib.pyplot as plt

    fig1, ax = plt.subplots()
    wiggle_plot(t, p, d, ax=ax, scale="trace", gain=1.0, clip=2.0)
    dev = [_deviation(ax, i, float(p[i])) for i in range(2)]
    assert dev[0] == pytest.approx(dev[1], rel=1e-6)
    fig2, ax2 = plt.subplots()
    wiggle_plot(t, p, d, ax=ax2, scale="gather", gain=1.0, clip=2.0)
    dev2 = [_deviation(ax2, i, float(p[i])) for i in range(2)]
    assert dev2[0] < 0.1 * dev2[1], "the one-scale gather must hide the weak trace"


def test_wiggle_polarity_blue_positive_red_negative(gather):
    t, p, d = gather
    ax = wiggle_plot(t, p, d, t_window=(1.0, 18.0))
    pos = ax.collections[0].get_facecolor()[0][:3]
    neg = ax.collections[1].get_facecolor()[0][:3]
    assert pos[2] > pos[0]
    assert neg[0] > neg[2]


def test_wiggle_phase_curves_are_drawn_through_the_gather(gather):
    t, p, d = gather
    t_ps = 5.0 + 100.0 * p**2
    ax = wiggle_plot(t, p, d, t_window=(1.0, 18.0), phase_curves=[t_ps])
    order = np.argsort(p, kind="stable")
    found = [
        line for line in ax.lines
        if np.asarray(line.get_ydata()).shape == p[order].shape
        and np.allclose(np.asarray(line.get_ydata()), p[order])
        and np.allclose(np.asarray(line.get_xdata()), t_ps[order])
    ]
    assert found, "the predicted times must be drawn as a line through the gather"


def _phase_curves(ax_gather, bases):
    return [
        line for line in ax_gather.lines
        if np.asarray(line.get_ydata()).shape == bases.shape
        and np.allclose(np.asarray(line.get_ydata()), bases)
    ]


def test_gather_figure_without_model_draws_no_curves(gather):
    t, p, d = gather
    _, (ax_gather, _) = gather_figure(t, p, d, t_window=(1.0, 18.0))
    bases = np.sort(p)
    assert _phase_curves(ax_gather, bases) == [], (
        "no predicted lines without a model: there is no default earth model"
    )


def test_gather_figure_layout_and_ps_moveout(gather, tmp_path):
    t, p, d = gather
    distance = _distance_from_p(p)
    model = {
        "H": [31.0, 34.0, 0.0],
        "Vp": [6.4, 8.1, 8.0],
        "Vs": [3.85, 4.5, 4.3],
        "target": 1,
    }
    fig, (ax_gather, ax_stack) = gather_figure(
        t, p, d, model=model, distance=distance, t_window=(1.0, 18.0),
        title="test gather",
    )
    assert ax_gather.get_ylim()[0] > ax_gather.get_ylim()[1]
    bases = np.arange(p.size, dtype=float)
    curves = _phase_curves(ax_gather, bases)
    assert len(curves) == 3, "Ps, PpPs and PpSs must be drawn"
    ps = np.asarray(curves[0].get_xdata())
    assert ps[0] < ps[-1], "Ps must arrive earlier at the far distance"
    assert ax_stack.get_xlabel()
    out = tmp_path / "gather.png"
    fig.savefig(out, dpi=80)
    assert out.stat().st_size > 1000
