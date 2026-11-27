import numpy as np
import pytest
from mandarin_tone_analyzer.alignment import at_edge, trim_f0, turning_point

def test_trim_removes_single_spike():
    y = np.full(10, 200.0)
    y[5] = 260.0        # one fake spike
    assert trim_f0(y)[5] == pytest.approx(200.0)

def test_turning_point_between_samples():
    # parabola with its true minimum at 155 ms, between tow 10 ms samples
    t = np.arange(0, 0.3, 0.01)
    y = 200 + 1000 * (t - 0.155) ** 2
    tp_t, _ = turning_point(t, y, find_max=False)
    assert tp_t == pytest.approx(0.155, abs=1e-4)

def test_turning_point_flat_run_gives_centre():
    # interpolated creak gap: 3 equal lowest values -> centre of the run
    t = np.arange(9) * 0.01
    y = np.array([5, 4, 3, 2, 2, 2, 3, 4, 5], dtype=float)
    tp_t, _ = turning_point(t, y, find_max=False)
    assert tp_t == pytest.approx(0.04)

def test_at_edge_tolerance():
    assert at_edge(0.105, start=0.1, end=0.3)       # 5 ms from start
    assert not at_edge(0.2, start=0.1, end=0.3)     # in the middle






