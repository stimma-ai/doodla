"""Lightning's first line is the channel that reaches the strike point."""

import numpy as np
import pytest

import doodla as dd


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("branches", [0.5, 1.1, 2.0])
def test_first_line_runs_from_start_to_strike_point(seed, branches):
    start, end = (120.0, 0.0), (300.0, 480.0)
    lines = dd.lightning(start=start, end=end, extent=(400, 500), seed=seed, branches=branches)
    main = np.asarray(lines[0])
    np.testing.assert_allclose(main[0, :2], start, atol=1e-3)
    np.testing.assert_allclose(main[-1, :2], end, atol=1e-3)
    # It is drawn thickest.
    assert main[:, 2].mean() >= max(np.asarray(l)[:, 2].mean() for l in lines[1:]) if len(lines) > 1 else True
