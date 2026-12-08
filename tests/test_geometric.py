"""Geometric controller (Lee et al., 2010): oracle O7."""

import mujoco
import numpy as np
import pytest

from conftest import GEOMETRIC_GAINS, hover_mission


@pytest.mark.parametrize("target", [(0.0, 0.0, 1.0), (1.3, -0.4, 2.2)])
def test_O7_geometric_at_reference(empty_model, params, target):
    """O7: at its reference (R = I, w = 0, zero position and velocity errors, a = 0, yaw 0) the
    geometric controller returns f = mg and M = 0. Tolerance 1e-9: exact algebra.

    The State comes from set_state/get_state and the Ref from a constant Mission, so the test uses
    only the SPEC section 2 interfaces. Gains are the test's choice (conftest.GEOMETRIC_GAINS); O7
    holds for any gains."""
    from drone.controllers.geometric import GeometricController
    from drone.state import get_state, set_state

    ref = hover_mission(target, hold=5.0).sample(1.0)
    np.testing.assert_allclose(np.asarray(ref.p), target, atol=1e-12)
    np.testing.assert_allclose(np.asarray(ref.v), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(ref.a), 0.0, atol=1e-12)
    assert float(ref.yaw) == 0.0

    d = mujoco.MjData(empty_model)
    set_state(empty_model, d, np.asarray(target, dtype=float))
    state = get_state(empty_model, d)

    ctrl = GeometricController(params, **GEOMETRIC_GAINS)
    f, M = ctrl.compute(state, ref)
    assert float(f) == pytest.approx(params.mass * params.g, abs=1e-9)
    np.testing.assert_allclose(np.asarray(M, dtype=float), np.zeros(3), atol=1e-9)
