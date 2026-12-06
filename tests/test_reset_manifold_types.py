"""``reset()`` accepts plain arrays for attitude-like keywords and stores manifold types.

For every system and backend, each attitude-like keyword the backend honours is
passed as a plain ``numpy`` array (and again as the manifold element), the
state is checked for the manifold type, and the default closed loop is run for
a few steps. The attitude controllers read ``.vector`` / manifold operators off
the state, so a plain array stored as given fails on the first controller call.
"""

import numpy as np
import pytest

from udaan.manif import S2, SO3, TS2, TSO3
from udaan.models.multi_quad_cspayload import MultiQuadCsPayloadBase, MultiQuadCsPayloadMujoco
from udaan.models.multi_quad_hose import MultiQuadHoseBase, MultiQuadHoseMujoco
from udaan.models.multi_quad_rigidbody import MultiQuadRigidbodyBase, MultiQuadRigidbodyMujoco
from udaan.models.quadrotor import QuadrotorBase, QuadrotorMujoco
from udaan.models.quadrotor_cspayload import QuadrotorCsPayloadBase, QuadrotorCsPayloadMujoco
from udaan.models.quadrotor_flexcable import QuadrotorFlexCableBase, QuadrotorFlexCableMujoco
from udaan.models.tethered_hose import (
    TetheredHoseBase,
    TetheredHoseMujoco,
    TetheredQuadrotorBase,
    TetheredQuadrotorMujoco,
)

#: state attribute -> manifold type, for every attitude-like keyword of any system.
MANIFOLD = {
    "orientation": SO3,
    "angular_velocity": TSO3,
    "cable_attitude": S2,
    "cable_angular_velocity": TS2,
    "payload_orientation": SO3,
    "payload_angular_velocity": TSO3,
    "orientations": SO3,
    "angular_velocities": TSO3,
    "cable_attitudes": S2,
    "cable_angular_velocities": TS2,
    "link_attitudes": S2,
    "link_angular_velocities": TS2,
}

#: the direction attribute a tangent rate is tangent to.
DIRECTION_OF = {
    "cable_angular_velocity": "cable_attitude",
    "cable_angular_velocities": "cable_attitudes",
    "link_angular_velocities": "link_attitudes",
}

#: (id, constructor, attitude-like keywords the backend honours)
CASES = [
    ("m1-base", lambda: QuadrotorBase(), ("orientation", "angular_velocity")),
    (
        "m1-mujoco",
        lambda: QuadrotorMujoco(render=False),
        ("orientation", "angular_velocity"),
    ),
    (
        "m2-base",
        lambda: QuadrotorCsPayloadBase(),
        ("orientation", "angular_velocity", "cable_attitude", "cable_angular_velocity"),
    ),
    (
        "m2-tendon",
        lambda: QuadrotorCsPayloadMujoco(render=False, cable_model="tendon"),
        ("orientation", "angular_velocity", "cable_attitude", "cable_angular_velocity"),
    ),
    (
        "m2-links",
        lambda: QuadrotorCsPayloadMujoco(render=False, cable_model="links"),
        ("orientation", "angular_velocity", "cable_attitude", "cable_angular_velocity"),
    ),
    (
        "m3-base",
        lambda: MultiQuadCsPayloadBase(num_quadrotors=3),
        ("orientations", "angular_velocities", "cable_attitudes", "cable_angular_velocities"),
    ),
    ("m3-mujoco", lambda: MultiQuadCsPayloadMujoco(render=False, num_quadrotors=3), ()),
    (
        "m4-base",
        lambda: MultiQuadRigidbodyBase(num_quadrotors=3),
        (
            "payload_orientation",
            "payload_angular_velocity",
            "orientations",
            "angular_velocities",
            "cable_attitudes",
            "cable_angular_velocities",
        ),
    ),
    ("m4-mujoco", lambda: MultiQuadRigidbodyMujoco(render=False, num_quadrotors=3), ()),
    (
        "m5-base",
        lambda: QuadrotorFlexCableBase(num_links=3),
        ("orientation", "angular_velocity", "link_attitudes", "link_angular_velocities"),
    ),
    (
        "m5-mujoco",
        lambda: QuadrotorFlexCableMujoco(render=False, num_links=3),
        ("orientation", "angular_velocity", "link_attitudes", "link_angular_velocities"),
    ),
    (
        "m6-base",
        lambda: MultiQuadHoseBase(num_quadrotors=2, num_links=4),
        ("orientations", "angular_velocities", "link_attitudes", "link_angular_velocities"),
    ),
    (
        "m6-mujoco",
        lambda: MultiQuadHoseMujoco(render=False, num_quadrotors=2, num_links=4),
        ("orientations", "angular_velocities", "link_attitudes", "link_angular_velocities"),
    ),
    (
        "m7-base",
        lambda: TetheredQuadrotorBase(),
        ("orientations", "angular_velocities", "link_attitudes", "link_angular_velocities"),
    ),
    (
        "m7-mujoco",
        lambda: TetheredQuadrotorMujoco(render=False),
        ("orientations", "angular_velocities", "link_attitudes", "link_angular_velocities"),
    ),
    (
        "m8-base",
        lambda: TetheredHoseBase(),
        ("orientations", "angular_velocities", "link_attitudes", "link_angular_velocities"),
    ),
    (
        "m8-mujoco",
        lambda: TetheredHoseMujoco(render=False),
        ("orientations", "angular_velocities", "link_attitudes", "link_angular_velocities"),
    ),
]


def _plain(value):
    """``value`` as plain arrays: one array, or a list of them for per-body entries."""
    if isinstance(value, (list, tuple)):
        return [np.array(v, dtype=float) for v in value]
    return np.array(value, dtype=float)


def _initial_conditions(mdl, keys):
    """Plain-array initial conditions near the model's own reset state."""
    mdl.reset()
    out = {}
    for key in keys:
        kind = MANIFOLD[key]
        arr = _plain(getattr(mdl.state, key))
        entries = arr if isinstance(arr, list) else [arr]
        if kind is SO3:
            c, s = np.cos(0.05), np.sin(0.05)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            entries = [R @ Rz for R in entries]
        elif kind is TSO3:
            entries = [w + np.array([0.01, -0.02, 0.01]) for w in entries]
        elif kind is TS2:
            # A tangent rate at the matching direction, where there is one.
            attitudes = getattr(mdl.state, DIRECTION_OF[key])
            attitudes = attitudes if isinstance(attitudes, list) else [attitudes]
            entries = [0.05 * np.cross([1.0, 0.0, 0.0], np.asarray(q)) for q in attitudes]
        out[key] = entries if isinstance(arr, list) else entries[0]
    return out


def _manifold_check(state, keys):
    for key in keys:
        stored = getattr(state, key)
        for element in stored if isinstance(stored, list) else [stored]:
            assert type(element) is MANIFOLD[key], f"{key} stored as {type(element).__name__}"


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
class TestResetStoresManifoldTypes:
    def test_plain_arrays_are_stored_as_manifold_elements_and_fly(self, case):
        _, make, keys = case
        mdl = make()
        kwargs = _initial_conditions(mdl, keys)
        snapshot = {k: _plain(v) for k, v in kwargs.items()}

        mdl.reset(**kwargs)
        _manifold_check(mdl.state, keys)
        mdl.simulate(0.01, **kwargs)
        _manifold_check(mdl.state, keys)

        # The caller's arrays are neither aliased into the state nor mutated.
        for key, before in snapshot.items():
            after = kwargs[key]
            for a, b in zip(
                after if isinstance(after, list) else [after],
                before if isinstance(before, list) else [before],
                strict=True,
            ):
                assert isinstance(a, np.ndarray)
                np.testing.assert_array_equal(a, b)

    def test_manifold_elements_are_accepted_too(self, case):
        _, make, keys = case
        mdl = make()
        kwargs = _initial_conditions(mdl, keys)
        wrapped = {
            k: [MANIFOLD[k](v) for v in val] if isinstance(val, list) else MANIFOLD[k](val)
            for k, val in kwargs.items()
        }
        mdl.simulate(0.01, **wrapped)
        _manifold_check(mdl.state, keys)
