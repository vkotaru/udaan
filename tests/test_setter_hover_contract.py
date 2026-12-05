"""Every system holds its setpoint after a parameter change, on both backends.

One protocol for the eight systems and their MuJoCo backends: build the model,
change a physical parameter through its public setter, bind a fixed setpoint,
reset with caller-owned arrays and fly ``simulate()``.  The tracked body must
end within :data:`HOVER_TOL` of the setpoint and the caller's arrays must be
exactly as they were passed.

The two halves pin two contracts that every ``models/<system>/base.py`` and
``mujoco.py`` share:

* a setter re-syncs the default controllers (and, on a MuJoCo backend, the
  physics) so the closed loop and the integrator describe the same machine;
* ``reset()`` copies its arguments, so an integrator that updates the state in
  place never writes into the caller's array.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pytest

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

if TYPE_CHECKING:
    from collections.abc import Callable

HOVER_TOL = 0.005  # m

ONE_METRE = np.array([0.0, 0.0, 1.0])
TWO_METRES = np.array([0.0, 0.0, 2.0])


def fixed(target):
    return lambda t: (target, np.zeros(3), np.zeros(3))


@dataclass(frozen=True)
class Case:
    """One system, one parameter change, one hover."""

    id: str
    base: type
    mujoco: type
    kwargs: dict
    change: Callable[[object], None]
    tracked: Callable[[object], np.ndarray]
    tf: float
    #: Model attribute whose ``setpoint`` is bound to the target; ``None`` keeps
    #: the controller's own default setpoint (the tethered systems' trim).
    controller: str | None = None
    #: Reset keyword that places the tracked body at the target.
    position_key: str | None = None
    #: Further caller-owned reset arrays, built per model.
    extra_reset: Callable[[object], dict] = field(default_factory=lambda: lambda m: {})
    target: np.ndarray | None = None
    slow: bool = False

    def resolve_target(self, mdl) -> np.ndarray:
        if self.target is not None:
            return np.array(self.target, dtype=float)
        return np.asarray(mdl.hose_controller.setpoint(0.0)[0], dtype=float)


def _scale(attr, factor):
    def change(mdl):
        setattr(mdl, attr, factor * np.asarray(getattr(mdl, attr), dtype=float))

    return change


def _set(attr, value):
    def change(mdl):
        setattr(mdl, attr, value)

    return change


def _payload(m):
    return m.state.payload_position


def _top_vehicle(m):
    return m.state.positions[-1]


def _zero_rates(m):
    return {"angular_velocities": [np.zeros(3) for _ in range(m.num_quadrotors)]}


CASES = [
    Case(
        "M1 mass x1.5",
        QuadrotorBase,
        QuadrotorMujoco,
        {},
        _scale("mass", 1.5),
        lambda m: m.state.position,
        4.0,
        controller="position_controller",
        position_key="position",
        extra_reset=lambda m: {"velocity": np.zeros(3)},
        target=TWO_METRES,
    ),
    Case(
        "M2 payload_mass x2",
        QuadrotorCsPayloadBase,
        QuadrotorCsPayloadMujoco,
        {"cable_model": "tendon"},
        _scale("payload_mass", 2.0),
        _payload,
        6.0,
        controller="payload_controller",
        position_key="payload_position",
        extra_reset=lambda m: {"payload_velocity": np.zeros(3)},
        target=ONE_METRE,
    ),
    Case(
        "M2 cable_length 1.4",
        QuadrotorCsPayloadBase,
        QuadrotorCsPayloadMujoco,
        {"cable_model": "tendon"},
        _set("cable_length", 1.4),
        _payload,
        6.0,
        controller="payload_controller",
        position_key="payload_position",
        target=ONE_METRE,
    ),
    Case(
        "M3 masses x1.2, payload_mass x1.5",
        MultiQuadCsPayloadBase,
        MultiQuadCsPayloadMujoco,
        {"num_quadrotors": 3},
        lambda m: (_scale("masses", 1.2)(m), _scale("payload_mass", 1.5)(m)),
        _payload,
        4.0,
        controller="payload_controller",
        position_key="payload_position",
        extra_reset=lambda m: {"payload_velocity": np.zeros(3)},
        target=ONE_METRE,
    ),
    Case(
        "M3 cable_lengths 1.3",
        MultiQuadCsPayloadBase,
        MultiQuadCsPayloadMujoco,
        {"num_quadrotors": 3},
        _set("cable_lengths", [1.3, 1.3, 1.3]),
        _payload,
        4.0,
        controller="payload_controller",
        position_key="payload_position",
        target=ONE_METRE,
    ),
    Case(
        "M4 masses x1.2, payload_mass x1.5",
        MultiQuadRigidbodyBase,
        MultiQuadRigidbodyMujoco,
        {"num_quadrotors": 4},
        lambda m: (_scale("masses", 1.2)(m), _scale("payload_mass", 1.5)(m)),
        _payload,
        4.0,
        controller="payload_controller",
        position_key="payload_position",
        target=ONE_METRE,
        slow=True,
    ),
    Case(
        "M4 cable_lengths 1.3, payload_inertia x2",
        MultiQuadRigidbodyBase,
        MultiQuadRigidbodyMujoco,
        {"num_quadrotors": 4},
        lambda m: (_set("cable_lengths", [1.3] * 4)(m), _scale("payload_inertia", 2.0)(m)),
        _payload,
        4.0,
        controller="payload_controller",
        position_key="payload_position",
        target=ONE_METRE,
        slow=True,
    ),
    Case(
        "M5 mass x1.3",
        QuadrotorFlexCableBase,
        QuadrotorFlexCableMujoco,
        {"num_links": 3},
        _scale("mass", 1.3),
        _payload,
        6.0,
        controller="payload_controller",
        position_key="payload_position",
        target=ONE_METRE,
    ),
    Case(
        "M6 masses x1.2",
        MultiQuadHoseBase,
        MultiQuadHoseMujoco,
        {"input": "wrench"},
        _scale("masses", 1.2),
        lambda m: m.state.root_position,
        12.0,
        controller="hose_controller",
        position_key="root_position",
        extra_reset=lambda m: {"root_velocity": np.zeros(3)},
        target=TWO_METRES,
        slow=True,
    ),
    Case(
        "M6 vertex_masses x1.5",
        MultiQuadHoseBase,
        MultiQuadHoseMujoco,
        {"input": "wrench"},
        _scale("vertex_masses", 1.5),
        lambda m: m.state.root_position,
        12.0,
        controller="hose_controller",
        position_key="root_position",
        target=TWO_METRES,
        slow=True,
    ),
    Case(
        "M7 masses x1.2",
        TetheredQuadrotorBase,
        TetheredQuadrotorMujoco,
        {},
        _scale("masses", 1.2),
        _top_vehicle,
        6.0,
        extra_reset=_zero_rates,
    ),
    Case(
        "M8 masses x1.2, inertias x2",
        TetheredHoseBase,
        TetheredHoseMujoco,
        {},
        lambda m: (_scale("masses", 1.2)(m), _scale("inertias", 2.0)(m)),
        _top_vehicle,
        6.0,
        extra_reset=_zero_rates,
    ),
    Case(
        "M8 vertex_masses x1.5",
        TetheredHoseBase,
        TetheredHoseMujoco,
        {},
        _scale("vertex_masses", 1.5),
        _top_vehicle,
        6.0,
        slow=True,
    ),
]


def _params():
    for case in CASES:
        for backend in ("base", "mujoco"):
            marks = []
            if backend == "mujoco":
                marks.append(pytest.mark.mujoco)
            if case.slow and backend == "base":
                marks.append(pytest.mark.slow)
            yield pytest.param(case, backend, id=f"{case.id} [{backend}]", marks=marks)


def _build(case: Case, backend: str):
    if backend == "base":
        return case.base(**case.kwargs)
    return case.mujoco(render=False, **case.kwargs)


def _snapshot(kwargs: dict) -> dict:
    out = {}
    for key, value in kwargs.items():
        if isinstance(value, list):
            out[key] = [np.array(v, dtype=float, copy=True) for v in value]
        else:
            out[key] = np.array(value, dtype=float, copy=True)
    return out


def _unchanged(value, snapshot) -> bool:
    if isinstance(value, list):
        return all(np.array_equal(np.asarray(v), s) for v, s in zip(value, snapshot, strict=True))
    return np.array_equal(np.asarray(value), snapshot)


@pytest.mark.parametrize("case, backend", _params())
def test_hover_after_a_parameter_change(case: Case, backend: str):
    mdl = _build(case, backend)
    case.change(mdl)
    target = case.resolve_target(mdl)
    if case.controller is not None:
        getattr(mdl, case.controller).setpoint = fixed(target)

    kwargs = dict(case.extra_reset(mdl))
    if case.position_key is not None:
        kwargs[case.position_key] = target.copy()
    before = _snapshot(kwargs)

    mdl.simulate(case.tf, **kwargs)

    error = float(np.linalg.norm(case.tracked(mdl) - target))
    assert error < HOVER_TOL, f"{case.id} [{backend}] ends {error * 1e3:.1f} mm off its setpoint"
    for key, value in kwargs.items():
        assert _unchanged(value, before[key]), f"reset({key}=...) wrote into the caller's array"
