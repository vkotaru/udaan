---
title: 'udaan: Models and controllers for quadrotors carrying cable-suspended payloads'
tags:
  - Python
  - robotics
  - aerial manipulation
  - quadrotor
  - geometric control
  - differential flatness
  - MuJoCo
authors:
  - name: Prasanth Kotaru
    orcid: 0000-0001-6608-7469
    affiliation: 1
affiliations:
  - name: Independent Researcher, United States
    index: 1
date: 2 December 2026
bibliography: paper.bib
---

# Summary

Quadrotors that carry loads on cables can lift objects too large or awkward for
one vehicle, deliver goods without landing, and drag hoses or tethers through the
air. The cable makes them hard to control: the load swings, the cable can go
slack, and several vehicles sharing one load must agree on how to split it.
`udaan` is a Python package of models, controllers and reference generators for
eight such systems: a single quadrotor; a quadrotor with a cable-suspended
payload; teams of quadrotors sharing a point-mass or rigid-body payload; a
payload on a flexible, many-link cable; quadrotors in series carrying a hose;
and one or more quadrotors flying on a hose pinned to the ground.

Every system runs on its analytical equations of motion and on the MuJoCo physics
engine [@todorov2012mujoco] behind one controller interface. The package installs
with `pip`, runs headless, and ships a command-line tool, documentation of the
theory behind every model, and a test suite that checks the two backends agree.

# Statement of need

Research on cable-suspended aerial transport has produced geometric controllers
on $SE(3)\times S^2$ [@sreenath2013geometric; @lee2018geometric], flatness-based
trajectory generation [@sreenath2013trajectory; @kotaru2017differential], and
controllers for flexible cables and hoses [@goodarzi2014geometric;
@kotaru2020hose]. Their implementations, the author's own included, were
written for individual papers in MATLAB, C++ and Python and were not maintained
as reusable software, so comparing a new method against them starts with
re-implementing the baselines.

`udaan` provides one maintained implementation of these models and controllers.
It is meant for researchers who need established baselines to compare a new
controller or estimator against; for anyone who needs dynamically feasible
references for a cable system; for learning-based control that needs a
known-good expert controller; and for students learning geometric and
flatness-based control on concrete systems.

# State of the field

General-purpose quadrotor simulators model the vehicle well but not the cable.
gym-pybullet-drones [@panerati2021learning] targets multi-agent reinforcement
learning on PyBullet; RotorPy [@folk2023rotorpy] focuses on multirotor
aerodynamics for education and research; Flightmare [@song2020flightmare] pairs a
fast physics engine with photorealistic rendering. None ships cable-suspended or
tethered payload models, or the controllers and flatness maps the cable
literature builds on. Adding them would mean adding a second, coupled multibody
system and controllers that need exact model parameters to each simulator.
`udaan` is built around those systems instead, using MuJoCo for the multibody
physics and keeping analytical models as the reference the physics backend is
checked against.

# Software design

The package is organised in layers: `core` (constants and types), `manif`
(manifold types), `flatness` (flat-to-state maps), `control` (controllers) and
`models` (dynamics and simulation backends).

- **Manifold types.** `SO3` and `S2`, with their tangent bundles, carry attitude
  and cable direction. Their `+` and `-` are retraction and error rather than
  element-wise arithmetic, so controllers read like the equations they implement
  [@lee2010geometric; @bullo2004geometric].
- **Differential flatness.** Each system has a flat-to-state map built from shared
  primitives — an arbitrary-order derivative engine, cable-direction jets and a
  tip-to-top cable-chain sweep [@fliess1995flatness] — which give feed-forward
  references for every system without deriving chain rules separately for each.
- **One model, two backends.** Each system has an analytical model and a MuJoCo
  subclass that overrides only stepping and reset. Controllers, references and
  the simulation loop are shared, and tests check the two backends agree.
- **Explicit choices where the physics leaves one open.** When several vehicles
  share a payload, the force split is a policy object passed to both the
  controller and the flatness map, so feed-forward and feedback allocate the
  load the same way.
- **Generated assets.** MuJoCo models of chains, hoses and fleets are generated
  from constructor parameters and cached per user under a hash of their
  configuration, so a read-only install works.

The package also ships an MCP server and an agent skill that expose the systems
to language-model assistants with bounded simulated and wall-clock time.

# Research impact statement

TODO: specific, verifiable evidence that `udaan` has been used in research —
papers or preprints that used it, use by other groups, use in teaching.

The package re-implements the models and controllers of the author's earlier
published work [@kotaru2017differential; @kotaru2020geometric; @kotaru2020hose],
with tests for each system.

# AI usage disclosure

Generative AI (Anthropic's Claude, through Claude Code; TODO: model versions) was
used in developing version 2 of `udaan`: writing and refactoring source code,
writing tests and documentation, and drafting this paper. The author framed the
problems, chose the models and made the control-design decisions, and reviewed,
edited and validated all AI-assisted output, including through the test suite and
by checking each system's simulation against its analytical model.

# Acknowledgements

This work received no external funding. The author declares no conflicts of
interest.

# References
