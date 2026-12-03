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

Cable-suspended payloads allow a quadrotor to pick up and deliver loads without
landing, and multiple quadrotors can cooperatively carry loads that are too
heavy or too large for a single vehicle. However, the cable adds degrees of
freedom that make these systems underactuated: the payload swings, the cable
can go slack, and when several quadrotors share a payload, the load has to be
distributed among them.

`udaan` is a Python package that provides the dynamics, controllers and
reference trajectories for eight such systems: a single quadrotor, a quadrotor
with a cable-suspended payload, multiple quadrotors carrying a point-mass or a
rigid-body payload, a quadrotor with a payload on a flexible cable, multiple
quadrotors carrying a flexible hose, and one or more quadrotors on a hose
tethered to the ground. Each system can be simulated either with its own
analytical equations of motion, with no physics engine, or with the MuJoCo
physics engine [@todorov2012mujoco], using the same controllers in both cases.

# Statement of need

Over the last couple of decades, quadrotors carrying cable-suspended payloads
have been studied by a large number of research groups. Early work established
the dynamics, control and planning for a single quadrotor with a point-mass
payload and for teams of quadrotors sharing a payload [@fink2011planning;
@sreenath2013geometric; @lee2013cooperative], and geometric controllers were
developed for teams carrying a rigid body [@lee2018geometric]. Differential
flatness was used to generate dynamically feasible trajectories
[@sreenath2013trajectory; @kotaru2017differential], and the models were extended
to payloads suspended through flexible cables [@goodarzi2014geometric] and to
multiple quadrotors carrying a flexible hose [@kotaru2020hose]. More recent work
has addressed the internal forces of cooperative manipulation
[@tognon2018aerial], distributed trajectory optimisation [@jackson2020scalable],
robust and adaptive transport under disturbances [@tagliabue2019robust;
@klausen2020cooperative], load distribution across a team [@geng2020cooperative],
nonlinear model predictive control [@li2023nonlinear; @sun2023nonlinear],
agile manipulation of a cable-suspended load [@sun2025agile], kinodynamic
planning in clutter [@wahba2024kinodynamic] and reinforcement learning for
single and multiple vehicles [@cao2026flare; @lorentz2025crazymarl]. Surveys of
this literature are given in [@villa2020survey; @ollero2022past;
@estevez2024review].

However, the software behind this research has remained specific to the
research labs that produced it. Each group developed its own models and
simulators for the papers at hand, in MATLAB, C++ or Python. A researcher who
wants to compare a new controller or estimator against the existing methods
must therefore re-implement them first.

`udaan` is intended to serve as one location where these systems are modeled
together. It provides the dynamics, the controllers and the differentially-flat
reference trajectories of the cable-suspended systems studied in the literature,
from a single quadrotor with a point-mass payload to multiple quadrotors
carrying a flexible hose, in one package with a common interface. It is intended
for researchers who require established baselines to compare against, for those
who require feasible reference trajectories for a cable-suspended system, for
learning-based control that requires a known-good expert controller, and for
students studying geometric and flatness-based control on concrete systems.

# State of the field

General-purpose quadrotor simulators such as gym-pybullet-drones
[@panerati2021learning], RotorPy [@folk2023rotorpy] and Flightmare
[@song2020flightmare] model the vehicle but not the cable. Two recent
simulators do model cable-suspended payloads. RotorTM [@li2024rotortm]
simulates a point-mass payload on a single quadrotor and a rigid-body payload
carried by several quadrotors through cables or rigid links, in MATLAB and
Python/ROS, and includes the hybrid slack-to-taut transition of the cables.
OmniDrones [@xu2024omnidrones] provides payload-transport tasks for
reinforcement learning on Isaac Sim. Flexible cables have been modeled as chains
of rigid links in Gazebo [@merton2026dynamics] and as MuJoCo tendons for
reinforcement learning [@lorentz2025crazymarl].

`udaan` is meant to serve as a shared baseline for these systems. It can be
used alongside the simulators above, providing the dynamics, the controllers
and the differentially-flat maps of each system, or in place of them. Every
system, from the point-mass payload to the flexible cable, the hose and the
ground tether, has an analytical model and a MuJoCo backend behind one
interface, so that a system can be flown without first designing a controller
for it, and the package installs with `pip` without ROS or a GPU simulator.

# Software design

`udaan` is organised in layers: `core` (physical constants and types), `manif`
(manifold types), `flatness` (flat-to-state maps), `control` (controllers) and
`models` (dynamics and simulation backends). In particular, the design choices
with respect to a general-purpose simulator are,

1. We represent the attitude of each quadrotor by a rotation matrix $R \in
   SO(3)$ and the direction of each cable by a unit vector $q \in S^2$, with
   their angular velocities on the corresponding tangent bundles. The `+` and
   `-` operators on these types are the retraction and the error on the
   manifold rather than element-wise arithmetic, so that the controllers are
   written as they appear in [@lee2010geometric; @bullo2004geometric] without
   local coordinates.
2. We implement the differentially-flat map of each system from a common set of
   primitives, namely an arbitrary-order derivative engine, derivatives of a
   cable direction and a sweep of a cable chain from its tip to the quadrotor
   [@fliess1995flatness]. The feed-forward references for every system follow
   from these primitives without deriving the chain rule separately for each
   system.
3. We implement each system as an analytical model and a MuJoCo subclass that
   overrides only the stepping and the reset. The controllers, the reference
   trajectories and the simulation loop are shared, and the test suite verifies
   that the two backends agree.
4. When multiple quadrotors share a payload, the distribution of the load among
   them is not determined by the dynamics. We make this distribution an explicit
   policy object that is passed to both the controller and the flatness map, so
   that the feed-forward and the feedback distribute the load in the same way.
5. We generate the MuJoCo models of the cable chains, hoses and fleets from the
   constructor parameters and cache them per user under a hash of the
   configuration, so that the package works from a read-only installation.

The package also provides an MCP server and an agent skill that expose the
systems to language-model assistants, with the simulated time and the
wall-clock time of every run bounded.

# Research impact statement

`udaan` reproduces, in one tested package, the models and controllers from our
earlier work on cable-suspended aerial transport: the differential flatness and
control of quadrotors with payloads suspended through flexible cables
[@kotaru2017differential], geometric $L_1$ adaptive attitude control
[@kotaru2020geometric] and multiple quadrotors carrying a flexible hose
[@kotaru2020hose], along with the geometric controllers of [@lee2010geometric;
@sreenath2013geometric; @lee2018geometric]. These implementations were
previously separate. In `udaan` they share one interface and two backends, so
that a new controller or estimator can be compared against them without
re-implementing them.

Each system is accompanied by a runnable example and a command-line entry point.
The test suite runs in continuous integration on Python 3.10, 3.11 and 3.12 and
verifies the analytical model of each system against its MuJoCo backend. The
package has been released on PyPI eleven times since April 2026, and the theory
behind each model and controller is documented at udaan.readthedocs.io.

# AI usage disclosure

Generative AI was used in developing `udaan`, for writing and refactoring the
source code, writing the tests and the documentation, and drafting this paper.

# Acknowledgements

This work is an evolution of the author's doctoral work [@kotaru2022dissertation]
at the Hybrid Robotics Lab, UC Berkeley.

# References
