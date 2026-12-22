"""
    to_dynamicalsystem(sys::DiscreteMap; params, initial_state=nothing) -> DeterministicIteratedMap
    to_dynamicalsystem(sys::ContinuousODE; params=sys.default_params, initial_state=nothing,
                       poincare=false, solver=Tsit5(), reltol=1e-9, abstol=1e-9,
                       Tmax=1e3, rootkw=(xrtol=1e-12, xatol=1e-12)) -> CoupledODEs or PoincareMap

Convert a DynamicsKit system into the equivalent DynamicalSystems.jl system, so that ChaosTools,
Attractors and the other DynamicalSystems.jl packages can be run on a DynamicsKit model.
Available when `DynamicalSystemsBase` is loaded.

A `DiscreteMap` becomes an out-of-place `DeterministicIteratedMap` with `SVector` states. A
`ContinuousODE` becomes an in-place `CoupledODEs` integrated with `solver`, `reltol` and `abstol`;
with `poincare=true` it becomes a `PoincareMap` on the system's section. This needs a section that
is a hyperplane (it has a `constant_normal` and an affine condition) with direction `:up` or
`:down`; other sections throw an `ArgumentError`.

`params` is required for a `DiscreteMap`. `initial_state` defaults to the origin for maps and to
`sys.default_initial_state` for flows.
"""
function to_dynamicalsystem end

"""
Hyperplane `(normal, offset)` with `dot(normal, u) == offset` on the section of `sys`, checked
against the section condition at a few probe states. Throws an `ArgumentError` when the section has
no `constant_normal` or its condition is not the affine function of that normal.
"""
function _section_hyperplane(sys::ContinuousODE)
    normal = sys.section.constant_normal
    length(normal) == sys.dim || throw(ArgumentError(
        "The Poincaré section of $(sys.name) has no constant_normal, so it is not a hyperplane."))
    condition = u -> Float64(sys.section.condition(u, 0.0, nothing))
    offset = -condition(zeros(Float64, sys.dim))
    probes = (ones(Float64, sys.dim), collect(Float64, 1:sys.dim), -2.5 .* ones(Float64, sys.dim))
    for u in probes
        expected = dot(normal, u) - offset
        abs(condition(u) - expected) <= 1e-12 * max(1.0, abs(expected)) || throw(ArgumentError(
            "The Poincaré section condition of $(sys.name) is not the affine function of its constant_normal."))
    end
    return collect(Float64, normal), offset
end

# DynamicsKit counts a crossing when the section condition rises through zero (`:up`) or falls
# through it (`:down`). A DynamicalSystemsBase `PoincareMap` with `direction = -1` counts crossings
# from `dot(normal, u) < offset` to `> offset`, which is `:up`.
function _poincaremap_direction(sys::ContinuousODE)
    sys.section.direction == 1 && return -1
    sys.section.direction == -1 && return 1
    throw(ArgumentError(
        "The Poincaré section of $(sys.name) counts crossings in both directions, which PoincareMap does not support."))
end
