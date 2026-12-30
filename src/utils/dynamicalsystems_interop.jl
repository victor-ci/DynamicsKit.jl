"""
    to_dynamicalsystem(sys::DiscreteMap; params=sys.default_params, initial_state=nothing) -> DeterministicIteratedMap
    to_dynamicalsystem(sys::ContinuousODE; params=sys.default_params, initial_state=nothing,
                       poincare=false, solver=Tsit5(), reltol=1e-9, abstol=1e-9,
                       Tmax=1e3, rootkw=(xrtol=1e-12, xatol=1e-12)) -> CoupledODEs or PoincareMap

Convert a system for use with ChaosTools, Attractors and the other DynamicalSystems.jl packages.

The method is available when `DynamicalSystemsBase` is loaded. With `poincare=true` a flow becomes a `PoincareMap`
on its section. The section must then be a hyperplane (`constant_normal` set and an affine condition) with
direction `:up` or `:down`; other sections throw an `ArgumentError`.

Values missing in `params` are taken from `sys.default_params`. `initial_state` defaults to the origin for maps and to
`sys.default_initial_state` for flows.
"""
function to_dynamicalsystem end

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

# `PoincareMap(direction = -1)` counts crossings with `dot(normal, u) - offset` rising, which is `:up`.
function _poincaremap_direction(sys::ContinuousODE)
    sys.section.direction == 1 && return -1
    sys.section.direction == -1 && return 1
    throw(ArgumentError(
        "The Poincaré section of $(sys.name) counts crossings in both directions, which PoincareMap does not support."))
end
