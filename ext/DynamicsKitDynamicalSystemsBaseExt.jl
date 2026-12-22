"""
Package extension converting DynamicsKit systems into DynamicalSystems.jl systems
(`to_dynamicalsystem`).
"""
module DynamicsKitDynamicalSystemsBaseExt

using DynamicsKit
using DynamicsKit: DiscreteMap, ContinuousODE, SVector, Tsit5, _section_hyperplane,
    _poincaremap_direction, _resolve_initial_state, _resolve_continuous_params
using DynamicalSystemsBase: DeterministicIteratedMap, CoupledODEs, PoincareMap

function DynamicsKit.to_dynamicalsystem(sys::DiscreteMap;
                                        params::AbstractVector,
                                        initial_state::Union{Nothing, AbstractVector}=nothing)
    isempty(params) && throw(ArgumentError("to_dynamicalsystem needs the parameter vector of $(sys.name)."))
    D = sys.dim
    u0 = isnothing(initial_state) ? zeros(SVector{D, Float64}) : SVector{D, Float64}(initial_state)
    f = sys.f
    rule = (u, p, n) -> f(u, p)
    return DeterministicIteratedMap(rule, u0, collect(Float64, params))
end

function DynamicsKit.to_dynamicalsystem(sys::ContinuousODE;
                                        params::AbstractVector=Float64[],
                                        initial_state::Union{Nothing, AbstractVector}=nothing,
                                        poincare::Bool=false,
                                        solver=Tsit5(),
                                        reltol::Real=1e-9,
                                        abstol::Real=1e-9,
                                        Tmax::Real=1e3,
                                        rootkw::NamedTuple=(xrtol=1e-12, xatol=1e-12))
    p = _resolve_continuous_params(sys, collect(Float64, params))
    u0 = _resolve_initial_state(sys, initial_state)
    ode = CoupledODEs(sys.f, u0, p; diffeq=(alg=solver, reltol=Float64(reltol), abstol=Float64(abstol)))
    poincare || return ode
    normal, offset = _section_hyperplane(sys)
    return PoincareMap(ode, vcat(normal, offset);
                       direction=_poincaremap_direction(sys), Tmax=Float64(Tmax), rootkw=rootkw)
end

end
