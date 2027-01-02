"""
    OperatingPointResult

Regime of one operating point, as returned by `classify_operating_point`.

# Fields
- `period`: confirmed period, `0` when none was confirmed.
- `status`: `:periodic`, `:aperiodic_or_high_period`, `:steady_state` (the oscillation died out),
  `:diverged`, `:insufficient_crossings`, `:integration_failed` or `:invalid_state`.
- `closure_period`: period found by the closure test (a return to an earlier state within the tolerance
  `precision`) in the last run, `0` when the orbit did not close. A positive value with the status
  `:aperiodic_or_high_period` marks an orbit that closed but was not confirmed as stable. With
  `confirmation=:stability` it can differ from `period`, the smallest period of the computed orbit.
- `closure_error`: smallest distance between the first tested state and a later one.
- `multiplier`: largest multiplier magnitude of the confirmed orbit, `NaN` when it was not computed.
- `reran`: whether the longer second run was needed.
- `final_state`: last state of the run (for a `ContinuousODE`, the last point on the section).
"""
struct OperatingPointResult
    period::Int
    status::Symbol
    closure_period::Int
    closure_error::Float64
    multiplier::Float64
    reran::Bool
    final_state::Vector{Float64}
end

_is_resolved(point::OperatingPointResult) = point.status in (:periodic, :aperiodic_or_high_period)
_is_unconfirmed(point::OperatingPointResult) =
    point.status === :aperiodic_or_high_period && point.closure_period > 0

function _operating_point_run(sys::DiscreteMap, params, initial_point, config::OperatingPointConfig,
                              iterations::Int; kwargs...)
    return _detect_discrete_map_period(sys, params, SVector{sys.dim, Float64}(initial_point),
        iterations - config.max_period - 1, config.max_period, config.precision,
        config.divergence_cutoff)
end

const _SOLVER_STEPS_PER_RETURN = 10_000

function _operating_point_run(sys::ContinuousODE, params, initial_point, config::OperatingPointConfig,
                              iterations::Int; solver, reltol, abstol)
    return _detect_continuous_poincare_period(sys, params; initial_point=initial_point,
        transient=iterations - config.max_period - 1, max_period=config.max_period,
        precision=config.precision, solver=solver, reltol=reltol, abstol=abstol,
        divergence_cutoff=config.divergence_cutoff, min_crossing_time=config.min_crossing_time,
        maxiters=_SOLVER_STEPS_PER_RETURN * iterations, return_crossing_diagnostics=false)
end

const _TIME_SAMPLES = 64

# The samples are spread by the golden ratio, so they do not fall in step with a periodic drive.
_is_driven(sys::ContinuousODE, params, state) = any(1:_TIME_SAMPLES) do k
    t = sys.tspan_hint * mod(k * Base.MathConstants.golden, 1)
    !isequal(_ode_rhs_vector(sys, state, params, t), _ode_rhs_vector(sys, state, params, 0.0))
end

_is_driven(::DiscreteMap, params, state) = false

# Fails early on an error in the system function, which the ODE detector would report as a failed
# integration.
function _check_system_function(sys::DiscreteMap, params, start, config)
    state = SVector{sys.dim, Float64}(start)
    sys.f(state, params)
    config.confirmation === :stability && !_map_accepts_duals(sys, params, state) && throw(ArgumentError(
        "$(sys.name) does not accept ForwardDiff dual numbers; use confirmation=:rerun."))
    return nothing
end

function _check_system_function(sys::ContinuousODE, params, start, config)
    _ode_rhs_vector(sys, start, params, 0.0)
    config.confirmation === :stability && _is_driven(sys, params, start) && throw(ArgumentError(
        "$(sys.name) depends on time, so its return map cannot be restarted from a section point; " *
        "use confirmation=:rerun."))
    return nothing
end

_state_scale(state) = max(norm(state), 1.0)

_section_point(sys::DiscreteMap, final_state, config) = final_state

function _section_point(sys::ContinuousODE, final_state, config)
    point = _project_section_state(sys.section, final_state)
    gap = norm(_lift_section_state(sys.section, point, sys.dim) .- final_state)
    gap <= config.precision * _state_scale(final_state) || throw(ArgumentError(
        "the section projection and template of $(sys.name) do not reproduce the full state on the " *
        "section, so its multipliers cannot be computed; use confirmation=:rerun."))
    return point
end

# State after `period` returns and the derivative of that map, or `nothing` when a return is missed.
function _return_with_jacobian(sys::DiscreteMap, params, point, period::Int, config; solver)
    returned(x) = begin
        state = SVector{sys.dim}(x)
        for _ in 1:period
            state = sys.f(state, params)
        end
        Vector(state)
    end
    return returned(point), ForwardDiff.jacobian(returned, point)
end

function _accepts_duals(sys::ContinuousODE, params, state)
    try
        _ode_state_jacobian(sys, state, params, 0.0)
        _section_condition_gradient(sys, state, 0.0)
        return true
    catch err
        err isa Union{MethodError, InexactError, TypeError, ArgumentError, ErrorException} || rethrow()
        return false
    end
end

function _return_with_jacobian(sys::ContinuousODE, params, point, period::Int, config; solver)
    settings = (period=period, solver=solver, reltol=config.rerun_tolerance,
        abstol=config.rerun_tolerance, min_crossing_time=config.min_crossing_time)
    if isempty(sys.section.constant_normal) || !isempty(switching_events(sys)) ||
            !_accepts_duals(sys, params, _lift_section_state(sys.section, point, sys.dim))
        returned(x) = first(_poincare_projected(sys, x, params; settings...))
        image, found = _poincare_projected(sys, point, params; settings...)
        return found ? (image, _fd_jacobian(returned, point)) : nothing
    end
    state, flow_jacobian, found = try
        _poincare_return_variational(sys, point, params; settings...)
    catch err
        # Thrown when the orbit is tangent to the section.
        err isa ErrorException || rethrow()
        return nothing
    end
    found || return nothing
    lift = Matrix{Float64}(I, sys.dim, sys.dim)[:, sys.section.projection]
    return _project_section_state(sys.section, state), flow_jacobian[sys.section.projection, :] * lift
end

_refinement_tolerance(::DiscreteMap, config) = 1e-12
_refinement_tolerance(::ContinuousODE, config) = 100 * config.rerun_tolerance

const _MAX_REFINEMENT_STEPS = 12
const _REFINEMENT_REACH = 100

# Newton's method from a closure to the exact periodic orbit. A chaotic orbit can close where no
# periodic orbit exists, so the search must converge close to where it started.
function _refine_closure(sys, params, start, period::Int, config; solver)
    tolerance = _refinement_tolerance(sys, config)
    reach = _REFINEMENT_REACH * config.precision * _state_scale(start)
    point = start
    for _ in 1:_MAX_REFINEMENT_STEPS
        evaluation = _return_with_jacobian(sys, params, point, period, config; solver=solver)
        isnothing(evaluation) && return nothing
        image, jacobian = evaluation
        all(isfinite, image) && all(isfinite, jacobian) || return nothing
        norm(image .- point) <= tolerance * _state_scale(point) && return (point=point, jacobian=jacobian)
        factors = lu(jacobian - I; check=false)
        issuccess(factors) || return nothing
        point = point .- factors \ (image .- point)
        norm(point .- start) <= reach || return nothing
    end
    return nothing
end

_reduction_tolerance(sys, config) = min(1e3 * _refinement_tolerance(sys, config), config.precision)

_minimal_period(sys::DiscreteMap, params, point, period::Int, config; solver) =
    _orbit_minimal_period(sys, point, params, period; precision=_reduction_tolerance(sys, config))

_minimal_period(sys::ContinuousODE, params, point, period::Int, config; solver) =
    _orbit_minimal_period(sys, point, params, period; precision=_reduction_tolerance(sys, config),
        solver=solver, reltol=config.rerun_tolerance, abstol=config.rerun_tolerance,
        min_crossing_time=config.min_crossing_time)

# Just after a period doubling the two halves of the orbit lie within the closure tolerance and the
# detector reports half the period, so twice the period is tried as well.
function _stable_orbit(sys, params, run, config; solver)
    start = _section_point(sys, collect(Float64, run.final_point), config)
    for candidate in (run.period, 2 * run.period)
        candidate <= config.max_period || continue
        orbit = _refine_closure(sys, params, start, candidate, config; solver=solver)
        isnothing(orbit) && continue
        _is_stable_equilibrium(sys, params, orbit.point, config) &&
            return (period=0, multiplier=NaN, status=:steady_state)
        multipliers = eigvals(orbit.jacobian)
        _multipliers_are_stable(multipliers) || continue
        period = _minimal_period(sys, params, orbit.point, candidate, config; solver=solver)
        return (period=period, multiplier=maximum(abs, multipliers)^(period / candidate), status=:periodic)
    end
    return (period=0, multiplier=NaN, status=:aperiodic_or_high_period)
end

_is_stable_equilibrium(::DiscreteMap, params, point, config) = false

# A decaying oscillation keeps crossing the section and closes like a period-one orbit. An equilibrium
# farther from `point` than the closure tolerance does not count, because a stable cycle may surround it.
function _is_stable_equilibrium(sys::ContinuousODE, params, point, config)
    scale = _state_scale(_lift_section_state(sys.section, point, sys.dim))
    equilibrium = _nearby_equilibrium(sys, params, point, config.precision * scale)
    return !isnothing(equilibrium) && all(value -> real(value) < 0, eigvals(equilibrium.jacobian))
end

# The offset of `point` from an equilibrium within `tolerance` and the Jacobian there, or `nothing`.
function _nearby_equilibrium(sys::ContinuousODE, params, point, tolerance::Float64)
    state = _lift_section_state(sys.section, point, sys.dim)
    _is_driven(sys, params, state) && return nothing
    field(u) = _ode_rhs_vector(sys, u, params, 0.0)
    equilibrium = state
    for _ in 1:_MAX_REFINEMENT_STEPS
        jacobian = _fd_jacobian(field, equilibrium)
        all(isfinite, jacobian) || return nothing
        factors = lu(jacobian; check=false)
        issuccess(factors) || return nothing
        step = factors \ field(equilibrium)
        equilibrium = equilibrium .- step
        offset = state .- equilibrium
        norm(offset) <= tolerance || return nothing
        norm(step) <= 1e-3 * tolerance && return (; offset, jacobian)
    end
    return nothing
end

# Returns the result and whether it is final. A result that is not final calls for the second run.
function _assess_run(sys, params, run, config, reran::Bool; solver)
    result(period, status, multiplier) = OperatingPointResult(period, status, run.period,
        run.min_closure_error, multiplier, reran, collect(Float64, run.final_point))
    run.period == 0 && return result(0, run.status, NaN), true
    _is_stable_equilibrium(sys, params, collect(Float64, run.final_point), config) &&
        return result(0, :steady_state, NaN), true
    if config.confirmation === :stability
        orbit = _stable_orbit(sys, params, run, config; solver=solver)
        return result(orbit.period, orbit.status, orbit.multiplier), orbit.status !== :aperiodic_or_high_period
    end
    accepted = config.confirmation === :none || run.period <= config.rerun_above
    return result(run.period, :periodic, NaN), accepted
end

function _checked_start(sys, initial_point)
    start = isnothing(initial_point) ? _default_start(sys) : collect(Float64, initial_point)
    length(start) == sys.dim || throw(ArgumentError(
        "initial_point has $(length(start)) entries; $(sys.name) has $(sys.dim) states."))
    return start
end

_default_start(sys::ContinuousODE) = _resolve_initial_state(sys, nothing)
_default_start(sys::DiscreteMap) = throw(ArgumentError(
    "$(sys.name) is a map and has no default initial state; pass initial_point (initial_points in " *
    "component_monte_carlo)."))

"""
    classify_operating_point(sys, params, config=OperatingPointConfig(); initial_point=nothing,
                             solver=select_ode_solver("auto"), reltol=1e-8, abstol=1e-8)
        -> OperatingPointResult

Find the period of the orbit reached from `initial_point` and confirm that it is stable.

A chaotic orbit that passes close to an unstable periodic orbit can look periodic in a single closure
test. By default the exact periodic orbit is therefore computed and its multipliers must show that it is
stable. A longer second run is made only when they do not. See `confirmation` in
`OperatingPointConfig` for the alternatives.

`initial_point` can be left out for a `ContinuousODE`, which then starts from its default state. Equations that
leave their domain give the status `:integration_failed`.
"""
function classify_operating_point(sys::DynamicalSystem, params::AbstractVector,
                                  config::OperatingPointConfig=OperatingPointConfig();
                                  initial_point::Union{Nothing, AbstractVector}=nothing,
                                  solver=select_ode_solver("auto"),
                                  reltol::Float64=1e-8, abstol::Float64=1e-8)
    start = _checked_start(sys, initial_point)
    parameters = _resolve_params(sys, params)
    try
        _check_system_function(sys, parameters, start, config)
        first_run = _operating_point_run(sys, parameters, start, config, config.iterations;
            solver=solver, reltol=reltol, abstol=abstol)
        result, final = _assess_run(sys, parameters, first_run, config, false; solver=solver)
        final && return result

        iterations = config.rerun_iterations == 0 ? 2 * config.iterations : config.rerun_iterations
        second_run = _operating_point_run(sys, parameters, start, config, iterations;
            solver=solver, reltol=config.rerun_tolerance, abstol=config.rerun_tolerance)
        return first(_assess_run(sys, parameters, second_run, config, true; solver=solver))
    catch err
        err isa DomainError || rethrow()
        return OperatingPointResult(0, :integration_failed, 0, Inf, NaN, false, start)
    end
end
