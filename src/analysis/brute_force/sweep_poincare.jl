_check_kept_iterations(config::BruteForceConfig) =
    config.transient < config.iterations || throw(ArgumentError(
        "BruteForceConfig: `iterations` ($(config.iterations)) must be larger than " *
        "`transient` ($(config.transient)), because it includes the transient."))

"""
    brute_force_diagram(sys, config::BruteForceConfig; initial_point=nothing, kwargs...) -> BruteForceResult

Sweep one parameter and collect the orbit points after the transient: the iterates of a map, or the Poincaré
section crossings of a flow in the coordinates kept by the section.

Every parameter value starts from the same `initial_point`. For a map, iterates with a component of magnitude
`amplitude_cutoff` or more are left out. For a flow, fewer points are returned where the integration ended before
the requested number of crossings.
"""
function brute_force_diagram(sys::DiscreteMap, config::BruteForceConfig;
                             initial_point::Union{Nothing, AbstractVector}=nothing,
                             amplitude_cutoff::Float64=500.0)
    _check_kept_iterations(config)
    param_values = range(config.param_min, config.param_max, length=config.param_steps + 1)
    x0 = isnothing(initial_point) ? zeros(SVector{sys.dim, Float64}) : SVector{sys.dim}(initial_point)

    all_points = Vector{Vector{SVector{sys.dim, Float64}}}(undef, length(param_values))
    base_params = build_sweep_params(sys, config, config.param_min)

    Threads.@threads for i in eachindex(param_values)
        a = param_values[i]
        p = inject_param(base_params, config.param_index, a, config.linked_param_indices)
        point = x0
        local_points = SVector{sys.dim, Float64}[]

        for j in 1:config.iterations
            point = sys.f(point, p)
            if j > config.transient && all(abs.(point) .< amplitude_cutoff)
                push!(local_points, point)
            end
        end
        all_points[i] = local_points
    end

    n_total = sum(length(local_points) for local_points in all_points)
    flat_params = Vector{Float64}(undef, n_total)
    points_mat = Matrix{Float64}(undef, n_total, sys.dim)
    write_idx = 0
    @inbounds for i in eachindex(param_values)
        a = param_values[i]
        for pt in all_points[i]
            write_idx += 1
            flat_params[write_idx] = a
            for k in 1:sys.dim
                points_mat[write_idx, k] = pt[k]
            end
        end
    end

    BruteForceResult(flat_params, points_mat, sys.name,
                     sys.param_names[config.param_index], now())
end

function brute_force_diagram(sys::ContinuousODE, config::BruteForceConfig;
                             initial_point::Union{Nothing, AbstractVector}=nothing,
                             solver=Tsit5(),
                             reltol::Float64=1e-8,
                             abstol::Float64=1e-8)
    _check_kept_iterations(config)
    param_values = range(config.param_min, config.param_max, length=config.param_steps + 1)
    u0 = _resolve_initial_state(sys, initial_point)
    proj = sys.section.projection
    map_dim = length(proj)
    n_keep = config.iterations - config.transient

    all_points = Vector{Vector{Vector{Float64}}}(undef, length(param_values))
    base_params = build_sweep_params(sys, config, config.param_min)

    Threads.@threads for i in eachindex(param_values)
        a = param_values[i]
        p = inject_param(base_params, config.param_index, a, config.linked_param_indices)
        all_points[i] = _collect_poincare_points(
            sys,
            p;
            initial_point=u0,
            crossings=n_keep,
            transient=config.transient,
            solver=solver,
            reltol=reltol,
            abstol=abstol,
            projected=true,
            min_crossing_time=config.min_crossing_time
        )
    end

    n_total = sum(length(local_points) for local_points in all_points)
    flat_params = Vector{Float64}(undef, n_total)
    points_mat = Matrix{Float64}(undef, n_total, map_dim)
    write_idx = 0
    @inbounds for i in eachindex(param_values)
        a = param_values[i]
        for pt in all_points[i]
            write_idx += 1
            flat_params[write_idx] = a
            for k in 1:map_dim
                points_mat[write_idx, k] = pt[k]
            end
        end
    end

    BruteForceResult(flat_params, points_mat, sys.name,
                     sys.param_names[config.param_index], now())
end

function _resolve_initial_state(sys::ContinuousODE, initial_point::Union{Nothing, AbstractVector})
    if isnothing(initial_point)
        return isempty(sys.default_initial_state) ? zeros(Float64, sys.dim) : copy(sys.default_initial_state)
    end
    return collect(Float64, initial_point)
end

# Both are limited by `tspan_hint`, so that a circuit with fast returns loses no crossing at the start.
_start_times(sys::ContinuousODE, min_crossing_time::Float64) =
    (min_crossing_time=min(min_crossing_time, 1e-2 * sys.tspan_hint),
     initial_dt=min(max(min_crossing_time, 1e-6), 1e-5 * sys.tspan_hint))

# `NaN` if the condition cannot be evaluated without an integrator.
function _section_value(sys::ContinuousODE, u::AbstractVector)
    try
        return Float64(sys.section.condition(u, 0.0, nothing))
    catch
        return NaN
    end
end

const _WARMUP_SAMPLES_PER_STEP = 4

# Stops the trajectory when it reaches the opposite side of the section from the one it first moved to. This happens
# at the latest at its next return.
function _other_side_callback(sys::ContinuousODE, start_value)
    side = Ref(0.0)
    value_at(state) = _section_value(sys, @view(state[1:sys.dim]))
    function reached(state, t, integrator)
        for k in 1:_WARMUP_SAMPLES_PER_STEP
            value = value_at(k == _WARMUP_SAMPLES_PER_STEP ? state :
                integrator(integrator.tprev + (t - integrator.tprev) * k / _WARMUP_SAMPLES_PER_STEP))
            if side[] == 0
                abs(value) > abs(start_value) && (side[] = sign(value))
            elseif value * side[] < 0
                return true
            end
        end
        return false
    end
    return DiscreteCallback(reached, terminate!; save_positions=(false, false))
end

# If `start` lies on the section, moves it off the section. The first `sys.dim` entries of `start` are the state. The
# usual warm-up time is shortened when it would skip a return.
function _leave_section(sys::ContinuousODE, rhs!, start::Vector{Float64}, params::AbstractVector;
                        solver=Tsit5(), reltol::Float64=1e-8, abstol::Float64=1e-8, maxiters::Int=10_000_000,
                        min_crossing_time::Float64=1e-6)
    times = _start_times(sys, min_crossing_time)
    unchanged = (; state=start, times...)
    section_value = _section_value(sys, @view(start[1:sys.dim]))
    isfinite(section_value) && abs(section_value) <= 100sqrt(eps(Float64)) || return unchanged

    integrate(time, dt; kwargs...) = solve(ODEProblem(rhs!, start, (0.0, time), collect(Float64, params)), solver;
        reltol, abstol, maxiters, dt, save_everystep=false, save_start=false, save_end=true, kwargs...)
    duration = max(1e-5, 10min_crossing_time, min(0.05, sys.tspan_hint * 1e-3))
    initial_dt = min(times.initial_dt, 1e-3 * duration)
    try
        solution = integrate(duration, initial_dt; callback=_other_side_callback(sys, section_value))
        if solution.retcode == SciMLBase.ReturnCode.Terminated
            duration = 0.1 * last(solution.t)
            initial_dt = min(initial_dt, 0.1 * duration)
            solution = integrate(duration, initial_dt)
        end
        return (state=collect(Float64, last(solution.u)), min_crossing_time=0.0, initial_dt=initial_dt)
    catch err
        err isa InterruptException && rethrow()
        return unchanged
    end
end

# `min_crossing_time` is zero after a start on the section, because every later crossing is then a return.
_warmup_from_section(sys::ContinuousODE, u0::AbstractVector, params::AbstractVector; kwargs...) =
    _leave_section(sys, sys.f, _plain_float_vector(u0), params; kwargs...)

function _make_poincare_callback(section::PoincareSection, on_crossing!::Function;
                                 min_crossing_time::Float64=1e-6)
    wrapped! = function(integrator)
        integrator.t <= min_crossing_time && return
        on_crossing!(integrator)
    end

    positive_affect! = section.direction == -1 ? (integrator -> nothing) : wrapped!
    negative_affect! = section.direction == 1 ? nothing : wrapped!

    ContinuousCallback(
        section.condition,
        positive_affect!;
        rootfind=SciMLBase.RightRootFind,
        affect_neg! = negative_affect!,
        save_positions=(false, false)
    )
end

function _poincare_crossing_diagnostics(; crossings_requested::Int,
                                        transient_crossings::Int,
                                        total_crossings_requested::Int,
                                        crossings_found::Int,
                                        total_crossings_found::Int,
                                        final_time::Float64,
                                        termination_reason::Symbol,
                                        final_status::Symbol,
                                        divergence_callback_activated::Bool,
                                        state_callback_activated::Bool,
                                        solver_retcode::AbstractString,
                                        error_message::Union{Nothing, AbstractString}=nothing)
    diagnostics = Dict{String, Any}(
        "crossingsRequested" => crossings_requested,
        "transientCrossings" => transient_crossings,
        "totalCrossingsRequested" => total_crossings_requested,
        "crossingsFound" => crossings_found,
        "totalCrossingsFound" => total_crossings_found,
        "finalTime" => final_time,
        "terminationReason" => String(termination_reason),
        "finalStatus" => String(final_status),
        "divergenceCallbackActivated" => divergence_callback_activated,
        "stateCallbackActivated" => state_callback_activated,
        "solverRetcode" => solver_retcode
    )
    isnothing(error_message) || (diagnostics["error"] = String(error_message))
    return diagnostics
end

_plain_float_vector(values) = Float64[Float64(values[i]) for i in 1:length(values)]

function _collect_poincare_points(sys::ContinuousODE, params::AbstractVector;
                                  initial_point::Union{Nothing, AbstractVector}=nothing,
                                  crossings::Int,
                                  transient::Int=0,
                                  solver=Tsit5(),
                                  reltol::Float64=1e-8,
                                  abstol::Float64=1e-8,
                                  projected::Bool=true,
                                  tmax::Union{Nothing, Float64}=nothing,
                                  maxiters::Int=10_000_000,
                                  min_crossing_time::Float64=1e-6,
                                  divergence_cutoff::Float64=Inf,
                                  return_diagnostics::Bool=false)
    if crossings <= 0
        points = Vector{Vector{Float64}}()
        diagnostics = _poincare_crossing_diagnostics(
            crossings_requested=max(crossings, 0),
            transient_crossings=max(transient, 0),
            total_crossings_requested=max(transient, 0) + max(crossings, 0),
            crossings_found=0,
            total_crossings_found=0,
            final_time=0.0,
            termination_reason=:no_crossings_requested,
            final_status=:ok,
            divergence_callback_activated=false,
            state_callback_activated=false,
            solver_retcode="not_run"
        )
        return return_diagnostics ? (points=points, diagnostics=diagnostics) : points
    end

    u0, min_crossing_time, initial_dt = _warmup_from_section(
        sys,
        _resolve_initial_state(sys, initial_point),
        params;
        solver=solver,
        reltol=reltol,
        abstol=abstol,
        maxiters=maxiters,
        min_crossing_time=min_crossing_time
    )
    total_crossings = transient + crossings
    local_tmax = isnothing(tmax) ? sys.tspan_hint * max(total_crossings, 1) * 2 : tmax

    found_points = Vector{Vector{Float64}}()
    crossing_count = Ref(0)
    completed = Ref(false)
    terminal_status = Ref(:running)
    final_point = Ref(copy(u0))

    function on_crossing!(integrator)
        crossing_count[] += 1
        final_point[] = collect(Float64, integrator.u)
        if crossing_count[] > transient
            point = projected ? _project_section_state(sys.section, integrator.u) : collect(Float64, integrator.u)
            push!(found_points, point)
        end
        if crossing_count[] >= total_crossings
            completed[] = true
            terminate!(integrator)
        end
    end

    cb = _make_poincare_callback(sys.section, on_crossing!; min_crossing_time=min_crossing_time)
    final_time = Ref(NaN)
    state_cb = _map_state_termination_callback(divergence_cutoff, terminal_status, final_point, final_time)
    callbacks = CallbackSet(cb, state_cb)
    prob = ODEProblem(sys.f, u0, (0.0, local_tmax), _resolve_params(sys, params))

    sol = try
        solve(
            prob,
            solver;
            callback=callbacks,
            reltol=reltol,
            abstol=abstol,
            dt=initial_dt,
            save_everystep=false,
            save_start=false,
            save_end=true,
            maxiters=maxiters
        )
    catch err
        err isa InterruptException && rethrow()
        points = Vector{Vector{Float64}}()
        diagnostics = _poincare_crossing_diagnostics(
            crossings_requested=crossings,
            transient_crossings=transient,
            total_crossings_requested=total_crossings,
            crossings_found=0,
            total_crossings_found=crossing_count[],
            final_time=NaN,
            termination_reason=:integration_failed,
            final_status=:integration_failed,
            divergence_callback_activated=false,
            state_callback_activated=false,
            solver_retcode="exception",
            error_message=_continuation_error_message(err)
        )
        return return_diagnostics ? (points=points, diagnostics=diagnostics) : points
    end

    final_time = isempty(sol.t) ? local_tmax : Float64(sol.t[end])
    final_status = terminal_status[] != :running ? terminal_status[] :
                   completed[] || SciMLBase.successful_retcode(sol.retcode) ? :ok : :integration_failed
    termination_reason = if final_status != :ok
        final_status
    elseif completed[]
        :requested_crossings_found
    else
        :insufficient_crossings
    end
    diagnostics = _poincare_crossing_diagnostics(
        crossings_requested=crossings,
        transient_crossings=transient,
        total_crossings_requested=total_crossings,
        crossings_found=length(found_points),
        total_crossings_found=crossing_count[],
        final_time=final_time,
        termination_reason=termination_reason,
        final_status=final_status,
        divergence_callback_activated=terminal_status[] == :diverged,
        state_callback_activated=terminal_status[] == :diverged || terminal_status[] == :invalid_state,
        solver_retcode=string(sol.retcode)
    )

    return return_diagnostics ? (points=found_points, diagnostics=diagnostics) : found_points
end

function _sample_discrete_orbit(sys::DiscreteMap, params::AbstractVector;
                                initial_point::Union{Nothing, AbstractVector}=nothing,
                                iterations::Int,
                                transient::Int=0,
                                amplitude_cutoff::Float64=500.0)
    total_iterations = max(iterations, 0)
    point = isnothing(initial_point) ? zeros(SVector{sys.dim, Float64}) : SVector{sys.dim}(initial_point)
    sampled_points = Vector{Vector{Float64}}()
    valid = true

    for step in 1:total_iterations
        point = sys.f(point, params)
        if !all(isfinite, point) || !all(abs.(point) .< amplitude_cutoff)
            valid = false
            break
        end
        step > transient && push!(sampled_points, collect(Float64, point))
    end

    return (
        points=sampled_points,
        valid=valid,
        diverged=!valid,
        final_point=collect(Float64, point)
    )
end

function _sample_continuous_poincare_orbit(sys::ContinuousODE, params::AbstractVector;
                                           initial_point::Union{Nothing, AbstractVector}=nothing,
                                           crossings::Int,
                                           transient::Int=0,
                                           solver=Tsit5(),
                                           reltol::Float64=1e-8,
                                           abstol::Float64=1e-8,
                                           projected::Bool=true,
                                           tmax::Union{Nothing, Float64}=nothing,
                                           maxiters::Int=10_000_000,
                                           min_crossing_time::Float64=1e-6)
    sample = _collect_poincare_points(
        sys,
        params;
        initial_point=initial_point,
        crossings=crossings,
        transient=transient,
        solver=solver,
        reltol=reltol,
        abstol=abstol,
        projected=projected,
        tmax=tmax,
        maxiters=maxiters,
        min_crossing_time=min_crossing_time,
        return_diagnostics=true
    )
    sampled_points = sample.points
    diagnostics = sample.diagnostics

    return (
        points=sampled_points,
        valid=length(sampled_points) == max(crossings, 0),
        diverged=get(diagnostics, "finalStatus", "") == "diverged",
        final_point=isempty(sampled_points) ? Float64[] : copy(last(sampled_points)),
        crossing_diagnostics=diagnostics
    )
end

function _orbit_closure_errors(points::AbstractVector, max_period::Int)
    errors = fill(Inf, max(max_period, 0))
    isempty(points) && return errors

    normalized_points = [collect(Float64, point) for point in points]
    for period in 1:length(errors)
        length(normalized_points) > period || continue
        total = 0.0
        count = 0
        for idx in 1:(length(normalized_points) - period)
            total += norm(normalized_points[idx] .- normalized_points[idx + period])
            count += 1
        end
        count > 0 && (errors[period] = total / count)
    end

    return errors
end

function _orbit_geometry_summary(points::AbstractVector)
    isempty(points) && return (center=Float64[], span=Float64[], minima=Float64[], maxima=Float64[])

    matrix = reduce(hcat, [collect(Float64, point) for point in points])'
    minima = vec(minimum(matrix; dims=1))
    maxima = vec(maximum(matrix; dims=1))
    center = vec(sum(matrix; dims=1)) ./ size(matrix, 1)
    return (center=center, span=maxima .- minima, minima=minima, maxima=maxima)
end
