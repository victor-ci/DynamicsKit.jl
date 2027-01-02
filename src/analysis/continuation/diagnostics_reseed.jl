"""
    continuation_branch_diagnostics(sys, branch::BranchResult, base_params; kwargs...) -> Dict{String, Any}

Residuals `norm(f^period(x) - x)` and multipliers at the recorded points of a branch, with summary values.

`"status"` is `"ok"`, `"warning"` if the largest residual exceeds `residual_warning_threshold` or an evaluation
failed, or `"unavailable"` if the system has no parameter of the name stored in the branch. Failed evaluations
are `NaN`, are left out of maxima and medians, and count as unstable. A point is stable if all moduli are at most
`1 + stability_tol`.

`max_points` limits the evaluation to points spread evenly along the branch; `0` evaluates all. For a flow the
solver keywords and `ode_jacobian_method` (`:finite_difference` or `:variational`) are accepted.
"""
function continuation_branch_diagnostics(sys::DynamicalSystem,
                                         branch::BranchResult,
                                         base_params::AbstractVector;
                                         linked_param_indices::AbstractVector{<:Integer}=Int[],
                                          max_points::Int=0,
                                          include_residuals::Bool=true,
                                          include_multipliers::Bool=true,
                                          include_spectra::Bool=true,
                                          include_switching_events::Bool=true,
                                          residual_warning_threshold::Float64=1e-6,
                                          stability_tol::Float64=_MAP_STABILITY_UNIT_CIRCLE_TOL,
                                          kwargs...)
    points = _branch_points(branch)
    point_count = length(points)
    param_index = findfirst(==(branch.param_name), sys.param_names)
    warnings = String[]
    ode_method = sys isa ContinuousODE ? get(kwargs, :ode_jacobian_method, :finite_difference) : :not_applicable
    if isnothing(param_index)
        push!(warnings, "branch parameter $(branch.param_name) is not defined by system $(sys.name)")
        return Dict{String, Any}(
            "version" => 1,
            "status" => "unavailable",
            "warnings" => warnings,
            "pointCount" => point_count,
            "evaluatedPointCount" => 0,
            "sampled" => false,
            "evaluatedIndices" => Int[],
            "paramValues" => Float64[],
            "residualNorms" => Float64[],
            "maxResidualNorm" => NaN,
            "medianResidualNorm" => NaN,
            "maxMultiplierModuli" => Float64[],
            "maxMultiplierModulus" => NaN,
            "stabilityFlags" => Bool[],
            "stableCount" => 0,
            "unstableCount" => 0,
            "multiplierSpectra" => Any[],
            "residualFailureCount" => 0,
            "multiplierFailureCount" => 0,
            "odeJacobianMethod" => string(ode_method),
            "switchingEvents" => switching_event_diagnostics(sys, Vector{Vector{Float64}}(), base_params)
        )
    end

    indices = _diagnostic_sample_indices(point_count, max_points)
    residual_norms = Float64[]
    max_multiplier_moduli = Float64[]
    stability_flags = Bool[]
    spectra = Any[]
    param_values = Float64[]
    residual_failures = 0
    multiplier_failures = 0
    period = max(branch.period, 1)
    base = _resolve_params(sys, base_params, [param_index; linked_param_indices])
    linked = collect(Int, linked_param_indices)
    switching_states = Vector{Vector{Float64}}()
    switching_params = Vector{Vector{Float64}}()

    for idx in indices
        pt = points[idx]
        p_value = Float64(pt.param)
        push!(param_values, p_value)
        local_params = inject_param(base, param_index, p_value, linked)
        state = _branch_point_state(pt)
        if include_switching_events
            push!(switching_states, collect(Float64, state))
            push!(switching_params, collect(Float64, local_params))
        end

        if include_residuals
            residual_norm = try
                residual = _map_residual(sys, state, local_params, period; kwargs...)
                norm(residual)
            catch err
                err isa InterruptException && rethrow()
                residual_failures += 1
                push!(warnings, "residual evaluation failed at point $idx: $(_continuation_error_message(err))")
                NaN
            end
            push!(residual_norms, residual_norm)
        end

        if include_multipliers
            point_multipliers = try
                _map_multipliers(sys, state, local_params, period; kwargs...)
            catch err
                err isa InterruptException && rethrow()
                multiplier_failures += 1
                push!(warnings, "multiplier evaluation failed at point $idx: $(_continuation_error_message(err))")
                nothing
            end

            if isnothing(point_multipliers)
                push!(max_multiplier_moduli, NaN)
                push!(stability_flags, false)
                include_spectra && push!(spectra, Any[])
            else
                max_modulus = maximum(abs.(point_multipliers))
                push!(max_multiplier_moduli, Float64(max_modulus))
                push!(stability_flags, _multipliers_are_stable(point_multipliers; tol=stability_tol))
                include_spectra && push!(spectra, _multiplier_spectrum_payload(point_multipliers))
            end
        end
    end

    max_residual = include_residuals ? _diagnostic_max(residual_norms) : NaN
    if include_residuals && isfinite(max_residual) && max_residual > residual_warning_threshold
        push!(warnings, "large residual norm")
    end
    unique!(warnings)

    stable_count = count(identity, stability_flags)
    switching_diag = include_switching_events ?
        switching_event_diagnostics(sys, switching_states, switching_params) :
        Dict{String, Any}("status" => "disabled", "eventCount" => length(switching_events(sys)))
    return Dict{String, Any}(
        "version" => 1,
        "status" => isempty(warnings) ? "ok" : "warning",
        "warnings" => warnings,
        "pointCount" => point_count,
        "evaluatedPointCount" => length(indices),
        "sampled" => length(indices) < point_count,
        "evaluatedIndices" => indices,
        "paramValues" => param_values,
        "residualNorms" => residual_norms,
        "maxResidualNorm" => max_residual,
        "medianResidualNorm" => include_residuals ? _diagnostic_median(residual_norms) : NaN,
        "residualWarningThreshold" => residual_warning_threshold,
        "maxMultiplierModuli" => max_multiplier_moduli,
        "maxMultiplierModulus" => include_multipliers ? _diagnostic_max(max_multiplier_moduli) : NaN,
        "stabilityFlags" => stability_flags,
        "stableCount" => stable_count,
        "unstableCount" => length(stability_flags) - stable_count,
        "multiplierSpectra" => spectra,
        "residualFailureCount" => residual_failures,
        "multiplierFailureCount" => multiplier_failures,
        "odeJacobianMethod" => string(ode_method),
        "switchingEvents" => switching_diag
    )
end

# Three samples along the branch, because different branches can cross at the midpoint.
function _branch_signature(branch::BranchResult)
    points = _branch_points(branch)
    isempty(points) && return (period=branch.period, param_min=NaN, param_max=NaN, sample_states=Float64[])
    pars = Float64[pt.param for pt in points]
    n = length(points)
    sample_indices = if n >= 3
        [clamp(round(Int, q * n + 0.5), 1, n) for q in (0.25, 0.5, 0.75)]
    else
        collect(1:n)
    end
    sample_states = [Float64(getproperty(points[i], :x1)) for i in sample_indices]
    return (
        period=branch.period,
        param_min=minimum(pars),
        param_max=maximum(pars),
        sample_states=sample_states
    )
end

function _is_duplicate_signature(candidate_signature,
                                 existing_signatures,
                                 param_tol::Float64,
                                 state_tol::Float64)
    for signature in existing_signatures
        signature.period == candidate_signature.period || continue
        abs(signature.param_min - candidate_signature.param_min) <= param_tol || continue
        abs(signature.param_max - candidate_signature.param_max) <= param_tol || continue
        length(signature.sample_states) == length(candidate_signature.sample_states) || continue
        if all(abs(a - b) <= state_tol for (a, b) in zip(signature.sample_states, candidate_signature.sample_states))
            return true
        end
    end

    return false
end

function _is_duplicate_branch(candidate::BranchResult, existing::Vector{BranchResult},
                              param_tol::Float64, state_tol::Float64)
    candidate_signature = _branch_signature(candidate)
    existing_signatures = _branch_signature.(existing)
    return _is_duplicate_signature(candidate_signature, existing_signatures, param_tol, state_tol)
end

function _run_continuation_direction(prob, config::ContinuationConfig;
                                     p_min::Float64,
                                     p_max::Float64,
                                     ds::Float64,
                                     shortest_rejected::Float64=_SHORTEST_REJECTED_AT_CORNERS)
    newton_opts = NewtonPar(
        tol = config.newton_tol,
        max_iterations = config.newton_max_iter
    )

    cont_opts = ContinuationPar(
        p_min = p_min,
        p_max = p_max,
        ds = ds,
        dsmax = config.dsmax,
        dsmin = config.dsmin,
        max_steps = config.max_steps,
        newton_options = newton_opts,
        detect_bifurcation = config.detect_bifurcation,
        n_inversion = 6,
        a = config.a,
        η = _first_step_divisor(ds, config.p_min, config.p_max, p_max - p_min; config.newton_tol),
        detect_fold = config.detect_fold,
        save_sol_every_step = config.save_sol_every_step
    )

    # Very short steps are always accepted. A rejection at `dsmin` ends the run, and the error of Newton's method can
    # look like a bend.
    shortest = max(shortest_rejected * config.dsmax, 1.01 * config.dsmin, 100 * config.newton_tol)
    continuation(prob, PALC(bls=_SingularSafeBorderedSolver()), cont_opts; normC=norminf, verbosity=0,
                 callback_newton=_RejectBentSteps(shortest))
end

# A step that ends much farther away than predicted has passed a bend or reached another part of the curve. It is
# repeated with half the length, down to the length `shortest`. The values were found by trial.
const _LONGEST_REGULAR_STEP = 1.2
# In multiples of `dsmax`. A tight bend needs short steps, but at a corner Newton's method can fail with them.
const _SHORTEST_REJECTED_AT_BENDS = 0.01
const _SHORTEST_REJECTED_AT_CORNERS = 0.2

mutable struct _RejectBentSteps
    shortest::Float64
    start::Vector{Float64}
    predicted::Float64
end
_RejectBentSteps(shortest) = _RejectBentSteps(shortest, Float64[], 0.0)

function (check::_RejectBentSteps)(state; fromNewton, kwargs...)
    fromNewton && return true
    point = [state.x; state.p]
    if state.step == 0 && hasproperty(state, :z0)
        check.start = [state.z0.u; state.z0.p]
        check.predicted = _arclength(point .- check.start)
    end
    state.residual < state.contparams.newton_options.tol || return true
    return check.predicted <= check.shortest ||
           _arclength(point .- check.start) <= _LONGEST_REGULAR_STEP * check.predicted
end

# Takes a least-squares step if the matrix is singular. The exception would end the run and lose all its points.
Base.@kwdef struct _SingularSafeBorderedSolver{S} <: BifurcationKit.AbstractBorderedLinearSolver
    solver::S = MatrixBLS()
end

function (bls::_SingularSafeBorderedSolver)(J, dR, dzu, dzp, R, n, ξu, ξp;
                                            shift=nothing, dotp=nothing, applyξu! =nothing)
    try
        return bls.solver(J, dR, dzu, dzp, R, n, ξu, ξp; shift, dotp, applyξu!)
    catch err
        err isa SingularException || rethrow()
    end
    A = isnothing(shift) ? J : J + shift * I
    M = vcat(hcat(A, dR), hcat(adjoint(dzu .* ξu), dzp * ξp))
    isnothing(applyξu!) || applyξu!(@view(M[end, begin:(end - 1)]))
    step = qr(M, ColumnNorm()) \ vcat(R, n)
    return step[begin:(end - 1)], step[end], true, 1
end

_continuation_error_message(err) = err isa AbstractString ? String(err) : sprint(showerror, err)

function _report_continuation_error(on_error::Union{Nothing, Function}, context::AbstractString, err)
    isnothing(on_error) && return nothing
    on_error("$context: $(_continuation_error_message(err))")
    return nothing
end

function _report_early_end(on_error, context::AbstractString, result)
    last_param = round(last(result.branch).param; sigdigits=6)
    _report_continuation_error(
        on_error, context,
        "The branch ends at parameter $last_param, inside the interval. If it should continue, try a smaller dsmax.")
end

_warn_lost_direction(messages) =
    @warn "The branch has no points on one side of its start. " * join(messages, "; ")

# The norm of BifurcationKit, in which a regular step is about as long as its `ds`. The parameter is the last entry.
_arclength(change) = sqrt((sum(abs2, change[1:(end - 1)]) / max(1, length(change) - 1) + change[end]^2) / 2)

_step_length(a, b) = _arclength([_branch_point_state(b) .- _branch_point_state(a); b.param - a.param])

# A much longer step has either passed a sharp bend or reached another orbit. Smaller steps lead to the same point only
# at a bend.
function _without_jumps(result, prob_from_seed::Function, config::ContinuationConfig)
    points = _segment_points(result)
    for i in 2:length(points)
        a, b = points[i - 1], points[i]
        ds = max(abs(a.ds), abs(b.ds))
        _step_length(a, b) > 2.5 * ds || continue
        towards = i > 2 ? a.param - points[i - 2].param : b.param - a.param
        _small_steps_connect(prob_from_seed, config, a, b, copysign(ds / 10, towards)) && continue
        return CombinedBranchResult(points[1:(i - 1)], filter(special -> special.idx < i, _segment_specials(result)))
    end
    return result
end

function _small_steps_connect(prob_from_seed::Function, config::ContinuationConfig, a, b, ds::Float64)
    step, h = _step_length(a, b), abs(ds)
    small = ContinuationConfig(config; ds=h, dsmax=h, dsmin=h / 10, max_steps=ceil(Int, 3step / h),
                               detect_bifurcation=0)
    points = try
        _segment_points(_run_continuation_direction(prob_from_seed(_branch_point_state(a), a.param), small;
                                                    p_min=config.p_min, p_max=config.p_max, ds))
    catch err
        err isa InterruptException && rethrow()
        return false
    end
    nearest = argmin(_step_length(pt, b) for pt in points)
    return _step_length(points[nearest], b) < 0.1 * step &&
           all(_step_length(points[k], points[k + 1]) < 0.5 * step for k in 1:(nearest - 1))
end

function _run_continuation_direction_safe(prob_builder::Function, config::ContinuationConfig;
                                          p_min::Float64,
                                          p_max::Float64,
                                          ds::Float64,
                                          check::Function=identity,
                                          on_error::Union{Nothing, Function}=nothing,
                                          context::AbstractString="Continuation direction failed",
                                          options...)
    try
        return check(_run_continuation_direction(prob_builder(), config; p_min, p_max, ds, options...))
    catch err
        err isa InterruptException && rethrow()
        _report_continuation_error(on_error, context, err)
        return nothing
    end
end

function _merge_continuation_branches(backward, forward)
    points = Any[]
    specials = Any[]

    if !isnothing(backward)
        append!(points, reverse(backward.branch))
        append!(specials, backward.specialpoint)
    end

    if !isnothing(forward)
        forward_points = collect(forward.branch)
        if !isempty(points) && !isempty(forward_points)
            # The first states can differ slightly if one direction was repeated with higher accuracy.
            same_start = points[end].param == forward_points[1].param
            forward_points = same_start ? forward_points[2:end] : forward_points
        end
        append!(points, forward_points)
        append!(specials, forward.specialpoint)
    end

    CombinedBranchResult(points, specials)
end

struct ReseedDiagnostics
    attempt_count::Int
    reseed_params::Vector{Float64}
    termination_reason::Symbol
end

_segment_points(result) = collect(result.branch)

function _segment_specials(result)
    try
        return collect(result.specialpoint)
    catch
        return Any[]
    end
end

function _append_segment!(points::Vector{Any}, specials::Vector{Any}, result;
                          state_tol::Float64=1e-8)
    seg_points = _segment_points(result)
    if !isempty(points) && !isempty(seg_points)
        last_pt = points[end]
        first_pt = seg_points[1]
        if isapprox(last_pt.param, first_pt.param; rtol=1e-9) &&
           abs(getproperty(last_pt, :x1) - getproperty(first_pt, :x1)) <= state_tol
            seg_points = seg_points[2:end]
        end
    end
    append!(points, seg_points)
    append!(specials, _segment_specials(result))
    return points
end

function _extrapolate_state(tail_params::Vector{Float64}, tail_states::Vector{Vector{Float64}},
                            p_query::Float64)
    n = length(tail_params)
    n < 2 && return copy(tail_states[end])
    dim = length(tail_states[end])
    p̄ = sum(tail_params) / n
    denom = sum((p - p̄)^2 for p in tail_params)
    x_query = Vector{Float64}(undef, dim)
    for d in 1:dim
        x̄ = sum(s[d] for s in tail_states) / n
        slope = denom > 0 ?
            sum((tail_params[i] - p̄) * (tail_states[i][d] - x̄) for i in 1:n) / denom : 0.0
        x_query[d] = x̄ + slope * (p_query - p̄)
    end
    return x_query
end

function _coord_spread(tail_states::Vector{Vector{Float64}})
    n = length(tail_states)
    dim = length(tail_states[end])
    spread = zeros(dim)
    n < 2 && return spread
    for d in 1:dim
        m = sum(s[d] for s in tail_states) / n
        spread[d] = sqrt(sum((s[d] - m)^2 for s in tail_states) / (n - 1))
    end
    return spread
end

# `prob_from_seed(x, p)` builds a new problem. `reseed_skeleton(p, x, lo, hi)` returns states of orbits with the
# right period inside the box.
function _run_continuation_direction_with_reseed(prob_from_seed::Function,
                                                 reseed_skeleton::Function,
                                                 config::ContinuationConfig,
                                                 reseed_cfg::ReseedConfig,
                                                 x0::AbstractVector,
                                                 p0::Float64;
                                                 p_min::Float64,
                                                 p_max::Float64,
                                                 ds::Float64,
                                                 check::Function=identity,
                                                 on_error::Union{Nothing, Function}=nothing,
                                                 context::AbstractString="Continuation direction failed",
                                                 options...)
    direction = ds >= 0 ? 1.0 : -1.0
    prange = p_max - p_min
    step = direction * min(abs(ds), 0.1 * prange)
    min_progress = something(reseed_cfg.min_progress_dp, min(1e-4, 1e-3 * prange))

    result = _run_continuation_direction_safe(
        () -> prob_from_seed(collect(Float64, x0), p0), config;
        p_min=p_min, p_max=p_max, ds=ds, check=check, on_error=on_error, context=context, options...)

    isnothing(result) && return nothing, ReseedDiagnostics(0, Float64[], :initial_failure)

    points = Any[]
    specials = Any[]
    _append_segment!(points, specials, result)

    reseed_params = Float64[]
    reason = :completed
    last_result = result

    while length(reseed_params) < reseed_cfg.max_attempts
        info = diagnose_continuation_termination(last_result, config)

        if info.reason == REACHED_BOUNDARY
            reason = :boundary; break
        elseif info.reason == UNKNOWN
            reason = :unknown; break
        elseif !isnothing(info.last_fold_param)
            reason = :fold; break
        end

        states, params = _termination_trajectory(last_result)
        K = min(reseed_cfg.trailing_k, length(states))
        tail_states = states[end - K + 1:end]
        tail_params = params[end - K + 1:end]
        p_dead = params[end]

        p_query = p_dead + step
        if p_query <= p_min || p_query >= p_max
            reason = :boundary; break
        end
        if !isempty(reseed_params) && abs(p_query - p0) <= reseed_cfg.circulus_vitiosus_frac * prange
            reason = :circulus_vitiosus; break
        end

        x_query = _extrapolate_state(tail_params, tail_states, p_query)
        spread = _coord_spread(tail_states)
        half = [max(reseed_cfg.box_half_width_min, reseed_cfg.box_half_width_scale * spread[d])
                for d in eachindex(x_query)]
        lo = x_query .- half
        hi = x_query .+ half

        candidates = try
            reseed_skeleton(p_query, x_query, lo, hi)
        catch err
            err isa InterruptException && rethrow()
            _report_continuation_error(
                on_error, "Search for a new start failed near parameter $(round(p_query, sigdigits=6))", err)
            Vector{Float64}[]
        end
        viable = [c for c in candidates if norm(c .- states[end]) > 1e-6]
        if isempty(viable)
            reason = :no_candidate; break
        end
        new_seed = viable[argmin([norm(c .- x_query) for c in viable])]

        seg = _run_continuation_direction_safe(
            () -> prob_from_seed(new_seed, p_query), config;
            p_min=p_min, p_max=p_max, ds=ds, check=check, on_error=on_error,
            context="Re-seeded continuation failed near parameter $(round(p_query, sigdigits=6))", options...)

        if isnothing(seg)
            reason = :resume_failed; break
        end

        _, seg_params = _termination_trajectory(seg)
        advanced = direction > 0 ? (maximum(seg_params) - p_dead) : (p_dead - minimum(seg_params))
        if length(seg_params) < reseed_cfg.min_progress_points || advanced < min_progress
            reason = :no_progress; break
        end

        push!(reseed_params, p_query)
        _append_segment!(points, specials, seg)
        last_result = seg
    end

    if reason == :completed && length(reseed_params) >= reseed_cfg.max_attempts
        reason = :max_attempts
    end

    return CombinedBranchResult(points, specials), ReseedDiagnostics(length(reseed_params), reseed_params, reason)
end

function _finishes_direction(result, config::ContinuationConfig, p_min::Float64, p_max::Float64)
    isnothing(result) && return false
    info = diagnose_continuation_termination(result, ContinuationConfig(config; p_min, p_max))
    return info.reason in (REACHED_BOUNDARY, HIT_MAX_STEPS)
end

function _recorded_length(result)
    isnothing(result) && return -1.0
    points = [[Float64(pt.param); _branch_point_state(pt)] for pt in result.branch]
    return sum(norm(points[i + 1] - points[i]) for i in 1:(length(points) - 1); init=0.0)
end

# `passes` lists settings and problems from coarse to accurate. A direction that stops early in one is repeated with
# the next, and the longest result is kept. Only the first pass shortens the
# steps enough for tight bends, so a single entry is used twice.
function _complete_continuous_branch(passes::Vector, p0::Float64, x0::AbstractVector;
                                     on_error::Union{Nothing, Function}=nothing,
                                     reseed_cfg::ReseedConfig=ReseedConfig(),
                                     reseed_skeleton::Union{Nothing, Function}=nothing,
                                     on_reseed::Union{Nothing, Function}=nothing)
    config = first(last(passes))
    length(passes) == 1 && (passes = repeat(passes, 2))
    messages = String[]
    messages_lock = ReentrantLock()
    use_reseed = reseed_cfg.enabled && !isnothing(reseed_skeleton)

    margin = 10eps(_param_scale(config.p_min, config.p_max))
    run_backward = p0 > config.p_min + margin
    run_forward = p0 < config.p_max - margin

    run_pass = function (pass_config, prob_from_seed, shortest_rejected, p_lo, p_hi, dsdir, ctx, report)
        check = result -> _without_jumps(result, prob_from_seed, pass_config)
        if use_reseed
            return _run_continuation_direction_with_reseed(
                prob_from_seed, reseed_skeleton, pass_config, reseed_cfg, x0, p0;
                p_min=p_lo, p_max=p_hi, ds=dsdir, check=check, on_error=report, context=ctx, shortest_rejected)
        end
        res = _run_continuation_direction_safe(
            () -> prob_from_seed(x0, p0), pass_config; p_min=p_lo, p_max=p_hi, ds=dsdir,
            check=check, on_error=report, context=ctx, shortest_rejected)
        return res, nothing
    end

    run_dir = function (p_lo, p_hi, dsdir, ctx)
        kept, kept_diag = nothing, nothing
        for (i, (pass_config, prob_from_seed)) in enumerate(passes)
            report = i < length(passes) ? nothing : message -> begin
                lock(() -> push!(messages, message), messages_lock)
                isnothing(on_error) || on_error(message)
            end
            shortest_rejected = i == 1 ? _SHORTEST_REJECTED_AT_BENDS : _SHORTEST_REJECTED_AT_CORNERS
            res, diag = run_pass(pass_config, prob_from_seed, shortest_rejected, p_lo, p_hi, dsdir, ctx, report)
            if _recorded_length(res) >= _recorded_length(kept)
                kept, kept_diag = res, diag
            end
            _finishes_direction(res, pass_config, p_lo, p_hi) &&
                any(pt -> abs(pt.param - p0) > 1e-4 * (p_hi - p_lo), res.branch) && break
        end
        isnothing(kept) || _finishes_direction(kept, config, p_lo, p_hi) || _report_early_end(on_error, ctx, kept)
        return kept, kept_diag
    end

    backward = nothing
    forward = nothing
    backward_diag = nothing
    forward_diag = nothing
    back_ctx = "Backward continuation failed near parameter $(round(p0, sigdigits=6))"
    fwd_ctx = "Forward continuation failed near parameter $(round(p0, sigdigits=6))"

    if run_backward && run_forward && Threads.nthreads() > 1
        backward_task = Threads.@spawn run_dir(config.p_min, p0, -abs(config.ds), back_ctx)
        forward_task = Threads.@spawn run_dir(p0, config.p_max, abs(config.ds), fwd_ctx)
        backward, backward_diag = fetch(backward_task)
        forward, forward_diag = fetch(forward_task)
    else
        if run_backward
            backward, backward_diag = run_dir(config.p_min, p0, -abs(config.ds), back_ctx)
        end
        if run_forward
            forward, forward_diag = run_dir(p0, config.p_max, abs(config.ds), fwd_ctx)
        end
    end

    if use_reseed && !isnothing(on_reseed)
        on_reseed(backward_diag, forward_diag)
    end

    lost = (run_backward && isnothing(backward)) || (run_forward && isnothing(forward))
    found = !(isnothing(backward) && isnothing(forward))
    lost && found && isnothing(on_error) && _warn_lost_direction(messages)

    if isnothing(backward)
        return forward
    elseif isnothing(forward)
        return backward
    end

    return _merge_continuation_branches(backward, forward)
end

_branch_points(result::BranchResult) = collect(result.branch.branch)
