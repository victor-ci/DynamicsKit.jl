# Fold, flip and Neimark-Sacker points on branches of maps and Poincaré maps. BifurcationKit tests the residual
# G(x) - x for Re λ < 0 with λ = μ - 1. At a flip μ = -1, so λ = -2 stays in Re λ < 0 and is missed.

# A complex pair contributes a non-negative factor to each product, so only a real multiplier changes the sign.
_map_fold_test(mult) = real(prod(z -> z - 1, mult))
_map_pd_test(mult) = real(prod(z -> z + 1, mult))
_map_ns_candidates(mult; imag_tol::Float64=1e-7) =
    ComplexF64[z for z in mult if imag(z) > imag_tol]
_map_ns_candidates(::Nothing; imag_tol::Float64=1e-7) = ComplexF64[]

function _match_map_ns_candidates(left, right)
    edges = [(abs(left[i] - right[j]), i, j)
             for i in eachindex(left) for j in eachindex(right)]
    sort!(edges; by=first)
    used_left = Set{Int}()
    used_right = Set{Int}()
    matches = Tuple{ComplexF64, ComplexF64}[]
    for (_, left_index, right_index) in edges
        (left_index in used_left || right_index in used_right) && continue
        push!(matches, (left[left_index], right[right_index]))
        push!(used_left, left_index)
        push!(used_right, right_index)
        length(matches) == min(length(left), length(right)) && break
    end
    sort!(matches; by=match -> findfirst(==(match[1]), left))
    return matches
end

function _map_ns_multiplier(mult; imag_tol::Float64=1e-7, reference=nothing)
    candidates = _map_ns_candidates(mult; imag_tol=imag_tol)
    isempty(candidates) && return nothing
    metric = reference === nothing ? abs.(abs.(candidates) .- 1.0) :
                                     abs.(candidates .- reference)
    return candidates[argmin(metric)]
end

function _map_special_test(kind::Symbol, mult; ns_reference=nothing)
    kind === :fold && return _map_fold_test(mult)
    kind === :pd && return _map_pd_test(mult)
    critical = _map_ns_multiplier(mult; reference=ns_reference)
    return critical === nothing ? NaN : abs(critical) - 1
end

_map_special_target(kind::Symbol) = kind === :fold ? complex(1.0) : complex(-1.0)

# Near a fold the multiplier approaches +1 only as sqrt(Δp), so `bifurcation_tol` itself would not be reached.
_map_converge_threshold(kind::Symbol, bifurcation_tol::Float64) =
    kind === :fold ? sqrt(bifurcation_tol) : bifurcation_tol

function _map_critical_multiplier(kind::Symbol, mult; ns_reference=nothing)
    if kind === :ns
        critical = _map_ns_multiplier(mult; reference=ns_reference)
        critical === nothing && return complex(NaN), Inf
        return critical, abs(abs(critical) - 1)
    end
    target = _map_special_target(kind)
    idx = argmin(abs.(mult .- target))
    return mult[idx], abs(mult[idx] - target)
end

function _map_resolve_point(sys::DynamicalSystem, x_seed::AbstractVector, params::AbstractVector,
                            period::Int; tol::Float64, max_iter::Int, fd_step::Float64, mult_kwargs)
    residual = x -> _map_residual(sys, x, params, period; fd_step=fd_step, mult_kwargs...)
    xstar, ok = try
        _newton_fd(residual, collect(Float64, x_seed), tol, max_iter, fd_step)
    catch err
        err isa DomainError || rethrow()
        x_seed, false
    end
    ok || return (collect(Float64, x_seed), nothing, false)
    mult = _map_special_multipliers(
        sys, xstar, params, period; fd_step=fd_step, mult_kwargs...)
    return (xstar, mult, mult !== nothing)
end

function _map_special_multipliers(sys, state, params, period; kwargs...)
    try
        return _map_multipliers(sys, state, params, period; kwargs...)
    catch err
        err isa InterruptException && rethrow()
        err isa Union{
            ErrorException,
            DomainError,
            LinearAlgebra.LAPACKException,
            LinearAlgebra.SingularException,
            LinearAlgebra.PosDefException,
            LinearAlgebra.ZeroPivotException,
        } || rethrow()
        @warn "Map multiplier evaluation was unavailable; the affected special-point sample was skipped." system=sys.name period exception=(err, catch_backtrace()) maxlog=3
        return nothing
    end
end

_changes_sign(a, b) = (a < 0 && b > 0) || (a > 0 && b < 0)

function _closest_sample(kind::Symbol, samples)
    isempty(samples) && return nothing, Inf
    found = map(samples) do (p, x, mult)
        critical, gap = _map_critical_multiplier(kind, mult)
        (p, x, mult, _map_special_test(kind, mult), critical), gap
    end
    return argmin(last, found)
end

# `samples` are the end points `(p, x, multipliers)` of the interval that may be returned in place of a refined point.
function _refine_map_special(sys::DynamicalSystem, kind::Symbol,
                             p_lo::Float64, p_hi::Float64,
                             x_lo::Vector{Float64}, x_hi::Vector{Float64},
                             phi_lo::Float64, base::Vector{Float64}, param_index::Int,
                             linked::Vector{Int}, period::Int;
                             iterations::Int, bifurcation_tol::Float64,
                             tol::Float64, max_iter::Int, fd_step::Float64, mult_kwargs,
                             samples=(), ns_reference_lo=nothing, ns_reference_hi=nothing)
    t_lo, t_hi = 0.0, 1.0
    phi_low = phi_lo
    reference_low = ns_reference_lo
    reference_high = ns_reference_hi
    # A fold lies outside the interval, so an end point can be the closest solution.
    best, best_gap = kind === :fold ? _closest_sample(kind, samples) : (nothing, Inf)
    converge_threshold = _map_converge_threshold(kind, bifurcation_tol)
    for _ in 1:iterations
        t_mid = 0.5 * (t_lo + t_hi)
        (t_mid == t_lo || t_mid == t_hi) && break
        p_mid = (1 - t_mid) * p_lo + t_mid * p_hi
        x_seed = (1 - t_mid) .* x_lo .+ t_mid .* x_hi
        local_params = inject_param(base, param_index, p_mid, linked)
        xstar, mult, ok = _map_resolve_point(sys, x_seed, local_params, period;
                                             tol=tol, max_iter=max_iter, fd_step=fd_step,
                                             mult_kwargs=mult_kwargs)
        (ok && mult !== nothing) || break
        reference = if kind === :ns
            alpha = (t_mid - t_lo) / (t_hi - t_lo)
            (1 - alpha) * reference_low + alpha * reference_high
        else
            nothing
        end
        critical, gap = _map_critical_multiplier(kind, mult; ns_reference=reference)
        phi_mid = kind === :ns ? abs(critical) - 1 : _map_special_test(kind, mult)
        if gap < best_gap
            best_gap = gap
            best = (p_mid, xstar, collect(ComplexF64, mult), phi_mid, critical)
        end
        gap <= bifurcation_tol && break
        if sign(phi_mid) == sign(phi_low)
            t_lo, phi_low = t_mid, phi_mid
            kind === :ns && (reference_low = critical)
        else
            t_hi = t_mid
            kind === :ns && (reference_high = critical)
        end
    end
    best === nothing && ((best, _) = _closest_sample(kind, samples))
    if best === nothing
        @warn "A bracketed $(kind) sign change between p = $(p_lo) and p = $(p_hi) could not be " *
              "refined (the fixed-point re-solve failed at the first bisection step); the " *
              "special point was dropped." maxlog=3
        return nothing
    end
    p_star, x_star, mult_star, phi_star, critical = best
    gap = kind === :ns ? abs(abs(critical) - 1) :
          last(_map_critical_multiplier(kind, mult_star))
    return MapSpecialPoint(kind, p_star, x_star, mult_star, critical, phi_star, period,
                           gap <= converge_threshold)
end

"""
    map_special_points(sys, branch::BranchResult, base_params; kwargs...) -> Vector{MapSpecialPoint}

Locate flips (`:pd`), folds (`:fold`) and Neimark-Sacker points (`:ns`) on a branch of a map or Poincaré map, sorted
by parameter.

The test functions are `∏(μ + 1)`, `∏(μ - 1)` and, for each complex pair, `|μ| - 1`, with `μ` the multipliers of the
orbit. BifurcationKit's own detection misses the flips of maps. A change of sign between two branch points is refined
by bisection in the parameter, where the orbit is solved again at every step. At a fold the branch turns back, so the
fold lies outside the parameter interval of the two points and is located only to within the step of the branch.

`converged` means that the critical multiplier is within `bifurcation_tol` of its critical value, or within
`sqrt(bifurcation_tol)` at a fold. At a fold it can be `false` only because the steps of the branch are large. For a
flow the finite-difference error of the multipliers can also be larger than `bifurcation_tol`. If the multiplier is far
from its critical value, it usually changes abruptly there, at a border collision or where the branch jumped to another
orbit. A warning names parameter intervals in which such a jump is likely.

# Keyword arguments
Selected keywords:
- `linked_param_indices`: parameters that follow the swept one.
- `attach_normal_forms`: adds the result of `map_normal_form` to every point.
- `tol`, `max_iter`, `fd_step`: Newton iteration for the orbit.
- `reltol`, `abstol`: tolerances of the integration (flows only), by default a hundredth of `tol` as in
  [`continuation_branch`](@ref).
- `normal_form_fd_step`, `solver`, `tmax`, `min_crossing_time`, `ode_jacobian_method`: used for flows only.
"""
function map_special_points(sys::DynamicalSystem, branch::BranchResult, base_params::AbstractVector;
                            linked_param_indices::AbstractVector{<:Integer}=Int[],
                            detect=(:pd, :fold, :ns),
                            attach_normal_forms::Bool=true,
                            normal_form_fd_step::Float64=3e-3,
                            duplicate_param_tol::Float64=1e-7,
                            duplicate_state_tol::Float64=1e-6,
                            duplicate_multiplier_tol::Float64=1e-6,
                            refine_iterations::Int=50,
                            bifurcation_tol::Float64=1e-7,
                            tol::Float64=1e-10, max_iter::Int=60, fd_step::Float64=1e-6,
                            solver=Tsit5(), reltol::Float64=_return_map_tol(tol),
                            abstol::Float64=_return_map_tol(tol),
                            tmax::Union{Nothing, Float64}=nothing, min_crossing_time::Float64=1e-6,
                            ode_jacobian_method::Symbol=:variational)
    for kind in detect
        kind in (:pd, :fold, :ns) || throw(ArgumentError(
            "map_special_points detect kinds must be :pd, :fold, or :ns; got $(repr(kind))."))
    end
    duplicate_param_tol >= 0 || throw(ArgumentError(
        "duplicate_param_tol must be non-negative; got $duplicate_param_tol."))
    duplicate_state_tol >= 0 || throw(ArgumentError(
        "duplicate_state_tol must be non-negative; got $duplicate_state_tol."))
    duplicate_multiplier_tol >= 0 || throw(ArgumentError(
        "duplicate_multiplier_tol must be non-negative; got $duplicate_multiplier_tol."))
    normal_form_fd_step > 0 || throw(ArgumentError(
        "normal_form_fd_step must be positive; got $normal_form_fd_step."))
    points = _branch_points(branch)
    length(points) >= 2 && return _map_special_points_impl(
        sys, branch, points, base_params, linked_param_indices, detect, refine_iterations,
        bifurcation_tol, tol, max_iter, fd_step, solver, reltol, abstol, tmax,
        min_crossing_time, ode_jacobian_method, attach_normal_forms,
        normal_form_fd_step, duplicate_param_tol, duplicate_state_tol,
        duplicate_multiplier_tol)
    return MapSpecialPoint[]
end

function _map_special_from_sample(kind::Symbol, param::Float64, state::AbstractVector,
                                  mult::AbstractVector, phi::Float64, period::Int,
                                  bifurcation_tol::Float64; ns_reference=nothing)
    critical, gap = _map_critical_multiplier(
        kind, mult; ns_reference=ns_reference)
    return MapSpecialPoint(kind, param, collect(Float64, state), collect(ComplexF64, mult),
                           critical, phi, period, gap <= _map_converge_threshold(kind, bifurcation_tol))
end

const _BRANCH_JUMP_FACTOR = 3.0

# The recorded phase of a map orbit can differ from the one the solver continued, so all phases are compared.
_solver_phases(sys::DiscreteMap, point, period, params) = _branch_point_orbit(sys, point, period, params)
_solver_phases(::ContinuousODE, point, period, params) = [_branch_point_state(point)]

# The solver records its arclength step in `ds`. If two neighbouring points are much further apart in the same norm,
# Newton's method has probably converged to another orbit.
function _warn_of_branch_jumps(sys, points, params, base, param_index, linked, period)
    all(point -> hasproperty(point, :ds), points) || return
    phases = [_solver_phases(sys, points[i], period, inject_param(base, param_index, params[i], linked))
              for i in eachindex(points)]
    jumps = String[]
    for i in 1:(length(points) - 1)
        step = max(abs(points[i].ds), abs(points[i + 1].ds))
        distance = minimum(zip(phases[i], phases[i + 1]); init=Inf) do (a, b)
            sqrt((sum(abs2, b - a) / length(a) + (params[i + 1] - params[i])^2) / 2)
        end
        isfinite(distance) && distance > _BRANCH_JUMP_FACTOR * step &&
            push!(jumps, string([round(params[k]; sigdigits=6) for k in (i, i + 1)]))
    end
    isempty(jumps) && return
    shown = join(first(jumps, 3), ", ") * (length(jumps) > 3 ? ", …" : "")
    @warn "The branch probably jumps to another orbit in $(length(jumps)) parameter interval(s): $shown. " *
          "Compute the branch again with a smaller `dsmax`."
end

function _map_special_points_impl(sys, branch, points, base_params, linked_param_indices,
                                  detect, refine_iterations, bifurcation_tol, tol, max_iter,
                                  fd_step, solver, reltol, abstol, tmax, min_crossing_time,
                                  ode_jacobian_method, attach_normal_forms,
                                  normal_form_fd_step, duplicate_param_tol,
                                  duplicate_state_tol, duplicate_multiplier_tol)
    period = max(branch.period, 1)
    param_index = findfirst(==(branch.param_name), sys.param_names)
    isnothing(param_index) && throw(ArgumentError(
        "branch parameter $(branch.param_name) is not defined by system $(sys.name)."))
    base = _resolve_params(sys, base_params, [param_index; linked_param_indices])
    linked = collect(Int, linked_param_indices)
    mult_kwargs = (solver=solver, reltol=reltol, abstol=abstol, tmax=tmax,
                   min_crossing_time=min_crossing_time, ode_jacobian_method=ode_jacobian_method)

    n = length(points)
    params = Vector{Float64}(undef, n)
    states = Vector{Vector{Float64}}(undef, n)
    mults = Vector{Union{Nothing, Vector{ComplexF64}}}(undef, n)
    for i in 1:n
        params[i] = Float64(points[i].param)
        states[i] = _branch_point_state(points[i])
        local_params = inject_param(base, param_index, params[i], linked)
        mults[i] = _map_special_multipliers(
            sys, states[i], local_params, period; fd_step=fd_step, mult_kwargs...)
    end

    _warn_of_branch_jumps(sys, points, params, base, param_index, linked, period)

    specials = MapSpecialPoint[]
    for kind in detect
        phi = kind === :ns ? Float64[] :
              [m === nothing ? NaN : _map_special_test(kind, m) for m in mults]
        # A sample exactly on the bifurcation has no change of sign and is stored directly. Signs are compared one
        # by one, because the product of two tiny values can underflow to zero.
        for i in 1:n
            if kind === :ns
                for critical in _map_ns_candidates(mults[i])
                    critical_phi = abs(critical) - 1
                    critical_phi == 0.0 || continue
                    push!(specials, _map_special_from_sample(
                        kind, params[i], states[i], mults[i], critical_phi, period,
                        bifurcation_tol; ns_reference=critical))
                end
            else
                (isfinite(phi[i]) && phi[i] == 0.0) || continue
                push!(specials, _map_special_from_sample(
                    kind, params[i], states[i], mults[i], phi[i], period,
                    bifurcation_tol))
            end
        end
        for i in 1:(n - 1)
            if kind === :ns
                left = _map_ns_candidates(mults[i])
                right = _map_ns_candidates(mults[i + 1])
                endpoint_matches = _match_map_ns_candidates(left, right)
                any(match -> (abs(match[1]) - 1) * (abs(match[2]) - 1) < 0,
                    endpoint_matches) || continue

                p_mid = 0.5 * (params[i] + params[i + 1])
                x_mid_seed = 0.5 .* (states[i] .+ states[i + 1])
                local_params = inject_param(base, param_index, p_mid, linked)
                _, midpoint_mult, midpoint_ok = _map_resolve_point(
                    sys, x_mid_seed, local_params, period;
                    tol=tol, max_iter=max_iter, fd_step=fd_step,
                    mult_kwargs=mult_kwargs)
                (midpoint_ok && midpoint_mult !== nothing) || continue
                midpoint = _map_ns_candidates(midpoint_mult)
                left_mid = _match_map_ns_candidates(left, midpoint)
                mid_right = _match_map_ns_candidates(midpoint, right)

                for (left_value, midpoint_value) in left_mid
                    right_match = findfirst(match -> match[1] == midpoint_value, mid_right)
                    isnothing(right_match) && continue
                    right_value = mid_right[right_match][2]
                    phi_left = abs(left_value) - 1
                    phi_right = abs(right_value) - 1
                    _changes_sign(phi_left, phi_right) || continue
                    sp = _refine_map_special(
                        sys, kind, params[i], params[i + 1], states[i], states[i + 1],
                        phi_left, base, param_index, linked, period;
                        iterations=refine_iterations, bifurcation_tol=bifurcation_tol,
                        tol=tol, max_iter=max_iter, fd_step=fd_step,
                        mult_kwargs=mult_kwargs, ns_reference_lo=left_value,
                        ns_reference_hi=right_value)
                    sp === nothing || push!(specials, sp)
                end
            else
                (isfinite(phi[i]) && isfinite(phi[i + 1])) || continue
                _changes_sign(phi[i], phi[i + 1]) || continue
                # An end point shared by two folds would be found for both.
                shared = (i > 1 && _changes_sign(phi[i - 1], phi[i]),
                          i + 2 <= n && _changes_sign(phi[i + 1], phi[i + 2]))
                samples = [(params[k], states[k], mults[k]) for (k, both) in zip((i, i + 1), shared)
                           if kind === :pd || !both]
                sp = _refine_map_special(
                    sys, kind, params[i], params[i + 1], states[i], states[i + 1],
                    phi[i], base, param_index, linked, period;
                    iterations=refine_iterations, bifurcation_tol=bifurcation_tol,
                    tol=tol, max_iter=max_iter, fd_step=fd_step,
                    mult_kwargs=mult_kwargs, samples=samples)
                sp === nothing || push!(specials, sp)
            end
        end
    end
    sort!(specials; by = s -> (
        s.param,
        String(s.kind),
        s.kind === :ns ? angle(s.critical_multiplier) : 0.0,
        real(s.critical_multiplier),
        imag(s.critical_multiplier),
    ))
    unique_specials = MapSpecialPoint[]
    for special in specials
        duplicate = any(existing -> existing.kind === special.kind &&
                                    abs(existing.param - special.param) <= duplicate_param_tol &&
                                    norm(existing.state - special.state, Inf) <=
                                    duplicate_state_tol &&
                                    (special.kind !== :ns ||
                                     abs(existing.critical_multiplier -
                                         special.critical_multiplier) <=
                                     duplicate_multiplier_tol),
                        unique_specials)
        duplicate || push!(unique_specials, special)
    end
    attach_normal_forms || return unique_specials

    return map(unique_specials) do special
        local_params = inject_param(base, param_index, special.param, linked)
        normal_form = map_normal_form(
            sys, special, local_params; normal_form_fd_step=normal_form_fd_step,
            solver=solver, reltol=reltol, abstol=abstol, tmax=tmax,
            min_crossing_time=min_crossing_time)
        MapSpecialPoint(
            special.kind, special.param, special.state, special.multipliers,
            special.critical_multiplier, special.test_value, special.period,
            special.converged, normal_form)
    end
end
