# Continuation of a flow in two passes: a coarse first pass gives the branch, then each point is corrected on its own.

# The tolerance is reduced for systems with small states and next to a period doubling, where the period-1 orbit almost
# solves the equations for period 2. Between the two orbits, the residual is only about `gap^1.5`, where `gap` is the
# distance of the closest multiplier from 1.
function _coarse_newton_tol(config::ContinuationConfig, x0, map_jacobian)
    gap = all(isfinite, map_jacobian) ? minimum(abs(1 - m) for m in eigvals(map_jacobian)) : 1.0
    return config.coarse_tol * min(1.0, norm(x0, Inf)) * min(1.0, gap^1.5)
end

# Keeps the last values, because BifurcationKit returns to earlier points and each evaluation integrates the equations.
function _remember_last(f)
    seen = Tuple{Vector{Float64}, Float64, Any}[]
    return function (x, p)
        for (x_seen, p_seen, value) in seen
            p_seen == p && x_seen == x && return copy(value)
        end
        value = f(x, p)
        length(seen) == 8 && popfirst!(seen)
        push!(seen, (collect(Float64, x), Float64(p), value))
        return copy(value)
    end
end

function _orbit_equations(sys::ContinuousODE, config::ContinuationConfig, period::Int, base_params;
                          fd_step::Float64, ode...)
    at(p) = inject_param(base_params, config.param_index, p, config.linked_param_indices)
    residual = _remember_last((x, p) -> _map_residual(sys, x, at(p), period; ode...))
    map_jacobian = (x, p) -> _map_jacobian(sys, x, at(p), period; residual=z -> residual(z, p), fd_step,
                                           config.ode_jacobian_method, ode...)
    return residual, map_jacobian
end

function _flow_problem_from_seed(sys::ContinuousODE, config::ContinuationConfig, period::Int, base_params;
                                 record::Function, fd_step::Float64, ode...)
    return function (x_seed, p_seed)
        residual, map_jacobian = _orbit_equations(sys, config, period, base_params; fd_step, ode...)
        remembered_jacobian = _remember_last(map_jacobian)
        delta = _param_fd_step(fd_step, config.p_min, config.p_max)
        # If the trajectory does not return to the section, the residual is NaN and the step is repeated with half the
        # length. A NaN in the derivative would end the run with an error and lose its points.
        newton_matrix = function (x, p)
            M = remembered_jacobian(x, p.p)
            return all(isfinite, M) ? M - I : -Matrix{Float64}(I, size(M)...)
        end
        # For the derivative in `p`, BifurcationKit evaluates the residual at `p` and then at `p + delta`. If the
        # trajectory does not return at `p + delta`, `p - delta` is used.
        x_last, p_last, p_without_return = Float64[], NaN, Inf
        newton_residual = function (x, p)
            if x != x_last || p.p != p_last + delta
                x_last, p_last = collect(Float64, x), p.p
                return residual(x, p.p)
            end
            at_last = residual(x, p_last)
            all(isfinite, at_last) || return at_last
            value = p.p < p_without_return ? residual(x, p.p) : fill(NaN, length(x))
            all(isfinite, value) && return value
            p_without_return = min(p_without_return, p.p)
            return 2 .* at_last .- residual(x, p_last - delta)
        end
        return BifurcationProblem(
            newton_residual, collect(Float64, x_seed), (p = p_seed,), (@optic _.p);
            J=newton_matrix,
            R01=BifurcationKit.FiniteDifferences(),
            delta,
            record_from_solution=record
        )
    end
end

function _flow_passes(sys::ContinuousODE, config::ContinuationConfig, period::Int, base_params, x0;
                      record::Function, fd_step::Float64, reltol::Float64, abstol::Float64, ode...)
    accurate = _flow_problem_from_seed(sys, config, period, base_params; record, fd_step, reltol, abstol, ode...)
    p0 = base_params[config.param_index]
    _, map_jacobian = _orbit_equations(sys, config, period, base_params; fd_step, reltol, abstol, ode...)
    coarse_tol = _coarse_newton_tol(config, x0, map_jacobian(x0, p0))
    coarse_tol > config.newton_tol || return [(config, accurate)]
    # A thousandth, because circuits with switching need more steps with the hundredth of `_return_map_tol`.
    ode_tol = coarse_tol / 1000
    coarse = _flow_problem_from_seed(sys, config, period, base_params; record, fd_step=_flow_fd_step(fd_step, ode_tol),
                                     reltol=max(reltol, ode_tol), abstol=max(abstol, ode_tol), ode...)
    return [(ContinuationConfig(config; newton_tol=coarse_tol), coarse), (config, accurate)]
end

# Newton's method with the derivative computed once, at the start point. Returns the point with the smallest residual.
function _orbit_newton(residual_at, step, x, p, tol, reach)
    best = (; x, p, residual=Inf)
    x_new, p_new = x, p
    for i in 1:5
        residual = residual_at(x_new, p_new)
        misfit = norm(residual, Inf)
        # Integration errors can raise a small residual slightly, so only a tenfold increase counts as divergence.
        misfit < 10 * best.residual || break
        misfit < best.residual && (best = (; x=x_new, p=p_new, residual=misfit))
        misfit <= tol && break
        dx, dp = step(residual)
        # The first step estimates the error of the start point, which can exceed the distance to its neighbours.
        i == 1 && (reach = max(reach, 2 * norm([dx; dp])))
        x_new, p_new = x_new .- dx, p_new - dp
        norm([x_new .- x; p_new - p]) <= reach || break
    end
    return best
end

# Newton's method at a fixed parameter. It can fail next to a fold, where a point of the first pass may have a parameter
# value at which the orbit does not exist. The parameter is then corrected together with the state.
function _corrected_orbit(residual_at, map_jacobian, x, p, tol, reach, p_step)
    M = map_jacobian(x, p)
    all(isfinite, M) || return nothing
    at_fixed_p = qr(M - I, ColumnNorm())
    best = _orbit_newton(residual_at, r -> (at_fixed_p \ r, 0.0), x, p, tol, reach)
    if best.residual > tol
        dF_dp = (residual_at(x, p + p_step) .- residual_at(x, p)) ./ p_step
        if all(isfinite, dF_dp)
            bordered = qr([M - I dF_dp], ColumnNorm())
            free = _orbit_newton(residual_at, r -> (d = bordered \ r; (d[1:(end - 1)], d[end])), x, p, tol, reach)
            free.residual < 0.01 * best.residual && (best = free)
        end
    end
    isfinite(best.residual) || return nothing
    multipliers = eigvals(M)
    # The correction is too small to change the stability unless a multiplier is close to the unit circle.
    if minimum(abs(abs(m) - 1.0) for m in multipliers) < sqrt(norm(best.x .- x))
        M = map_jacobian(best.x, best.p)
        all(isfinite, M) || return nothing
        multipliers = eigvals(M)
    end
    return (; best.x, best.p, best.residual, multipliers)
end

function _corrected_branch(sys::ContinuousODE, branch::BranchResult, config::ContinuationConfig, base_params;
                           record::Function, fd_step::Float64, on_error, ode...)
    points = _branch_points(branch)
    p_step = _param_fd_step(fd_step, config.p_min, config.p_max)
    coordinates = [[Float64(pt.param); _branch_point_state(pt, state_dim(sys))] for pt in points]
    residuals = fill(Inf, length(points))
    corrected = Vector{Any}(nothing, length(points))
    Threads.@threads for i in eachindex(points)
        gaps = [norm(coordinates[i] - coordinates[j]) for j in (i - 1, i + 1) if checkbounds(Bool, coordinates, j)]
        reach = isempty(gaps) ? Inf : 0.1 * maximum(gaps)
        residual_at, map_jacobian = _orbit_equations(sys, config, branch.period, base_params; fd_step, ode...)
        x, p = coordinates[i][2:end], coordinates[i][1]
        orbit = _corrected_orbit(residual_at, map_jacobian, x, p, config.newton_tol, reach, p_step)
        isnothing(orbit) && continue
        residuals[i] = orbit.residual
        corrected[i] = merge(points[i], NamedTuple(record(orbit.x, orbit.p; iter=nothing, state=nothing)),
                             (param=orbit.p, stable=_multipliers_are_stable(orbit.multipliers)))
    end
    kept = findall(!isnothing, corrected)
    context = "Period-$(branch.period) branch"
    isempty(kept) && error("$context of $(branch.system_name): no point could be corrected.")
    dropped = length(points) - length(kept)
    dropped > 0 && _report_continuation_error(
        on_error, context, "$dropped of $(length(points)) points were removed, because trajectories started near " *
        "them did not return to the section.")
    # Integration errors keep the residual of circuits with switching slightly above a small `newton_tol`.
    inaccurate = count(>(10 * config.newton_tol), residuals[kept])
    inaccurate > 0 && _report_continuation_error(
        on_error, context, "$inaccurate of $(length(kept)) points have a residual above 10 times newton_tol. The " *
        "largest residual is $(round(maximum(residuals[kept]); sigdigits=2)).")
    return BranchResult(CombinedBranchResult(corrected[kept], _segment_specials(branch.branch)), branch.period,
                        branch.system_name, branch.param_name, branch.timestamp)
end
