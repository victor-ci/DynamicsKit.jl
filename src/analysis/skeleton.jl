# Periodic orbits at one parameter value, found by Newton iteration from many start points.

function _serialize_skeleton_result(item)
    Dict(
        "period" => item.period,
        "point" => collect(Float64, item.point),
        "multipliers_real" => Float64[real(value) for value in item.multipliers],
        "multipliers_imag" => Float64[imag(value) for value in item.multipliers],
        "stable" => Bool(item.stable)
    )
end

function _deserialize_skeleton_result(data)
    real_part = _as_float_vector(get(data, "multipliers_real", Float64[]), Float64[])
    imag_part = _as_float_vector(get(data, "multipliers_imag", Float64[]), Float64[])
    return (
        period=_as_int(get(data, "period", 1), 1),
        point=_as_float_vector(get(data, "point", Float64[]), Float64[]),
        multipliers=ComplexF64.(real_part, imag_part),
        stable=_as_bool(get(data, "stable", false), false)
    )
end

function _load_periodic_skeleton_cache(file_path::AbstractString, inputs::Dict{String, Any})
    isfile(file_path) || return nothing
    try
        payload = JLD2.load(String(file_path))
        payload["metadata"]["libraryVersion"] == _library_version() || return nothing
        isempty(_changed_inputs(payload["inputs"], inputs)) || return nothing
        return [_deserialize_skeleton_result(item) for item in payload["results"]]
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
end

function _save_periodic_skeleton_cache(file_path::AbstractString, results, inputs::Dict{String, Any};
                                       metadata::AbstractDict{<:AbstractString, <:Any}=Dict{String, Any}())
    dir = dirname(String(file_path))
    !isempty(dir) && !isdir(dir) && mkpath(dir)
    payload = [_serialize_skeleton_result(item) for item in results]
    stored = Dict{String, Any}(String(k) => v for (k, v) in pairs(metadata))
    stored["libraryVersion"] = _library_version()
    jldsave(String(file_path); results=payload, metadata=stored, inputs=inputs)
    return String(file_path)
end

"""
    find_periodic_skeleton(sys, periods, param_value; kwargs...) -> Vector{NamedTuple}

Find periodic orbits of the given `periods` at one parameter value by Newton iteration from many start points.

An element `(period, point, multipliers, stable)` holds one point of the orbit, the eigenvalues of the Jacobian
of the `period`-fold map at this point, and whether all of them lie inside the unit circle. For a flow the map
is the Poincaré map in section coordinates, with a finite-difference Jacobian. An orbit is listed once and
only under its minimal period. Orbits that no start point converges to are missing. Close to a period doubling or a
fold, neighbouring orbits count as one if their distance is within the accuracy of the search; a smaller `tol`
separates them.

# Keyword arguments
Selected keywords:
- `search_min`, `search_max`: search box; solutions farther outside than 25 % of its width are dropped. The default
  is `[-3, 3]` in every coordinate for a map and the surroundings of a sampled trajectory for a flow, which needs
  either both or none. For a flow, a Newton iteration that moves far outside the box
  is stopped.
- `seed_points`: start points used before those of the grid, moved into the box if they lie outside.
- `n_initial`: grid points per coordinate, about half as many if `seed_points` are given.
- `params`: full parameter vector; `param_index` and `linked_param_indices` take `param_value`.
- `reltol`, `abstol`: tolerances of the integration (flows only), by default a hundredth of the Newton tolerance `tol`,
  as in [`continuation_branch`](@ref).
- `cache_file`: file for the results. Stored results are returned under the conditions given at
  [`continuation_atlas`](@ref), otherwise the search is repeated and replaces them.
"""
function find_periodic_skeleton(sys::DiscreteMap, periods::AbstractVector{Int},
                                param_value::Float64;
                                n_initial::Int=15,
                                search_min::Union{Nothing, AbstractVector}=nothing,
                                search_max::Union{Nothing, AbstractVector}=nothing,
                                seed_points::Union{Nothing, AbstractVector}=nothing,
                                params::Vector{Float64}=Float64[],
                                param_index::Int=1,
                                linked_param_indices::Vector{Int}=Int[],
                                tol::Float64=1e-10,
                                max_iter::Int=50,
                                threaded::Bool=Threads.nthreads() > 1,
                                cache_file::Union{Nothing, AbstractString}=nothing,
                                cache_metadata::AbstractDict{<:AbstractString, <:Any}=Dict{String, Any}(),
                                cache_enabled::Bool=true)
    dim = sys.dim
    lo = isnothing(search_min) ? fill(-3.0, dim) : collect(search_min)
    hi = isnothing(search_max) ? fill(3.0, dim) : collect(search_max)

    base_params = _resolve_params(sys, params, [param_index; linked_param_indices])
    pv = inject_param(base_params, param_index, param_value, linked_param_indices)

    cache_inputs = nothing
    if cache_enabled && !isnothing(cache_file)
        cache_inputs = _cache_inputs(sys, [pv]; periods, n_initial, search_min, search_max,
                                     seed_points, tol, max_iter)
        cached = isnothing(cache_inputs) ? nothing : _load_periodic_skeleton_cache(String(cache_file), cache_inputs)
        isnothing(cached) || return cached
    end

    initial_points = _skeleton_initial_points(lo, hi, n_initial; min_grid=3, seed_points=seed_points)

    results = NamedTuple{(:period, :point, :multipliers, :stable), Tuple{Int, Vector{Float64}, Vector{ComplexF64}, Bool}}[]
    found_points = Vector{Float64}[]
    found_periods = Int[]
    map_step = x -> Array(sys.f(SVector{dim}(x), pv))

    for period in periods
        F = (x) -> begin
            _iterate_map(map_step, x, period) .- x
        end

        candidates = _collect_skeleton_candidates(
            initial_points,
            x0 -> _newton_ad(F, x0, tol, max_iter);
            threaded=threaded
        )

        for point in candidates

            if !_within_search_box(point, lo, hi)
                continue
            end

            # F(x) = f^p(x) - x, so the Jacobian of f^p is J + I.
            J = ForwardDiff.jacobian(F, point)
            map_jacobian = J + Matrix{Float64}(I, length(point), length(point))
            multipliers = eigvals(map_jacobian)
            _is_new_orbit(map_step, point, period, multipliers, found_points, found_periods, tol) || continue
            stable = all(abs.(multipliers) .< 1.0)

            push!(results, (period=period, point=point, multipliers=multipliers, stable=stable))
            push!(found_points, point)
            push!(found_periods, period)
        end
    end

    if !isnothing(cache_inputs)
        _save_periodic_skeleton_cache(String(cache_file), results, cache_inputs; metadata=cache_metadata)
    end

    return results
end

function find_periodic_skeleton(sys::ContinuousODE, periods::AbstractVector{Int},
                                param_value::Float64;
                                n_initial::Int=12,
                                search_min::Union{Nothing, AbstractVector}=nothing,
                                search_max::Union{Nothing, AbstractVector}=nothing,
                                seed_points::Union{Nothing, AbstractVector}=nothing,
                                params::Vector{Float64}=Float64[],
                                param_index::Int=1,
                                linked_param_indices::Vector{Int}=Int[],
                                tol::Float64=1e-8,
                                max_iter::Int=40,
                                fd_step::Float64=1e-6,
                                solver=Tsit5(),
                                reltol::Float64=_return_map_tol(tol),
                                abstol::Float64=_return_map_tol(tol),
                                tmax::Union{Nothing, Float64}=nothing,
                                min_crossing_time::Float64=1e-6,
                                threaded::Bool=Threads.nthreads() > 1,
                                cache_file::Union{Nothing, AbstractString}=nothing,
                                cache_metadata::AbstractDict{<:AbstractString, <:Any}=Dict{String, Any}(),
                                cache_enabled::Bool=true)
    base_params = _resolve_params(sys, params, [param_index; linked_param_indices])
    base_params = inject_param(base_params, param_index, param_value, linked_param_indices)

    cache_inputs = nothing
    if cache_enabled && !isnothing(cache_file)
        cache_inputs = _cache_inputs(sys, [base_params]; periods, n_initial, search_min, search_max,
                                     seed_points, tol, max_iter, fd_step, solver, reltol, abstol, tmax,
                                     min_crossing_time)
        cached = isnothing(cache_inputs) ? nothing : _load_periodic_skeleton_cache(String(cache_file), cache_inputs)
        isnothing(cached) || return cached
    end

    lo, hi = if isnothing(search_min) || isnothing(search_max)
        _estimate_section_bounds(
            sys,
            param_value,
            base_params,
            param_index;
            linked_param_indices=linked_param_indices,
            initial_point=sys.default_initial_state,
            solver=solver,
            reltol=reltol,
            abstol=abstol,
            tmax=tmax,
            min_crossing_time=min_crossing_time
        )
    else
        collect(Float64, search_min), collect(Float64, search_max)
    end

    initial_points = _skeleton_initial_points(
        lo,
        hi,
        n_initial;
        min_grid=4,
        seed_points=seed_points
    )

    results = NamedTuple{(:period, :point, :multipliers, :stable), Tuple{Int, Vector{Float64}, Vector{ComplexF64}, Bool}}[]
    found_points = Vector{Float64}[]
    found_periods = Int[]
    map_step = x -> begin
        next_point, found = _poincare_projected(
            sys,
            x,
            base_params;
            period=1,
            solver=solver,
            reltol=reltol,
            abstol=abstol,
            tmax=tmax,
            min_crossing_time=min_crossing_time
        )
        found || error("Poincaré return failed during skeleton search")
        next_point
    end
    newton_step = _flow_fd_step(fd_step, max(reltol, abstol))
    for period in periods
        F = x -> begin
            next_point, found = _poincare_projected(
                sys,
                x,
                base_params;
                period=period,
                solver=solver,
                reltol=reltol,
                abstol=abstol,
                tmax=tmax,
                min_crossing_time=min_crossing_time
            )
            found || return fill(1e6, length(x))
            next_point .- x
        end

        candidates = _collect_skeleton_candidates(
            initial_points,
            x0 -> _newton_fd(F, x0, tol, max_iter, newton_step; stop=x -> _far_from_box(x, lo, hi));
            threaded=threaded
        )

        for point in candidates

            if !_within_search_box(point, lo, hi)
                continue
            end

            if !_is_different_regime(map_step, point, found_points, found_periods, tol * 100)
                continue
            end

            if !_is_true_period(map_step, point, period, tol * 100)
                continue
            end

            # Smaller tolerances, because the finite difference divides the integration errors by `fd_step`.
            jacobian = _map_jacobian(sys, point, base_params, period; fd_step, solver, tmax, min_crossing_time,
                                     reltol=_return_map_tol(reltol, reltol), abstol=_return_map_tol(abstol, abstol))
            all(isfinite, jacobian) || continue
            multipliers = eigvals(jacobian)
            _is_new_orbit(map_step, point, period, multipliers, found_points, found_periods, tol) || continue
            _is_equilibrium(sys, base_params, point, tol) && continue
            stable = all(abs.(multipliers) .< 1.0)

            push!(results, (period=period, point=point, multipliers=multipliers, stable=stable))
            push!(found_points, point)
            push!(found_periods, period)
        end
    end

    if !isnothing(cache_inputs)
        _save_periodic_skeleton_cache(String(cache_file), results, cache_inputs; metadata=cache_metadata)
    end

    return results
end

function _skeleton_initial_points(lo::AbstractVector, hi::AbstractVector, n_initial::Int;
                                  min_grid::Int, seed_points::Union{Nothing, AbstractVector}=nothing)
    preferred = _prepare_seed_points(seed_points, lo, hi, n_initial)
    grid_n_initial = isempty(preferred) ? n_initial : max(min_grid, cld(n_initial, 2))
    spacing = _seed_point_spacing(lo, hi, grid_n_initial) .* 0.5
    initial_points = copy(preferred)

    grids = [_seed_axis(lo[d], hi[d], grid_n_initial) for d in eachindex(lo)]
    for point in Iterators.product(grids...)
        _push_unique_seed_point!(initial_points, Float64[point...], spacing)
    end

    return initial_points
end

# Of points that lie close together the first is kept, and the list is cut at `max_points`, so callers put the best
# points first.
function _prepare_seed_points(seed_points::Union{Nothing, AbstractVector},
                              lo::AbstractVector,
                              hi::AbstractVector,
                              n_initial::Int;
                              max_points::Int=max(8, 2 * n_initial))
    isnothing(seed_points) && return Vector{Vector{Float64}}()

    spacing = _seed_point_spacing(lo, hi, n_initial)
    prepared = Vector{Vector{Float64}}()
    for point in seed_points
        raw = Vector{Float64}(point)
        length(raw) == length(lo) || continue
        # clamp with static-array bounds gives a SizedVector, which _push_unique_seed_point! does not accept.
        clamped = Vector{Float64}(clamp.(raw, lo, hi))
        _push_unique_seed_point!(prepared, clamped, spacing) || continue
        length(prepared) >= max_points && break
    end

    return prepared
end

# A single point lies in the middle of the interval.
_seed_axis(lo, hi, n::Int) = n == 1 ? [(lo + hi) / 2] : range(lo, hi, length=n)

function _seed_point_spacing(lo::AbstractVector, hi::AbstractVector, n_initial::Int)
    denom = max(n_initial - 1, 1)
    [max((hi[d] - lo[d]) / denom, sqrt(eps(Float64))) for d in eachindex(lo)]
end

function _push_unique_seed_point!(points::Vector{Vector{Float64}}, point::Vector{Float64}, spacing::AbstractVector)
    for existing in points
        if all(abs.(existing .- point) .<= spacing)
            return false
        end
    end

    push!(points, point)
    return true
end

function _collect_skeleton_candidates(initial_points, solver!::Function;
                                      threaded::Bool=Threads.nthreads() > 1)
    if !threaded || Threads.nthreads() == 1 || length(initial_points) <= 1
        candidates = Vector{Vector{Float64}}()
        for ip in initial_points
            point, converged = solver!(collect(Float64, ip))
            converged && push!(candidates, point)
        end
        return candidates
    end

    # Slots by seed index give the serial order on any thread count. The order matters: of equal orbits the
    # deduplication keeps the first, and continuation starts from that point.
    slots = Vector{Union{Nothing, Vector{Float64}}}(nothing, length(initial_points))

    Threads.@threads for idx in 1:length(initial_points)
        point, converged = solver!(collect(Float64, initial_points[idx]))
        converged && (slots[idx] = point)
    end

    return Vector{Float64}[point for point in slots if point !== nothing]
end

# Relative for states larger than 1: an absolute limit is not reached on attractors of large amplitude.
_newton_convergence_threshold(x, tol) = max(tol, tol * norm(x))

function _newton_ad(F, x0, tol, max_iter)
    x = copy(x0)
    for _ in 1:max_iter
        Fx = F(x)
        all(isfinite, Fx) || return x, false
        if norm(Fx) < _newton_convergence_threshold(x, tol)
            return x, true
        end
        J = ForwardDiff.jacobian(F, x)
        all(isfinite, J) || return x, false
        cnd = cond(J)
        if !isfinite(cnd) || cnd > 1e15
            return x, false
        end
        x = x .- J \ Fx
    end
    return x, norm(F(x)) < _newton_convergence_threshold(x, tol)
end

# Integrating a flow from a state far outside the search box can take minutes.
_far_from_box(point, lo, hi) = any(@. abs(point - (lo + hi) / 2) > 100 * max(hi - lo, 1))

function _newton_fd(F, x0, tol, max_iter, fd_step; stop=Returns(false))
    x = copy(x0)
    for _ in 1:max_iter
        Fx = F(x)
        all(isfinite, Fx) || return x, false
        if norm(Fx) < _newton_convergence_threshold(x, tol)
            return x, true
        end
        J = _fd_jacobian(F, x, fd_step)
        all(isfinite, J) || return x, false
        cnd = cond(J)
        if !isfinite(cnd) || cnd > 1e15
            return x, false
        end
        x = x .- J \ Fx
        stop(x) && return x, false
    end
    return x, norm(F(x)) < _newton_convergence_threshold(x, tol)
end

function _is_true_period(map_step, point, period, tol)
    if period == 1
        return true
    end
    next_point = copy(point)
    for _ in 1:(period - 1)
        next_point = map_step(next_point)
        if norm(next_point .- point) < tol
            return false
        end
    end
    return true
end

function _iterate_map(map_step, point, period)
    next_point = copy(point)
    for _ in 1:period
        next_point = map_step(next_point)
    end
    return next_point
end

# Newton can leave the search box and converge to an unrelated orbit far away, such as the escape orbit of the
# Rössler system at large z.
function _within_search_box(point::AbstractVector, lo::AbstractVector, hi::AbstractVector;
                            margin::Float64=0.25)
    length(point) == length(lo) == length(hi) || return false
    for i in eachindex(point)
        span = hi[i] - lo[i]
        slack = max(margin * abs(span), 1e-9)
        if point[i] < lo[i] - slack || point[i] > hi[i] + slack
            return false
        end
    end
    return true
end

function _is_different_regime(map_step, point, found_points, found_periods, tol)
    for (stored_point, stored_period) in zip(found_points, found_periods)
        next_point = copy(stored_point)
        for _ in 1:stored_period
            next_point = map_step(next_point)
            if norm(next_point .- point) < tol
                return false
            end
        end
    end
    return true
end

# Points closer than `limit` count as the same orbit. The error of an orbit is about tol / |1 - μ|, where μ is the
# multiplier closest to 1, and about cbrt(tol) at a bifurcation. Next to a period doubling, the search for period 2 can
# therefore return the period-1 orbit. The term with `norm(point)` keeps the orbits of systems with small states apart.
function _is_new_orbit(map_step, point, period, multipliers, found_points, found_periods, tol)
    gap = minimum(abs(1 - m) for m in multipliers)
    residual = _newton_convergence_threshold(point, tol)
    limit = max(100 * residual, min(100 * residual / gap, 5 * cbrt(residual), 0.05 * norm(point)))
    return _is_true_period(map_step, point, period, limit) &&
           _is_different_regime(map_step, point, found_points, found_periods, limit)
end

# Close to an equilibrium, every point returns to itself within the tolerance and looks like a period-1 orbit. The
# multipliers of the map are not accurate there, so the change over one turn is found from the linearised flow.
function _is_equilibrium(sys::ContinuousODE, params, point, tol)
    residual = _newton_convergence_threshold(point, tol)
    equilibrium = _nearby_equilibrium(sys, params, point, 5 * cbrt(residual))
    isnothing(equilibrium) && return false
    (; offset, jacobian) = equilibrium
    frequency = maximum(abs ∘ imag, eigvals(jacobian))
    change = iszero(frequency) ? offset : exp(2π / frequency * jacobian) * offset .- offset
    return norm(change) <= 2 * residual
end

function _is_unique(point, found_points, tol)
    for fp in found_points
        if norm(point .- fp) < tol
            return false
        end
    end
    return true
end
