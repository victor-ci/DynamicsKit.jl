function _branch_point_state(point)
    coords = Float64[]
    for name in propertynames(point)
        startswith(String(name), "x") || continue
        suffix = tryparse(Int, String(name)[2:end])
        isnothing(suffix) && continue
        push!(coords, Float64(getproperty(point, name)))
    end
    return coords
end

function _branch_point_distance(a, b)
    ax = _branch_point_state(a)
    bx = _branch_point_state(b)
    length(ax) == length(bx) || return Inf
    isempty(ax) && return abs(a.param - b.param)
    return norm(ax .- bx)
end

function _branch_point_coordinate_fields(point)
    fields = Tuple(
        name for name in propertynames(point)
        if startswith(String(name), "x") && !isnothing(tryparse(Int, String(name)[2:end]))
    )
    return sort(collect(fields); by=name -> tryparse(Int, String(name)[2:end]))
end

function _branch_point_with_state(point, state::AbstractVector{<:Real})
    coord_fields = _branch_point_coordinate_fields(point)
    length(coord_fields) == length(state) || return point
    fields = propertynames(point)
    coord_lookup = Dict(field => idx for (idx, field) in pairs(coord_fields))
    values = ntuple(length(fields)) do idx
        field = fields[idx]
        coord_idx = get(coord_lookup, field, 0)
        coord_idx == 0 ? getproperty(point, field) : Float64(state[coord_idx])
    end
    return NamedTuple{fields}(values)
end

function _branch_point_orbit(sys::DiscreteMap,
                             point,
                             period::Int,
                             params::AbstractVector)
    dim = sys.dim
    state = _branch_point_state(point)
    length(state) == dim || return Vector{Vector{Float64}}()
    current = SVector{dim, Float64}(state)
    orbit = Vector{Float64}[]
    for phase in 1:max(period, 1)
        push!(orbit, collect(Float64, current))
        phase == period && continue
        current = sys.f(current, params)
        all(isfinite, current) || return Vector{Vector{Float64}}()
    end
    return orbit
end

function _canonical_orbit_shift(orbit::AbstractVector{<:AbstractVector{<:Real}})
    period = length(orbit)
    period <= 1 && return 0

    # Lexicographic comparison in place, without building the rotated orbits.
    function rotation_precedes(shift_a::Int, shift_b::Int)
        shift_a == shift_b && return false
        for phase in 1:period
            a = orbit[mod1(phase + shift_a, period)]
            b = orbit[mod1(phase + shift_b, period)]
            for k in eachindex(a)
                a[k] < b[k] && return true
                a[k] > b[k] && return false
            end
        end
        return false
    end

    best_shift = 0
    for shift in 1:(period - 1)
        rotation_precedes(shift, best_shift) && (best_shift = shift)
    end
    return best_shift
end

# Records the same phase of a period-N orbit along the whole branch, so that x1, x2, ... do not jump between phases.
function _canonicalize_branch_representatives(sys::DiscreteMap,
                                              branch::BranchResult,
                                              base_params::AbstractVector,
                                              linked_param_indices::Vector{Int})
    branch.period <= 1 && return branch
    points = _branch_points(branch)
    isempty(points) && return branch
    param_index = findfirst(==(branch.param_name), sys.param_names)
    isnothing(param_index) && return branch

    base = collect(Float64, base_params)
    aligned_points = Any[]
    previous_orbit = nothing
    changed = false

    for point in points
        local_params = inject_param(base, param_index, Float64(point.param), linked_param_indices)
        orbit = _branch_point_orbit(sys, point, branch.period, local_params)
        isempty(orbit) && (push!(aligned_points, point); previous_orbit = nothing; continue)
        shift = isnothing(previous_orbit) ? _canonical_orbit_shift(orbit) : _orbit_phase_alignment_shift(previous_orbit, orbit)
        aligned_orbit = shift == 0 ? orbit : [orbit[mod1(idx + shift, length(orbit))] for idx in 1:length(orbit)]
        aligned_point = _branch_point_with_state(point, aligned_orbit[1])
        changed |= aligned_point != point
        push!(aligned_points, aligned_point)
        previous_orbit = aligned_orbit
    end

    special_points = try
        collect(branch.branch.specialpoint)
    catch
        Any[]
    end
    aligned_specials = Any[]
    for point in special_points
        hasproperty(point, :param) || (push!(aligned_specials, point); continue)
        local_params = inject_param(base, param_index, Float64(point.param), linked_param_indices)
        orbit = _branch_point_orbit(sys, point, branch.period, local_params)
        isempty(orbit) && (push!(aligned_specials, point); continue)
        shift = _canonical_orbit_shift(orbit)
        aligned_orbit = shift == 0 ? orbit : [orbit[mod1(idx + shift, length(orbit))] for idx in 1:length(orbit)]
        aligned_point = _branch_point_with_state(point, aligned_orbit[1])
        changed |= aligned_point != point
        push!(aligned_specials, aligned_point)
    end

    changed || return branch
    return BranchResult(
        CombinedBranchResult(Vector{Any}(aligned_points), Vector{Any}(aligned_specials)),
        branch.period,
        branch.system_name,
        branch.param_name,
        branch.timestamp
    )
end

_canonicalize_branch_representatives(::ContinuousODE, branch::BranchResult, _base_params::AbstractVector, _linked_param_indices::Vector{Int}) = branch

# Closure limits for the minimal period, far above the error that Newton leaves at a converged point. The value for
# flows is larger because every return carries integration error.
const _PERIOD_TRIM_PRECISION_DISCRETE = 1e-4
const _PERIOD_TRIM_PRECISION_CONTINUOUS = 1e-3
const _PERIOD_TRIM_PARAM_TOL = 1e-12
# Longer branches of a flow are classified at this many points to limit the integration time.
const _PERIOD_TRIM_MAX_CONTINUOUS_CHECKS = 400

function _set_period_trim_diagnostics!(target::Union{Nothing, Base.RefValue}, diagnostics::Dict{String, Any})
    isnothing(target) || (target[] = diagnostics)
    return nothing
end

function _param_intervals_for_indices(points::AbstractVector, indices::AbstractVector{Int})
    isempty(indices) && return Dict{String, Any}[]
    intervals = Dict{String, Any}[]
    start_idx = first(indices)
    prev_idx = first(indices)
    for idx in Iterators.drop(indices, 1)
        if idx == prev_idx + 1
            prev_idx = idx
            continue
        end
        params = Float64[Float64(points[i].param) for i in start_idx:prev_idx]
        push!(intervals, Dict{String, Any}(
            "indexStart" => start_idx,
            "indexEnd" => prev_idx,
            "paramMin" => minimum(params),
            "paramMax" => maximum(params)
        ))
        start_idx = idx
        prev_idx = idx
    end
    params = Float64[Float64(points[i].param) for i in start_idx:prev_idx]
    push!(intervals, Dict{String, Any}(
        "indexStart" => start_idx,
        "indexEnd" => prev_idx,
        "paramMin" => minimum(params),
        "paramMax" => maximum(params)
    ))
    return intervals
end

function _minimal_period_counts(minimal_periods::AbstractVector{Int}, requested_period::Int)
    counts = Dict{String, Int}()
    for p in minimal_periods
        p == requested_period && continue
        key = string(p)
        counts[key] = get(counts, key, 0) + 1
    end
    return counts
end

function _minimal_period_trim_diagnostics(branch::BranchResult;
                                          reason::AbstractString,
                                          applied::Bool=false,
                                          point_count::Int=length(_branch_points(branch)),
                                          kept_count::Int=point_count,
                                          dropped_count::Int=max(0, point_count - kept_count),
                                          kept_intervals::Vector{Dict{String, Any}}=Dict{String, Any}[],
                                          dropped_intervals::Vector{Dict{String, Any}}=Dict{String, Any}[],
                                          lower_period_counts::Dict{String, Int}=Dict{String, Int}(),
                                          precision::Union{Nothing, Float64}=nothing,
                                          sampled_classification::Bool=false,
                                          evaluated_count::Int=point_count)
    return Dict{String, Any}(
        "requestedPeriod" => branch.period,
        "applied" => applied,
        "reason" => String(reason),
        "pointCount" => point_count,
        "keptCount" => kept_count,
        "droppedCount" => dropped_count,
        "keptIntervals" => kept_intervals,
        "droppedIntervals" => dropped_intervals,
        "lowerPeriods" => lower_period_counts,
        "precision" => precision,
        "sampledClassification" => sampled_classification,
        "evaluatedCount" => evaluated_count
    )
end

function _finalize_minimal_period_trim(sys::DynamicalSystem,
                                       branch::BranchResult,
                                       base_params::AbstractVector,
                                       linked_param_indices::Vector{Int};
                                       trim_to_minimal_period::Bool=false,
                                       on_trim::Union{Nothing, Function}=nothing,
                                       kwargs...)
    if !trim_to_minimal_period
        canonical = _canonicalize_branch_representatives(sys, branch, base_params, linked_param_indices)
        return _branch_with_recomputed_stability(sys, canonical, base_params, linked_param_indices; kwargs...)
    end
    diag_ref = Ref{Any}(nothing)
    trimmed = _trim_branch_to_period(
        sys,
        branch,
        base_params,
        linked_param_indices;
        trim_diagnostics=diag_ref,
        kwargs...
    )
    isnothing(on_trim) || on_trim(diag_ref[])
    if isnothing(trimmed)
        dropped = diag_ref[] isa AbstractDict ? get(diag_ref[], "droppedCount", length(_branch_points(branch))) : length(_branch_points(branch))
        error("Minimal-period trimming removed all $dropped points from the period-$(branch.period) branch of $(branch.system_name); the continued curve is a lower-period alias.")
    end
    canonical = _canonicalize_branch_representatives(sys, trimmed, base_params, linked_param_indices)
    return _branch_with_recomputed_stability(sys, canonical, base_params, linked_param_indices; kwargs...)
end

# Smallest m with f^m(x) ≈ x. A solution of f^N(x) = x can have any divisor of N as its minimal period. Returns
# `period` if nothing closes earlier or the state cannot be judged.
function _orbit_minimal_period(sys::DiscreteMap, state::AbstractVector, params::AbstractVector,
                               period::Int; precision::Float64=_PERIOD_TRIM_PRECISION_DISCRETE)
    period <= 1 && return 1
    length(state) == sys.dim || return period
    x0 = SVector{sys.dim, Float64}(state)
    sv = x0
    base = max(norm(x0), 1.0)
    for m in 1:period
        sv = sys.f(sv, params)
        all(isfinite, sv) || return period
        norm(sv .- x0) < precision * max(base, norm(sv)) && return m
    end
    return period
end

function _orbit_minimal_period(sys::ContinuousODE, state::AbstractVector, params::AbstractVector,
                               period::Int; precision::Float64=_PERIOD_TRIM_PRECISION_CONTINUOUS, solver=Tsit5(),
                               reltol::Float64=1e-8, abstol::Float64=1e-8,
                               min_crossing_time::Float64=1e-6)
    period <= 1 && return 1
    lifted = _lift_section_state(sys.section, state, sys.dim)
    pts = _collect_poincare_points(sys, collect(Float64, params);
                                   initial_point=lifted, crossings=period, transient=0,
                                   solver=solver, reltol=reltol, abstol=abstol,
                                   projected=true, min_crossing_time=min_crossing_time)
    length(pts) < period && return period
    s0 = collect(Float64, state)
    base = max(norm(s0), 1.0)
    for m in 1:period
        pm = collect(Float64, pts[m])
        length(pm) == length(s0) || continue
        norm(pm .- s0) < precision * max(base, norm(pm)) && return m
    end
    return period
end

# Returns `nothing` if no point with minimal period N remains.
function _trim_branch_to_period(sys::DynamicalSystem, branch::BranchResult,
                                base_params::AbstractVector, linked_param_indices::Vector{Int};
                                precision::Union{Nothing, Float64}=nothing,
                                solver=Tsit5(), reltol::Float64=1e-8, abstol::Float64=1e-8,
                                min_crossing_time::Float64=1e-6,
                                trim_diagnostics::Union{Nothing, Base.RefValue}=nothing)
    N = branch.period
    if N <= 1
        _set_period_trim_diagnostics!(
            trim_diagnostics,
            _minimal_period_trim_diagnostics(branch; reason="period_one", applied=false)
        )
        return branch
    end
    pts = _branch_points(branch)
    if isempty(pts)
        _set_period_trim_diagnostics!(
            trim_diagnostics,
            _minimal_period_trim_diagnostics(branch; reason="empty_branch", applied=false, point_count=0, kept_count=0)
        )
        return branch
    end
    # Any other position in the parameter vector would misclassify every point.
    param_index = findfirst(==(branch.param_name), sys.param_names)
    if isnothing(param_index)
        _set_period_trim_diagnostics!(
            trim_diagnostics,
            _minimal_period_trim_diagnostics(branch; reason="missing_parameter_name", applied=false)
        )
        return branch
    end
    base = collect(Float64, base_params)
    tol = isnothing(precision) ?
          (sys isa ContinuousODE ? _PERIOD_TRIM_PRECISION_CONTINUOUS : _PERIOD_TRIM_PRECISION_DISCRETE) :
          precision

    npts = length(pts)
    minimal_periods = fill(N, npts)
    classify(i) = begin
        pt = pts[i]
        p = inject_param(base, param_index, Float64(pt.param), linked_param_indices)
        state = _branch_point_state(pt)
        sys isa ContinuousODE ?
            _orbit_minimal_period(sys, state, p, N; precision=tol, solver=solver,
                                  reltol=reltol, abstol=abstol, min_crossing_time=min_crossing_time) :
            _orbit_minimal_period(sys, state, p, N; precision=tol)
    end

    keep = trues(npts)
    sampled_classification = false
    evaluated_count = npts
    if sys isa ContinuousODE && npts > _PERIOD_TRIM_MAX_CONTINUOUS_CHECKS
        # The other points take the class of the nearest checked point in branch order. The nearest parameter value
        # would be wrong: on a folded branch several orbits share a parameter value and can differ in period.
        check_idx = unique(round.(Int, range(1, npts, length=_PERIOD_TRIM_MAX_CONTINUOUS_CHECKS)))
        checked_periods = Int[classify(i) for i in check_idx]
        checked_is_n = Bool[p == N for p in checked_periods]
        for i in 1:npts
            nearest = argmin(abs.(check_idx .- i))
            keep[i] = checked_is_n[nearest]
            minimal_periods[i] = checked_periods[nearest]
        end
        sampled_classification = true
        evaluated_count = length(check_idx)
    else
        for i in 1:npts
            minimal_periods[i] = classify(i)
            keep[i] = minimal_periods[i] == N
        end
    end

    kept_count = count(keep)
    dropped_count = npts - kept_count
    kept_indices = findall(identity, keep)
    dropped_indices = findall(!, keep)
    diag = _minimal_period_trim_diagnostics(
        branch;
        reason=all(keep) ? "all_kept" : (kept_count == 0 ? "all_dropped" : "trimmed"),
        applied=!all(keep),
        point_count=npts,
        kept_count=kept_count,
        dropped_count=dropped_count,
        kept_intervals=_param_intervals_for_indices(pts, kept_indices),
        dropped_intervals=_param_intervals_for_indices(pts, dropped_indices),
        lower_period_counts=_minimal_period_counts(minimal_periods, N),
        precision=tol,
        sampled_classification=sampled_classification,
        evaluated_count=evaluated_count
    )
    _set_period_trim_diagnostics!(trim_diagnostics, diag)

    all(keep) && return branch
    kept_count == 0 && return nothing

    kept_pts = pts[keep]
    kept_params = Float64[Float64(pt.param) for pt in kept_pts]
    plo, phi = extrema(kept_params)
    special = try
        collect(branch.branch.specialpoint)
    catch
        Any[]
    end
    kept_special = Any[sp for sp in special
                       if hasproperty(sp, :param) && (plo - _PERIOD_TRIM_PARAM_TOL) <= Float64(sp.param) <= (phi + _PERIOD_TRIM_PARAM_TOL)]
    combined = CombinedBranchResult(Vector{Any}(kept_pts), Vector{Any}(kept_special))
    return BranchResult(combined, N, branch.system_name, branch.param_name, branch.timestamp)
end

function _merge_param_intervals(intervals::Vector{Tuple{Float64, Float64}})
    isempty(intervals) && return Tuple{Float64, Float64}[]
    ordered = sort([(min(lo, hi), max(lo, hi)) for (lo, hi) in intervals]; by=first)
    merged = Tuple{Float64, Float64}[ordered[1]]
    for (lo, hi) in Iterators.drop(ordered, 1)
        prev_lo, prev_hi = merged[end]
        if lo <= prev_hi + 100eps(Float64)
            merged[end] = (prev_lo, max(prev_hi, hi))
        else
            push!(merged, (lo, hi))
        end
    end
    return merged
end

function _continuous_branch_refinement_intervals(branch::BranchResult, config::ContinuationConfig;
                                                 gap_factor::Float64=4.0,
                                                 interval_padding_factor::Float64=0.75,
                                                 detect_short_branches::Bool=true,
                                                 short_branch_span_factor::Float64=8.0,
                                                 short_branch_max_points::Int=160,
                                                 short_branch_min_median_gap_factor::Float64=0.3)
    points = _branch_points(branch)
    length(points) < 2 && return Tuple{Float64, Float64}[]

    pars = Float64[pt.param for pt in points]
    gaps = abs.(diff(pars))
    abs_ds = abs(config.ds)
    dsmax_scale = max(abs(config.dsmax), abs_ds, eps(Float64))
    intervals = Tuple{Float64, Float64}[]

    for i in 1:(length(pars) - 1)
        gap = abs(pars[i + 1] - pars[i])
        gap > gap_factor * abs_ds || continue
        pad = interval_padding_factor * gap
        lo = max(config.p_min, min(pars[i], pars[i + 1]) - pad)
        hi = min(config.p_max, max(pars[i], pars[i + 1]) + pad)
        hi > lo && push!(intervals, (lo, hi))
    end

    if detect_short_branches
        span = maximum(pars) - minimum(pars)
        # A short but densely sampled branch is left alone: a new sweep would lose resolution and can run past the
        # range in which the branch exists.
        uniformly_coarse = _diagnostic_median(gaps) >= short_branch_min_median_gap_factor * dsmax_scale
        if span > 0 &&
           span <= short_branch_span_factor * abs_ds &&
           length(points) <= short_branch_max_points &&
           uniformly_coarse
            pad = max(abs_ds, interval_padding_factor * span)
            lo = max(config.p_min, minimum(pars) - pad)
            hi = min(config.p_max, maximum(pars) + pad)
            hi > lo && push!(intervals, (lo, hi))
        end
    end

    return _merge_param_intervals(intervals)
end

function _discrete_branch_refinement_intervals(branch::BranchResult, config::ContinuationConfig;
                                               gap_factor::Float64=2.5,
                                               gap_dsmax_factor::Float64=0.7,
                                               interval_padding_factor::Float64=0.75,
                                               tail_window::Int=6,
                                               detect_short_branches::Bool=true,
                                               short_branch_span_factor::Float64=4.0,
                                               short_branch_max_points::Int=32,
                                               short_branch_min_median_gap_factor::Float64=0.3)
    points = _branch_points(branch)
    length(points) < 2 && return Tuple{Float64, Float64}[]

    pars = Float64[pt.param for pt in points]
    gaps = abs.(diff(pars))
    isempty(gaps) && return Tuple{Float64, Float64}[]

    dsmax_scale = max(abs(config.dsmax), abs(config.ds), eps(Float64))
    reference_gaps = length(gaps) > tail_window ? gaps[1:max(end - tail_window, 1)] : gaps
    typical_gap = max(_diagnostic_median(reference_gaps), abs(config.ds), eps(Float64))
    # Below dsmax, so that the wide gaps left by steps close to dsmax are found.
    max_allowed_gap = max(gap_factor * typical_gap, gap_dsmax_factor * dsmax_scale)
    intervals = Tuple{Float64, Float64}[]

    for i in eachindex(gaps)
        gaps[i] > max_allowed_gap || continue
        pad = max(interval_padding_factor * gaps[i], abs(config.ds))
        lo = max(config.p_min, min(pars[i], pars[i + 1]) - pad)
        hi = min(config.p_max, max(pars[i], pars[i + 1]) + pad)
        hi > lo && push!(intervals, (lo, hi))
    end

    if detect_short_branches
        span = maximum(pars) - minimum(pars)
        max_gap = maximum(gaps)
        # See `_continuous_branch_refinement_intervals`.
        uniformly_coarse = _diagnostic_median(gaps) >= short_branch_min_median_gap_factor * dsmax_scale
        if span > 0 &&
           span <= short_branch_span_factor * dsmax_scale &&
           length(points) <= short_branch_max_points &&
           max_gap >= 0.7 * dsmax_scale &&
           uniformly_coarse
            pad = max(dsmax_scale, interval_padding_factor * span)
            lo = max(config.p_min, minimum(pars) - pad)
            hi = min(config.p_max, maximum(pars) + pad)
            hi > lo && push!(intervals, (lo, hi))
        end
    end

    return _merge_param_intervals(intervals)
end

# Point next to the largest gap in the interval, where new points are needed most. Fewer than two points inside
# define no gap; then the point nearest to the middle is taken.
function _refinement_seed_index(branch::BranchResult, from_param::Float64, to_param::Float64)
    points = _branch_points(branch)
    pars = Float64[pt.param for pt in points]
    lo = min(from_param, to_param)
    hi = max(from_param, to_param)
    in_window = findall(p -> lo - 100eps(Float64) <= p <= hi + 100eps(Float64), pars)

    if length(in_window) >= 2
        sorted_window = sort(in_window; by=i -> pars[i])
        sorted_pars = pars[sorted_window]
        boundaries = Float64[lo, sorted_pars..., hi]
        best_gap_size = -Inf
        best_gap_center = (lo + hi) / 2
        for k in 1:(length(boundaries) - 1)
            gap = boundaries[k + 1] - boundaries[k]
            if gap > best_gap_size
                best_gap_size = gap
                best_gap_center = (boundaries[k + 1] + boundaries[k]) / 2
            end
        end
        local_idx = argmin(abs.(sorted_pars .- best_gap_center))
        return sorted_window[local_idx]
    end

    mid = (lo + hi) / 2
    search_set = isempty(in_window) ? collect(eachindex(pars)) : in_window
    local_idx = argmin(abs.(pars[search_set] .- mid))
    return search_set[local_idx]
end

function _deduplicate_branch_points(points::AbstractVector;
                                    param_tol::Float64=1e-10,
                                    state_tol::Float64=1e-7)
    isempty(points) && return points
    deduped = Any[points[1]]
    for pt in Iterators.drop(points, 1)
        prev = deduped[end]
        if abs(pt.param - prev.param) <= param_tol && _branch_point_distance(pt, prev) <= state_tol
            continue
        end
        push!(deduped, pt)
    end
    return deduped
end

function _contiguous_index_runs(indices::Vector{Int})
    isempty(indices) && return Vector{UnitRange{Int}}()
    sorted_idx = sort(indices)
    runs = UnitRange{Int}[]
    start_idx = sorted_idx[1]
    prev_idx = sorted_idx[1]
    for idx in Iterators.drop(sorted_idx, 1)
        if idx == prev_idx + 1
            prev_idx = idx
            continue
        end
        push!(runs, start_idx:prev_idx)
        start_idx = idx
        prev_idx = idx
    end
    push!(runs, start_idx:prev_idx)
    return runs
end

function _branch_state_scale(points::AbstractVector)
    states = [_branch_point_state(pt) for pt in points]
    nonempty = [state for state in states if !isempty(state)]
    isempty(nonempty) && return 1.0
    dim = minimum(length.(nonempty))
    dim == 0 && return 1.0
    spans = Float64[]
    for j in 1:dim
        vals = Float64[state[j] for state in nonempty if length(state) >= j]
        isempty(vals) && continue
        push!(spans, maximum(vals) - minimum(vals))
    end
    return max(isempty(spans) ? 0.0 : maximum(spans), 1.0)
end

function _branch_point_metric(a, b, param_scale::Float64, state_scale::Float64)
    p_dist = abs(Float64(a.param) - Float64(b.param)) / max(param_scale, eps(Float64))
    s_dist = _branch_point_distance(a, b) / max(state_scale, eps(Float64))
    return hypot(p_dist, s_dist)
end

function _refined_segment_run_score(points::AbstractVector,
                                    segment_points::AbstractVector,
                                    run::UnitRange{Int},
                                    param_scale::Float64,
                                    state_scale::Float64)
    isempty(segment_points) && return Inf
    samples = unique(round.(Int, range(1, length(segment_points), length=min(5, length(segment_points)))))
    isempty(samples) && return Inf
    total = 0.0
    for sample_idx in samples
        seg_pt = segment_points[sample_idx]
        total += minimum(_branch_point_metric(seg_pt, points[i], param_scale, state_scale) for i in run)
    end
    return total / length(samples)
end

function _orient_refined_segment(points::AbstractVector,
                                 segment_points::AbstractVector,
                                 replace_run::UnitRange{Int},
                                 param_scale::Float64,
                                 state_scale::Float64)
    length(segment_points) <= 1 && return segment_points
    first_original = points[first(replace_run)]
    last_original = points[last(replace_run)]
    forward_score = _branch_point_metric(segment_points[1], first_original, param_scale, state_scale) +
                    _branch_point_metric(segment_points[end], last_original, param_scale, state_scale)
    reverse_score = _branch_point_metric(segment_points[end], first_original, param_scale, state_scale) +
                    _branch_point_metric(segment_points[1], last_original, param_scale, state_scale)
    return reverse_score < forward_score ? reverse(segment_points) : segment_points
end

function _splice_refined_segment_points(points::AbstractVector,
                                        segment_points::AbstractVector;
                                        param_tol::Float64=1e-10,
                                        state_tol::Float64=1e-7)
    isempty(segment_points) && return points
    isempty(points) && return segment_points

    segment_params = Float64[Float64(pt.param) for pt in segment_points]
    lo, hi = extrema(segment_params)
    param_scale = max(maximum(Float64[Float64(pt.param) for pt in vcat(points, segment_points)]) -
                      minimum(Float64[Float64(pt.param) for pt in vcat(points, segment_points)]), abs(hi - lo), 1.0)
    state_scale = _branch_state_scale(vcat(points, segment_points))
    candidate_indices = Int[i for i in eachindex(points) if lo - param_tol <= Float64(points[i].param) <= hi + param_tol]
    runs = _contiguous_index_runs(candidate_indices)

    if !isempty(runs)
        scores = Float64[_refined_segment_run_score(points, segment_points, run, param_scale, state_scale) for run in runs]
        run = runs[argmin(scores)]
        ordered_segment = _orient_refined_segment(points, segment_points, run, param_scale, state_scale)
        merged = Any[
            points[1:(first(run) - 1)]...,
            ordered_segment...,
            points[(last(run) + 1):end]...
        ]
        return _deduplicate_branch_points(merged; param_tol=param_tol, state_tol=state_tol)
    end

    first_idx = argmin(_branch_point_metric(segment_points[1], pt, param_scale, state_scale) for pt in points)
    last_idx = argmin(_branch_point_metric(segment_points[end], pt, param_scale, state_scale) for pt in points)
    insert_after = min(first_idx, last_idx)
    replace_run = min(first_idx, last_idx):max(first_idx, last_idx)
    ordered_segment = _orient_refined_segment(points, segment_points, replace_run, param_scale, state_scale)
    merged = Any[
        points[1:insert_after]...,
        ordered_segment...,
        points[(insert_after + 1):end]...
    ]
    return _deduplicate_branch_points(merged; param_tol=param_tol, state_tol=state_tol)
end

function _splice_refined_branches(original::BranchResult,
                                  refined_segments::Vector{BranchResult};
                                  param_tol::Float64=1e-10,
                                  state_tol::Float64=1e-7)
    isempty(refined_segments) && return original
    special_points = Any[]
    merged_points = _branch_points(original)

    for segment in refined_segments
        pts = _branch_points(segment)
        isempty(pts) && continue
        merged_points = _splice_refined_segment_points(
            merged_points,
            Vector{Any}(pts);
            param_tol=param_tol,
            state_tol=state_tol
        )
        append!(special_points, segment.branch.specialpoint)
    end

    merged_specials = vcat(original.branch.specialpoint, special_points)
    merged_branch = CombinedBranchResult(merged_points, merged_specials)
    return BranchResult(merged_branch, original.period, original.system_name, original.param_name, now())
end

_splice_refined_continuous_branches(original::BranchResult,
                                    refined_segments::Vector{BranchResult};
                                    param_tol::Float64=1e-10,
                                    state_tol::Float64=1e-7) =
    _splice_refined_branches(original, refined_segments; param_tol=param_tol, state_tol=state_tol)

"""
    refine_branch(sys, original::BranchResult, config::RefinementConfig; kwargs...) -> BranchResult

Repeat the continuation of `original` between `config.from_param` and `config.to_param` with the step sizes of
`config`.

The result contains only the new branch in this interval; `auto_refine_branch` also inserts it into the original.
A map starts at `from_param`, a flow at a recorded point next to the widest gap in the interval. Pass the `params`
and `linked_param_indices` used for `original`, because a `BranchResult` does not store them.
"""
function refine_branch(sys::ContinuousODE, original::BranchResult, config::RefinementConfig;
                       params::Vector{Float64}=Float64[],
                       linked_param_indices::Vector{Int}=Int[],
                       record::Union{Nothing, Function}=nothing,
                       search_min::Union{Nothing, AbstractVector}=nothing,
                       search_max::Union{Nothing, AbstractVector}=nothing,
                       n_initial::Int=12,
                       tol::Float64=1e-8,
                       max_iter::Int=40,
                       fd_step::Float64=1e-6,
                       solver=Tsit5(),
                       reltol::Float64=1e-8,
                       abstol::Float64=1e-8,
                       tmax::Union{Nothing, Float64}=nothing,
                       min_crossing_time::Float64=1e-6,
                       reseed::ReseedConfig=ReseedConfig(),
                       on_reseed::Union{Nothing, Function}=nothing)
    points = _branch_points(original)
    isempty(points) && error("Cannot refine an empty branch.")

    param_index = something(findfirst(==(original.param_name), sys.param_names), 1)
    seed_idx = _refinement_seed_index(original, config.from_param, config.to_param)
    seed_point = _branch_point_state(points[seed_idx])
    seed_param = Float64(points[seed_idx].param)
    base_params = _resolve_continuous_params(sys, params)
    local_params = inject_param(base_params, param_index, seed_param, linked_param_indices)

    local_config = ContinuationConfig(
        p_min=min(config.from_param, config.to_param),
        p_max=max(config.from_param, config.to_param),
        ds=sign(config.to_param - config.from_param) == 0 ? config.ds : sign(config.to_param - config.from_param) * abs(config.ds),
        dsmax=config.dsmax,
        dsmin=config.dsmin,
        max_steps=config.max_steps,
        newton_tol=config.newton_tol,
        newton_max_iter=config.newton_max_iter,
        detect_bifurcation=config.detect_bifurcation,
        param_index=param_index,
        linked_param_indices=copy(linked_param_indices),
        a=config.a,
        detect_fold=config.detect_fold,
        save_sol_every_step=config.save_sol_every_step,
        ode_jacobian_method=config.ode_jacobian_method
    )

    return continuation_branch(
        sys,
        local_config,
        original.period;
        initial_point=seed_point,
        params=local_params,
        record=record,
        search_min=search_min,
        search_max=search_max,
        n_initial=n_initial,
        tol=tol,
        max_iter=max_iter,
        fd_step=fd_step,
        solver=solver,
        reltol=reltol,
        abstol=abstol,
        tmax=tmax,
        min_crossing_time=min_crossing_time,
        reseed=reseed,
        on_reseed=on_reseed
    )
end

"""
    auto_refine_branch(sys, original::BranchResult, base_config::ContinuationConfig; kwargs...) -> BranchResult

Find parts of a branch with too few points, repeat the continuation there with smaller steps and insert the new
points.

A part is repeated if the parameter gap between two points exceeds a limit: `gap_factor` times `ds` for a flow,
and for a map `gap_factor` times the median gap, but at least `0.7 dsmax`. With `detect_short_branches`, short
branches with wide gaps throughout are repeated as a whole. Each of up to `max_passes` passes divides the steps by
`refine_factor`. An interval in which the continuation fails raises an error. Pass the `params` used for
`original`.
"""
function auto_refine_branch(sys::ContinuousODE, original::BranchResult, base_config::ContinuationConfig;
                            params::Vector{Float64}=Float64[],
                            linked_param_indices::Vector{Int}=copy(base_config.linked_param_indices),
                            record::Union{Nothing, Function}=nothing,
                            search_min::Union{Nothing, AbstractVector}=nothing,
                            search_max::Union{Nothing, AbstractVector}=nothing,
                            n_initial::Int=12,
                            tol::Float64=1e-8,
                            max_iter::Int=40,
                            fd_step::Float64=1e-6,
                            solver=Tsit5(),
                            reltol::Float64=1e-8,
                            abstol::Float64=1e-8,
                            tmax::Union{Nothing, Float64}=nothing,
                            min_crossing_time::Float64=1e-6,
                            max_passes::Int=1,
                            refine_factor::Float64=4.0,
                            gap_factor::Float64=4.0,
                            interval_padding_factor::Float64=0.75,
                            detect_short_branches::Bool=true,
                            short_branch_span_factor::Float64=8.0,
                            short_branch_max_points::Int=160,
                            reseed::ReseedConfig=ReseedConfig(),
                            on_reseed::Union{Nothing, Function}=nothing)
    refined = original
    current_config = base_config

    for _ in 1:max_passes
        intervals = _continuous_branch_refinement_intervals(
            refined,
            current_config;
            gap_factor=gap_factor,
            interval_padding_factor=interval_padding_factor,
            detect_short_branches=detect_short_branches,
            short_branch_span_factor=short_branch_span_factor,
            short_branch_max_points=short_branch_max_points
        )
        isempty(intervals) && break

        refined_segments = BranchResult[]
        for (from_param, to_param) in intervals
            local_refine = RefinementConfig(
                from_param=from_param,
                to_param=to_param,
                ds=abs(current_config.ds) / refine_factor,
                dsmax=max(abs(current_config.ds) / refine_factor, current_config.dsmax / refine_factor),
                dsmin=min(current_config.dsmin, abs(current_config.ds) / refine_factor^3),
                max_steps=max(current_config.max_steps, ceil(Int, current_config.max_steps * refine_factor)),
                newton_tol=current_config.newton_tol,
                newton_max_iter=max(current_config.newton_max_iter, 30),
                detect_bifurcation=current_config.detect_bifurcation,
                a=current_config.a,
                detect_fold=current_config.detect_fold,
                save_sol_every_step=current_config.save_sol_every_step,
                ode_jacobian_method=current_config.ode_jacobian_method
            )
            push!(refined_segments, refine_branch(
                sys,
                refined,
                local_refine;
                params=params,
                linked_param_indices=linked_param_indices,
                record=record,
                search_min=search_min,
                search_max=search_max,
                n_initial=n_initial,
                tol=tol,
                max_iter=max_iter,
                fd_step=fd_step,
                solver=solver,
                reltol=reltol,
                abstol=abstol,
                tmax=tmax,
                min_crossing_time=min_crossing_time,
                reseed=reseed,
                on_reseed=on_reseed
            ))
        end

        refined = _splice_refined_branches(refined, refined_segments)
        base_params = _resolve_continuous_params(sys, params)
        refined = _branch_with_recomputed_stability(
            sys,
            refined,
            base_params,
            linked_param_indices;
            fd_step=fd_step,
            solver=solver,
            reltol=reltol,
            abstol=abstol,
            tmax=tmax,
            ode_jacobian_method=current_config.ode_jacobian_method,
            min_crossing_time=min_crossing_time
        )
        current_config = ContinuationConfig(
            p_min=current_config.p_min,
            p_max=current_config.p_max,
            ds=abs(current_config.ds) / refine_factor,
            dsmax=max(abs(current_config.ds) / refine_factor, current_config.dsmax / refine_factor),
            dsmin=min(current_config.dsmin, abs(current_config.ds) / refine_factor^3),
            max_steps=max(current_config.max_steps, ceil(Int, current_config.max_steps * refine_factor)),
            newton_tol=current_config.newton_tol,
            newton_max_iter=current_config.newton_max_iter,
            detect_bifurcation=current_config.detect_bifurcation,
            param_index=current_config.param_index,
            linked_param_indices=copy(current_config.linked_param_indices),
            ode_jacobian_method=current_config.ode_jacobian_method
        )
    end

    return refined
end

function auto_refine_branch(sys::DiscreteMap, original::BranchResult, base_config::ContinuationConfig;
                            params::Vector{Float64}=Float64[],
                            linked_param_indices::Vector{Int}=copy(base_config.linked_param_indices),
                            fd_step::Float64=1e-6,
                            solver=nothing,
                            reltol::Float64=1e-8,
                            abstol::Float64=1e-8,
                            tmax::Union{Nothing, Float64}=nothing,
                            min_crossing_time::Float64=1e-6,
                            max_passes::Int=1,
                            refine_factor::Float64=4.0,
                            gap_factor::Float64=2.5,
                            interval_padding_factor::Float64=0.75,
                            tail_window::Int=6,
                            detect_short_branches::Bool=true,
                            short_branch_span_factor::Float64=4.0,
                            short_branch_max_points::Int=32,
                            reseed::ReseedConfig=ReseedConfig(),
                            on_reseed::Union{Nothing, Function}=nothing)
    refined = original
    current_config = base_config
    base = isempty(params) ? Float64[] : collect(Float64, params)

    for _ in 1:max_passes
        intervals = _discrete_branch_refinement_intervals(
            refined,
            current_config;
            gap_factor=gap_factor,
            interval_padding_factor=interval_padding_factor,
            tail_window=tail_window,
            detect_short_branches=detect_short_branches,
            short_branch_span_factor=short_branch_span_factor,
            short_branch_max_points=short_branch_max_points
        )
        isempty(intervals) && break

        refined_segments = BranchResult[]
        for (from_param, to_param) in intervals
            local_refine = RefinementConfig(
                from_param=from_param,
                to_param=to_param,
                ds=abs(current_config.ds) / refine_factor,
                dsmax=max(abs(current_config.ds) / refine_factor, current_config.dsmax / refine_factor),
                dsmin=min(current_config.dsmin, abs(current_config.ds) / refine_factor^3),
                max_steps=max(current_config.max_steps, ceil(Int, current_config.max_steps * refine_factor)),
                newton_tol=current_config.newton_tol,
                newton_max_iter=current_config.newton_max_iter,
                detect_bifurcation=current_config.detect_bifurcation,
                a=current_config.a,
                detect_fold=current_config.detect_fold,
                save_sol_every_step=current_config.save_sol_every_step,
                ode_jacobian_method=current_config.ode_jacobian_method
            )
            push!(refined_segments, refine_branch(
                sys,
                refined,
                local_refine;
                params=base,
                linked_param_indices=linked_param_indices,
                reseed=reseed,
                on_reseed=on_reseed
            ))
        end

        refined = _splice_refined_branches(refined, refined_segments)
        refined = _canonicalize_branch_representatives(sys, refined, base, linked_param_indices)
        refined = _branch_with_recomputed_stability(
            sys,
            refined,
            base,
            linked_param_indices;
            fd_step=fd_step,
            solver=solver,
            reltol=reltol,
            abstol=abstol,
            tmax=tmax,
            ode_jacobian_method=current_config.ode_jacobian_method,
            min_crossing_time=min_crossing_time
        )
        current_config = ContinuationConfig(
            p_min=current_config.p_min,
            p_max=current_config.p_max,
            ds=abs(current_config.ds) / refine_factor,
            dsmax=max(abs(current_config.ds) / refine_factor, current_config.dsmax / refine_factor),
            dsmin=min(current_config.dsmin, abs(current_config.ds) / refine_factor^3),
            max_steps=max(current_config.max_steps, ceil(Int, current_config.max_steps * refine_factor)),
            newton_tol=current_config.newton_tol,
            newton_max_iter=current_config.newton_max_iter,
            detect_bifurcation=current_config.detect_bifurcation,
            param_index=current_config.param_index,
            linked_param_indices=copy(current_config.linked_param_indices),
            a=current_config.a,
            detect_fold=current_config.detect_fold,
            save_sol_every_step=current_config.save_sol_every_step,
            ode_jacobian_method=current_config.ode_jacobian_method
        )
    end

    return refined
end

function refine_branch(sys::DiscreteMap, original::BranchResult, config::RefinementConfig;
                       params::Vector{Float64}=[1.0],
                       linked_param_indices::Vector{Int}=Int[],
                       reseed::ReseedConfig=ReseedConfig(),
                       on_reseed::Union{Nothing, Function}=nothing)
    period = original.period
    branch = original.branch
    param_index = something(findfirst(==(original.param_name), sys.param_names), 1)

    branch_points = collect(branch.branch)
    all_pars = [pt.param for pt in branch_points]
    all_x1 = [getproperty(pt, :x1) for pt in branch_points]

    from_p = min(config.from_param, config.to_param)
    to_p = max(config.from_param, config.to_param)
    start_param = clamp(config.from_param, from_p, to_p)

    # `from_param` may be the upper end of the interval; the branch then runs to lower parameters.
    before_idx = findlast(p -> p <= start_param, all_pars)
    after_idx = findfirst(p -> p >= start_param, all_pars)

    if isnothing(before_idx) && isnothing(after_idx)
        error("Refinement interval [$from_p, $to_p] has no overlap with branch parameter range [$(minimum(all_pars)), $(maximum(all_pars))]")
    end

    hint_idx = isnothing(before_idx) ? after_idx : before_idx

    dim = sys.dim

    F_start = (x) -> begin
        pv = inject_param(params, param_index, start_param, linked_param_indices)
        sv = SVector{dim}(x)
        for _ in 1:period
            sv = sys.f(sv, pv)
        end
        Array(sv) .- x
    end
    # All coordinates are needed: with zeros beyond x1, Newton can fail even well inside the branch.
    hint_state = _branch_point_state(branch_points[hint_idx])
    x1_hint = isempty(hint_state) ? all_x1[hint_idx] : hint_state[1]
    x0_guess = zeros(dim)
    if isempty(hint_state)
        x0_guess[1] = x1_hint
    else
        @inbounds for d in 1:min(length(hint_state), dim)
            x0_guess[d] = hint_state[d]
        end
    end

    x0, converged = _newton_for_refine(F_start, x0_guess, 1e-10, 50)
    if !converged
        for scale in [0.3, 0.1, -0.3, 0.5, -0.5]
            x0_guess2 = copy(x0_guess)
            for d in 2:dim
                x0_guess2[d] = abs(x0_guess[d]) > 1e-9 ? x0_guess[d] * (1 + scale) : x1_hint * scale
            end
            x0, converged = _newton_for_refine(F_start, x0_guess2, 1e-10, 50)
            converged && break
        end
    end
    if !converged
        error("Could not find fixed point at start of refinement interval (param=$start_param)")
    end

    if period == 1
        F = (x, p) -> begin
            pv = inject_param(params, param_index, p.p, linked_param_indices)
            Array(sys.f(SVector{dim}(x), pv)) .- x
        end
    else
        F = (x, p) -> begin
            pv = inject_param(params, param_index, p.p, linked_param_indices)
            sv = SVector{dim}(x)
            for _ in 1:period
                sv = sys.f(sv, pv)
            end
            Array(sv) .- x
        end
    end

    local_config = ContinuationConfig(
        p_min=from_p, p_max=to_p,
        ds=sign(config.to_param - config.from_param) == 0 ? config.ds : sign(config.to_param - config.from_param) * abs(config.ds),
        dsmax=config.dsmax, dsmin=config.dsmin,
        max_steps=config.max_steps,
        newton_tol=config.newton_tol, newton_max_iter=config.newton_max_iter,
        detect_bifurcation=config.detect_bifurcation,
        param_index=param_index,
        linked_param_indices=copy(linked_param_indices),
        a=config.a, detect_fold=config.detect_fold,
        save_sol_every_step=config.save_sol_every_step
    )
    # The continuation starts at the parameter value found in `local_params`.
    local_params = inject_param(params, param_index, start_param, linked_param_indices)

    branch = _run_discrete_continuation(sys, local_config, period, x0, F, _default_record,
                                        local_params, reseed, on_reseed)
    return _finalize_minimal_period_trim(
        sys,
        branch,
        local_params,
        linked_param_indices;
        trim_to_minimal_period=false
    )
end

function _newton_for_refine(F, x0, tol, max_iter)
    x = copy(x0)
    for _ in 1:max_iter
        Fx = F(x)
        if norm(Fx) < tol
            return x, true
        end
        J = ForwardDiff.jacobian(F, x)
        cnd = cond(J)
        if !isfinite(cnd) || cnd > 1e15
            return x, false
        end
        x = x .- J \ Fx
    end
    return x, norm(F(x)) < tol
end
