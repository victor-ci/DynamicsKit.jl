# Automatic continuation atlas: result types, cache, budgets and configuration.

"""
    AtlasReconSample

Orbit sampled at one parameter value by the reconnaissance sweep of `continuation_atlas`.

# Fields
- `param`: parameter value.
- `classification`, `best_period`: `:periodic` with the period, or `:nonperiodic` or `:insufficient` (no points)
  with period `0`.
- `confidence`: 1 for an orbit that closes exactly, falling to 0 at the closure tolerance; 0 if not periodic.
- `closure_errors`: mean distance between points `T` steps apart, for `T = 1, 2, ...`; `Inf` if there are too few
  points.
- `support_points`: the sampled points.
- `orbit_center`, `orbit_span`: their mean and their extent in each coordinate.
- `diagnostics`: closure tolerance, origin of the sample and further details.
"""
struct AtlasReconSample
    param::Float64
    classification::Symbol
    best_period::Int
    confidence::Float64
    closure_errors::Vector{Float64}
    support_points::Vector{Vector{Float64}}
    orbit_center::Vector{Float64}
    orbit_span::Vector{Float64}
    diagnostics::Dict{String, Any}
end

"""
    AtlasWindow

Parameter interval in which `continuation_atlas` expects an orbit of one period.

# Fields
- `id`, `period`, `param_min`, `param_max`: name, period and interval.
- `support`: number of samples that show the period.
- `mean_confidence`: mean confidence of these samples, shrunk towards 0.5 if there are few.
- `classification`: `:periodic`, or `:probe_hidden_period` if the period closes in samples classified otherwise.
- `sample_indices`: positions in `AtlasResult.recon_samples`.
- `priority_score`: windows with a higher score are searched first.
- `status`: `:recovered` (branches cover at least `coverage_threshold` of the window), `:partial`, `:failed` (no
  coverage) or `:unattempted` (not searched, because a budget was spent or `max_total_windows` was reached).
- `diagnostics`: search attempts and coverage.
"""
struct AtlasWindow
    id::String
    period::Int
    param_min::Float64
    param_max::Float64
    support::Int
    mean_confidence::Float64
    classification::Symbol
    sample_indices::Vector{Int}
    priority_score::Float64
    status::Symbol
    diagnostics::Dict{String, Any}
end

"""
    AtlasBranchRecord

Continuation branch found by `continuation_atlas`, with its origin.

`coverage_score` is the fraction of the window `window_id` covered by the branch, multiplied by its agreement with
the sampled orbits (both 0 to 1). `seed_param` is the parameter value at which the continuation started.
"""
struct AtlasBranchRecord
    id::String
    branch::BranchResult
    seed_param::Float64
    window_id::String
    coverage_score::Float64
    param_min::Float64
    param_max::Float64
    diagnostics::Dict{String, Any}
end

"""
    AtlasGap

Part of an `AtlasWindow` for which `continuation_atlas` found no sufficient branch.

# Fields
- `id`, `period`, `param_min`, `param_max`: name, period and interval.
- `confidence`: `mean_confidence` of the window in which the gap lies.
- `reason`: `:insufficient_coverage` (branches found, but not for this part), `:skeleton_failed` (no periodic orbit
  found), `:continuation_failed` (no branch found from it), `:period_trimmed` (only orbits of a smaller period),
  `:no_seed` (no sample to start from), `:low_confidence` (a finer sweep did not show the period) or
  `:budget_exhausted` (not searched further, because a budget was spent or `max_total_windows` was reached). If the
  attempts of one search failed at different steps, the reason is that of the attempt that progressed furthest.
- `depth`: number of refinements that led to this gap.
- `retryable`: whether the run could still refine the gap.
- `diagnostics`: window and search attempts.
"""
struct AtlasGap
    id::String
    period::Int
    param_min::Float64
    param_max::Float64
    confidence::Float64
    reason::Symbol
    depth::Int
    retryable::Bool
    diagnostics::Dict{String, Any}
end

"""
    AtlasResult

Result of `continuation_atlas`.

`windows` lists the intervals searched, `branch_records` the branches found in them and `gaps` the parts left
without a sufficient branch. `coverage_summary` counts the windows by outcome. `diagnostics["reproducible"]` is
`false` if the time budget cut the search.

Windows beyond `max_total_windows` are kept as `:unattempted`, each with a gap.
`diagnostics["workBudgetExceeded"]` is then `true`, as it is when `max_recovery_attempts` is spent. If the calibration
of the closure tolerance was refused, no window is searched; see `diagnostics["reconCalibration"]`.
"""
struct AtlasResult
    brute_force::BruteForceResult
    recon_samples::Vector{AtlasReconSample}
    windows::Vector{AtlasWindow}
    branch_records::Vector{AtlasBranchRecord}
    gaps::Vector{AtlasGap}
    coverage_summary::Dict{String, Any}
    system_name::String
    param_name::Symbol
    timestamp::DateTime
    diagnostics::Dict{String, Any}
end

const _AtlasSeedEntry = NamedTuple{(:param, :point, :stamp), Tuple{Float64, Vector{Float64}, Int}}
const _AtlasSeedCache = Dict{Int, Vector{_AtlasSeedEntry}}

"""
    atlas_branches(result::AtlasResult) -> Vector{BranchResult}

The branches of `result.branch_records`.
"""
atlas_branches(result::AtlasResult) = [record.branch for record in result.branch_records]

function _atlas_log!(log::Union{Nothing, Function}, message::AbstractString)
    isnothing(log) || log(String(message))
    return nothing
end

function _atlas_with_diagnostics(result::AtlasResult, updates::AbstractDict{<:AbstractString, <:Any})
    return AtlasResult(
        result.brute_force,
        result.recon_samples,
        result.windows,
        result.branch_records,
        result.gaps,
        result.coverage_summary,
        result.system_name,
        result.param_name,
        result.timestamp,
        merge(copy(result.diagnostics), Dict{String, Any}(String(k) => _plain(v) for (k, v) in pairs(updates)))
    )
end

function _atlas_cache_path(cache_file::Union{Nothing, AbstractString})
    isnothing(cache_file) && return nothing
    path = String(cache_file)
    isempty(path) && return nothing
    return path
end

function _load_cached_atlas_result(cache_path::String;
                                   cache_key::Union{Nothing, AbstractString}=nothing,
                                   log::Union{Nothing, Function}=nothing)
    payload = JLD2.load(cache_path)
    brute_force_data = get(payload, "brute_force", nothing)
    atlas_data = get(payload, "atlas_result", nothing)
    brute_force_data isa AbstractDict || error("Atlas cache file '$cache_path' does not contain a serialized brute-force payload.")
    atlas_data isa AbstractDict || error("Atlas cache file '$cache_path' does not contain a serialized atlas payload.")
    brute_force = _deserialize_bruteforce_result(_jsonish_dict(brute_force_data))
    result = _deserialize_atlas_result(_jsonish_dict(atlas_data); brute_force=brute_force)
    metadata = _jsonish_dict(get(payload, "metadata", Dict{String, Any}()))
    stored_version = get(metadata, "libraryVersion", nothing)
    stored_version == _library_version() || error(
        "Atlas cache '$cache_path' was written by $(isnothing(stored_version) ? "an unknown DynamicsKit version" : "DynamicsKit $stored_version"); this is $(_library_version()).")
    requested_key = isnothing(cache_key) ? nothing : String(cache_key)
    stored_key = get(metadata, "cacheKey", get(result.diagnostics, "cacheKey", nothing))
    if !isnothing(requested_key) && !isnothing(stored_key) && String(stored_key) != requested_key
        error("Atlas cache key mismatch for '$cache_path': expected '$requested_key', found '$(stored_key)'.")
    end
    _atlas_log!(log, "Atlas cache hit: loaded cached result from '$cache_path'.")
    return _atlas_with_diagnostics(result, Dict(
        "cacheEnabled" => true,
        "cacheKey" => requested_key,
        "cacheFile" => cache_path,
        "cacheHit" => true,
        "cacheLoadedAt" => string(now())
    ))
end

function _store_cached_atlas_result(result::AtlasResult,
                                    cache_path::String;
                                    cache_key::Union{Nothing, AbstractString}=nothing,
                                    log::Union{Nothing, Function}=nothing)
    dir = dirname(cache_path)
    !isempty(dir) && !isdir(dir) && mkpath(dir)
    metadata = Dict(
        "cacheKey" => isnothing(cache_key) ? nothing : String(cache_key),
        "libraryVersion" => _library_version(),
        "cachedAt" => string(now()),
        "systemName" => result.system_name,
        "paramName" => String(result.param_name),
        "windowCount" => length(result.windows),
        "branchCount" => length(result.branch_records),
        "gapCount" => length(result.gaps)
    )
    jldsave(
        cache_path;
        brute_force=_serialize_bruteforce_result(result.brute_force),
        atlas_result=_serialize_atlas_result(result),
        metadata=metadata
    )
    _atlas_log!(log, "Atlas cache store: wrote result to '$cache_path'.")
    return cache_path
end

_atlas_elapsed_seconds(started_at::Float64) = max(0.0, time() - started_at)

function _atlas_time_budget_exhausted(config::AtlasConfig, started_at::Float64)
    isnothing(config.time_budget_s) && return false
    return _atlas_elapsed_seconds(started_at) >= config.time_budget_s
end

# One attempt is one search for the branches of a window, from the reconnaissance or from a refinement. Attempts are
# counted in the serial order of the run, so the limit stops it at the same point on every machine. The `refused`
# flags are set only if a search was left out.
mutable struct _AtlasBudget
    started_at::Float64
    attempts::Int
    work_refused::Bool
    time_refused::Bool
end
_AtlasBudget(started_at::Float64=time()) = _AtlasBudget(started_at, 0, false, false)

_atlas_elapsed_seconds(budget::_AtlasBudget) = _atlas_elapsed_seconds(budget.started_at)
_atlas_time_budget_exhausted(config::AtlasConfig, budget::_AtlasBudget) =
    _atlas_time_budget_exhausted(config, budget.started_at)

function _atlas_work_budget_exhausted(config::AtlasConfig, budget::_AtlasBudget)
    isnothing(config.max_recovery_attempts) && return false
    return budget.attempts >= config.max_recovery_attempts
end

function _atlas_budget_refusal!(config::AtlasConfig, budget::_AtlasBudget)
    if _atlas_time_budget_exhausted(config, budget)
        budget.time_refused = true
        return :time_budget
    elseif _atlas_work_budget_exhausted(config, budget)
        budget.work_refused = true
        return :work_budget
    end
    return nothing
end

function _atlas_take_attempt!(config::AtlasConfig, budget::_AtlasBudget, window_index::Int)
    if window_index > config.max_total_windows
        budget.work_refused = true
        return :window_limit
    end
    refusal = _atlas_budget_refusal!(config, budget)
    isnothing(refusal) && (budget.attempts += 1)
    return refusal
end

function _atlas_next_id!(counter::Base.RefValue{Int}, prefix::AbstractString)
    id = "$(prefix)-$(counter[])"
    counter[] += 1
    return id
end

_atlas_interval_span(param_min::Float64, param_max::Float64) = max(abs(param_max - param_min), eps(Float64))

function _atlas_requested_periods(config::AtlasConfig)
    periods = isempty(config.periods) ? collect(1:max(config.max_period, 1)) : sort(unique(filter(>(0), config.periods)))
    isempty(periods) && error("AtlasConfig must target at least one positive period.")
    return periods
end

function _atlas_bruteforce_config(config::AtlasConfig, periods::AbstractVector{Int})
    !isnothing(config.brute_force) && return config.brute_force
    error("AtlasConfig.brute_force must be provided in the current continuation_atlas implementation.")
end

function _atlas_continuation_config(config::AtlasConfig, bf_config::BruteForceConfig)
    if !isnothing(config.continuation)
        return config.continuation
    end
    return ContinuationConfig(
        p_min=bf_config.param_min,
        p_max=bf_config.param_max,
        param_index=bf_config.param_index,
        linked_param_indices=copy(bf_config.linked_param_indices)
    )
end

function _atlas_base_params(sys::DynamicalSystem,
                            params::Vector{Float64},
                            bf_config::BruteForceConfig,
                            cont_config::ContinuationConfig)
    required_len = maximum(vcat(
        [bf_config.param_index, cont_config.param_index, 1],
        bf_config.linked_param_indices,
        cont_config.linked_param_indices,
        sys isa ContinuousODE ? [length(sys.default_params)] : Int[],
        [length(params), length(bf_config.fixed_params)]
    ))
    base = if !isempty(params)
        copy(params)
    elseif !isempty(bf_config.fixed_params)
        copy(bf_config.fixed_params)
    elseif sys isa ContinuousODE && !isempty(sys.default_params)
        copy(sys.default_params)
    else
        zeros(Float64, required_len)
    end
    if length(base) < required_len
        old_len = length(base)
        resize!(base, required_len)
        fill!(@view(base[(old_len + 1):required_len]), 0.0)
    end
    return base
end

