# System types, and the plain-data result types of all analyses.

# --- system types ---

"""
    DynamicalSystem

Supertype of `DiscreteMap` and `ContinuousODE`.
"""
abstract type DynamicalSystem end

"""
    SwitchingEvent(name, guard; kind=:border_collision, description="", tolerance=1e-6, scale=1.0)

A switching boundary (border) of a nonsmooth map or flow, given by the zero set of `guard(x, p)`.

The guard returns a signed number, or a vector with one signed value per boundary. The Filippov functions need a
scalar guard. Quantities on the side with a negative guard are called `L` or `minus`, on the positive side `R` or
`plus`.

# Fields
- `name`, `description`, `kind`: labels; no analysis depends on them.
- `guard`: the guard function.
- `tolerance`: a state with `|guard|` up to this value counts as near the boundary, in the unit of the guard.
- `scale`: `|guard| / scale` is the normalised distance used to compare different events.
"""
struct SwitchingEvent
    name::String
    kind::Symbol
    guard::Function
    description::String
    tolerance::Float64
    scale::Float64
end

function SwitchingEvent(name::AbstractString, guard::Function;
                        kind::Symbol=:border_collision,
                        description::AbstractString="",
                        tolerance::Float64=1e-6,
                        scale::Float64=1.0)
    tolerance >= 0 || throw(ArgumentError("SwitchingEvent tolerance must be non-negative, got $tolerance."))
    scale > 0 || throw(ArgumentError("SwitchingEvent scale must be positive, got $scale."))
    return SwitchingEvent(String(name), kind, guard, String(description), tolerance, scale)
end

"""
    PoincareSection(condition; direction=:up, projection=[1, 3], template=Float64[], constant_normal=Float64[])

The surface on which the flow of a `ContinuousODE` is reduced to a return map.

# Fields
- `condition`: function `(u, t, integrator) -> Real` that is zero on the section. It may depend on the state `u`
  only, because many analyses call it with `t = 0` and `integrator = nothing`. Without `constant_normal` it must
  also accept dual numbers.
- `direction`: crossings that count: `:up` (condition rising through zero), `:down` or `:both`; stored as
  `1`, `-1` and `0`.
- `projection`: indices of the state variables that are the coordinates of the return map. Leave out a variable
  that is constant on the section.
- `template`: full state on the section that supplies the variables left out by `projection` when a section point
  is turned back into a full state. If empty, they are set to zero.
- `constant_normal`: gradient of `condition` if it is the same everywhere, for example the k-th unit vector for
  `u[k] - c`. The variational Lyapunov field needs it on a GPU. If empty, the gradient comes from automatic
  differentiation.
"""
struct PoincareSection{F}
    condition::F
    direction::Int
    projection::Vector{Int}
    template::Vector{Float64}
    constant_normal::Vector{Float64}
end

function PoincareSection(condition::F;
                         direction::Symbol=:up,
                         projection::Vector{Int}=[1, 3],
                         template::AbstractVector=Float64[],
                         constant_normal::AbstractVector=Float64[]) where F
    direction in (:up, :down, :both) || throw(ArgumentError(
        "PoincareSection.direction must be :up, :down, or :both; got $(repr(direction))."))
    dir_int = direction == :up ? 1 : direction == :down ? -1 : 0
    PoincareSection{F}(condition, dir_int, projection, collect(Float64, template),
                       collect(Float64, constant_normal))
end

"""
    DiscreteMap(f, dim, param_names, name; default_params=Float64[], switching_events=SwitchingEvent[])

A map `x_{n+1} = f(x_n, p)`.

# Fields
- `f`: function `(x::SVector, p) -> SVector`. As for [`ContinuousODE`](@ref), it must not change memory that several
  threads share.
- `dim`: number of state variables.
- `param_names`: names of the parameters, in the order of the parameter vector `p`.
- `name`: label used in results and plots.
- `switching_events`: boundaries at which the map changes its form.
- `default_params`: values used for parameters that are not given. `NaN` marks a parameter without a default; it must be
  given unless it is swept.
"""
struct DiscreteMap{F} <: DynamicalSystem
    f::F
    dim::Int
    param_names::Vector{Symbol}
    name::String
    switching_events::Vector{SwitchingEvent}
    default_params::Vector{Float64}
end

function DiscreteMap(f::F, dim::Int, param_names::Vector{Symbol}, name::String;
                     default_params::AbstractVector=Float64[],
                     switching_events::AbstractVector{SwitchingEvent}=SwitchingEvent[]) where F
    DiscreteMap{F}(f, dim, param_names, name, collect(SwitchingEvent, switching_events),
                   collect(Float64, default_params))
end

"""
    ContinuousODE(f, dim, section, param_names, name; tspan_hint=20.0, kwargs...)

A flow `du/dt = f(u, p, t)` with a Poincaré section. The periodic-orbit analyses assume an autonomous system.

# Fields
- `f`: in-place right-hand side `(du, u, p, t) -> nothing`, used on the CPU. Several threads call it at the same time,
  so it must not write to memory that the calls share, such as a preallocated array.
- `dim`: number of state variables.
- `section`: the `PoincareSection`.
- `param_names`: names of the parameters, in the order of the parameter vector `p`.
- `name`: label used in results and plots.
- `tspan_hint`: time of one return to the section, in the time unit of the equations. Choose it close to the
  longest return. Time limits are multiples of it, so a value that is much too small loses returns. The first
  solver step and the time during which crossings are ignored are fractions of it, so a value that is much too
  large can skip fast returns.
- `default_initial_state`: full state from which sweeps start if none is given.
- `default_params`: values used for parameters that are not given. `NaN` marks a parameter without a default; it must be
  given unless it is swept.
- `switching_events`: boundaries at which the right-hand side changes its form.
- `f_svector`: the same right-hand side out of place, `(u::SVector, p, t) -> SVector`. A GPU run needs it; with
  `nothing` the system runs on the CPU only.
"""
struct ContinuousODE{F,S<:PoincareSection,G} <: DynamicalSystem
    f::F
    dim::Int
    section::S
    param_names::Vector{Symbol}
    name::String
    tspan_hint::Float64
    default_initial_state::Vector{Float64}
    default_params::Vector{Float64}
    switching_events::Vector{SwitchingEvent}
    f_svector::G
end

function ContinuousODE(f::F, dim::Int, section::S, param_names::Vector{Symbol}, name::String;
                       tspan_hint::Float64=20.0,
                       default_initial_state::AbstractVector=zeros(Float64, dim),
                       default_params::AbstractVector=Float64[],
                       switching_events::AbstractVector{SwitchingEvent}=SwitchingEvent[],
                       f_svector::G=nothing) where {F, S<:PoincareSection, G}
    ContinuousODE{F,S,G}(
        f,
        dim,
        section,
        param_names,
        name,
        tspan_hint,
        collect(Float64, default_initial_state),
        collect(Float64, default_params),
        collect(SwitchingEvent, switching_events),
        f_svector
    )
end

continuous_gpu_rhs(sys::ContinuousODE) = sys.f_svector
has_continuous_gpu_rhs(sys::ContinuousODE) = sys.f_svector !== nothing

"""
    state_dim(sys) -> Int

Number of coordinates of the map that the analyses iterate: all state variables of a `DiscreteMap`, or the section
coordinates of a `ContinuousODE`.
"""
state_dim(sys::DiscreteMap) = sys.dim
state_dim(sys::ContinuousODE) = length(sys.section.projection)

"""
    switching_events(sys) -> Vector{SwitchingEvent}

The switching boundaries declared for a system; empty if there are none.
"""
switching_events(sys::DynamicalSystem) = SwitchingEvent[]
switching_events(sys::DiscreteMap) = sys.switching_events
switching_events(sys::ContinuousODE) = sys.switching_events

function _switching_state_samples(state::AbstractVector{<:Real})
    return [collect(Float64, state)]
end

function _switching_state_samples(states::AbstractVector)
    isempty(states) && return Vector{Float64}[]
    first(states) isa Real && return [collect(Float64, states)]
    return [collect(Float64, state) for state in states]
end

function _switching_param_samples(params::AbstractVector{<:Real}, n::Int)
    base = collect(Float64, params)
    return [copy(base) for _ in 1:n]
end

function _switching_param_samples(params::AbstractVector, n::Int)
    if length(params) == n && all(item -> item isa AbstractVector, params)
        return [collect(Float64, item) for item in params]
    end
    return [collect(Float64, params) for _ in 1:n]
end

function _switching_guard_value(event::SwitchingEvent, state::AbstractVector, params::AbstractVector)
    value = event.guard(state, params)
    if value isa Number
        return Float64(value)
    elseif value isa AbstractVector
        finite = Float64[Float64(v) for v in value if isfinite(Float64(v))]
        isempty(finite) && return NaN
        return finite[argmin(abs.(finite))]
    end
    throw(ArgumentError("SwitchingEvent $(event.name) guard returned $(typeof(value)); expected a number or vector."))
end

"""
    switching_event_diagnostics(sys, states, params) -> Dict{String, Any}

Report how close states come to the switching boundaries of a system.

`states` is one state or a vector of states, and `params` one parameter vector or one per state. The dictionary
holds the distance to the nearest event, chosen by normalised distance, and under `"events"` those of each event.
`"minDistance"` is in the unit of the guard and `"minNormalizedDistance"` is divided by the scale of the event;
both are `nothing` if no guard value was finite. `"status"` is `"ok"`, `"warning"` if a guard failed, or
`"unavailable"` if the system has no events.
"""
function switching_event_diagnostics(sys::DynamicalSystem, states, params)
    events = switching_events(sys)
    samples = _switching_state_samples(states)
    param_samples = _switching_param_samples(params, length(samples))
    length(param_samples) == length(samples) || throw(ArgumentError(
        "Switching diagnostic parameter sample count $(length(param_samples)) does not match state sample count $(length(samples))."
    ))

    event_payloads = Vector{Dict{String, Any}}()
    nearest_event = nothing
    nearest_index = nothing
    nearest_distance = Inf
    nearest_normalized = Inf
    near_count = 0
    warnings = String[]

    for event in events
        min_distance = Inf
        min_normalized = Inf
        min_index = nothing
        failure_count = 0
        for idx in eachindex(samples)
            value = try
                _switching_guard_value(event, samples[idx], param_samples[idx])
            catch err
                err isa InterruptException && rethrow()
                failure_count += 1
                push!(warnings, "switching guard $(event.name) failed at sample $idx: $(sprint(showerror, err))")
                NaN
            end
            isfinite(value) || continue
            distance = abs(value)
            normalized = distance / event.scale
            if normalized < min_normalized
                min_distance = distance
                min_normalized = normalized
                min_index = idx
            end
        end

        near = isfinite(min_distance) && min_distance <= event.tolerance
        near && (near_count += 1)
        if min_normalized < nearest_normalized
            nearest_event = event.name
            nearest_index = min_index
            nearest_distance = min_distance
            nearest_normalized = min_normalized
        end
        push!(event_payloads, Dict{String, Any}(
            "name" => event.name,
            "kind" => String(event.kind),
            "description" => event.description,
            "tolerance" => event.tolerance,
            "scale" => event.scale,
            "near" => near,
            "minDistance" => isfinite(min_distance) ? min_distance : nothing,
            "minNormalizedDistance" => isfinite(min_normalized) ? min_normalized : nothing,
            "nearestSampleIndex" => min_index,
            "failureCount" => failure_count
        ))
    end
    unique!(warnings)

    return Dict{String, Any}(
        "eventCount" => length(events),
        "sampledPointCount" => length(samples),
        "nearEventCount" => near_count,
        "nearestEvent" => nearest_event,
        "nearestSampleIndex" => nearest_index,
        "minDistance" => isfinite(nearest_distance) ? nearest_distance : nothing,
        "minNormalizedDistance" => isfinite(nearest_normalized) ? nearest_normalized : nothing,
        "events" => event_payloads,
        "warnings" => warnings,
        "status" => isempty(events) ? "unavailable" : (isempty(warnings) ? "ok" : "warning")
    )
end

function switching_event_grid_summary(diagnostics::AbstractArray)
    min_distances = fill(NaN, size(diagnostics))
    nearest_events = fill("", size(diagnostics))
    near_event_cells = 0
    populated_cells = 0
    event_counts = Dict{String, Int}()
    warning_count = 0

    for idx in eachindex(diagnostics)
        diag = diagnostics[idx]
        diag isa AbstractDict || continue
        isempty(diag) && continue
        populated_cells += 1
        distance = get(diag, "minNormalizedDistance", nothing)
        if distance isa Real
            min_distances[idx] = Float64(distance)
        end
        event_name = get(diag, "nearestEvent", nothing)
        if event_name isa AbstractString
            nearest_events[idx] = String(event_name)
        end
        near_count = Int(get(diag, "nearEventCount", 0))
        near_count > 0 && (near_event_cells += 1)
        warnings = get(diag, "warnings", Any[])
        warnings isa AbstractVector && (warning_count += length(warnings))
        for event_diag in get(diag, "events", Any[])
            event_diag isa AbstractDict || continue
            get(event_diag, "near", false) == true || continue
            name = String(get(event_diag, "name", "unknown"))
            event_counts[name] = get(event_counts, name, 0) + 1
        end
    end

    finite_distances = Float64[value for value in min_distances if isfinite(value)]
    return Dict{String, Any}(
        "populatedCells" => populated_cells,
        "nearEventCells" => near_event_cells,
        "nearEventCounts" => event_counts,
        "nearestEvents" => nearest_events,
        "minNormalizedDistances" => min_distances,
        "globalMinNormalizedDistance" => isempty(finite_distances) ? nothing : minimum(finite_distances),
        "warningCount" => warning_count
    )
end

_project_section_state(section::PoincareSection, u) = collect(Float64, u[section.projection])

function _lift_section_state(section::PoincareSection, point, full_dim::Int)
    projected = collect(Float64, point)
    if length(projected) == full_dim
        return projected
    end

    length(projected) == length(section.projection) || error(
        "Projected section point has length $(length(projected)) but section projection expects $(length(section.projection)) coordinates"
    )

    full_state = if !isempty(section.template)
        length(section.template) == full_dim || error(
            "Poincaré section template has length $(length(section.template)) but system dimension is $full_dim"
        )
        copy(section.template)
    else
        zeros(Float64, full_dim)
    end

    full_state[section.projection] = projected
    return full_state
end

# --- result types ---

"""
    BruteForceResult

Result of `brute_force_diagram`, with one row of `points` per retained point.

`params[i]` is the parameter value of `points[i, :]`. A row is the state of a map or the section coordinates of a
flow.
"""
struct BruteForceResult
    params::Vector{Float64}
    points::Matrix{Float64}
    system_name::String
    param_name::Symbol
    timestamp::DateTime
end

"""
    LyapunovDiagramResult

Result of `lyapunov_diagram`: the largest Lyapunov exponent along one parameter.

# Fields
- `params`, `exponents`: swept values and exponents (natural logarithm), per iteration for a map and per Poincaré
  return for a flow.
- `classifications`: `:chaotic_candidate` (exponent above `neutral_tolerance`), `:periodic` (below its negative),
  `:quasiperiodic_neutral_candidate` (between them) or `:unresolved` (no valid estimate).
- `estimation_statuses`: `:ok`; `:collapsed` (the separation shrank to zero, exponent `-Inf`, counted as
  periodic); or the reason of a failure: `:diverged`, `:invalid_state`, `:insufficient_crossings`,
  `:integration_failed`. A failed estimate is `NaN` or the mean over the samples collected before the failure.
- `sample_counts`: iterations or returns used per value.
- `neutral_tolerance`: threshold of the classification.
- `lyapunov_method`: `:variational` or `:two_trajectory`.
"""
struct LyapunovDiagramResult
    params::Vector{Float64}
    exponents::Vector{Float64}
    classifications::Vector{Symbol}
    estimation_statuses::Vector{Symbol}
    sample_counts::Vector{Int}
    neutral_tolerance::Float64
    system_name::String
    param_name::Symbol
    timestamp::DateTime
    lyapunov_method::Symbol
end

LyapunovDiagramResult(params, exponents, classifications, estimation_statuses, sample_counts,
                      neutral_tolerance, system_name, param_name, timestamp) =
    LyapunovDiagramResult(params, exponents, classifications, estimation_statuses, sample_counts,
                          neutral_tolerance, system_name, param_name, timestamp, :two_trajectory)

"""
    BasinsResult

Result of `basins_of_attraction`: the detected period for each initial condition of a grid.

# Fields
- `x_grid`, `y_grid`: initial values of the state variables `x_index` and `y_index`.
- `periodicity`: period at `[i, j]` for `x_grid[i]`, `y_grid[j]`. `0` means that no period up to `max_period` was
  found (chaos, quasiperiodicity, a longer period or too few section crossings); `-1` means that the orbit
  diverged.
- `bif_param`, `max_period`: parameter value and longest period searched.
- `x_index`, `y_index`, `ic_template`: varied state variables, and the full state that supplies the others.
- `compute_backend`: `:cpu`, or the GPU vendor such as `:cuda`.
"""
struct BasinsResult
    x_grid::Vector{Float64}
    y_grid::Vector{Float64}
    periodicity::Matrix{Int}
    bif_param::Float64
    max_period::Int
    system_name::String
    timestamp::DateTime
    x_index::Int
    y_index::Int
    ic_template::Vector{Float64}
    compute_backend::Symbol
end

function BasinsResult(x_grid::AbstractVector{<:Real},
                      y_grid::AbstractVector{<:Real},
                      periodicity::AbstractMatrix{<:Integer},
                      bif_param::Real,
                      max_period::Integer,
                      system_name::AbstractString,
                      timestamp::DateTime,
                      x_index::Integer=1,
                      y_index::Integer=2,
                      ic_template::AbstractVector{<:Real}=Float64[];
                      compute_backend::Symbol=:cpu)
    return BasinsResult(collect(Float64, x_grid), collect(Float64, y_grid), Matrix{Int}(periodicity),
                        Float64(bif_param), Int(max_period), String(system_name), timestamp,
                        Int(x_index), Int(y_index), collect(Float64, ic_template), compute_backend)
end

"""
    LyapunovSpectrumResult

Result of `lyapunov_spectrum` at one parameter vector.

# Fields
- `exponents`: from largest to smallest, per iteration for a map and per unit of time for a flow; all `NaN` after
  a failure. A flow has one exponent near zero, along the trajectory.
- `convergence`: running estimates, one row per orthonormalisation interval and one column per exponent.
- `estimation_status`: `:ok`, `:collapsed`, `:diverged`, `:invalid_state` or `:integration_failed`.
- `sample_count`, `total_time`: number of intervals, and iterations or elapsed time over which they were taken.
- `kind`: `:discrete_map` or `:continuous_flow`.
"""
struct LyapunovSpectrumResult
    exponents::Vector{Float64}
    convergence::Matrix{Float64}
    estimation_status::Symbol
    sample_count::Int
    total_time::Float64
    kind::Symbol
    params::Vector{Float64}
    system_name::String
    timestamp::DateTime
end

"""
    LyapunovFieldResult

Result of `lyapunov_field`: the largest Lyapunov exponent over two parameters.

# Fields
- `a_grid`, `b_grid`, `param_names`: parameter values and names; matrices are indexed `[a, b]`.
- `exponents`: exponents in the unit given by `normalization`.
- `normalization`: `:per_iteration`, `:per_return` (Poincaré returns), `:flow_time` (unit of time of the
  equations) or `:unspecified`.
- `classification_status_codes`: `0` not computed, `1` periodic, `2` chaotic, `3` neutral (possibly
  quasiperiodic), `4` unresolved.
- `estimation_status_codes`: `0` not requested, `1` ok, `2` collapsed, `3` diverged, `4` invalid state,
  `5` too few crossings, `6` integration failed, `7` too few samples, `8` flow tangent to the section. Failed
  estimates are described at `LyapunovDiagramResult`.
- `sample_counts`, `neutral_tolerance`, `lyapunov_method`: as in `LyapunovDiagramResult`.
- `compute_backend`: `:cpu`, or the GPU vendor such as `:cuda`.
"""
struct LyapunovFieldResult
    a_grid::Vector{Float64}
    b_grid::Vector{Float64}
    exponents::Matrix{Float64}
    classification_status_codes::Matrix{Int}
    estimation_status_codes::Matrix{Int}
    sample_counts::Matrix{Int}
    neutral_tolerance::Float64
    system_name::String
    param_names::Tuple{Symbol, Symbol}
    timestamp::DateTime
    compute_backend::Symbol
    lyapunov_method::Symbol
    normalization::Symbol
end

function LyapunovFieldResult(a_grid::Vector{Float64},
                             b_grid::Vector{Float64},
                             exponents::Matrix{Float64},
                             classification_status_codes::Matrix{Int},
                             estimation_status_codes::Matrix{Int},
                             sample_counts::Matrix{Int},
                             neutral_tolerance::Float64,
                             system_name::String,
                             param_names::Tuple{Symbol, Symbol},
                             timestamp::DateTime;
                             compute_backend::Symbol=:cpu,
                             lyapunov_method::Symbol=:two_trajectory,
                             normalization::Symbol=:unspecified)
    lyapunov_method in (:variational, :two_trajectory) || throw(ArgumentError(
        "LyapunovFieldResult.lyapunov_method must be :variational or :two_trajectory; got $(repr(lyapunov_method))."))
    normalization in (:flow_time, :per_return, :per_iteration, :unspecified) || throw(ArgumentError(
        "LyapunovFieldResult.normalization must be :flow_time, :per_return, :per_iteration, or :unspecified; " *
        "got $(repr(normalization))."))
    return LyapunovFieldResult(a_grid, b_grid, exponents, classification_status_codes, estimation_status_codes,
                               sample_counts, neutral_tolerance, system_name, param_names, timestamp,
                               compute_backend, lyapunov_method, normalization)
end

"""
    BifurcationMapResult

Result of `bifurcation_map`: the detected period over two parameters.

# Fields
- `a_grid`, `b_grid`, `param_names`: parameter values and names.
- `periodicity`: period at `[i, j]` for `a_grid[i]`, `b_grid[j]`. `0` means that no period up to `max_period` was
  found and also covers diverged and failed cells; the diagnostics of `bifurcation_map_kernel` tell them apart.
- `max_period`: longest period searched.
- `lyapunov`: the `LyapunovFieldResult` of the same grid, or `nothing` if it was not requested.
- `compute_backend`: `:cpu`, or the GPU vendor such as `:cuda`.
"""
struct BifurcationMapResult
    a_grid::Vector{Float64}
    b_grid::Vector{Float64}
    periodicity::Matrix{Int}
    max_period::Int
    system_name::String
    param_names::Tuple{Symbol, Symbol}
    timestamp::DateTime
    lyapunov::Union{Nothing, LyapunovFieldResult}
    compute_backend::Symbol
end

function BifurcationMapResult(a_grid::Vector{Float64},
                              b_grid::Vector{Float64},
                              periodicity::Matrix{Int},
                              max_period::Int,
                              system_name::String,
                              param_names::Tuple{Symbol, Symbol},
                              timestamp::DateTime;
                              lyapunov::Union{Nothing, LyapunovFieldResult}=nothing,
                              compute_backend::Symbol=:cpu)
    return BifurcationMapResult(a_grid, b_grid, periodicity, max_period, system_name, param_names, timestamp, lyapunov, compute_backend)
end

"""
    AdaptiveMapSample

One evaluated parameter point of `adaptive_bifurcation_map`.

# Fields
- `a`, `b`: parameter values.
- `period`: detected period, `0` if none was found.
- `status_code`: outcome of the period detection; `map_status_label` gives its name.
- `confidence`: from 0 (closure error at the threshold, or not available) to 1 (exact closure).
- `depth`: `0` for the coarse grid, otherwise the refinement level.
"""
struct AdaptiveMapSample
    a::Float64
    b::Float64
    period::Int
    status_code::Int
    confidence::Float64
    depth::Int
end

"""
    AdaptiveMapLeafCell

A cell of the adaptive grid that was not divided further.

# Fields
- `a0`, `a1`, `b0`, `b1`: parameter bounds.
- `ia0`, `ia1`, `ib0`, `ib1`: the same bounds as integer coordinates on the finest grid.
- `depth`: refinement level.
- `si_sw`, `si_se`, `si_nw`, `si_ne`, `si_center`: indices into `AdaptiveMapResult.samples` of the corners
  `(a0, b0)`, `(a1, b0)`, `(a0, b1)`, `(a1, b1)` and of the centre; `si_center` is `0` if it was not evaluated.
- `terminal`: `:interior` (corners and centre agree), `:uninspected` (corners agree, centre not evaluated),
  `:boundary` (a difference remains at the depth limit or its trigger is disabled) or `:budget_limited` (the
  evaluation budget did not allow the division).
- `reasons`: triggers that flagged the cell: `:period_disagreement`, `:status_disagreement`, `:low_confidence`,
  `:confidence_delta`, `:center_disagreement`.
"""
struct AdaptiveMapLeafCell
    a0::Float64; a1::Float64
    b0::Float64; b1::Float64
    ia0::Int; ia1::Int
    ib0::Int; ib1::Int
    depth::Int
    si_sw::Int
    si_se::Int
    si_nw::Int
    si_ne::Int
    si_center::Int
    terminal::Symbol
    reasons::Vector{Symbol}
end

"""
    AdaptiveMapSegment

A straight piece of the boundary between two classes of an adaptive map.

# Fields
- `a0`, `b0`, `a1`, `b1`: end points in parameter units, the lexicographically smaller one first.
- `key_a`, `key_b`: the two classes as `(status_code, period)`, the smaller one first.
- `ambiguity`: `:resolved`; `:ambiguous` (diagonal corners agree and the centre was not evaluated); or
  `:multi_region` (three or more classes in the cell). Segments of the last two kinds end at the cell centre.
"""
struct AdaptiveMapSegment
    a0::Float64
    b0::Float64
    a1::Float64
    b1::Float64
    key_a::Tuple{Int,Int}
    key_b::Tuple{Int,Int}
    ambiguity::Symbol
end

"""
    AdaptiveMapResult

Result of `adaptive_bifurcation_map`.

# Fields
- `samples`: all evaluated points. Those of depth 0 come first and follow the coarse grid, with `b` varying
  fastest.
- `leaf_cells`, `boundary_segments`: final cells, and the boundaries between classes.
- `coarse_result`: the `BifurcationMapResult` of the coarse grid.
- `total_budget`, `budget_used`: allowed and performed evaluations, coarse grid included.
- `coarse_evaluations`, `refinement_evaluations`: the two parts of `budget_used`.
- `budget_exhausted`: `true` if the budget prevented a division or the evaluation of a centre.
- `uninspected_cell_count`: cells with equal corners whose centre was not evaluated, because of the budget or the
  depth limit. A small region of another class may be hidden in them.
- `max_depth_reached`, `max_depth_allowed`: deepest level created and permitted.
- `flagged_cells`, `split_cells`: cells with at least one refinement trigger, and cells that were divided.
- `compute_backend`: `:cpu`, or the GPU vendor such as `:cuda`.
"""
struct AdaptiveMapResult
    samples::Vector{AdaptiveMapSample}
    leaf_cells::Vector{AdaptiveMapLeafCell}
    boundary_segments::Vector{AdaptiveMapSegment}
    coarse_result::BifurcationMapResult
    total_budget::Int
    budget_used::Int
    coarse_evaluations::Int
    refinement_evaluations::Int
    budget_exhausted::Bool
    uninspected_cell_count::Int
    max_depth_reached::Int
    max_depth_allowed::Int
    flagged_cells::Int
    split_cells::Int
    compute_backend::Symbol
    system_name::String
    param_names::Tuple{Symbol,Symbol}
    timestamp::DateTime
end

"""
    PhasePortraitResult

Result of `phase_portrait`: a trajectory and its section crossings, one full state per row.

`t` and `trajectory` hold the last `tail_fraction` of the saved points. `poincare_points` holds the first crossings
after the start of the integration, so it can include the transient.
"""
struct PhasePortraitResult
    t::Vector{Float64}
    trajectory::Matrix{Float64}
    poincare_points::Matrix{Float64}
    params::Vector{Float64}
    system_name::String
    state_names::Vector{Symbol}
    timestamp::DateTime
end

"""
    PowerSpectrumResult

Result of `power_spectrum` for one state variable.

# Fields
- `t`, `signal`: retained tail of the time series.
- `frequency`: cycles per unit of time of the equations.
- `power`: `|FFT|²` of the windowed signal without its mean. It is not normalised and depends on the number of
  samples and the window, so compare heights only within one spectrum.
- `state_index`: observed state variable.
"""
struct PowerSpectrumResult
    t::Vector{Float64}
    signal::Vector{Float64}
    frequency::Vector{Float64}
    power::Vector{Float64}
    params::Vector{Float64}
    state_index::Int
    system_name::String
    timestamp::DateTime
end

"""
    Codim2CurveResult

Bifurcation curve in two parameters, assembled from one-parameter continuations at fixed secondary values.

# Fields
- `primary_values`, `secondary_values`: the curve; `primary_values` is `NaN` where no candidate was accepted.
- `valid_mask`: `true` where a candidate was accepted.
- `raw_candidates`: all primary values found in each slice.
- `candidate_sources`: `:special_point` (the multiplier is close to its critical value at every point of the slice),
  `:stability_flip` (at least one point is a jump of the multiplier across -1 or another change of stability) or
  `:none`.
- `slice_statuses`, `slice_messages`: `:ok`, `:no_candidates`, `:continuation_failed` or `:not_run`, and details.
- `slice_point_counts`, `slice_special_point_counts`: branch points and special points of BifurcationKit per slice.
- `bifurcation_kind`, `period`: `:pd`, `:fold` or `:ns`, and the period of the cycle.
- `engine`: `:slice_tracking`.
- `tracking_anchor`: secondary value at which the tracking starts.
- `tracking_tolerance`: largest accepted change of the primary value between neighbouring slices.
"""
struct Codim2CurveResult
    primary_values::Vector{Float64}
    secondary_values::Vector{Float64}
    valid_mask::BitVector
    raw_candidates::Vector{Vector{Float64}}
    candidate_sources::Vector{Symbol}
    slice_statuses::Vector{Symbol}
    slice_messages::Vector{String}
    slice_point_counts::Vector{Int}
    slice_special_point_counts::Vector{Int}
    bifurcation_kind::Symbol
    period::Int
    system_name::String
    param_names::Tuple{Symbol, Symbol}
    engine::Symbol
    tracking_anchor::Float64
    tracking_tolerance::Float64
    timestamp::DateTime
end

"""
    Codim2ContinuationResult

Bifurcation curve in two parameters, obtained by continuing an extended system in which the periodic point, its
critical eigenvector and the primary parameter are solved together.

# Fields
- `primary_values`, `secondary_values`: the curve in the order of continuation; it may fold in both parameters.
- `states`: periodic point, one column per sample.
- `defining_vectors`, `defining_vectors_imag`: real and imaginary part of the critical eigenvector, one column per
  sample; the imaginary part is empty for `:pd` and `:fold`.
- `phase_angles`: angle θ in radians of the critical multiplier `exp(iθ)` for `:ns`, otherwise `NaN`.
- `fixed_point_residuals`, `multipliers`: closure error and multipliers of the return map. They are `NaN` and empty
  with `curve_diagnostics=false`; the residual is also `NaN` if a return was not found.
- `curve_fold_secondary_values`: secondary values at which the curve turns back.
- `seed_primary`, `seed_secondary`: starting point of the continuation.
- `bifurcation_kind`, `period`: `:pd`, `:fold` or `:ns`, and the period of the cycle.
- `engine`: `:defining_system`.
"""
struct Codim2ContinuationResult
    primary_values::Vector{Float64}
    secondary_values::Vector{Float64}
    states::Matrix{Float64}
    defining_vectors::Matrix{Float64}
    defining_vectors_imag::Matrix{Float64}
    phase_angles::Vector{Float64}
    fixed_point_residuals::Vector{Float64}
    multipliers::Vector{Vector{ComplexF64}}
    curve_fold_secondary_values::Vector{Float64}
    seed_primary::Float64
    seed_secondary::Float64
    bifurcation_kind::Symbol
    period::Int
    system_name::String
    param_names::Tuple{Symbol, Symbol}
    engine::Symbol
    timestamp::DateTime
end

"""
    BranchResult

One continued branch of period-`period` points of a map or a Poincaré map.

`branch` holds the continued points, as a BifurcationKit `ContResult` or a merged branch with the same fields. In
branches from `continuation_branch`, `stable` of each point is computed from the multipliers of the cycle.
"""
struct BranchResult
    branch::Any
    period::Int
    system_name::String
    param_name::Symbol
    timestamp::DateTime
end

"""
    OrbitBranchResult

One branch of periodic orbits of a flow, continued by collocation.

# Fields
- `branch`, `coll`: BifurcationKit `ContResult`, and the collocation problem that decodes its orbits.
- `period`: Poincaré returns per cycle. The durations of the cycles are given by `orbit_branch_periods`.
- `base_params`, `param_index`, `linked_param_indices`: parameter vector and the positions that take the continued
  value.
- `method`: `:collocation`.
"""
struct OrbitBranchResult
    branch::Any
    coll::Any
    period::Int
    base_params::Vector{Float64}
    param_index::Int
    linked_param_indices::Vector{Int}
    system_name::String
    param_name::Symbol
    method::Symbol
    timestamp::DateTime
end

"""
    HomoclinicOrbitRecord

One connecting orbit stored on a `HomoclinicBranchResult`.

# Fields
- `branch_index`: index of the curve sample to which the orbit belongs.
- `t`, `states`: times, and states with one column per time.
- `saddle`: equilibrium, or phase point of the source cycle, that the orbit leaves.
- `primary_param`, `secondary_param`: parameter values.
- `return_time`: duration of the computed part of the orbit; the exact connection takes infinite time.
- `epsilon_start`, `epsilon_end`: distances of the end points from the source and from the target.
"""
struct HomoclinicOrbitRecord
    branch_index::Int
    t::Vector{Float64}
    states::Matrix{Float64}
    saddle::Vector{Float64}
    primary_param::Float64
    secondary_param::Float64
    return_time::Float64
    epsilon_start::Float64
    epsilon_end::Float64
end

"""
    HomoclinicSpecialPoint

A point of a connecting-orbit curve at which one of the test functions of the library changes sign.

The test functions are evaluated on a truncated orbit and compared between samples, so a detected point is a candidate
that needs an independent check.

# Fields
- `kind`, `label`: code of the test function and its name, see [`homoclinic_special_point_label`](@ref).
- `branch_index`: curve sample before the sign change.
- `primary_param`, `secondary_param`: parameter values, interpolated linearly between two samples.
- `test_value`: `0` at an interpolated point.
- `status`: `:available`, because only samples with a valid test function are compared.
- `quality`: position of the zero between the two samples: 1 midway or exactly on a sample, near 0 close to one of
  them. It does not measure the error.
"""
struct HomoclinicSpecialPoint
    kind::Symbol
    label::String
    branch_index::Int
    primary_param::Float64
    secondary_param::Float64
    test_value::Float64
    status::Symbol
    quality::Float64
end

"""
    HomoclinicBranchResult

Curve of connecting orbits in two parameters.

# Fields
- `primary_values`, `secondary_values`: the curve.
- `connection_kind`: `:homoclinic`, `:heteroclinic`, `:saddle_cycle` or `:cycle_connection`.
- `return_times`, `epsilon_start_values`, `epsilon_end_values`: as in `HomoclinicOrbitRecord`.
- `saddles`, `target_saddles`: source and target equilibrium or cycle phase point, one column per sample; equal for
  a homoclinic orbit.
- `test_functions`, `test_statuses`: value and status per test and sample: `:available`, `:unavailable` (the
  eigenvalues do not allow the test, value `NaN`) or `:degenerate` (flip test where the leading eigenvalue is
  complex or where another real eigenvalue has just become the leading one).
- `special_points`: events of the test functions, see [`homoclinic_special_point_label`](@ref); empty for
  `:saddle_cycle` and `:cycle_connection`.
- `orbits`: selected orbits.
- `residuals`: residual norm of the boundary-value problem.
- `corrector_paths`: `:newton`, or `:fallback` if the damped pseudo-inverse iteration was needed.
- `source_period`, `source_index`: periodic orbit used as the seed; `0` for a seed given explicitly.
- `source_primary_value`: primary parameter of the corrected seed.
- `base_params`, `primary_param_index`, `secondary_param_index`: parameter vector and the two varied positions.
- `diagnostics`: mesh, seed, fallback counts and warnings.
"""
struct HomoclinicBranchResult
    primary_values::Vector{Float64}
    secondary_values::Vector{Float64}
    return_times::Vector{Float64}
    epsilon_start_values::Vector{Float64}
    epsilon_end_values::Vector{Float64}
    saddles::Matrix{Float64}
    target_saddles::Matrix{Float64}
    test_functions::Dict{Symbol, Vector{Float64}}
    test_statuses::Dict{Symbol, Vector{Symbol}}
    special_points::Vector{HomoclinicSpecialPoint}
    orbits::Vector{HomoclinicOrbitRecord}
    residuals::Vector{Float64}
    corrector_paths::Vector{Symbol}
    connection_kind::Symbol
    source_period::Int
    source_index::Int
    source_primary_value::Float64
    base_params::Vector{Float64}
    primary_param_index::Int
    secondary_param_index::Int
    system_name::String
    param_names::Tuple{Symbol, Symbol}
    diagnostics::Dict{String, Any}
    timestamp::DateTime
end

"""
    CycleConnectionSeedResult

Result of `cycle_connection_seed`: a seed trajectory for `cycle_connection_continuation`, found by integrating from
the source cycle along its unstable directions.

# Fields
- `status`: `:found` if `distance` is within the configured tolerance, otherwise `:not_found`.
- `distance`: smallest distance to a sampled point of the target cycle; `Inf` if no trajectory was usable.
- `orbit_guess`, `truncation_time`: trajectory up to that point, one column per time, and its duration; empty and
  `NaN` if no trajectory was usable.
- `source_cycle_states`, `target_cycle_states`: the cycles, rotated to start at the selected phase.
- `source_phase_index`, `target_phase_index`: selected phases; `0` if none.
- `source_direction_index`, `source_direction_sign`: unstable direction and side of the start; `0` if none.
- `diagnostics`, `timestamp`: search settings and counts, and time of the run.
"""
struct CycleConnectionSeedResult
    orbit_guess::Matrix{Float64}
    truncation_time::Float64
    source_cycle_states::Matrix{Float64}
    target_cycle_states::Matrix{Float64}
    source_phase_index::Int
    target_phase_index::Int
    source_direction_index::Int
    source_direction_sign::Float64
    distance::Float64
    status::Symbol
    diagnostics::Dict{String, Any}
    timestamp::DateTime
end

"""
    FilippovGuardDiagnostic

Guard `h` and its change along the flow `f` at one state.

# Fields
- `event_name`, `state`, `params`: where the guard was evaluated.
- `guard_value`, `normal`, `vector_field`: `h`, `∇h` and `f`.
- `normal_velocity`: `∇h⋅f`, the rate at which `h` changes along the flow.
- `normal_acceleration`: rate of change of `normal_velocity` along the flow.
- `status`, `message`: `:ok`, or `:unavailable` with the reason; the numbers are then `NaN` and the vectors empty.
"""
struct FilippovGuardDiagnostic
    event_name::String
    state::Vector{Float64}
    params::Vector{Float64}
    guard_value::Float64
    normal::Vector{Float64}
    vector_field::Vector{Float64}
    normal_velocity::Float64
    normal_acceleration::Float64
    status::Symbol
    message::String
end

"""
    FilippovGrazingPoint

A point where an orbit touches a switching boundary: `h = 0` and `∇h⋅f = 0`.

# Fields
- `event_name`, `time`, `state`, `params`: where the contact occurs.
- `guard_value`, `normal_velocity`, `normal_acceleration`: see [`FilippovGuardDiagnostic`](@ref).
- `status`: `:grazing`, or `:degenerate` if the normal acceleration is zero within its tolerance.
- `converged`: `true` for every returned point.
"""
struct FilippovGrazingPoint
    event_name::String
    time::Float64
    state::Vector{Float64}
    params::Vector{Float64}
    guard_value::Float64
    normal_velocity::Float64
    normal_acceleration::Float64
    status::Symbol
    converged::Bool
end

"""
    FilippovGrazingResult

Contacts of one orbit with a switching boundary.

# Fields
- `points`: the contacts found.
- `status`: `:grazing`, `:degenerate` (only degenerate contacts), `:not_found` or `:warning` (see `warnings`).
- `params`, `tspan`: parameter vector and integration interval.
- `warnings`: messages of failed evaluations.
"""
struct FilippovGrazingResult
    points::Vector{FilippovGrazingPoint}
    system_name::String
    event_name::String
    params::Vector{Float64}
    tspan::Tuple{Float64, Float64}
    status::Symbol
    warnings::Vector{String}
    timestamp::DateTime
end

"""
    FilippovGrazingLocusResult

Grazing curve in two parameters, solved separately at each secondary value.

# Fields
- `primary_values`, `secondary_values`: the curve; `primary_values` is `NaN` where no solution was bracketed.
- `states`: contact states, one column per sample.
- `guard_values`, `normal_velocities`, `normal_accelerations`: see [`FilippovGuardDiagnostic`](@ref).
- `statuses`: `:grazing`, `:degenerate`, `:not_bracketed` (no sign change in the primary interval),
  `:unavailable` (evaluation failed) or `:not_found` (primary value found, contact not confirmed). The last three
  leave `NaN` in the other columns.
"""
struct FilippovGrazingLocusResult
    primary_values::Vector{Float64}
    secondary_values::Vector{Float64}
    states::Matrix{Float64}
    guard_values::Vector{Float64}
    normal_velocities::Vector{Float64}
    normal_accelerations::Vector{Float64}
    statuses::Vector{Symbol}
    system_name::String
    event_name::String
    param_names::Tuple{Symbol, Symbol}
    timestamp::DateTime
end

"""
    FilippovSlidingSegment

Consecutive samples of a switching boundary with the same behaviour.

# Fields
- `event_name`: the switching event.
- `start_index`, `end_index`, `start_state`, `end_state`: first and last sample.
- `normal_velocity_minus`, `normal_velocity_plus`: `∇h⋅f` on the sides `h < 0` and `h > 0`, averaged over the
  segment.
- `kind`: `:attracting` (both sides flow towards the boundary, so the orbit slides), `:repelling` (both flow away),
  `:crossing`, or `:degenerate` (a normal velocity is zero within the tolerance).
- `status`: `:classified`.
"""
struct FilippovSlidingSegment
    event_name::String
    start_index::Int
    end_index::Int
    start_state::Vector{Float64}
    end_state::Vector{Float64}
    normal_velocity_minus::Float64
    normal_velocity_plus::Float64
    kind::Symbol
    status::Symbol
end

"""
    FilippovSlidingResult

Sliding and crossing segments of the sampled points of a switching boundary.

# Fields
- `segments`: the segments in the order of the samples.
- `sample_count`: number of samples.
- `status`: `:ok`, `:warning` (some samples failed), `:unavailable` (all failed) or `:empty` (no samples).
- `warnings`: messages of failed evaluations.
"""
struct FilippovSlidingResult
    segments::Vector{FilippovSlidingSegment}
    event_name::String
    sample_count::Int
    status::Symbol
    warnings::Vector{String}
    timestamp::DateTime
end

"""
    MapNormalForm

Normal form of a codimension-1 bifurcation of a map, which tells how the bifurcation unfolds.

# Fields
- `kind`: `:fold`, `:pd` or `:ns`.
- `coefficient_name`, `coefficient`: `:b` for a fold, `:c` for a flip, `:d` for a Neimark-Sacker point; the value
  is `nothing` if it could not be computed reliably.
- `criticality`: `:supercritical` (flip with `c > 0`, Neimark-Sacker with `d < 0`), `:subcritical`,
  `:nondegenerate` (fold), `:degenerate` (coefficient zero within the tolerance) or `:unclassified`.
- `status`: `:ok`, `:degenerate`, or the reason why there is no classification.
- `convention`: normalisation of the coefficient.
"""
struct MapNormalForm
    kind::Symbol
    coefficient_name::Symbol
    coefficient::Union{Nothing, Float64}
    criticality::Symbol
    status::Symbol
    convention::String
end

"""
    Codim2NormalForm

Reduced coefficients or test values of a codimension-two point of a map.

# Fields
- `kind`: as in `Codim2SpecialPoint`.
- `coefficient_names`, `coefficients`: names and values in the same order. Cusp, generalised flip and Bautin points
  have a normal-form coefficient. Fold-flip and resonance points only have the distances of the multipliers from
  their critical values.
- `criticality`: class given by the sign of the coefficient, or `:unclassified`. Fold-flip and resonance
  points are always `:unclassified`.
- `status`: `:ok`, `:degenerate`, or the reason why the reduction is missing.
- `convention`: definition of the coefficients.
"""
struct Codim2NormalForm
    kind::Symbol
    coefficient_names::Vector{Symbol}
    coefficients::Vector{Float64}
    criticality::Symbol
    status::Symbol
    convention::String
end

"""
    MapSpecialPoint

Codimension-one bifurcation point on a branch of a map or a Poincaré map.

# Fields
- `kind`: `:pd` (multiplier -1), `:fold` (multiplier +1) or `:ns` (complex pair on the unit circle).
- `param`, `state`, `period`: parameter value, periodic point and period of the cycle.
- `multipliers`, `critical_multiplier`: all multipliers, and the one that defines the bifurcation. Several
  Neimark-Sacker pairs at one parameter value give one point each.
- `test_value`: `∏(μ + 1)`, `∏(μ - 1)` or `|μ| - 1` for the three kinds; zero at the bifurcation.
- `converged`: whether the critical multiplier reached its target within the tolerance (its square root at a fold).
- `normal_form`: a `MapNormalForm`, or `nothing` if it was not requested.
"""
struct MapSpecialPoint
    kind::Symbol
    param::Float64
    state::Vector{Float64}
    multipliers::Vector{ComplexF64}
    critical_multiplier::ComplexF64
    test_value::Float64
    period::Int
    converged::Bool
    normal_form::Union{Nothing, MapNormalForm}
end

MapSpecialPoint(kind::Symbol, param::Real, state::AbstractVector,
                multipliers::AbstractVector, critical_multiplier::Number,
                test_value::Real, period::Integer, converged::Bool) =
    MapSpecialPoint(kind, Float64(param), collect(Float64, state),
                    collect(ComplexF64, multipliers), ComplexF64(critical_multiplier),
                    Float64(test_value), Int(period), converged, nothing)

"""
    Codim2SpecialPoint

Codimension-2 point found by `codim2_special_points` on a `Codim2ContinuationResult`.

# Fields
- `kind`: which condition holds on the curve `locus_kind`:
  - `:cusp`: the fold coefficient `b` vanishes (`:fold`).
  - `:generalized_flip`: the flip coefficient `c` changes sign (`:pd`).
  - `:fold_flip`: a second multiplier reaches +1 or -1 (`:pd`, `:fold`).
  - `:resonance_1_1`, `:resonance_1_2`: the multiplier angle passes 0 or π (`:ns`).
  - `:bautin`: the Neimark-Sacker coefficient `d` changes sign (`:ns`).
- `locus_kind`, `period`: kind of the curve and period of the cycle.
- `primary_param`, `secondary_param`, `state`: position of the point.
- `multipliers`: multipliers of the cycle; empty if the curve was computed with `curve_diagnostics=false`.
- `test_value`: value of the test function; `0` at an interpolated point.
- `status`: `:interpolated` (linear interpolation between two samples) or `:sampled` (a sample whose test
  value is within `test_tolerance` of zero).
- `converged`: `false`; the point is not corrected onto the curve.
- `normal_form`: codimension-one coefficients at a sampled `:cusp`, `:generalized_flip` or `:bautin` point, otherwise
  `nothing`.
- `codim2_normal_form`: a `Codim2NormalForm`, or `nothing` if the parameter vector was not supplied.
"""
struct Codim2SpecialPoint
    kind::Symbol
    locus_kind::Symbol
    primary_param::Float64
    secondary_param::Float64
    state::Vector{Float64}
    multipliers::Vector{ComplexF64}
    test_value::Float64
    period::Int
    converged::Bool
    status::Symbol
    normal_form::Union{Nothing, MapNormalForm}
    codim2_normal_form::Union{Nothing, Codim2NormalForm}
end

Codim2SpecialPoint(kind::Symbol, locus_kind::Symbol, primary_param::Real,
                   secondary_param::Real, state::AbstractVector,
                   multipliers::AbstractVector, test_value::Real,
                   period::Integer, converged::Bool, status::Symbol,
                   normal_form::Union{Nothing, MapNormalForm}) =
    Codim2SpecialPoint(kind, locus_kind, Float64(primary_param), Float64(secondary_param),
                       collect(Float64, state), collect(ComplexF64, multipliers),
                       Float64(test_value), Int(period), Bool(converged), status,
                       normal_form, nothing)

"""
    BifurcationResult

Brute-force diagram and continuation branches of one system.
"""
struct BifurcationResult
    brute_force::Union{BruteForceResult, Nothing}
    branches::Vector{BranchResult}
    system_name::String
    timestamp::DateTime
end

"""
    StableWindowEvidence

A stable periodic orbit found by `robust_chaos_certificate`, which speaks against robust chaos.

`param_min` and `param_max` bound one contiguous stable part of a branch, and `stable_sample_count` is its number
of branch points. `branch_id` and `window_id` refer to the `id` of an `AtlasBranchRecord` and an `AtlasWindow`.
"""
struct StableWindowEvidence
    branch_id::String
    window_id::String
    period::Int
    param_min::Float64
    param_max::Float64
    stable_sample_count::Int
end

"""
    RobustChaosCertificate

Verdict of `robust_chaos_certificate` on a parameter interval. See that function for the three layers of evidence and
the limits of the verdict.

# Fields
- `overall_verdict`: `:certified` (all layers pass), `:fragile` (at least one fails) or `:inconclusive`.
- `lyapunov_verdict`, `atlas_verdict`, `basin_verdict`: `:pass`, `:fail` or `:inconclusive`.
- `robustness_score`: from 0 to 1, the smallest of three scores: positive × resolved fraction (Lyapunov),
  `atlas_coverage_effort` or `0` with stable evidence (atlas), and chaotic × resolved fraction (basin).
- `param_min`, `param_max`, `param_index`, `system_name`, `timestamp`: what was examined.
- `lyapunov_n_total`, `lyapunov_n_resolved`, `lyapunov_n_positive`: sample counts.
- `lyapunov_positive_fraction`, `lyapunov_resolved_fraction`: positive among resolved, and resolved among all.
- `lyapunov_min_resolved_exponent`: in the unit of `lyapunov_diagram`; `NaN` if no sample was resolved.
- `atlas_searched_periods`, `atlas_search_complete`: periods searched, and whether no budget, window limit or failed
  calibration cut the search short.
- `atlas_n_windows`, `atlas_n_covered`, `atlas_n_partial`, `atlas_n_unresolved`, `atlas_n_gaps`: window counts.
- `atlas_coverage_effort`: covered windows among all, halved if a budget or the window limit was hit. Without
  windows, `1` if the search was complete and left no gaps, otherwise `0`.
- `atlas_unresolved_stability_count`: branch points whose stability could not be computed.
- `stable_evidence`: the stable orbits found, as `StableWindowEvidence`.
- `basin_param`: the single parameter value at which the initial conditions were tested.
- `basin_n_total`, `basin_n_resolved`, `basin_n_chaotic`, `basin_class_counts`: counts of initial conditions.
- `basin_chaotic_fraction`, `basin_resolved_fraction`: chaotic among resolved, and resolved among all.
- `certificate_items`: the individual checks as dictionaries.
"""
struct RobustChaosCertificate
    param_min::Float64
    param_max::Float64
    system_name::String
    param_index::Int

    lyapunov_verdict::Symbol
    atlas_verdict::Symbol
    basin_verdict::Symbol
    overall_verdict::Symbol

    lyapunov_positive_fraction::Float64
    lyapunov_resolved_fraction::Float64
    lyapunov_min_resolved_exponent::Float64
    lyapunov_n_total::Int
    lyapunov_n_resolved::Int
    lyapunov_n_positive::Int

    atlas_searched_periods::Vector{Int}
    atlas_search_complete::Bool
    atlas_coverage_effort::Float64
    atlas_n_windows::Int
    atlas_n_covered::Int
    atlas_n_partial::Int
    atlas_n_unresolved::Int
    atlas_n_gaps::Int
    atlas_unresolved_stability_count::Int
    stable_evidence::Vector{StableWindowEvidence}

    basin_param::Float64
    basin_chaotic_fraction::Float64
    basin_resolved_fraction::Float64
    basin_n_total::Int
    basin_n_resolved::Int
    basin_n_chaotic::Int
    basin_class_counts::Dict{Symbol, Int}

    robustness_score::Float64
    certificate_items::Vector{Dict{String, Any}}
    timestamp::DateTime
end

"""
    RobustChaosRegion

One connected region of two parameters examined by `robust_chaos_region_certificate`.

Verdicts, score and fractions are read as in `RobustChaosCertificate`.

# Fields
- `id`: number of the region.
- `verdict`, `lyapunov_verdict`, `atlas_verdict`, `basin_verdict`: overall verdict and layers.
- `robustness_score`: as in `RobustChaosCertificate`; the atlas part is the smallest coverage times the fraction of
  slices that passed.
- `a_min`, `a_max`, `b_min`, `b_max`: bounding box.
- `area`: sum of the cell areas, in the product of the parameter units.
- `leaf_cell_count`, `finest_depth`, `coarsest_depth`: cells of the adaptive map and their refinement levels.
- `lyapunov_n_total`, `lyapunov_n_resolved`, `lyapunov_n_positive`, `lyapunov_positive_fraction`,
  `lyapunov_resolved_fraction`, `lyapunov_min_resolved_exponent`: the Lyapunov layer. The unit is
  `RobustChaosRegionResult.lyapunov_normalization`.
- `atlas_slice_count`, `atlas_passed_slices`, `atlas_coverage_effort`, `atlas_stable_evidence_count`: atlas
  searches along lines through the region.
- `basin_knot_count`, `basin_n_total`, `basin_n_resolved`, `basin_n_chaotic`, `basin_chaotic_fraction`,
  `basin_resolved_fraction`: tested parameter points and their initial conditions.
- `boundary_margin`: smallest distance to a regime boundary, see [`regime_boundary_distances`](@ref); `NaN` if unknown.
- `boundary_edge_censored`: `true` if the edge of the map limits a distance, which makes it a lower bound.
- `counter_evidence`: one message per layer that did not pass, and `boundary:edge_censored` if
  `boundary_edge_censored` is `true`.
- `certificate_items`: the individual checks as dictionaries.
"""
struct RobustChaosRegion
    id::Int
    verdict::Symbol
    robustness_score::Float64
    a_min::Float64
    a_max::Float64
    b_min::Float64
    b_max::Float64
    area::Float64
    leaf_cell_count::Int
    finest_depth::Int
    coarsest_depth::Int
    lyapunov_verdict::Symbol
    lyapunov_positive_fraction::Float64
    lyapunov_resolved_fraction::Float64
    lyapunov_min_resolved_exponent::Float64
    lyapunov_n_total::Int
    lyapunov_n_resolved::Int
    lyapunov_n_positive::Int
    atlas_verdict::Symbol
    atlas_slice_count::Int
    atlas_passed_slices::Int
    atlas_coverage_effort::Float64
    atlas_stable_evidence_count::Int
    basin_verdict::Symbol
    basin_knot_count::Int
    basin_chaotic_fraction::Float64
    basin_resolved_fraction::Float64
    basin_n_total::Int
    basin_n_resolved::Int
    basin_n_chaotic::Int
    boundary_margin::Float64
    boundary_edge_censored::Bool
    counter_evidence::Vector{String}
    certificate_items::Vector{Dict{String, Any}}
end

"""
    RobustChaosRegionResult

Result of `robust_chaos_region_certificate`.

# Fields
- `regions`: the regions examined.
- `candidate_leaf_count`, `rejected_leaf_count`: cells of the adaptive map with a candidate status, and those in
  regions below the minimum area.
- `adaptive_budget_used`, `adaptive_total_budget`, `adaptive_budget_exhausted`, `adaptive_uninspected_cell_count`,
  `adaptive_max_depth_reached`, `adaptive_max_depth_allowed`: effort of the map, see [`AdaptiveMapResult`](@ref).
- `lyapunov_method`, `lyapunov_normalization`: method and unit of the exponents, see [`LyapunovFieldResult`](@ref).
- `boundary_edge_policy`: treatment of the map edge, see [`regime_boundary_distances`](@ref).
- `certificate_items`: the individual checks as dictionaries.
"""
struct RobustChaosRegionResult
    regions::Vector{RobustChaosRegion}
    system_name::String
    param_names::Tuple{Symbol, Symbol}
    candidate_leaf_count::Int
    rejected_leaf_count::Int
    adaptive_budget_used::Int
    adaptive_total_budget::Int
    adaptive_budget_exhausted::Bool
    adaptive_uninspected_cell_count::Int
    adaptive_max_depth_reached::Int
    adaptive_max_depth_allowed::Int
    lyapunov_method::Symbol
    lyapunov_normalization::Symbol
    boundary_edge_policy::Symbol
    timestamp::DateTime
    certificate_items::Vector{Dict{String, Any}}
end

"""
    ChaosDesignVariable(name, param_index, lower, upper)

A parameter that `design_chaos_source` may vary between `lower` and `upper`.
"""
struct ChaosDesignVariable
    name::Symbol
    param_index::Int
    lower::Float64
    upper::Float64

    function ChaosDesignVariable(name::Symbol, param_index::Int, lower::Real, upper::Real)
        isempty(String(name)) && throw(ArgumentError("ChaosDesignVariable.name must not be empty."))
        param_index >= 1 || throw(ArgumentError(
            "ChaosDesignVariable.param_index must be >= 1; got $param_index."))
        lo = Float64(lower)
        hi = Float64(upper)
        isfinite(lo) && isfinite(hi) && hi > lo || throw(ArgumentError(
            "ChaosDesignVariable requires finite bounds with upper > lower; got [$lo, $hi]."))
        return new(name, param_index, lo, hi)
    end
end

"""
    ChaosDesignTarget(; min_amplitude=0.0, max_amplitude=Inf, min_spectral_flatness=0.0,
                      min_robustness_score=0.0)

Requirements on a candidate of `design_chaos_source`.

The amplitude is peak to peak, in the unit of the observed state variable. The spectral flatness is near 0 for a few
sharp lines and about 0.56 for white noise, and the robustness score is the one of `RobustChaosCertificate`.
"""
struct ChaosDesignTarget
    min_amplitude::Float64
    max_amplitude::Float64
    min_spectral_flatness::Float64
    min_robustness_score::Float64

    function ChaosDesignTarget(;
        min_amplitude::Real=0.0,
        max_amplitude::Real=Inf,
        min_spectral_flatness::Real=0.0,
        min_robustness_score::Real=0.0,
    )
        min_amp = Float64(min_amplitude)
        max_amp = Float64(max_amplitude)
        flatness = Float64(min_spectral_flatness)
        robustness = Float64(min_robustness_score)
        isfinite(min_amp) && min_amp >= 0.0 || throw(ArgumentError(
            "ChaosDesignTarget.min_amplitude must be finite and >= 0."))
        (isfinite(max_amp) || max_amp == Inf) && max_amp > min_amp || throw(ArgumentError(
            "ChaosDesignTarget.max_amplitude must be greater than min_amplitude and finite or Inf."))
        0.0 <= flatness <= 1.0 || throw(ArgumentError(
            "ChaosDesignTarget.min_spectral_flatness must be in [0, 1]."))
        0.0 <= robustness <= 1.0 || throw(ArgumentError(
            "ChaosDesignTarget.min_robustness_score must be in [0, 1]."))
        return new(min_amp, max_amp, flatness, robustness)
    end
end

"""
    ChaosDesignCandidate

One evaluated set of design values.

# Fields
- `design_values`: values in the order of the design variables.
- `certificate`: the `RobustChaosCertificate` of the candidate.
- `signal_status`: `:ok`, `:diverged` or `:insufficient_samples`.
- `amplitude`, `spectral_flatness_value`: see [`ChaosDesignTarget`](@ref); `nothing` unless the signal is `:ok`.
- `feasible`: `true` if the certificate is `:certified` and all targets are met.
- `robust_score`, `amplitude_score`, `flatness_score`, `objective`: scores from 0 to 1 and their product. A high
  objective does not imply that the candidate is feasible.
"""
struct ChaosDesignCandidate
    design_values::Vector{Float64}
    certificate::RobustChaosCertificate
    signal_status::Symbol
    amplitude::Union{Nothing, Float64}
    spectral_flatness_value::Union{Nothing, Float64}
    feasible::Bool
    robust_score::Float64
    amplitude_score::Float64
    flatness_score::Float64
    objective::Float64
end

"""
    ChaosDesignResult

Result of `design_chaos_source`.

`ranked_candidates` lists the feasible candidates first and then sorts by objective. `best_candidate` is the first
of them, so check its `feasible` field. If `budget_reached` is `true`, the search stopped at the evaluation limit.
"""
struct ChaosDesignResult
    system_name::String
    operating_band::Tuple{Float64, Float64}
    operating_param_index::Int
    variables::Vector{ChaosDesignVariable}
    target::ChaosDesignTarget
    candidates::Vector{ChaosDesignCandidate}
    ranked_candidates::Vector{ChaosDesignCandidate}
    best_candidate::Union{Nothing, ChaosDesignCandidate}
    n_evaluated::Int
    n_feasible::Int
    budget_reached::Bool
    refinement_levels_completed::Int
    timestamp::DateTime
end

const _BORDER_COLLISION_CONVENTION =
    "Feigin/Simpson/di Bernardo border-collision classification for continuous piecewise-smooth " *
    "maps. Persistence vs nonsmooth fold from sign(det(I-A_L)*det(I-A_R)); companion 2q-cycle " *
    "creation from sign(det(I+A_L)*det(I+A_R)). A_L, A_R are the one-sided q-return Jacobians " *
    "(guard-negative and guard-positive branch at the colliding phase) and differ only at the " *
    "colliding phase. Stability is reported separately; the classification never infers chaos, " *
    "robust chaos, period-adding, torus creation, or any spectral-radius verdict."

"""
    BorderCollisionClassification

Outcome of a border collision of a continuous piecewise-smooth map, see [`border_collision_classify`](@ref).

`L` denotes the side with a negative guard and `R` the positive side. The classification says which cycles exist
near the collision. For chaos see [`border_scenario_predict`](@ref).

# Fields
- `scenario`: `:persistence` (one cycle on each side of the collision), `:nonsmooth_fold` (two cycles on one side,
  none on the other), either of them with the suffix `_with_companion_cycle` (a cycle of twice the period also
  appears), or `:undetermined`.
- `status`: `:ok`, or why there is no scenario: `:noncontinuous`, `:nontransversal`, `:degenerate` (an eigenvalue
  at +1 or -1), `:multiple_border_phases`, `:invalid` (unusable input) or `:unavailable` (no one-sided Jacobians).
- `period`, `jacobian_L`, `jacobian_R`: period `q` and the one-sided Jacobians `A_L`, `A_R` of `q` iterations.
- `det_I_minus_L`, `det_I_minus_R`, `persistence_product`, `persistence_sign`: `det(I - A)` and the product of
  both; a positive sign means persistence, a negative one a nonsmooth fold.
- `det_I_plus_L`, `det_I_plus_R`, `companion_product`, `companion_sign`: `det(I + A)` and the product of both; a
  negative sign means a companion cycle. Values that were not computed are `NaN`, signs `0`.
- `sigma_plus_L`, `sigma_plus_R`, `sigma_minus_L`, `sigma_minus_R`, `sigma_reliable`: numbers of real eigenvalues
  above +1 and below -1, and whether they can be trusted.
- `spectrum_L`, `spectrum_R`, `spectral_radius_L`, `spectral_radius_R`, `stable_L`, `stable_R`: eigenvalues and
  stability on each side; `nothing` if marginal or unknown.
- `companion_exists`, `companion_stable`, `companion_spectral_radius`, `companion_multipliers`: the companion
  cycle; the last three have a meaning only if it exists.
- `companion_admissible`: `nothing`, because the Jacobians do not decide it.
- `transversality_measure`, `transversal`: change of the guard per unit of the parameter, and whether it is
  not zero.
- `continuous`, `continuity_residual`, `continuity_tolerance`: test of the continuity of the map at the border. The
  residual is the larger of the mismatch of the Jacobians and the magnitude of `jump`.
- `jump`: jump of the map at the border, signed for a scalar map, see [`border_collision_classify`](@ref). A value of 0
  can also mean that a difference was found but not confirmed as a jump; `nothing` means that it was not measured.
- `generic`: whether all conditions of the classification hold.
- `inference`, `warnings`, `convention`: explanation in words, problems, and sign conventions.
"""
struct BorderCollisionClassification
    scenario::Symbol
    status::Symbol
    period::Int

    det_I_minus_L::Float64
    det_I_minus_R::Float64
    det_I_plus_L::Float64
    det_I_plus_R::Float64
    persistence_product::Float64
    persistence_sign::Int
    companion_product::Float64
    companion_sign::Int

    sigma_plus_L::Union{Nothing, Int}
    sigma_plus_R::Union{Nothing, Int}
    sigma_minus_L::Union{Nothing, Int}
    sigma_minus_R::Union{Nothing, Int}
    sigma_reliable::Bool

    spectrum_L::Vector{ComplexF64}
    spectrum_R::Vector{ComplexF64}

    stable_L::Union{Nothing, Bool}
    stable_R::Union{Nothing, Bool}
    spectral_radius_L::Float64
    spectral_radius_R::Float64

    companion_exists::Union{Nothing, Bool}
    companion_admissible::Union{Nothing, Bool}
    companion_stable::Union{Nothing, Bool}
    companion_spectral_radius::Union{Nothing, Float64}
    companion_multipliers::Vector{ComplexF64}

    transversal::Union{Nothing, Bool}
    transversality_measure::Union{Nothing, Float64}

    continuous::Union{Nothing, Bool}
    continuity_residual::Union{Nothing, Float64}
    continuity_tolerance::Float64
    jump::Union{Nothing, Float64}

    generic::Bool

    jacobian_L::Matrix{Float64}
    jacobian_R::Matrix{Float64}

    inference::String
    warnings::Vector{String}
    convention::String
end

function BorderCollisionClassification(;
        scenario::Symbol,
        status::Symbol,
        period::Integer=1,
        det_I_minus_L::Real=NaN,
        det_I_minus_R::Real=NaN,
        det_I_plus_L::Real=NaN,
        det_I_plus_R::Real=NaN,
        persistence_product::Real=NaN,
        persistence_sign::Integer=0,
        companion_product::Real=NaN,
        companion_sign::Integer=0,
        sigma_plus_L::Union{Nothing, Integer}=nothing,
        sigma_plus_R::Union{Nothing, Integer}=nothing,
        sigma_minus_L::Union{Nothing, Integer}=nothing,
        sigma_minus_R::Union{Nothing, Integer}=nothing,
        sigma_reliable::Bool=false,
        spectrum_L::AbstractVector=ComplexF64[],
        spectrum_R::AbstractVector=ComplexF64[],
        stable_L::Union{Nothing, Bool}=nothing,
        stable_R::Union{Nothing, Bool}=nothing,
        spectral_radius_L::Real=NaN,
        spectral_radius_R::Real=NaN,
        companion_exists::Union{Nothing, Bool}=nothing,
        companion_admissible::Union{Nothing, Bool}=nothing,
        companion_stable::Union{Nothing, Bool}=nothing,
        companion_spectral_radius::Union{Nothing, Real}=nothing,
        companion_multipliers::AbstractVector=ComplexF64[],
        transversal::Union{Nothing, Bool}=nothing,
        transversality_measure::Union{Nothing, Real}=nothing,
        continuous::Union{Nothing, Bool}=nothing,
        continuity_residual::Union{Nothing, Real}=nothing,
        continuity_tolerance::Real=NaN,
        jump::Union{Nothing, Real}=nothing,
        generic::Bool=false,
        jacobian_L::AbstractMatrix=Matrix{Float64}(undef, 0, 0),
        jacobian_R::AbstractMatrix=Matrix{Float64}(undef, 0, 0),
        inference::AbstractString="",
        warnings::AbstractVector=String[],
        convention::AbstractString=_BORDER_COLLISION_CONVENTION)
    return BorderCollisionClassification(
        scenario, status, Int(period),
        Float64(det_I_minus_L), Float64(det_I_minus_R),
        Float64(det_I_plus_L), Float64(det_I_plus_R),
        Float64(persistence_product), Int(persistence_sign),
        Float64(companion_product), Int(companion_sign),
        sigma_plus_L === nothing ? nothing : Int(sigma_plus_L),
        sigma_plus_R === nothing ? nothing : Int(sigma_plus_R),
        sigma_minus_L === nothing ? nothing : Int(sigma_minus_L),
        sigma_minus_R === nothing ? nothing : Int(sigma_minus_R),
        sigma_reliable,
        collect(ComplexF64, spectrum_L), collect(ComplexF64, spectrum_R),
        stable_L, stable_R, Float64(spectral_radius_L), Float64(spectral_radius_R),
        companion_exists, companion_admissible, companion_stable,
        companion_spectral_radius === nothing ? nothing : Float64(companion_spectral_radius),
        collect(ComplexF64, companion_multipliers),
        transversal, transversality_measure === nothing ? nothing : Float64(transversality_measure),
        continuous, continuity_residual === nothing ? nothing : Float64(continuity_residual),
        Float64(continuity_tolerance), jump === nothing ? nothing : Float64(jump),
        generic,
        Matrix{Float64}(jacobian_L), Matrix{Float64}(jacobian_R),
        String(inference), collect(String, warnings), String(convention))
end

"""
    BorderCollisionPoint

A border collision of a cycle, located by `border_collision_at_cycle` or `border_collision_points`.

# Fields
- `param`: parameter value; `NaN` if the cycle was given without a swept parameter.
- `orbit`, `period`: the points of the cycle and their number.
- `colliding_phase`: index of the point on the border; `0` if it could not be determined.
- `itinerary`: side of each point (`-1` or `1`, and `0` for the colliding point); empty if undetermined.
- `event_name`, `guard_component`, `guard_values`: the guard, its component and its value at each point.
- `classification`: the `BorderCollisionClassification`.
- `converged`: whether location, Jacobians and classification all succeeded.
"""
struct BorderCollisionPoint
    param::Float64
    orbit::Vector{Vector{Float64}}
    colliding_phase::Int
    itinerary::Vector{Int}
    event_name::String
    guard_component::Int
    guard_values::Vector{Float64}
    period::Int
    classification::BorderCollisionClassification
    converged::Bool
end

function BorderCollisionPoint(param::Real, orbit::AbstractVector, colliding_phase::Integer,
                              itinerary::AbstractVector, event_name::AbstractString,
                              guard_component::Integer, guard_values::AbstractVector,
                              period::Integer, classification::BorderCollisionClassification,
                              converged::Bool)
    return BorderCollisionPoint(
        Float64(param),
        [collect(Float64, phase) for phase in orbit],
        Int(colliding_phase),
        collect(Int, itinerary),
        String(event_name),
        Int(guard_component),
        collect(Float64, guard_values),
        Int(period),
        classification,
        converged)
end

"""
    BorderScenarioRung

One itinerary of the period-adding (Farey) order.

`word` is the itinerary, the sequence of sides `L` and `R`, and `rotation_numerator / period` its rotation number. It
joins `left_parent` and `right_parent`, which are `nothing` for the two itineraries of one symbol.
"""
struct BorderScenarioRung
    word::String
    rotation_numerator::Int
    period::Int
    left_parent::Union{Nothing, String}
    right_parent::Union{Nothing, String}
end

function BorderScenarioRung(word::AbstractString, rotation_numerator::Integer,
                            period::Integer, left_parent, right_parent)
    period >= 1 || throw(ArgumentError("BorderScenarioRung period must be >= 1; got $period."))
    0 <= rotation_numerator <= period || throw(ArgumentError(
        "BorderScenarioRung rotation numerator must lie in 0:period; got $rotation_numerator/$period."))
    return BorderScenarioRung(String(word), Int(rotation_numerator), Int(period),
        left_parent === nothing ? nothing : String(left_parent),
        right_parent === nothing ? nothing : String(right_parent))
end

"""
    BorderScenarioPrediction

Expected dynamics beyond a border collision, see [`border_scenario_predict`](@ref).

# Fields
- `status`: `:ok` or `:refused` (see `warnings`).
- `model`: `:bcnf_2d` (two-dimensional border-collision normal form), `:scalar_pwl` (piecewise-linear map of one
  variable) or `:unsupported`.
- `classification`: the `BorderCollisionClassification` it is based on.
- `bcnf_parameters`: trace `tau` and determinant `delta` of the Jacobian on each side.
- `predicted_cascade`: `:robust_chaos_candidate`, `:period_adding_order`, `:none` or `:undetermined`.
- `robust_chaos_verdict`: `:glendinning_fixed_point_candidate` (trapping and homoclinic inequalities hold),
  `:byg_trapping_candidate` (trapping inequality only), `:inside_bcnf_rc_wedge`, `:outside_bcnf_rc` or
  `:not_applicable`.
- `robust_chaos_conditions`, `validity_region`: evaluated inequalities, and the assumptions of the prediction.
- `period_adding_rungs`: the period-adding order, for a map of one variable with a jump at the border.
- `inference`, `warnings`, `convention`: explanation in words, problems, and version of the conventions.
"""
struct BorderScenarioPrediction
    status::Symbol
    model::Symbol
    classification::BorderCollisionClassification
    bcnf_parameters::Dict{String, Float64}
    predicted_cascade::Symbol
    robust_chaos_verdict::Symbol
    robust_chaos_conditions::Dict{String, Any}
    period_adding_rungs::Vector{BorderScenarioRung}
    validity_region::Dict{String, Any}
    inference::String
    warnings::Vector{String}
    convention::String
end

function BorderScenarioPrediction(; status::Symbol, model::Symbol,
        classification::BorderCollisionClassification,
        bcnf_parameters::AbstractDict=Dict{String, Float64}(),
        predicted_cascade::Symbol=:undetermined,
        robust_chaos_verdict::Symbol=:not_applicable,
        robust_chaos_conditions::AbstractDict=Dict{String, Any}(),
        period_adding_rungs::AbstractVector{BorderScenarioRung}=BorderScenarioRung[],
        validity_region::AbstractDict=Dict{String, Any}(),
        inference::AbstractString="",
        warnings::AbstractVector=String[],
        convention::AbstractString="border-scenario-v1")
    params = Dict{String, Float64}(String(k) => Float64(v) for (k, v) in bcnf_parameters)
    conditions = Dict{String, Any}(String(k) => v for (k, v) in robust_chaos_conditions)
    region = Dict{String, Any}(String(k) => v for (k, v) in validity_region)
    return BorderScenarioPrediction(status, model, classification, params, predicted_cascade,
        robust_chaos_verdict, conditions, collect(BorderScenarioRung, period_adding_rungs),
        region, String(inference), collect(String, warnings), String(convention))
end

"""
    BorderScenarioVerification

Comparison of a parameter sweep with a `BorderScenarioPrediction`.

# Fields
- `consistency_passed`: whether the sweep agrees with the prediction.
- `status`, `prediction_status`: `:ok` or `:refused`, for the comparison and for the prediction.
- `verification_kind`: `:period_sequence`, `:finite_time_chaos` or `:not_applicable`.
- `param_values`, `observed_periods`: swept values and detected periods; `0` means none found or diverged.
- `observed_runs`: consecutive samples with equal period. For chaos the last entry is a Lyapunov summary.
- `lyapunov_exponents`, `lyapunov_statuses`: exponents per iteration and their estimation statuses.
- `positive_lyapunov_fraction`, `aperiodic_fraction`: fractions of all samples; `NaN` if not applicable. Diverged
  orbits do not count as aperiodic.
- `matched_prefix_length`, `required_prefix_length`: number of leading periods that agree with the expected
  sequence, and the number needed.
- `inference`, `warnings`: explanation in words, and problems.
"""
struct BorderScenarioVerification
    status::Symbol
    prediction_status::Symbol
    verification_kind::Symbol
    param_values::Vector{Float64}
    observed_periods::Vector{Int}
    observed_runs::Vector{Dict{String, Any}}
    lyapunov_exponents::Vector{Float64}
    lyapunov_statuses::Vector{Symbol}
    positive_lyapunov_fraction::Float64
    aperiodic_fraction::Float64
    matched_prefix_length::Int
    required_prefix_length::Int
    consistency_passed::Bool
    inference::String
    warnings::Vector{String}
end

function BorderScenarioVerification(; status::Symbol, prediction_status::Symbol,
        verification_kind::Symbol=:period_sequence,
        param_values::AbstractVector, observed_periods::AbstractVector{<:Integer},
        observed_runs::AbstractVector=Dict{String, Any}[],
        lyapunov_exponents::AbstractVector{<:Real}=Float64[],
        lyapunov_statuses::AbstractVector{Symbol}=Symbol[],
        positive_lyapunov_fraction::Real=NaN,
        aperiodic_fraction::Real=NaN,
        matched_prefix_length::Integer=0, required_prefix_length::Integer=0,
        consistency_passed::Bool=false, inference::AbstractString="",
        warnings::AbstractVector=String[])
    return BorderScenarioVerification(status, prediction_status, verification_kind,
        collect(Float64, param_values), collect(Int, observed_periods),
        collect(Dict{String, Any}, observed_runs), collect(Float64, lyapunov_exponents),
        collect(Symbol, lyapunov_statuses), Float64(positive_lyapunov_fraction),
        Float64(aperiodic_fraction), Int(matched_prefix_length),
        Int(required_prefix_length), consistency_passed, String(inference),
        collect(String, warnings))
end
