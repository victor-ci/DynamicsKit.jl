"""
Core type definitions for dynamical systems and results.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# System types
# ═══════════════════════════════════════════════════════════════════════════════

"""
    DynamicalSystem

Abstract supertype for all dynamical systems.
"""
abstract type DynamicalSystem end

"""
    SwitchingEvent

Optional guard metadata for nonsmooth maps or flows. `guard(x, p)` returns a
signed distance-like value; values near zero indicate a border/grazing event.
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
    PoincareSection

Defines a Poincaré section for continuous-time systems.

# Fields
- `condition`: Function `(u, t, integrator) -> Real` — zero-crossing defines the section
- `direction`: `:up` (+1), `:down` (-1), or `:both` (0) — crossing direction to detect
- `projection`: Indices of state variables kept after section crossing (the Poincaré map coordinates)
- `template`: Optional full-state template used to lift projected section coordinates back to a full state
- `constant_normal`: Optional constant section normal vector (gradient of `condition` w.r.t. state),
  required for the GPU variational Lyapunov path; CPU paths derive the normal via automatic
  differentiation when this is empty. For coordinate-hyperplane sections (`u[k] = c`), the normal is
  the k-th unit vector. Leave empty for sections with non-constant normals (only CPU is supported there).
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
    DiscreteMap{F} <: DynamicalSystem

A discrete-time dynamical system (iterated map) `x_{n+1} = f(x_n, p)`.

# Fields
- `f`: Mapping function `(x::SVector, p::AbstractVector) -> SVector`
- `dim`: State space dimension
- `param_names`: Names of bifurcation parameters
- `name`: Human-readable system name
- `switching_events`: Optional guard functions for nonsmooth borders/grazing events
"""
struct DiscreteMap{F} <: DynamicalSystem
    f::F
    dim::Int
    param_names::Vector{Symbol}
    name::String
    switching_events::Vector{SwitchingEvent}
end

function DiscreteMap(f::F, dim::Int, param_names::Vector{Symbol}, name::String;
                     switching_events::AbstractVector{SwitchingEvent}=SwitchingEvent[]) where F
    DiscreteMap{F}(f, dim, param_names, name, collect(SwitchingEvent, switching_events))
end

"""
    ContinuousODE{F,S,G} <: DynamicalSystem

A continuous-time ODE system `du/dt = f(u, p, t)` with a Poincaré section.

# Fields
- `f`: ODE right-hand side `(du, u, p, t) -> nothing` (in-place; the CPU integration path)
- `dim`: Full state space dimension
- `section`: Poincaré section definition
- `param_names`: Names of bifurcation parameters
- `name`: Human-readable system name
- `tspan_hint`: Suggested integration time span for one return to section, in the time unit of the equations.
  Choose it close to the longest return; time limits and the first solver step are derived from it
- `default_initial_state`: Default state used by brute-force and skeleton searches
- `default_params`: Default parameter vector used when callers omit `params`
- `switching_events`: Optional guard functions for nonsmooth borders/grazing events
- `f_svector`: Optional GPU-compatible out-of-place right-hand side
  `(u::SVector, p, t) -> SVector` (`nothing` when unavailable). This is a *native* second
  form, not a wrapper around `f`: the in-place `f` stays the zero-overhead CPU hot-loop path,
  while `f_svector` is what the GPU ensemble path (`EnsembleGPUKernel`) requires (out-of-place,
  StaticArray in/out). Built-in continuous systems provide it; user/imported systems that only
  supply `f` leave it `nothing`, which makes them GPU-ineligible (never silently downgraded).

The extra `G` type parameter keeps `f_svector` concretely typed so it participates in GPU kernel
specialization; `G === Nothing` marks a system with no GPU right-hand side.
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

"""
    continuous_gpu_rhs(sys::ContinuousODE)

The system's GPU-compatible out-of-place SVector right-hand side, or `nothing` if it has none.
"""
continuous_gpu_rhs(sys::ContinuousODE) = sys.f_svector

"""
    has_continuous_gpu_rhs(sys::ContinuousODE) -> Bool

Whether `sys` carries a GPU-compatible out-of-place SVector right-hand side (`f_svector`), a
precondition for GPU-accelerating its Poincaré-map sweeps.
"""
has_continuous_gpu_rhs(sys::ContinuousODE) = sys.f_svector !== nothing

state_dim(sys::DiscreteMap) = sys.dim
state_dim(sys::ContinuousODE) = length(sys.section.projection)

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

"""Project a full ODE state onto the coordinates retained by the Poincaré section."""
_project_section_state(section::PoincareSection, u) = collect(Float64, u[section.projection])

"""Lift projected Poincaré coordinates back to a full state using the section template when available."""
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

# ═══════════════════════════════════════════════════════════════════════════════
# Result types
# ═══════════════════════════════════════════════════════════════════════════════

"""
    BruteForceResult

Result of a brute-force bifurcation diagram computation.
"""
struct BruteForceResult
    params::Vector{Float64}           # Bifurcation parameter values for each point
    points::Matrix{Float64}           # State values (n_points × dim)
    system_name::String
    param_name::Symbol
    timestamp::DateTime
end

"""
    LyapunovDiagramResult

Result of a 1D largest-Lyapunov-Exponent sweep over one bifurcation parameter. `lyapunov_method`
records the estimator that ran (`:variational` or `:two_trajectory`); results built without it,
including older serialized payloads, record `:two_trajectory`.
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

Result of a basins of attraction computation. For each (x, y) grid point,
stores the detected periodicity at a fixed parameter value.
"""
struct BasinsResult
    x_grid::Vector{Float64}           # x-axis grid values (initial condition 1)
    y_grid::Vector{Float64}           # y-axis grid values (initial condition 2)
    periodicity::Matrix{Int}          # Detected period at each (x, y) — size (nx × ny)
    bif_param::Float64                # Fixed bifurcation parameter value
    max_period::Int                   # Maximum period searched for
    system_name::String
    timestamp::DateTime
    x_index::Int
    y_index::Int
    ic_template::Vector{Float64}
    compute_backend::Symbol           # :cpu, or the GPU vendor (e.g. :cuda) that computed this grid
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

Full Lyapunov spectrum at a single operating point, from the Benettin/QR
(tangent-space) method. `exponents` are ordered from largest to smallest;
`convergence` stores the running finite-time estimate after each accumulated
reorthonormalization interval (size `sample_count` × `length(exponents)`), so the
approach to the reported values can be inspected. `total_time` is the accumulation
horizon: iteration count for discrete maps, elapsed time for continuous flows.
`kind` is `:discrete_map` or `:continuous_flow`.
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

Largest-Lyapunov-Exponent field over a 2D parameter sweep.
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
    compute_backend::Symbol           # :cpu, or the GPU vendor (e.g. :cuda) that computed this field
    lyapunov_method::Symbol           # :variational or :two_trajectory
    normalization::Symbol             # :flow_time, :per_return, :per_iteration, or :unspecified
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

Result of a 2D bifurcation map (two-parameter sweep). For each (a, b) grid point,
stores the detected periodicity of the attractor.
"""
struct BifurcationMapResult
    a_grid::Vector{Float64}           # First parameter grid values
    b_grid::Vector{Float64}           # Second parameter grid values
    periodicity::Matrix{Int}          # Detected period at each (a, b) — size (na × nb)
    max_period::Int                   # Maximum period searched for
    system_name::String
    param_names::Tuple{Symbol, Symbol}
    timestamp::DateTime
    lyapunov::Union{Nothing, LyapunovFieldResult}
    compute_backend::Symbol           # :cpu, or the GPU vendor (e.g. :cuda) that computed this grid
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

A single uniquely-evaluated sample produced by `adaptive_bifurcation_map`.
`depth == 0` identifies coarse-grid samples shared with the underlying
`BifurcationMapResult`; higher depths are refinement samples.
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

A terminal (leaf) cell in the adaptive quadtree produced by
`adaptive_bifurcation_map`.

Sample indices reference the `samples` vector of the containing
`AdaptiveMapResult` (1-based). `si_center` is `0` when the cell center was
not evaluated.

`terminal` records why this cell was not split further:
- `:interior` — all four corners share the same classification; the center was
  evaluated and agreed (si_center > 0).
- `:boundary` — corners disagree but their disagreement triggers were disabled, or
  corners/center disagree and `max_depth` was reached.
- `:budget_limited` — corners disagree but the remaining evaluation budget could not
  cover all required mid-point evaluations for a split.
- `:uninspected` — corners agree but the center was not evaluated (`si_center == 0`)
  because center-screening was blocked by budget exhaustion or the configured max depth.
"""
struct AdaptiveMapLeafCell
    a0::Float64; a1::Float64
    b0::Float64; b1::Float64
    ia0::Int; ia1::Int        # integer-lattice a coordinates
    ib0::Int; ib1::Int        # integer-lattice b coordinates
    depth::Int
    si_sw::Int                # sample index — corner (a0, b0)
    si_se::Int                # sample index — corner (a1, b0)
    si_nw::Int                # sample index — corner (a0, b1)
    si_ne::Int                # sample index — corner (a1, b1)
    si_center::Int            # sample index — center, 0 if unevaluated
    terminal::Symbol          # :interior | :boundary | :budget_limited | :uninspected
    reasons::Vector{Symbol}   # refinement triggers that flagged this cell
end

"""
    AdaptiveMapSegment

A classification boundary segment produced by categorical marching-squares
applied to the leaf cells of `adaptive_bifurcation_map`.

Physical endpoints: `(a0, b0)` – `(a1, b1)`, stored in canonical order
(`(a0, b0) <= (a1, b1)` lexicographically).

`key_a` and `key_b` are the two classification keys on either side,
each a `(status_code::Int, period::Int)` tuple in canonical order
(`key_a <= key_b`). Period values are not interpolated.

`ambiguity`:
- `:resolved` — two-key ordinary or center-disambiguated checkerboard cell.
- `:ambiguous` — checkerboard cell without a center evaluation; endpoints connect
  to the physical cell center as a conservative approximation.
- `:multi_region` — three or more distinct classifications present, or odd crossing
  count; each crossing midpoint connects to the physical cell center.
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

First-class result of `adaptive_bifurcation_map`. Contains the full set of
uniquely-evaluated samples, all quadtree leaf cells, extracted boundary segments,
and provenance summary.

The `coarse_result` field holds the standard `BifurcationMapResult` from the
initial uniform sweep. All `AdaptiveMapSample` entries at `depth == 0` correspond
exactly to the coarse grid, in column-major order `(i, j)` with `i` along the
a-axis and `j` along the b-axis.

Provenance:
- `total_budget` — requested upper bound on unique evaluations.
- `budget_used` — actual unique evaluations (coarse + refinement); always ≤ total_budget.
- `coarse_evaluations` — number of coarse-grid samples.
- `refinement_evaluations` — unique refinement-only samples evaluated.
- `budget_exhausted` — true when budget prevented at least one otherwise-eligible
  refinement split or center-screening step; false when all triggered and
  center-check-eligible cells were processed.
- `uninspected_cell_count` — number of `:uninspected` leaf cells (uniform corners,
  `si_center == 0`) whose center was not evaluated due to budget exhaustion or the
  configured max depth.
- `max_depth_reached` — deepest subdivision level actually created.
- `max_depth_allowed` — the configured `AdaptiveMapConfig.max_depth`.
- `flagged_cells` — cells that triggered at least one refinement criterion
  (corner disagreement or center disagreement).
- `split_cells` — cells that were actually split.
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

Result of a continuous-time phase portrait integration.
"""
struct PhasePortraitResult
    t::Vector{Float64}                # Retained trajectory timestamps
    trajectory::Matrix{Float64}       # Retained full-state trajectory (n_points × dim)
    poincare_points::Matrix{Float64}  # Full-state Poincaré section crossings (n_points × dim)
    params::Vector{Float64}
    system_name::String
    state_names::Vector{Symbol}
    timestamp::DateTime
end

"""
    PowerSpectrumResult

Time-domain tail and one-sided power spectrum for one observed state coordinate.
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

Tracked codimension-2 bifurcation curve assembled from repeated 1D continuation
slices across a second parameter.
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

Codimension-2 bifurcation curve obtained by continuing a minimally augmented
defining system (fixed point + bifurcation condition) in the secondary
parameter. Samples are ordered along the continuation arc, so the curve may
fold back in either parameter. `states` and `defining_vectors` hold one column
per sample (the fixed point and the defining eigenvector; for `:ns` curves the
defining vector is complex and `defining_vectors`/`defining_vectors_imag`
carry its real/imaginary parts while `phase_angles` holds the multiplier angle
θ with μ = e^{iθ}; for `:pd`/`:fold` curves `defining_vectors_imag` is empty
and `phase_angles` is NaN). Diagnostics vectors are empty/NaN when
`Codim2Config.curve_diagnostics` was `false`.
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

Result of a continuation branch computation.
"""
struct BranchResult
    branch::Any                       # BifurcationKit ContResult
    period::Int
    system_name::String
    param_name::Symbol
    timestamp::DateTime
end

"""
    OrbitBranchResult

Result of a full-orbit periodic-orbit continuation by collocation. Unlike `BranchResult`
(a continued fixed point of the Poincaré return map), this carries the whole continued
family of time-parameterized orbits: `branch` is the BifurcationKit periodic-orbit
`ContResult` and `coll` the collocation problem needed to decode each stored orbit and
its period. `period` is the requested topological period (number of section returns per
cycle). `base_params`, `param_index`, and `linked_param_indices` record the
parameter-injection mapping so orbit stability can be evaluated at any branch point.
"""
struct OrbitBranchResult
    branch::Any                       # BifurcationKit periodic-orbit ContResult
    coll::Any                         # BifurcationKit Collocation problem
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

One normalized orbit sampled from a homoclinic continuation branch. `states`
is a `dim × length(t)` matrix. The branch index ties the stored trajectory back
to the full parameter locus without retaining backend-specific BVP objects.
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

Typed event detected along a connecting-orbit locus. `kind` uses the standard
AUTO/HomCont test-function codes in lowercase (`:nns`, `:sh`, `:bt`, `:ofu`,
`:ifs`, and related values); `label` provides a stable human-readable
description. `status` records whether the test function was `:available`,
`:unavailable` (the geometry cannot support that codimension — e.g. an
inclination flip needs at least two stable or two unstable eigenvalues), or
`:degenerate`. `quality` is a bounded numerical-confidence indicator in `[0, 1]`
derived from how cleanly the test function crossed zero.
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

Plain-data connecting-orbit continuation result (homoclinic, heteroclinic,
homoclinic-to-saddle-cycle, or saddle-cycle-to-saddle-cycle). The full
two-parameter locus and saddle/cycle-phase diagnostics are retained columnarly;
bounded `orbits` preserve selected trajectories for inspection.

Numerical provenance is explicit: `residuals` is the converged projection
boundary-value residual norm at each locus sample, `corrector_paths` records
whether the primary Newton corrector or the damped-pseudoinverse fallback
produced each point, `connection_kind` is `:homoclinic`, `:heteroclinic`,
`:saddle_cycle`, or `:cycle_connection`, and `target_saddles` stores the target
equilibrium or target cycle phase point (equal to `saddles` for a homoclinic
connection). `test_statuses` preserves the
`:available`, `:unavailable`, or `:degenerate` status of every test function at
every locus sample. `diagnostics` carries free-form provenance (mesh size,
epsilon policy, seed origin, fallback counts, warnings). `source_period` and
`source_index` identify a collocation source orbit; both are zero for an explicit
seed. `source_primary_value` is always the primary parameter of the corrected
seed point, independent of continuation direction.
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

Automatic seed-discovery result for a saddle-cycle to saddle-cycle connecting
orbit. `source_cycle_states` and `target_cycle_states` are rotated so the
selected source and target phases are the first/last projection reference phases
used by `cycle_connection_continuation`; `orbit_guess` is the discovered
connecting trajectory segment and `truncation_time` its elapsed time.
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

Local guard diagnostics for a flow-side switching surface. `guard_value` is
`h(x,p)`, `normal` is `∇h`, `normal_velocity` is `∇h⋅f`, and
`normal_acceleration` is the directional derivative of `normal_velocity` along
the flow. `status` is `:ok` when all quantities are available.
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

Detected tangency between a continuous-flow orbit and a `SwitchingEvent`
guard. `status == :grazing` means `h = 0`, `∇h⋅f = 0`, and the second
normal derivative is nonzero within the configured tolerances;
`:degenerate` means the same first two conditions hold but genericity failed.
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

Orbit-level grazing detection result for a continuous-time system.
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

Two-parameter grazing locus assembled by solving a signed guard-margin
condition on repeated secondary-parameter slices. Each sample records the
primary/secondary coordinates and the corresponding grazing state when
available.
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

Consecutive guard samples classified from the one-sided normal velocities.
`kind` is `:attracting`, `:repelling`, `:crossing`, or `:degenerate`.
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

Sliding/crossing classification for sampled points on a switching surface.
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

Plain-data normal-form classification for a map bifurcation. `coefficient_name` is `:b`
for a fold, `:c` for a flip, and `:d` for a Neimark-Sacker point. `coefficient` is
`nothing` whenever the coefficient cannot be computed reliably; `status` and
`criticality` then state why no classification was made. `convention` records the
normalization and formula convention used for the coefficient.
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

Plain-data normal-form classification for a map codimension-two organising point.
`coefficient_names` and `coefficients` are paired arrays so the record remains
JSON-plain without relying on symbol-keyed dictionaries. `criticality` names the
sign-based local class when the reduction is nondegenerate; `status` is `:ok`,
`:degenerate`, or an explicit unavailable reason.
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

A period-doubling (`:pd`, multiplier crossing -1), fold (`:fold`, multiplier crossing
+1), or Neimark-Sacker (`:ns`, a complex-conjugate pair crossing the unit circle)
special point located on a continued map / Poincare return-map branch.
`critical_multiplier` is the representative critical multiplier; `test_value` is the
map test function at the located point; `converged` reports whether refinement reached
the bifurcation tolerance. Simultaneous Neimark-Sacker pairs are represented by separate
points distinguished by `critical_multiplier`. `normal_form` is the optional local
classification.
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

A codimension-2 bifurcation point detected on a `Codim2ContinuationResult` locus via
`codim2_special_points`. Supported kinds and their applicable loci:

- `:cusp` — fold normal-form coefficient `b = 1/2<p,B(q,q)>` crosses/vanishes (`:fold` locus)
- `:generalized_flip` — flip normal-form coefficient `c` changes sign (`:pd` locus)
- `:fold_flip` — a non-tracked second multiplier reaches ∓1 (`:pd` or `:fold` locus)
- `:resonance_1_1` — tracked unit-circle angle crosses 0 mod 2π (`:ns` locus)
- `:resonance_1_2` — tracked unit-circle angle crosses π mod 2π (`:ns` locus)
- `:bautin` — NS normal-form coefficient `d` changes sign (`:ns` locus)

`locus_kind` records which locus produced this point. `primary_param` and
`secondary_param` are the two-parameter coordinates of the located point. `state`
is the fixed-point state vector; `multipliers` is the full multiplier set (empty when
`Codim2Config.curve_diagnostics` was `false`). `test_value` is the scalar test
function at the located point (zero for interpolated detections). `converged` is
`true` only when Newton correction to the defining locus succeeded. `status` records
the resolution:

- `:interpolated` — point located by linear interpolation between two bracketing locus
  samples; state is not corrected back to the locus.
- `:sampled` — reported directly from the closest locus sample; no interpolation.
- `:unavailable` — detection was requested but required data (multipliers, normal-form
  coefficients) were absent or numerically unstable.

`normal_form` carries the codim-1 normal form used by coefficient detectors.
`codim2_normal_form` carries the codimension-two reduction when it is available;
otherwise it is `nothing` and `status` identifies the point-location status only.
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

Aggregated result containing brute-force and/or branch data.
"""
struct BifurcationResult
    brute_force::Union{BruteForceResult, Nothing}
    branches::Vector{BranchResult}
    system_name::String
    timestamp::DateTime
end

"""
    StableWindowEvidence

Plain-data record of a stable low-period orbit found on an atlas branch within a
`robust_chaos_certificate` search. Any such evidence means the region may not be
robustly chaotic under the configured search.

# Fields
- `branch_id`: Atlas branch record identifier (`AtlasBranchRecord.id`)
- `window_id`: Atlas window identifier (`AtlasWindow.id`)
- `period`: Period of the orbit
- `param_min`: Lower bound of the parameter sub-interval over which stability was confirmed
- `param_max`: Upper bound of that interval
- `stable_sample_count`: Number of branch points on this record classified as stable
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

Conservative certificate for a robust-chaos region, produced by `robust_chaos_certificate`.
Three analysis layers — Lyapunov sweep, continuation-atlas window search, and basin-of-attraction
Lyapunov re-estimation — are orchestrated and issue layered verdicts.

**Bounded semantics**: certification is bounded to the configured sampling, search periods, and
parameter range. It does **not** mathematically prove the absence of stable orbits or chaotic
behaviour outside the configured search.

# Overall verdicts
- `:certified`: all three layers passed with sufficient resolved coverage
- `:fragile`: at least one layer found positive evidence against chaos (stable periodic orbit, or
  chaotic fraction definitively too low)
- `:inconclusive`: no layer failed but coverage was insufficient to issue a certificate

# Robustness score ∈ [0, 1]
Conservative minimum of three layer scores:
- **Lyapunov**: `lyapunov_positive_fraction × lyapunov_resolved_fraction`
- **Atlas**: `0` if any stable evidence was found; otherwise the atlas coverage/effort measure
- **Basin**: `basin_chaotic_fraction × basin_resolved_fraction`

# Fields
- `param_min`, `param_max`: Audited scan interval (from `lyapunov.param_min/max`)
- `system_name`: System name
- `param_index`: Bifurcation parameter index shared by all three layers
- `lyapunov_verdict`, `atlas_verdict`, `basin_verdict`, `overall_verdict`: Layer verdicts
- `lyapunov_positive_fraction`: Fraction of *resolved* Lyapunov samples that are `:chaotic_candidate`
- `lyapunov_resolved_fraction`: Fraction of all Lyapunov samples with a finite estimate
- `lyapunov_min_resolved_exponent`: Minimum exponent among resolved samples (can be negative)
- `lyapunov_n_total`, `lyapunov_n_resolved`, `lyapunov_n_positive`: Lyapunov sample counts
- `atlas_searched_periods`: Periods searched by the atlas recon
- `atlas_search_complete`: Whether the atlas ran to completion, with neither its wall-clock budget nor its
  recovery-attempt budget refusing a search
- `atlas_coverage_effort`: Bounded [0, 1] measure of atlas window coverage effort
- `atlas_n_windows`, `atlas_n_covered`, `atlas_n_partial`, `atlas_n_unresolved`, `atlas_n_gaps`
- `atlas_unresolved_stability_count`: Branch samples whose stability could not be evaluated
- `stable_evidence`: `StableWindowEvidence` records (empty when atlas layer passes or is inconclusive)
- `basin_param`: Representative parameter value used for basin evaluation
- `basin_chaotic_fraction`: Fraction of *resolved* basin seeds classified as chaotic
- `basin_resolved_fraction`: Fraction of all basin seeds that were resolved
- `basin_n_total`, `basin_n_resolved`, `basin_n_chaotic`: Basin seed counts
- `basin_class_counts`: Classification → count for all basin seeds
- `robustness_score`: Conservative [0, 1] score (see above)
- `certificate_items`: Ordered audit trail (Vector of plain-data Dicts)
- `timestamp`: When the certificate was computed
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

One connected two-parameter candidate region checked by
`robust_chaos_region_certificate`. The verdict is bounded to the sampled
operating-map cells, Lyapunov-field grid, atlas slices, basin knots, and finite
search periods recorded in `certificate_items`.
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

Summary of a two-parameter robust-chaos region certification run. It records the
candidate-region discovery effort, all checked regions, and global budget/scale
provenance. Use `serialize_robust_chaos_region_result` for a versioned
JSON-plain representation.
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
    ChaosDesignVariable

One scalar design-parameter axis for `design_chaos_source`.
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
    ChaosDesignTarget

Amplitude, spectral-flatness, and certificate-robustness requirements applied to
every design candidate.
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

One evaluated design-space candidate. `objective` is the product of the robust,
amplitude, and spectral desirability scores; feasibility is reported separately
so a near miss cannot be mistaken for a design satisfying every target.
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

Bounded deterministic search result from `design_chaos_source`.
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

Plain-data classification of a border-collision bifurcation (BCB) of a **continuous**
piecewise-smooth map, following the Feigin/Simpson/di Bernardo determinant-sign theory.

`A_L`/`A_R` are the two one-sided ordered *q*-return Jacobians at the colliding phase
(`jacobian_L` = guard-negative branch, `jacobian_R` = guard-positive branch); for a
period-`q` collision they differ only in the colliding phase's one-sided factor.

# Scenario (only when `status === :ok`)
- `:persistence` — `sign(det(I-A_L)·det(I-A_R)) > 0`, no companion cycle
- `:nonsmooth_fold` — `sign(det(I-A_L)·det(I-A_R)) < 0`, no companion cycle
- `:persistence_with_companion_cycle` — persistence plus a companion `2q`-cycle
  (`sign(det(I+A_L)·det(I+A_R)) < 0`)
- `:nonsmooth_fold_with_companion_cycle` — nonsmooth fold plus a companion `2q`-cycle
- `:undetermined` — no scenario issued (see `status`)

# Status
- `:ok` — a generic scenario was issued
- `:noncontinuous` — the map is not continuous at the border (rank-one continuity/normal
  condition violated); classification is refused for discontinuous maps
- `:nontransversal` — the border/eigenvalue crossing is not transverse
- `:degenerate` — a `+1` or `-1` eigenvalue makes the determinant sign(s) ambiguous
- `:multiple_border_phases` — more than one phase/guard component sits on the border
- `:invalid` — non-square, mismatched, or non-finite Jacobians, or an unusable switching normal
- `:unavailable` — the one-sided return Jacobians could not be formed

Determinant invariants (`det_I_minus_*`, `det_I_plus_*`) and their sign products are the
robust classifiers. The `sigma_plus_*`/`sigma_minus_*` counts (real eigenvalues `> 1` and
`< -1`) are tolerance-aware diagnostics; `sigma_reliable` flags whether they are trustworthy.
Stability (`stable_L`/`stable_R`, `spectral_radius_*`) is reported separately and is `nothing`
when marginal. Companion-cycle fields are populated only when `status === :ok`;
`companion_admissible` remains `nothing` because admissibility is not decidable from the return
Jacobians alone.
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
        Float64(continuity_tolerance),
        generic,
        Matrix{Float64}(jacobian_L), Matrix{Float64}(jacobian_R),
        String(inference), collect(String, warnings), String(convention))
end

"""
    BorderCollisionPoint

A located border-collision of a period-`q` cycle on a continued map / return-map branch,
together with its `BorderCollisionClassification`.

# Fields
- `param`: Bifurcation parameter value at the collision (`NaN` when classifying a bare cycle
  without a swept parameter)
- `orbit`: The reconstructed `q`-cycle phases at the collision
- `colliding_phase`: 1-based index of the single phase sitting on the border
- `itinerary`: Sign of the colliding guard component at each phase (`0` at the colliding phase)
- `event_name`: Name of the `SwitchingEvent` whose guard collided
- `guard_component`: 1-based index of the guard component that collided (`1` for a scalar guard)
- `guard_values`: Colliding guard-component value at each phase
- `period`: Cycle period `q`
- `classification`: The determinant-sign classification
- `converged`: Whether both the collision refinement and the one-sided Jacobians converged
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

One symbolic rung in a Farey/Stern-Brocot period-adding ordering. `word` is the
left/right itinerary label, `rotation_numerator / period` is the corresponding
symbolic rotation number, and the parent labels identify the neighbouring words
whose concatenation produced this rung.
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

Prediction layer built from one-sided border-collision data. The determinant-sign
classification is retained, the 2-D BCNF reduction stores trace/determinant
parameters when available, robust-chaos conditions store the evaluated
Banerjee--Yorke--Grebogi / Glendinning inequalities, and `period_adding_rungs`
stores only the scalar Farey ordering that is valid under the 1-D discontinuous
piecewise-linear hypotheses.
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

Result of a targeted one-parameter sweep against a `BorderScenarioPrediction`.
`observed_runs` compresses consecutive samples with the same detected period;
`matched_prefix_length` compares the observed positive-period sequence with the
prediction's expected period list (or an explicitly supplied list).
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
