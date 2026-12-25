"""
    ComponentMonteCarloResult

Circuits drawn and classified by `component_monte_carlo`.

# Fields
- `part_names`: names of the columns of `values`.
- `values`: part values, one row per circuit.
- `parameters`: system parameters built from each row.
- `outcomes`: one `OperatingPointResult` per circuit (row) and initial state (column).
- `circuits_per_lot`: number of consecutive circuits built from the same lots of parts.
- `parts`: the `CircuitPart`s drawn from, empty when stored values were supplied.
- `config`, `solver`, `reltol`, `abstol`, `initial_points`: classification settings. An empty
  `initial_points` means the default state of each system.
- `seed`, `label`, `system_name`, `library_version`, `timestamp`: provenance.
"""
struct ComponentMonteCarloResult
    part_names::Vector{Symbol}
    values::Matrix{Float64}
    parameters::Vector{Vector{Float64}}
    outcomes::Matrix{OperatingPointResult}
    circuits_per_lot::Int
    parts::Vector{CircuitPart}
    config::OperatingPointConfig
    solver::String
    reltol::Float64
    abstol::Float64
    initial_points::Vector{Vector{Float64}}
    seed::UInt64
    label::String
    system_name::String
    library_version::String
    timestamp::DateTime
end

"""
    part_values(result::ComponentMonteCarloResult, circuit) -> NamedTuple

Part values of one circuit, in the form passed to the `build` function.
"""
part_values(result::ComponentMonteCarloResult, circuit::Integer) =
    _named_values(result.part_names, view(result.values, circuit, :))

_named_values(names, values) = NamedTuple{Tuple(names)}(Tuple(values))

# FNV-1a. `hash` may change between Julia versions, which would change every draw.
function _stable_name_key(name::Symbol)
    key = 0xcbf29ce484222325
    for byte in codeunits(String(name))
        key = (key ⊻ byte) * 0x00000100000001b3
    end
    return key
end

# The uniform number depends only on seed, name and index, so adding a part or changing the thread
# count leaves every other draw as it was.
_part_uniform(seed::UInt64, name::Symbol, index::Int) = _keyed_uniform(_named_key(seed, name), index)

_named_key(seed::UInt64, name::Symbol) = _splitmix64(seed ⊻ _stable_name_key(name))

_keyed_uniform(key::UInt64, index::Int) =
    (Float64(_splitmix64(key ⊻ UInt64(index)) >> 12) + 0.5) * 2.0^-52

const _GAUSSIAN_CUT = 2.0

function _part_factor(part::CircuitPart, u::Float64)
    s = 2u - 1
    part.distribution === :loguniform && return (1 + part.tolerance)^s
    part.distribution === :gaussian &&
        return 1 + part.tolerance * sqrt(2) * erfinv(s * erf(_GAUSSIAN_CUT / sqrt(2))) / _GAUSSIAN_CUT
    return 1 + sign(s) * (part.excluded + (part.tolerance - part.excluded) * abs(s))
end

function _draw_part(part::CircuitPart, seed::UInt64, circuit::Int, circuits_per_lot::Int)
    factor = _part_factor(part, _part_uniform(seed, part.name, circuit))
    if part.lot_tolerance > 0
        lot_seed = _splitmix64(~seed)
        lot_index = cld(circuit, circuits_per_lot)
        lot_deviation = part.lot_tolerance * (2 * _part_uniform(lot_seed, part.lot, lot_index) - 1)
        factor = part.distribution === :loguniform ? factor * (1 + lot_deviation) : factor + lot_deviation
    end
    return part.nominal * factor
end

"""
    component_monte_carlo(build, parts, config=OperatingPointConfig(); n=1000, seed=1,
                          circuits_per_lot=1, kwargs...)
    component_monte_carlo(build, values, config=OperatingPointConfig(); circuits_per_lot=1, kwargs...)
        -> ComponentMonteCarloResult

Draw the part values of `n` circuits and classify each circuit with `classify_operating_point`.

`build(v)` receives the part values as a `NamedTuple` and returns `(system, parameters)`. It is
called once per circuit, one after another, before the threaded classification. Pass a vector of
`NamedTuple`s in place of `parts` to classify stored circuits.

With `circuits_per_lot > 1`, that many consecutive circuits share the lot deviations of their parts.

Each value depends only on the seed, the part and the circuit number, and for parts that share a lot
also on the lot name and `circuits_per_lot`.

A circuit whose equations leave their domain, for example through the square root of a negative number,
is recorded as `:integration_failed`.

# Keywords
- `initial_points`: initial states to classify from. Required for a `DiscreteMap`; a `ContinuousODE`
  starts from its default state when they are omitted.
- `solver`, `reltol`, `abstol`: ODE settings.
- `threaded`: classify the circuits in parallel; the results are the same either way.
- `label`: free text stored with the result.

# Example
```julia
parts = [CircuitPart(:C1, 1e-9, 0.05), CircuitPart(:C2, 0.2e-9, 0.05), CircuitPart(:trim, 1.0, 0.01)]
build(v) = (vilnius_oscillator(), [0.363 * v.trim, 30.0, v.C2 / v.C1])    # parameters a, b, ε
result = component_monte_carlo(build, parts; n=1000)
accepted_fraction(point -> point.period == 0, result)
```
"""
function component_monte_carlo(build, parts::AbstractVector{CircuitPart},
                               config::OperatingPointConfig=OperatingPointConfig();
                               n::Integer=1000, seed::Integer=1, circuits_per_lot::Integer=1, kwargs...)
    _check_draws(parts, n, seed)
    _check_lots(n, circuits_per_lot)
    drawn = _draw_circuits(parts, Int(n), UInt64(seed), Int(circuits_per_lot))
    return _component_monte_carlo(build, drawn.names, drawn.values, config, drawn.source; kwargs...)
end

function _check_draws(parts, n, seed)
    n >= 1 || throw(ArgumentError("n must be >= 1; got $n."))
    seed >= 0 || throw(ArgumentError("seed must be >= 0; got $seed."))
    isempty(parts) && throw(ArgumentError("parts must not be empty."))
    names = [part.name for part in parts]
    allunique(names) || throw(ArgumentError("part names must be unique; got $(join(names, ", "))."))
    return nothing
end

function _draw_circuits(parts, n::Int, seed::UInt64, circuits_per_lot::Int)
    values = [_draw_part(part, seed, i, circuits_per_lot) for i in 1:n, part in parts]
    source = (parts=collect(parts), seed=seed, circuits_per_lot=circuits_per_lot)
    return (names=[part.name for part in parts], values=values, source=source)
end

function component_monte_carlo(build, values::AbstractVector{<:NamedTuple},
                               config::OperatingPointConfig=OperatingPointConfig();
                               circuits_per_lot::Integer=1, kwargs...)
    stored = _stored_circuits(values, circuits_per_lot)
    return _component_monte_carlo(build, stored.names, stored.values, config, stored.source; kwargs...)
end

function _stored_circuits(values, circuits_per_lot)
    isempty(values) && throw(ArgumentError("values must not be empty."))
    names = collect(keys(first(values)))
    all(v -> collect(keys(v)) == names, values) || throw(ArgumentError(
        "every circuit must have the same part names in the same order."))
    _check_lots(length(values), circuits_per_lot)
    table = Float64[v[name] for v in values, name in names]
    source = (parts=CircuitPart[], seed=UInt64(0), circuits_per_lot=Int(circuits_per_lot))
    return (names=names, values=table, source=source)
end

_check_lots(n, circuits_per_lot) = circuits_per_lot >= 1 && n % circuits_per_lot == 0 ||
    throw(ArgumentError("circuits_per_lot must be >= 1 and divide the number of circuits; " *
        "got $n circuits and circuits_per_lot=$circuits_per_lot."))

# An auto-switching solver is a composite; its members identify it.
_solver_name(solver) = hasproperty(solver, :algs) ? join(_solver_name.(solver.algs), "+") :
    string(nameof(typeof(solver)))

function _build_circuit(build, names, values, i)
    sys, params = build(_named_values(names, view(values, i, :)))
    parameters = collect(Float64, params)
    all(isfinite, parameters) || throw(ArgumentError("circuit $i has a parameter that is not finite."))
    return sys, parameters
end

function _classify_circuits(circuits, starts, config; solver, reltol, abstol, threaded)
    outcomes = Matrix{OperatingPointResult}(undef, length(circuits), max(length(starts), 1))
    _foreach(vec(CartesianIndices(outcomes)), threaded) do index
        circuit, start = Tuple(index)
        sys, params = circuits[circuit]
        outcomes[index] = classify_operating_point(sys, params, config;
            initial_point=isempty(starts) ? nothing : starts[start],
            solver=solver, reltol=reltol, abstol=abstol)
    end
    return outcomes
end

function _foreach(f, items, threaded::Bool)
    if threaded && Threads.nthreads() > 1
        Threads.@threads :greedy for item in items
            f(item)
        end
    else
        foreach(f, items)
    end
    return nothing
end

function _checked_starts(values, initial_points)
    all(isfinite, values) || throw(ArgumentError("part values must be finite."))
    !isnothing(initial_points) && isempty(initial_points) &&
        throw(ArgumentError("initial_points must not be empty."))
    return isnothing(initial_points) ? Vector{Float64}[] : [collect(Float64, x) for x in initial_points]
end

# Classifies the circuits up to each number in `checkpoints` in turn and stops at the first one where
# `finished(outcomes)` holds. The result contains the classified circuits only.
function _component_monte_carlo(build, names::Vector{Symbol}, values::Matrix{Float64},
                                config::OperatingPointConfig, source,
                                checkpoints=(size(values, 1),), finished=(_ -> false);
                                initial_points::Union{Nothing, AbstractVector{<:AbstractVector}}=nothing,
                                solver=select_ode_solver("auto"), reltol::Float64=1e-8,
                                abstol::Float64=1e-8, threaded::Bool=true, label::AbstractString="")
    starts = _checked_starts(values, initial_points)
    parameters = Vector{Float64}[]
    outcomes = Matrix{OperatingPointResult}(undef, 0, max(length(starts), 1))
    system_name = ""
    for checkpoint in checkpoints
        circuits = [_build_circuit(build, names, values, i) for i in size(outcomes, 1)+1:checkpoint]
        isempty(starts) && foreach(circuit -> _default_start(first(circuit)), circuits)
        isempty(parameters) && (system_name = circuits[1][1].name)
        append!(parameters, last.(circuits))
        outcomes = vcat(outcomes, _classify_circuits(circuits, starts, config;
            solver=solver, reltol=reltol, abstol=abstol, threaded=threaded))
        finished(outcomes) && break
    end

    return ComponentMonteCarloResult(names, values[axes(outcomes, 1), :], parameters, outcomes,
        source.circuits_per_lot, source.parts, config, _solver_name(solver), reltol, abstol, starts,
        source.seed, String(label), system_name, _library_version(), now())
end

_binomial_upper(k::Real, n::Real, alpha::Float64) =
    k >= n ? 1.0 : beta_inc_inv(k + 1.0, Float64(n - k), 1 - alpha)[1]
_binomial_lower(k::Real, n::Real, alpha::Float64) =
    k <= 0 ? 0.0 : beta_inc_inv(Float64(k), n - k + 1.0, alpha)[1]
_binomial_interval(k::Real, n::Real, confidence::Real) =
    (lower=_binomial_lower(k, n, (1 - confidence) / 2), upper=_binomial_upper(k, n, (1 - confidence) / 2))

_accepts(accept, point) = _is_resolved(point) && accept(point)::Bool

_accepted_circuits(accept, outcomes) =
    [all(point -> _accepts(accept, point), circuit) for circuit in eachrow(outcomes)]

"""
    accepted_fraction(accept, result::ComponentMonteCarloResult; confidence=0.95) -> NamedTuple

Fraction of the circuits for which `accept` returns `true`, with an exact binomial (Clopper-Pearson) interval.

`accept` receives an `OperatingPointResult` and returns `true` or `false`, for example
`point -> point.period == 0` for a chaos source or `point -> point.period == 1` for a converter. A
circuit is accepted when `accept` returns `true` for every initial state. Circuits that diverged,
stopped oscillating or failed to integrate are rejected without calling `accept`.

# Returned fields
- `accepted`, `circuits`, `fraction`: number accepted, number drawn and their ratio.
- `lower`, `upper`: limits of the interval. With `circuits_per_lot > 1` every lot counts as one
  observation, because circuits from the same lot are correlated, and the interval is wide unless
  there are many lots.
- `failed`: row numbers of the circuits that diverged, stopped oscillating or failed to integrate.
- `unconfirmed`: row numbers of the circuits whose orbit closed but was not confirmed as stable. The
  rule `point.period == 0` accepts them.
- `lot_fractions`: accepted fraction of each lot, empty unless several circuits share a lot.
"""
function accepted_fraction(accept, result::ComponentMonteCarloResult; confidence::Real=0.95)
    0 < confidence < 1 || throw(ArgumentError("confidence must lie between 0 and 1; got $confidence."))
    circuits = collect(eachrow(result.outcomes))
    n = length(circuits)
    accepted = _accepted_circuits(accept, result.outcomes)
    per_lot = result.circuits_per_lot
    lot_fractions = per_lot == 1 ? Float64[] : [mean(lot) for lot in Iterators.partition(accepted, per_lot)]
    observations = n ÷ per_lot
    fraction = mean(accepted)
    return (
        accepted=count(accepted),
        circuits=n,
        fraction=fraction,
        _binomial_interval(fraction * observations, observations, confidence)...,
        failed=findall(circuit -> !all(_is_resolved, circuit), circuits),
        unconfirmed=findall(circuit -> any(_is_unconfirmed, circuit), circuits),
        lot_fractions=lot_fractions,
    )
end

# Largest gap between the distributions of `x` in the rejected and in the accepted circuits.
function _distribution_gap(x, accepted)
    order = sortperm(x)
    n_accepted, n_rejected = count(accepted), count(!, accepted)
    gap = 0.0
    accepted_below = 0
    for (k, i) in enumerate(order)
        accepted_below += accepted[i]
        is_last_of_equals = k == length(order) || x[order[k + 1]] > x[i]
        is_last_of_equals &&
            (gap = max(gap, abs(accepted_below / n_accepted - (k - accepted_below) / n_rejected)))
    end
    return gap
end

"""
    part_influence(accept, result::ComponentMonteCarloResult) -> Vector{NamedTuple}

Rank the parts by how strongly their values differ between the rejected and the accepted circuits.

`accept` is the rule described in `accepted_fraction`. Each entry has the fields

- `part`: name of the part;
- `separation`: largest difference between the cumulative distributions of the part value in the two
  sets (Kolmogorov-Smirnov distance), from 0 to 1. The distance of the value from its median is tested
  as well, so a part that fails at both ends of its range is found, and the larger result is returned;
- `chance_level`: when no part has any influence, the largest separation exceeds this value in at
  most 5 % of runs (large-sample approximation). It exceeds 1 when too few circuits were accepted or rejected to tell.

The list is empty when all circuits were accepted or all were rejected. Each part is examined on its own,
so two parts that matter only through their ratio both show a reduced separation.
"""
function part_influence(accept, result::ComponentMonteCarloResult)
    return _part_influence(result.part_names, result.values, _accepted_circuits(accept, result.outcomes),
        result.circuits_per_lot)
end

function _part_influence(names, values, accepted, circuits_per_lot)
    n, k = length(accepted), count(accepted)
    ranking = @NamedTuple{part::Symbol, separation::Float64, chance_level::Float64}[]
    0 < k < n || return ranking
    comparisons = 2 * length(names)
    chance_level = sqrt(log(2 * comparisons / 0.05) / 2 * n / (k * (n - k)) * circuits_per_lot)
    for (name, x) in zip(names, eachcol(values))
        separation = max(_distribution_gap(x, accepted), _distribution_gap(abs.(x .- median(x)), accepted))
        push!(ranking, (part=name, separation=separation, chance_level=chance_level))
    end
    return sort!(ranking; by=entry -> entry.separation, rev=true)
end
