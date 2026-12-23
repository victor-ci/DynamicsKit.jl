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
function _part_uniform(seed::UInt64, name::Symbol, index::Int)
    bits = _splitmix64(_splitmix64(seed ⊻ _stable_name_key(name)) ⊻ UInt64(index))
    return (Float64(bits >> 12) + 0.5) * 2.0^-52
end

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
    n >= 1 || throw(ArgumentError("n must be >= 1; got $n."))
    seed >= 0 || throw(ArgumentError("seed must be >= 0; got $seed."))
    isempty(parts) && throw(ArgumentError("parts must not be empty."))
    names = [part.name for part in parts]
    allunique(names) || throw(ArgumentError("part names must be unique; got $(join(names, ", "))."))
    _check_lots(n, circuits_per_lot)
    values = [_draw_part(part, UInt64(seed), i, Int(circuits_per_lot)) for i in 1:n, part in parts]
    source = (parts=collect(parts), seed=UInt64(seed), circuits_per_lot=Int(circuits_per_lot))
    return _component_monte_carlo(build, names, values, config, source; kwargs...)
end

function component_monte_carlo(build, values::AbstractVector{<:NamedTuple},
                               config::OperatingPointConfig=OperatingPointConfig();
                               circuits_per_lot::Integer=1, kwargs...)
    isempty(values) && throw(ArgumentError("values must not be empty."))
    names = collect(keys(first(values)))
    all(v -> collect(keys(v)) == names, values) || throw(ArgumentError(
        "every circuit must have the same part names in the same order."))
    _check_lots(length(values), circuits_per_lot)
    table = Float64[v[name] for v in values, name in names]
    source = (parts=CircuitPart[], seed=UInt64(0), circuits_per_lot=Int(circuits_per_lot))
    return _component_monte_carlo(build, names, table, config, source; kwargs...)
end

_check_lots(n, circuits_per_lot) = circuits_per_lot >= 1 && n % circuits_per_lot == 0 ||
    throw(ArgumentError("circuits_per_lot must be >= 1 and divide the number of circuits; " *
        "got $n circuits and circuits_per_lot=$circuits_per_lot."))

# An auto-switching solver is a composite; its members identify it.
_solver_name(solver) = hasproperty(solver, :algs) ? join(_solver_name.(solver.algs), "+") :
    string(nameof(typeof(solver)))

function _build_circuits(build, names, values)
    return map(axes(values, 1)) do i
        sys, params = build(_named_values(names, view(values, i, :)))
        parameters = collect(Float64, params)
        all(isfinite, parameters) || throw(ArgumentError("circuit $i has a parameter that is not finite."))
        (sys, parameters)
    end
end

function _component_monte_carlo(build, names::Vector{Symbol}, values::Matrix{Float64},
                                config::OperatingPointConfig, source;
                                initial_points::Union{Nothing, AbstractVector{<:AbstractVector}}=nothing,
                                solver=select_ode_solver("auto"), reltol::Float64=1e-8,
                                abstol::Float64=1e-8, threaded::Bool=true, label::AbstractString="")
    all(isfinite, values) || throw(ArgumentError("part values must be finite."))
    circuits = _build_circuits(build, names, values)
    isnothing(initial_points) && foreach(circuit -> _default_start(first(circuit)), circuits)
    starts = isnothing(initial_points) ? Vector{Float64}[] : [collect(Float64, x) for x in initial_points]
    !isnothing(initial_points) && isempty(starts) && throw(ArgumentError("initial_points must not be empty."))

    outcomes = Matrix{OperatingPointResult}(undef, length(circuits), max(length(starts), 1))
    function classify!(index)
        circuit, start = Tuple(index)
        sys, params = circuits[circuit]
        outcomes[index] = classify_operating_point(sys, params, config;
            initial_point=isempty(starts) ? nothing : starts[start],
            solver=solver, reltol=reltol, abstol=abstol)
    end
    if threaded && Threads.nthreads() > 1
        Threads.@threads :greedy for index in vec(CartesianIndices(outcomes))
            classify!(index)
        end
    else
        foreach(classify!, CartesianIndices(outcomes))
    end

    return ComponentMonteCarloResult(names, values, last.(circuits), outcomes, source.circuits_per_lot,
        source.parts, config, _solver_name(solver), reltol, abstol, starts, source.seed, String(label),
        circuits[1][1].name, _library_version(), now())
end

_binomial_upper(k::Real, n::Real, alpha::Float64) =
    k >= n ? 1.0 : beta_inc_inv(k + 1.0, Float64(n - k), 1 - alpha)[1]
_binomial_lower(k::Real, n::Real, alpha::Float64) =
    k <= 0 ? 0.0 : beta_inc_inv(Float64(k), n - k + 1.0, alpha)[1]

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
function accepted_fraction(accept, result::ComponentMonteCarloResult; confidence::Float64=0.95)
    0 < confidence < 1 || throw(ArgumentError("confidence must lie between 0 and 1; got $confidence."))
    circuits = collect(eachrow(result.outcomes))
    n = length(circuits)
    accepted = [all(point -> _is_resolved(point) && accept(point)::Bool, circuit) for circuit in circuits]
    per_lot = result.circuits_per_lot
    lot_fractions = per_lot == 1 ? Float64[] : [mean(lot) for lot in Iterators.partition(accepted, per_lot)]
    observations = n ÷ per_lot
    fraction = mean(accepted)
    alpha = (1 - confidence) / 2
    return (
        accepted=count(accepted),
        circuits=n,
        fraction=fraction,
        lower=_binomial_lower(fraction * observations, observations, alpha),
        upper=_binomial_upper(fraction * observations, observations, alpha),
        failed=findall(circuit -> !all(_is_resolved, circuit), circuits),
        unconfirmed=findall(circuit -> any(_is_unconfirmed, circuit), circuits),
        lot_fractions=lot_fractions,
    )
end
