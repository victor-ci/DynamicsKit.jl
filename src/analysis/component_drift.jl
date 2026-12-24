"""
    ComponentDriftResult

Result of `component_drift`.

# Fields
- `at_reference`: `ComponentMonteCarloResult` of all circuits at the reference condition.
- `conditions`: conditions tested, in increasing order, including those added by halving the steps.
- `reference`: condition at which the circuits were first classified.
- `outcomes`: `OperatingPointResult` for each circuit, condition and start. The initial states come first.
  With `follow=true`, the states carried over from the previous condition come after them, one for each
  initial state. Entries that were not simulated are `missing`.
- `accepted`: verdict of the acceptance rule for each entry of `outcomes`.
- `follow`: whether each circuit was also started from its states at the previous condition.
- `refinement`: number of conditions and of surviving circuits before the steps were halved and after
  each halving.

`surviving_fraction` and `first_failures` evaluate the result.
"""
struct ComponentDriftResult
    at_reference::ComponentMonteCarloResult
    conditions::Vector{Float64}
    reference::Float64
    outcomes::Array{Union{Missing, OperatingPointResult}, 3}
    accepted::Array{Union{Missing, Bool}, 3}
    follow::Bool
    refinement::Vector{@NamedTuple{conditions::Int, survived::Int}}
end

_reference_index(result::ComponentDriftResult) = findfirst(==(result.reference), result.conditions)
_initial_starts(result::ComponentDriftResult) = size(result.at_reference.outcomes, 2)

_is_rejected(result::ComponentDriftResult, circuit, condition) =
    any(isequal(false), view(result.accepted, circuit, condition, :))

_accepted_at_reference(result::ComponentDriftResult) =
    findall(circuit -> !_is_rejected(result, circuit, _reference_index(result)), axes(result.accepted, 1))

_first_rejected(result::ComponentDriftResult, circuit, path) =
    something(findfirst(condition -> _is_rejected(result, circuit, condition), path), 0)

function _drift_paths(result::ComponentDriftResult)
    reference = _reference_index(result)
    return (reference-1:-1:1, reference+1:length(result.conditions))
end

_survives(result::ComponentDriftResult, circuit) =
    all(path -> _first_rejected(result, circuit, path) == 0, _drift_paths(result))

# Circuits rejected only from a carried-over state. A smaller step can still change that verdict, because the
# state then stays closer to the regime it is in.
function _undecided(result::ComponentDriftResult)
    failures = first_failures(result)
    rejected_initially = Set(f.circuit for f in failures if f.from_initial)
    return length(setdiff(Set(f.circuit for f in failures), rejected_initially))
end

function _drift_at_reference(accept, at_reference, conditions, reference, follow)
    n_circuits, n_initial = size(at_reference.outcomes)
    dimensions = (n_circuits, length(conditions), follow ? 2 * n_initial : n_initial)
    result = ComponentDriftResult(at_reference, conditions, reference,
        Array{Union{Missing, OperatingPointResult}, 3}(missing, dimensions),
        Array{Union{Missing, Bool}, 3}(missing, dimensions), follow, [])
    points = follow ? hcat(at_reference.outcomes, at_reference.outcomes) : at_reference.outcomes
    result.outcomes[:, _reference_index(result), :] = points
    result.accepted[:, _reference_index(result), :] = _accepts.(accept, points)
    return result
end

# The runs from the initial states stay valid when conditions are inserted. The carried-over states do
# not, because the previous condition is a different one.
function _halve_steps(result::ComponentDriftResult)
    coarse = result.conditions
    conditions = Vector{Float64}(undef, 2 * length(coarse) - 1)
    conditions[1:2:end] = coarse
    conditions[2:2:end] = (coarse[1:end-1] .+ coarse[2:end]) ./ 2
    reference = _reference_index(result)
    function spread(table)
        wider = fill!(similar(table, size(table, 1), length(conditions), size(table, 3)), missing)
        wider[:, 1:2:end, 1:_initial_starts(result)] = table[:, :, 1:_initial_starts(result)]
        wider[:, 2*reference-1, :] = table[:, reference, :]
        return wider
    end
    return ComponentDriftResult(result.at_reference, conditions, result.reference, spread(result.outcomes),
        spread(result.accepted), result.follow, result.refinement)
end

const _CARRIED_STATE_DISPLACEMENT = 0.01

# Noise moves a real circuit away from an orbit that has become unstable. Without a displacement a state
# exactly on that orbit would stay there. The components are displaced by different amounts, because equal
# ones would keep a symmetric state symmetric.
function _carried_state(point, config)
    state = point.final_state
    displacement = _CARRIED_STATE_DISPLACEMENT * config.precision * _state_scale(state)
    return state .+ displacement .* eachindex(state) ./ length(state)
end

function _check_restart(sys, params, state)
    driven = try
        _is_driven(sys, params, state)
    catch err
        err isa DomainError || rethrow()
        false
    end
    driven && throw(ArgumentError(
        "$(sys.name) depends on time, so it cannot be restarted from its previous state; use follow=false."))
    return nothing
end

# All circuits advance together, so that `build` is called outside the threaded part and only for conditions
# that a circuit reaches.
function _follow_circuits!(result::ComponentDriftResult, accept, build, starts, config; threaded, settings...)
    n_initial = _initial_starts(result)
    paths = _drift_paths(result)
    active = [(circuit, path) for path in paths for circuit in _accepted_at_reference(result)]
    for step in 1:maximum(length, paths)
        filter!(((circuit, path),) -> step <= length(path), active)
        runs = []
        for (circuit, path) in active
            condition, previous = path[step], step == 1 ? _reference_index(result) : path[step-1]
            pending = findall(ismissing, result.outcomes[circuit, condition, :])
            isempty(pending) && continue
            sys, params = build(circuit, result.conditions[condition])
            for start in pending
                state = start <= n_initial ? starts[start] :
                    _carried_state(result.outcomes[circuit, previous, start], config)
                start > n_initial && _check_restart(sys, params, state)
                push!(runs, (index=CartesianIndex(circuit, condition, start), sys=sys, params=params, state=state))
            end
        end
        _foreach(runs, threaded) do run
            point = classify_operating_point(run.sys, run.params, config; initial_point=run.state, settings...)
            result.outcomes[run.index] = point
            result.accepted[run.index] = _accepts(accept, point)
        end
        filter!(((circuit, path),) -> !_is_rejected(result, circuit, path[step]), active)
    end
    survived = count(circuit -> _survives(result, circuit), _accepted_at_reference(result))
    push!(result.refinement, (conditions=length(result.conditions), survived=survived))
    return nothing
end

"""
    component_drift(build, parts, conditions, config=OperatingPointConfig(); accept,
                    reference=first(conditions), n=1000, seed=1, follow=true, max_halvings=3, kwargs...)
    component_drift(build, values, conditions, config=OperatingPointConfig(); accept, kwargs...)
        -> ComponentDriftResult

Follow the circuits accepted at the `reference` condition while the condition, for example the temperature or
the operating hours, changes, and record where each one is first rejected.

`build(v, condition)` receives the part values and the condition and returns `(system, parameters)`; the
dependence of the parts on the condition is written there. `conditions` are numbers, and `reference` must
be one of them. `parts`, `values`, `n`, `seed` and the remaining keywords are those of
`component_monte_carlo`, except `circuits_per_lot`: every circuit is built from different lots. `accept` is
the rule described in `accepted_fraction`.

All circuits are classified at the reference. Each accepted circuit is then followed from there towards
smaller and larger conditions until it is rejected for the first time. At every condition it is started from
its initial states, like a circuit switched on at that condition. With `follow=true` it is also started from
its final states at the previous condition, like a circuit that stays switched on. It must be accepted from
every start. The carried-over states are displaced by a hundredth of the closure tolerance, because noise
would move a real circuit away from an orbit that has become unstable.

A circuit that is rejected only between two conditions, for example in a narrow periodic window, is missed.
With `follow=true`, a step that is too large can also reject a circuit, because the carried-over state then
lies in the basin of another regime. The steps are therefore halved, at most `max_halvings` times. Halving
stops earlier when the change in the number of survivors plus the number of circuits rejected only from a
carried-over state, divided by the number accepted at the reference, is less than half the width of the
95 % interval.

Without halving, up to `2n` operating points are classified per condition with one initial state. Three
halvings take up to 12 times as many, so try a small `n` and `max_halvings=0` first.

# Example
```julia
# `tc_trim` holds the temperature coefficient of the gain as 1 + coefficient: ±100 ppm/K.
parts = [CircuitPart(:C1, 1e-9, 0.05), CircuitPart(:C2, 0.13e-9, 0.05), CircuitPart(:trim, 1.0, 0.01),
         CircuitPart(:tc_trim, 1.0, 100e-6)]
function build(v, temperature)
    a = 0.4588 * v.trim * (1 + (v.tc_trim - 1) * (temperature - 25))
    b = 30.0 * 298.15 / (273.15 + temperature)    # thermal voltage
    return vilnius_oscillator(), [a, b, v.C2 / v.C1]
end
result = component_drift(build, parts, 0:12.5:50; reference=25, accept=point -> point.period == 0, n=100)
surviving_fraction(result)
```
"""
function component_drift(build, parts::AbstractVector{CircuitPart}, conditions,
                         config::OperatingPointConfig=OperatingPointConfig();
                         n::Integer=1000, seed::Integer=1, kwargs...)
    _check_draws(parts, n, seed)
    drawn = _draw_circuits(parts, Int(n), UInt64(seed), 1)
    return _component_drift(build, drawn, conditions, config; kwargs...)
end

component_drift(build, values::AbstractVector{<:NamedTuple}, conditions,
                config::OperatingPointConfig=OperatingPointConfig(); kwargs...) =
    _component_drift(build, _stored_circuits(values, 1), conditions, config; kwargs...)

function _component_drift(build, drawn, conditions, config; accept, reference::Real=first(conditions),
                          follow::Bool=true, max_halvings::Integer=3,
                          initial_points::Union{Nothing, AbstractVector{<:AbstractVector}}=nothing,
                          solver=select_ode_solver("auto"), reltol::Float64=1e-8, abstol::Float64=1e-8,
                          threaded::Bool=true, label::AbstractString="")
    grid = sort(unique(collect(Float64, conditions)))
    length(grid) >= 2 && all(isfinite, grid) ||
        throw(ArgumentError("conditions must contain at least two different finite numbers."))
    Float64(reference) in grid || throw(ArgumentError("reference=$reference is not among the conditions."))
    max_halvings >= 0 || throw(ArgumentError("max_halvings must be >= 0; got $max_halvings."))

    build_at(circuit, condition) = _build_circuit(v -> build(v, condition), drawn.names, drawn.values, circuit)
    starts = _checked_starts(drawn.values, initial_points)
    isempty(starts) && (starts = [nothing])
    if follow
        sys, params = build_at(1, Float64(reference))
        _check_restart(sys, params, _checked_start(sys, first(starts)))
    end

    settings = (solver=solver, reltol=reltol, abstol=abstol, threaded=threaded)
    at_reference = _component_monte_carlo(v -> build(v, Float64(reference)), drawn.names, drawn.values, config,
        drawn.source; initial_points=initial_points, label=label, settings...)
    result = _drift_at_reference(accept, at_reference, grid, Float64(reference), follow)
    _follow_circuits!(result, accept, build_at, starts, config; settings...)
    for _ in 1:max_halvings
        before = surviving_fraction(result)
        before.survived + _undecided(result) == 0 && break
        result = _halve_steps(result)
        _follow_circuits!(result, accept, build_at, starts, config; settings...)
        after = surviving_fraction(result)
        unsettled = abs(before.survived - after.survived) + _undecided(result)
        unsettled / after.circuits < (after.upper - after.lower) / 2 && break
    end
    return result
end

"""
    surviving_fraction(result::ComponentDriftResult; confidence=0.95) -> NamedTuple

Fraction of the circuits accepted at the reference that stay accepted at every condition tested.

A circuit that is rejected only between two tested conditions is counted as surviving, so the true fraction
can be smaller. It can be larger if circuits were rejected only from a carried-over state (`from_previous`
in `first_failures`), because the steps may have been too large to follow their regime.

# Returns
- `survived`, `circuits`, `fraction`: number that stayed accepted, number accepted at the reference and
  their ratio.
- `lower`, `upper`: exact binomial (Clopper-Pearson) interval.
- `by_condition`: for each entry of `result.conditions`, the fraction of circuits that are accepted there and
  at every condition between it and the reference.

`fraction` and `by_condition` are `NaN` when no circuit was accepted at the reference.
"""
function surviving_fraction(result::ComponentDriftResult; confidence::Real=0.95)
    0 < confidence < 1 || throw(ArgumentError("confidence must lie between 0 and 1; got $confidence."))
    circuits = _accepted_at_reference(result)
    n = length(circuits)
    reference = _reference_index(result)
    survived = count(circuit -> _survives(result, circuit), circuits)
    by_condition = map(eachindex(result.conditions)) do condition
        path = reference:(condition < reference ? -1 : 1):condition
        count(circuit -> _first_rejected(result, circuit, path) == 0, circuits) / n
    end
    interval = n == 0 ? (lower=0.0, upper=1.0) : _binomial_interval(survived, n, confidence)
    return (survived=survived, circuits=n, fraction=survived / n, interval..., by_condition=by_condition)
end

"""
    first_failures(result::ComponentDriftResult) -> Vector{NamedTuple}

First rejection of each circuit on either side of the reference. A circuit rejected on both sides has two
entries.

The parameters at which a circuit fails are `build(part_values(result.at_reference, circuit), first_rejected)`.

# Returns
- `circuit`: row number of the circuit in `result.at_reference`.
- `last_accepted`, `first_rejected`: the conditions between which the circuit fails.
- `from_initial`, `from_previous`: whether it was rejected when started from its initial states and from its
  states at the previous condition. With `follow=true`, a single `true` means that the two kinds of start
  gave different verdicts. With `follow=false`, `from_previous` is always `false`.
"""
function first_failures(result::ComponentDriftResult)
    n_initial = _initial_starts(result)
    failures = @NamedTuple{circuit::Int, last_accepted::Float64, first_rejected::Float64, from_initial::Bool,
        from_previous::Bool}[]
    for circuit in _accepted_at_reference(result), path in _drift_paths(result)
        position = _first_rejected(result, circuit, path)
        position == 0 && continue
        condition = path[position]
        rejected = isequal.(result.accepted[circuit, condition, :], false)
        push!(failures, (circuit=circuit, last_accepted=result.conditions[condition-step(path)],
            first_rejected=result.conditions[condition], from_initial=any(rejected[1:n_initial]),
            from_previous=any(rejected[n_initial+1:end])))
    end
    return failures
end

"""
    part_influence(result::ComponentDriftResult) -> Vector{NamedTuple}

Rank the parts by how strongly their values differ between the circuits that failed and those that stayed
accepted, among the circuits accepted at the reference. The fields are those of
`part_influence(accept, result::ComponentMonteCarloResult)`.
"""
function part_influence(result::ComponentDriftResult)
    circuits = _accepted_at_reference(result)
    survived = [_survives(result, circuit) for circuit in circuits]
    return _part_influence(result.at_reference.part_names, result.at_reference.values[circuits, :], survived, 1)
end
