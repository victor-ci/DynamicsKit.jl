"""
    ToleranceGradeTest

Test of one combination of tolerance grades by `widest_tolerance`.

# Fields
- `tolerances`: tolerance of each group of parts.
- `decision`: `:accepted`, `:rejected`, or `:undecided` when the largest number of circuits did not
  settle it.
- `rejected`: number of circuits rejected by the acceptance rule.
- `doubtful`: number of circuits whose acceptance depends on an orbit that closed without being confirmed
  as stable.
- `monte_carlo`: the circuits classified for this test.
"""
struct ToleranceGradeTest
    tolerances::Vector{Float64}
    decision::Symbol
    rejected::Int
    doubtful::Int
    monte_carlo::ComponentMonteCarloResult
end

const _ToleranceCheckpoint = @NamedTuple{circuits::Int, accept_up_to::Int, reject_from::Int}

"""
    WidestToleranceResult

Result of `widest_tolerance`.

# Fields
- `groups`: part names of each group.
- `grades`: tolerances considered for each group, in increasing order.
- `widest`: accepted combinations, one tolerance per group, that no other accepted combination exceeds.
  Empty when no grade was accepted.
- `tests`: one `ToleranceGradeTest` per tested combination, in the order of testing.
- `checkpoints`: numbers of circuits after which a decision is attempted. A combination is accepted with
  at most `accept_up_to` rejected circuits and rejected with at least `reject_from`. A `reject_from` above
  `circuits` means that rejection is not possible yet.
- `max_rejected`, `confidence`: the requirement.
- `seed`: seed of the search. Each test has its own seed, derived from this one and the tolerances.
"""
struct WidestToleranceResult
    groups::Vector{Vector{Symbol}}
    grades::Vector{Vector{Float64}}
    widest::Vector{Vector{Float64}}
    tests::Vector{ToleranceGradeTest}
    checkpoints::Vector{_ToleranceCheckpoint}
    max_rejected::Float64
    confidence::Float64
    seed::UInt64
end

# Every checkpoint gets the same share of the permitted error. The first one is the smallest number of
# circuits that can lead to acceptance, each further one doubles the previous, and the last one is `n`.
function _tolerance_checkpoints(max_rejected::Float64, error_level::Float64, n::Int)
    smallest(level) = ceil(BigInt, log(level) / log1p(-max_rejected))
    smallest(error_level) <= n || throw(ArgumentError(
        "n=$n circuits are too few for max_rejected=$max_rejected at this confidence; " *
        "at least $(smallest(error_level)) are needed."))
    circuits = Int[n]
    for looks in 1:n
        circuits = Int[Iterators.takewhile(<(n), (smallest(error_level / looks) * 2^k for k in 0:62))..., n]
        length(circuits) <= looks && break
    end
    level = error_level / length(circuits)
    return _ToleranceCheckpoint[(
        circuits=m,
        accept_up_to=findlast(k -> _binomial_upper(k, m, level) <= max_rejected, 0:m) - 1,
        reject_from=something(findfirst(k -> _binomial_lower(k, m, level) > max_rejected, 0:m), m + 2) - 1,
    ) for m in circuits]
end

function _judge_circuits(accept, outcomes, checkpoints)
    surely_accepted = count(eachrow(outcomes)) do circuit
        all(point -> !_is_unconfirmed(point) && _accepts(accept, point), circuit)
    end
    possibly_accepted = count(eachrow(outcomes)) do circuit
        all(point -> _is_unconfirmed(point) || _accepts(accept, point), circuit)
    end
    n = size(outcomes, 1)
    limits = only(filter(checkpoint -> checkpoint.circuits == n, checkpoints))
    decision = n - surely_accepted <= limits.accept_up_to ? :accepted :
        n - possibly_accepted >= limits.reject_from ? :rejected : :undecided
    return (decision=decision, rejected=count(!, _accepted_circuits(accept, outcomes)),
        doubtful=possibly_accepted - surely_accepted)
end

_grade_groups(grades::Pair) = _grade_groups([grades])
function _grade_groups(grades)
    isempty(grades) && throw(ArgumentError("grades must not be empty."))
    groups = [names isa Symbol ? [names] : collect(Symbol, names) for (names, _) in grades]
    tolerances = [sort(unique(collect(Float64, values))) for (_, values) in grades]
    any(isempty, groups) && throw(ArgumentError("a group of parts is empty."))
    any(isempty, tolerances) && throw(ArgumentError("a group of parts has no grades."))
    return groups, tolerances
end

function _check_grade_groups(groups, parts)
    listed = reduce(vcat, groups)
    allunique(listed) || throw(ArgumentError("a part may appear in one group only."))
    for name in listed
        index = findfirst(part -> part.name === name, parts)
        isnothing(index) && throw(ArgumentError("grades refer to $name, which is not among the parts."))
        parts[index].distribution === :loguniform && throw(ArgumentError(
            "part $name has a :loguniform distribution, which has no tolerance grades."))
    end
    return nothing
end

# A grade is the datasheet limit, which includes the lot deviation.
function _with_grade(part::CircuitPart, grade::Float64)
    limit = part.tolerance + part.lot_tolerance
    share(value) = limit == 0 ? 0.0 : value / limit * grade
    lot_tolerance = share(part.lot_tolerance)
    return CircuitPart(part.name, part.nominal, grade - lot_tolerance; distribution=part.distribution,
        excluded=min(share(part.excluded), grade - lot_tolerance), lot=part.lot, lot_tolerance=lot_tolerance)
end

function _parts_with_grades(parts, groups, tolerances)
    return map(parts) do part
        group = findfirst(names -> part.name in names, groups)
        isnothing(group) ? part : _with_grade(part, tolerances[group])
    end
end

# The seed depends on the tolerances alone, so adding a grade to the list leaves the circuits of the
# others as they were.
_grade_seed(seed::UInt64, tolerances) =
    foldl((key, tolerance) -> _splitmix64(key ⊻ reinterpret(UInt64, tolerance)), tolerances; init=seed)

"""
    widest_tolerance(build, parts, grades, config=OperatingPointConfig(); accept, max_rejected=0.05,
                     n=1000, confidence=0.95, seed=1, kwargs...) -> WidestToleranceResult

Find the widest tolerance grades with which at most the fraction `max_rejected` of the circuits is rejected.

`build` and `parts` are those of `component_monte_carlo`. `grades` lists the purchasable tolerances of one or more
groups of parts, for example `[:C1, :C2] => [0.01, 0.02, 0.05]` or a vector of such pairs. A grade replaces the sum
of `tolerance` and `lot_tolerance` of a part; both, and its `excluded` range, are scaled by the same factor. Parts
that are not listed keep their tolerance.

A combination of grades is tested, on new circuits, only when all smaller ones were accepted, because the rejected
fraction can fall again at a wider tolerance. With probability `confidence`, no accepted combination has a true
rejected fraction above `max_rejected`. A circuit whose orbit closed without being confirmed as stable never counts
in favour of a decision, so it can leave a grade undecided.

# Keyword arguments
Selected keywords:
- `accept`: rule described in `accepted_fraction`.
- `n`: largest number of circuits per combination. Fewer are simulated when the decision is clear earlier.
- `kwargs`: those of `component_monte_carlo`, except `circuits_per_lot`; every circuit is built from different lots.

# Example
```julia
parts = [CircuitPart(:C1, 1e-9, 0.05), CircuitPart(:C2, 0.13e-9, 0.05), CircuitPart(:trim, 1.0, 0.01)]
build(v) = (vilnius_oscillator(), [0.4588 * v.trim, 30.0, v.C2 / v.C1])    # parameters a, b, ε
result = widest_tolerance(build, parts, [:C1, :C2] => [0.01, 0.02, 0.05]; accept=point -> point.period == 0)
result.widest    # [[0.05]]
```
"""
function widest_tolerance(build, parts::AbstractVector{CircuitPart}, grades,
                          config::OperatingPointConfig=OperatingPointConfig();
                          accept, max_rejected::Real=0.05, n::Integer=1000, confidence::Real=0.95,
                          seed::Integer=1, kwargs...)
    0 < max_rejected < 1 || throw(ArgumentError("max_rejected must lie between 0 and 1; got $max_rejected."))
    0 < confidence < 1 || throw(ArgumentError("confidence must lie between 0 and 1; got $confidence."))
    _check_draws(parts, n, seed)
    groups, tolerances = _grade_groups(grades)
    _check_grade_groups(groups, parts)
    combinations = [collect(combination) for combination in Iterators.product(tolerances...)]
    graded_parts = [_parts_with_grades(parts, groups, combination) for combination in combinations]

    # Along the longest list, grades beyond the first unacceptable one are tested only if that one was
    # accepted by mistake, so only that error has to be controlled. There is one such sequence per
    # combination of the other lists.
    sequences = length(combinations) ÷ maximum(length, tolerances)
    checkpoints = _tolerance_checkpoints(Float64(max_rejected), (1 - confidence) / sequences, Int(n))
    judge(outcomes) = _judge_circuits(accept, outcomes, checkpoints)

    tests = ToleranceGradeTest[]
    accepted = falses(size(combinations))
    smaller(index) = (index - step for step in CartesianIndices(ntuple(_ -> 0:1, ndims(accepted)))
                      if sum(Tuple(step)) == 1 && checkbounds(Bool, accepted, index - step))
    for index in sort(vec(CartesianIndices(accepted)); by=index -> sum(Tuple(index)))
        all(neighbour -> accepted[neighbour], smaller(index)) || continue
        drawn = _draw_circuits(graded_parts[index], Int(n), _grade_seed(UInt64(seed), combinations[index]), 1)
        monte_carlo = _component_monte_carlo(build, drawn.names, drawn.values, config, drawn.source,
            [checkpoint.circuits for checkpoint in checkpoints],
            outcomes -> judge(outcomes).decision !== :undecided; kwargs...)
        verdict = judge(monte_carlo.outcomes)
        accepted[index] = verdict.decision === :accepted
        push!(tests, ToleranceGradeTest(combinations[index], verdict..., monte_carlo))
    end

    passed = [test.tolerances for test in tests if test.decision === :accepted]
    widest = filter(a -> !any(b -> a != b && all(a .<= b), passed), passed)
    return WidestToleranceResult(groups, tolerances, widest, tests, checkpoints, Float64(max_rejected),
        Float64(confidence), UInt64(seed))
end

"""
    widest_tolerance_summary(result::WidestToleranceResult) -> Vector{NamedTuple}

List `tolerances`, `decision`, `circuits`, `rejected` and `doubtful` of every test, in the order of testing.
"""
widest_tolerance_summary(result::WidestToleranceResult) =
    [(tolerances=test.tolerances, decision=test.decision, circuits=size(test.monte_carlo.outcomes, 1),
      rejected=test.rejected, doubtful=test.doubtful) for test in result.tests]
