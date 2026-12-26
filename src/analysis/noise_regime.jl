"""
    NoiseRegimeResult

Result of `noise_regime`. For a `ContinuousODE`, a cycle is one return to the section, and the orbit and its
scatter are given in the coordinates kept by the `projection` of the section. "Map" below then means the
return map.

# Fields
- `regime`:
  - `:periodic`: the orbit of the noise-free map persists for all simulated cycles.
  - `:intermittent`: at least one escape from the orbit, but most cycles are spent on it.
  - `:chaotic`: the largest Lyapunov exponent is positive.
  - `:irregular`: no periodic orbit persists, although the exponent is negative.
  - `:undetermined`: the sign of the exponent is not certain.
  - `:diverged`: with noise, the state exceeded `divergence_cutoff`.
  - `:invalid_state`: with noise, the state left the domain of the map or did not return to the section.
  - `:integration_failed`, `:steady_state`, `:insufficient_crossings`: status of the noise-free run; nothing
    was simulated with noise. For these and the previous two regimes the exponent, the scatter,
    `away_fraction` and `border_margin` are `NaN`.
- `exponent`, `exponent_error`: largest Lyapunov exponent per cycle, the rate at which two circuits with
  the same noise move apart, and the half-width of its 95 % confidence interval.
- `escapes`: number of escapes from the orbit, including those during `transient`.
- `away_fraction`: fraction of the cycles spent away from the orbit, `NaN` without a periodic orbit.
- `orbit`: periodic orbit of the noise-free map, one column per cycle; empty when there is none.
- `scatter`: rms deviation from `orbit`, counting only the cycles spent on it.
- `predicted_scatter`: the same for the map linearised along the orbit.
- `border_margin`: distance of an orbit point from a switching border divided by the rms variation of that
  distance in the linearised map; the smallest value over all orbit points and borders. It is `Inf`
  when the system lists no switching events. `predicted_scatter` can be inaccurate when `border_margin` is
  below about 4, and also close to a bifurcation.
- `noise_free`: `OperatingPointResult` without noise.
- `noise`, `parameters`, `initial_point`, `config`, `cycles`, `transient`, `seed`: inputs.
- `system_name`, `library_version`, `timestamp`: provenance.
"""
struct NoiseRegimeResult
    regime::Symbol
    exponent::Float64
    exponent_error::Float64
    escapes::Int
    away_fraction::Float64
    orbit::Matrix{Float64}
    scatter::Matrix{Float64}
    predicted_scatter::Matrix{Float64}
    border_margin::Float64
    noise_free::OperatingPointResult
    noise::Union{Vector{CycleNoise}, Vector{CircuitNoise}}
    parameters::Vector{Float64}
    initial_point::Vector{Float64}
    config::OperatingPointConfig
    cycles::Int
    transient::Int
    seed::UInt64
    system_name::String
    library_version::String
    timestamp::DateTime
end

"""
    EscapeRateResult

Result of `escape_rate`.

# Fields
- `levels`: one entry per noise level, in increasing order, with the fields `factor` (multiplies the
  amplitudes or densities in `noise`), `escapes`, `cycles` (number simulated), `rate` (escapes per cycle) and `lower`,
  `upper` (limits of the rate). Without an escape `upper` is a one-sided bound, about `3 / cycles` at 95 %.
- `cycles`: number of cycles requested per level.
- `confidence`: confidence of the limits.
- `noise_free`: `OperatingPointResult` without noise.
- `noise`, `parameters`, `initial_point`, `config`, `seed`: inputs.
- `system_name`, `library_version`, `timestamp`: provenance.
"""
struct EscapeRateResult
    levels::Vector{@NamedTuple{factor::Float64, escapes::Int, cycles::Int, rate::Float64,
                               lower::Float64, upper::Float64}}
    cycles::Int
    confidence::Float64
    noise_free::OperatingPointResult
    noise::Union{Vector{CycleNoise}, Vector{CircuitNoise}}
    parameters::Vector{Float64}
    initial_point::Vector{Float64}
    config::OperatingPointConfig
    seed::UInt64
    system_name::String
    library_version::String
    timestamp::DateTime
end

_noise_vector(noise::Union{CycleNoise, CircuitNoise}) = [noise]
_noise_vector(noise::AbstractVector) = collect(noise)

# `core` is a distance from an orbit point, relative to `scale`, within which the tested states settle on
# the orbit in step with that point. `patience` is the number of cycles after which a state counts as not settled,
# and two states closer than `recurrence` count as the same.
struct _NoiseFreeOrbit{D, F}
    step::F
    points::Vector{SVector{D, Float64}}
    scale::SVector{D, Float64}
    core::Float64
    patience::Int
    recurrence::Float64
    cutoff::Float64
end

_distance(state, point, scale) = norm((state - point) ./ scale)
_next_phase(phase::Int, period::Int) = phase == period ? 1 : phase + 1

const _LARGEST_CORE = 1e-2
const _SMALLEST_SCALE = 1e-4
const _LONGEST_PATIENCE = 1_000_000

function _noise_free_orbit(sys, params, point::OperatingPointResult, config, settings, threaded)
    refined = _refine_closure(sys, params, _section_point(sys, point.final_state, config), point.period, config;
        solver=_solver(settings))
    isnothing(refined) && throw(ArgumentError(
        "the periodic orbit of $(sys.name) could not be computed; increase iterations."))
    step = _noise_free_step(sys, params, settings)
    points = _orbit_points(sys, step, SVector{state_dim(sys), Float64}(refined.point), point)
    scale = _orbit_scale(points)
    limits = _orbit_limits(settings)
    core = _verified_core(sys, step, points, scale, point.multiplier, limits.smallest_core, threaded)
    patience = max(limits.shortest_patience, _settling_cycles(point.multiplier, core, point.period))
    return _NoiseFreeOrbit(step, points, scale, core, patience,
        _recurrence(core, patience, limits.resolution / minimum(scale)), config.divergence_cutoff)
end

# Solver errors keep a repeating state from recurring exactly. A state that settles slowly on the orbit moves by more
# than core / patience in every period, except very close to an unstable orbit.
_recurrence(core, patience, resolution) = max(1e-8 * core, min(resolution, core / patience))

# A component that stays near zero has no scale of its own and is given a small fraction of the largest one.
function _orbit_scale(points::Vector{SVector{D, Float64}}) where {D}
    largest = reduce((a, b) -> max.(a, abs.(b)), points; init=zero(SVector{D, Float64}))
    peak = maximum(largest)
    return peak > 1e-9 ? max.(largest, _SMALLEST_SCALE * peak) : ones(SVector{D, Float64})
end

# Twice the time that the multiplier gives for this contraction, and 20 periods for a state that starts too
# far away to contract regularly. A deviation of the largest component can be 1 / _SMALLEST_SCALE times larger
# in the scale of the smallest one.
function _settling_cycles(multiplier, contraction, period)
    cycles = period * (20 + 2 * log(contraction * _SMALLEST_SCALE) / log(min(multiplier, 1 - 1e-9)))
    cycles <= _LONGEST_PATIENCE || throw(ArgumentError("the orbit is too close to a bifurcation for a noise " *
        "analysis: with the multiplier $multiplier it needs about $(ceil(Int, cycles)) cycles to settle, more " *
        "than the limit of $_LONGEST_PATIENCE."))
    return ceil(Int, cycles)
end

# A coexisting orbit or a switching border can lie very close, so the size of the core is tested.
function _verified_core(sys, step, points::Vector{SVector{D, Float64}}, scale, multiplier, smallest,
                        threaded) where {D}
    period = length(points)
    separation = minimum((_distance(points[i], points[j], scale) for i in 1:period for j in 1:i-1); init=Inf)
    cycles = _settling_cycles(multiplier, 1e-3, period)
    directions = _test_directions(Val(D))
    radius = min(2 * _LARGEST_CORE, separation / 4)
    while radius > smallest
        all_settle = Threads.Atomic{Bool}(true)
        _foreach(vec(CartesianIndices((period, length(directions)))), threaded) do index
            phase, k = Tuple(index)
            all_settle[] || return
            state = _tested_state(sys, points[phase] + scale .* (radius .* directions[k]))
            _settles_in_step(step, points, scale, phase, state, radius / 1000, cycles) || (all_settle[] = false)
        end
        all_settle[] && return radius / 2
        radius /= 2
    end
    throw(ArgumentError("states next to the periodic orbit do not return to it; the orbit lies on a " *
        "switching border or another orbit is too close. For a ContinuousODE, smaller values of reltol and " *
        "abstol allow a closer test."))
end

function _test_directions(::Val{D}) where {D}
    axes = [SVector{D, Float64}(ntuple(i -> i == k ? sign : 0.0, Val(D))) for k in 1:D for sign in (1.0, -1.0)]
    others = [normalize(SVector{D, Float64}(ntuple(i -> _standard_normal(UInt64(k), i), Val(D)))) for k in 1:8]
    return vcat(axes, others)
end

function _settles_in_step(step, points, scale, phase, state, target, cycles::Int)
    for _ in 1:cycles
        state = step(state)
        phase = _next_phase(phase, length(points))
        _distance(state, points[phase], scale) <= target && return true
    end
    return false
end

# Orbit point with which `state` is in step: the noise-free map is followed until it settles on the orbit.
# Returns 0 when it does not settle. With `directly=true` the nearest orbit point must also advance by one in every
# cycle, which tells a state that is back on the orbit from one that still moves irregularly before it settles.
function _settling_phase(orbit::_NoiseFreeOrbit, state; directly::Bool=false)
    period = length(orbit.points)
    start = 0
    earlier = state
    for cycle in 0:orbit.patience
        _map_state_status_code(state, orbit.cutoff) == _STATE_CODE_OK || return 0
        distance, nearest = findmin(point -> _distance(state, point, orbit.scale), orbit.points)
        cycle == 0 && (start = nearest)
        directly && nearest != mod1(start + cycle, period) && return 0
        distance <= orbit.core && return mod1(nearest - cycle, period)
        # A state that repeats has settled elsewhere.
        cycle > 0 && _distance(state, earlier, orbit.scale) <= orbit.recurrence && return 0
        ispow2(cycle) && (earlier = state)
        state = orbit.step(state)
    end
    return 0
end

function _start_noise_analysis(sys, params, noise, config, initial_point, seed, settings, threaded::Bool)
    seed >= 0 || throw(ArgumentError("seed must be >= 0; got $seed."))
    config.confirmation === :stability || throw(ArgumentError(
        "noise analysis needs the exact periodic orbit; use confirmation=:stability."))
    parameters = collect(Float64, params)
    noise_vector = _noise_vector(noise)
    isempty(noise_vector) && throw(ArgumentError("noise must not be empty."))
    _check_noise(sys, parameters, noise_vector)
    start = _checked_start(sys, initial_point)
    noise_free = _classify_noise_free(sys, parameters, config, start, settings)
    noisy_settings = _noisy_settings(sys, parameters, noise_free, config, settings)
    orbit = noise_free.period > 0 ?
        _noise_free_orbit(sys, parameters, noise_free, config, noisy_settings, threaded) : nothing
    return (parameters=parameters, noise=noise_vector, start=start, noise_free=noise_free, orbit=orbit,
        settings=noisy_settings)
end

# A run starts on the orbit, and the noise needs several times the decay time of a deviation to have its full effect.
function _check_run_length(noise_free, cycles::Int, runs::Int)
    noise_free.period > 0 || return nothing
    decay_time = -noise_free.period / log(min(noise_free.multiplier, 1 - 1e-9))
    needed = ceil(Int, 10 * decay_time * runs)
    cycles >= needed || throw(ArgumentError("deviations from this orbit decay slowly (multiplier " *
        "$(noise_free.multiplier)), so cycles must be at least $needed; got $cycles."))
    return nothing
end

const _EXPONENT_BATCHES = 20
const _EXPONENT_QUANTILE = 2.093    # Student t, 97.5 %, 19 degrees of freedom

function _exponent_with_error(batches)
    exponent = mean(batches)
    isfinite(exponent) || return exponent, 0.0
    return exponent, _EXPONENT_QUANTILE * std(batches) / sqrt(length(batches))
end

function _classify_noise_regime(exponent, exponent_error, escapes, away_fraction)
    was_lost = escapes > 0 || away_fraction > 0
    was_lost && away_fraction < 0.5 && return :intermittent
    exponent - exponent_error > 0 && return :chaotic
    exponent + exponent_error < 0 && return away_fraction == 0 ? :periodic : :irregular
    return :undetermined
end

function _find_noise_regime(sys, params, noise, config, settings; initial_point, cycles::Int, transient::Int, seed,
                            threaded::Bool)
    cycles >= _EXPONENT_BATCHES && transient >= 0 || throw(ArgumentError(
        "cycles must be >= $_EXPONENT_BATCHES and transient >= 0; got $cycles and $transient."))
    setup = _start_noise_analysis(sys, params, noise, config, initial_point, seed, settings, threaded)
    cycles >= _EXPONENT_BATCHES * setup.noise_free.period || throw(ArgumentError(
        "cycles must be at least $_EXPONENT_BATCHES times the period $(setup.noise_free.period); got $cycles."))
    _check_run_length(setup.noise_free, cycles, 1)
    run = _is_resolved(setup.noise_free) ?
        _run_with_noise(sys, setup, UInt64(seed), config, cycles, transient) :
        _run_without_scatter(sys, nothing, setup.noise_free.status)
    return NoiseRegimeResult(run.regime, run.exponent, run.exponent_error, run.escapes, run.away_fraction,
        run.orbit, run.scatter, run.predicted_scatter, run.border_margin, setup.noise_free, setup.noise,
        setup.parameters, setup.start, config, cycles, transient, UInt64(seed), sys.name,
        _library_version(), now())
end

function _run_without_scatter(sys, orbit, regime::Symbol; exponent=NaN, exponent_error=NaN, escapes=0)
    points = isnothing(orbit) ? zeros(state_dim(sys), 0) : Matrix(reduce(hcat, orbit.points))
    return (regime=regime, exponent=exponent, exponent_error=exponent_error, escapes=escapes,
        away_fraction=NaN, orbit=points, scatter=fill(NaN, size(points)),
        predicted_scatter=fill(NaN, size(points)), border_margin=NaN)
end

function _run_with_noise(sys, setup, seed::UInt64, config, cycles::Int, transient::Int)
    orbit = setup.orbit
    noisy = _noisy_system(sys, setup, setup.noise, seed)
    tracker = isnothing(orbit) ? nothing : _OrbitTracker(orbit)
    start = isnothing(orbit) ?
        SVector{state_dim(sys), Float64}(_section_point(sys, setup.noise_free.final_state, config)) :
        first(orbit.points)
    status, exponent, exponent_error = _follow_noisy_system(noisy, tracker, start, config, cycles, transient)
    status === :ok || return _run_without_scatter(sys, orbit, status;
        escapes=isnothing(tracker) ? 0 : tracker.escapes + (tracker.phase > 0))
    isnothing(tracker) && return _run_without_scatter(sys, nothing,
        _classify_noise_regime(exponent, exponent_error, 0, NaN); exponent=exponent, exponent_error=exponent_error)
    away_fraction = tracker.away_cycles / cycles
    return (
        regime=_classify_noise_regime(exponent, exponent_error, tracker.escapes, away_fraction),
        exponent=exponent,
        exponent_error=exponent_error,
        escapes=tracker.escapes,
        away_fraction=away_fraction,
        orbit=Matrix(reduce(hcat, orbit.points)),
        scatter=Matrix(reduce(hcat, [sqrt.(sum ./ n) for (sum, n) in zip(tracker.squares, tracker.samples)])),
        _linear_results(sys, setup, seed, cycles, transient)...,
    )
end

# No component is zero. A direction that lies entirely in the driven part of a system would stay there and miss
# the exponent of the driving part.
_generic_direction(::Val{D}) where {D} = normalize(SVector{D, Float64}(ntuple(i -> 1 / sqrt(i + 1), Val(D))))

function _follow_noisy_system(noisy, tracker, state::SVector{D, Float64}, config, cycles::Int, transient::Int) where {D}
    tangent = _generic_direction(Val(D))
    batches = zeros(_EXPONENT_BATCHES)
    batch_cycles = zeros(Int, _EXPONENT_BATCHES)
    for cycle in 1:(transient + cycles)
        recorded = cycle - transient
        isnothing(tracker) || _track!(tracker, state, recorded >= 1)
        state, stretched = _noisy_tangent_step(noisy, state, tangent, cycle)
        code = _map_state_status_code(state, config.divergence_cutoff)
        code == _STATE_CODE_OK || return _map_status_symbol(_map_status_code_from_state_code(code)), NaN, NaN
        growth = norm(stretched)
        tangent = growth > 0 ? stretched / growth : _generic_direction(Val(D))
        if recorded >= 1
            batch = cld(recorded * _EXPONENT_BATCHES, cycles)
            batches[batch] += log(growth)
            batch_cycles[batch] += 1
        end
    end
    isnothing(tracker) || _update_phase!(tracker, state)
    return (:ok, _exponent_with_error(batches ./ batch_cycles)...)
end

# Follows a noisy trajectory relative to the orbit. `phase` is the expected orbit point, 0 while away.
mutable struct _OrbitTracker{D, F}
    const orbit::_NoiseFreeOrbit{D, F}
    const squares::Vector{SVector{D, Float64}}
    const samples::Vector{Int}
    phase::Int
    escapes::Int
    away_cycles::Int
end

_OrbitTracker(orbit::_NoiseFreeOrbit{D}) where {D} = _OrbitTracker(orbit,
    fill(zero(SVector{D, Float64}), length(orbit.points)), zeros(Int, length(orbit.points)), 1, 0, 0)

function _update_phase!(tracker::_OrbitTracker, state)
    if tracker.phase > 0 && _settling_phase(tracker.orbit, state) != tracker.phase
        tracker.escapes += 1
        tracker.phase = 0
    end
    tracker.phase == 0 && (tracker.phase = _settling_phase(tracker.orbit, state; directly=true))
    return nothing
end

function _track!(tracker::_OrbitTracker, state, record::Bool)
    orbit = tracker.orbit
    _update_phase!(tracker, state)
    if tracker.phase == 0
        tracker.away_cycles += record
        return nothing
    end
    if record
        tracker.squares[tracker.phase] += abs2.(state - orbit.points[tracker.phase])
        tracker.samples[tracker.phase] += 1
    end
    tracker.phase = _next_phase(tracker.phase, length(orbit.points))
    return nothing
end

const _ESCAPES_PER_RUN = 100

# The same number of runs for every position of the orbit relative to a repeated sequence.
_escape_runs(period::Int) = period * cld(16, period)

# After every escape the simulation restarts on the orbit, at the point expected in that cycle.
function _count_escapes(noisy, orbit::_NoiseFreeOrbit, phase::Int, cycles::Int, largest_count::Int)
    state = orbit.points[phase]
    escapes = 0
    for cycle in 1:cycles
        state = _noisy_step(noisy, state, cycle)
        phase = _next_phase(phase, length(orbit.points))
        _settling_phase(orbit, state) == phase && continue
        escapes += 1
        escapes == largest_count && return (escapes=escapes, cycles=cycle)
        state = orbit.points[phase]
        _restart!(noisy)
    end
    return (escapes=escapes, cycles=cycles)
end

function _escape_run(sys, setup, noise, seed::UInt64, run::Int, runs::Int, cycles::Int)
    orbit = setup.orbit
    sequence_length = _longest_sequence(noise)
    offset = (run - 1) * sequence_length ÷ runs
    noisy = _noisy_system(sys, setup, noise, seed, run, offset)
    first_phase = mod1(offset + run, length(orbit.points))
    # With a sequence the rate differs between runs, so stopping those with many escapes would bias the average.
    largest_count = sequence_length > 0 ? typemax(Int) : _ESCAPES_PER_RUN
    return _count_escapes(noisy, orbit, first_phase, cycles, largest_count)
end

function _poisson_rate(escapes::Int, cycles::Int, confidence::Float64)
    rate = escapes / cycles
    escapes == 0 && return (rate=rate, lower=0.0, upper=-log1p(-confidence) / cycles)
    tail = (1 - confidence) / 2
    return (rate=rate, lower=gamma_inc_inv(Float64(escapes), tail, 1 - tail) / cycles,
        upper=gamma_inc_inv(escapes + 1.0, 1 - tail, tail) / cycles)
end

function _find_escape_rate(sys, params, noise, config, settings; initial_point, factors, cycles::Int, confidence,
                           seed, threaded::Bool)
    isempty(factors) && throw(ArgumentError("factors must not be empty."))
    0 < confidence < 1 || throw(ArgumentError("confidence must lie between 0 and 1; got $confidence."))
    setup = _start_noise_analysis(sys, params, noise, config, initial_point, seed, settings, threaded)
    isnothing(setup.orbit) && throw(ArgumentError("escape_rate needs a stable periodic orbit, and " *
        "$(sys.name) did not reach one from this initial_point (status :$(setup.noise_free.status))."))
    any(_is_random, setup.noise) || throw(ArgumentError(
        "escape_rate needs at least one random noise source; use noise_regime for a sequence alone."))
    runs = _escape_runs(setup.noise_free.period)
    # Every part of the sequence has to meet every orbit point.
    shortest = max(runs, setup.noise_free.period * _longest_sequence(setup.noise))
    cycles >= shortest || throw(ArgumentError("cycles must be >= $shortest, the larger of the number of runs " *
        "and the length of the sequence times the period; got $cycles."))

    _check_run_length(setup.noise_free, cycles, runs)

    ordered = sort!(unique(Float64.(factors)))
    scaled = [_scaled.(setup.noise, factor) for factor in ordered]
    _check_noise(sys, setup.parameters, last(scaled))
    counts = Matrix{@NamedTuple{escapes::Int, cycles::Int}}(undef, runs, length(ordered))
    _foreach(vec(CartesianIndices(counts)), threaded) do index
        run, level = Tuple(index)
        counts[index] = _escape_run(sys, setup, scaled[level], UInt64(seed), run, runs, cld(cycles, runs))
    end
    levels = map(ordered, eachcol(counts)) do factor, column
        escapes, simulated = sum(run.escapes for run in column), sum(run.cycles for run in column)
        (factor=factor, escapes=escapes, cycles=simulated,
            _poisson_rate(escapes, simulated, Float64(confidence))...)
    end
    return EscapeRateResult(levels, cycles, Float64(confidence), setup.noise_free, setup.noise,
        setup.parameters, setup.start, config, UInt64(seed), sys.name, _library_version(), now())
end

"""
    acceptable_noise(result::EscapeRateResult, cycles; probability=0.05) -> NamedTuple

Largest tested noise level at which the probability of an escape within `cycles` cycles is at most
`probability`.

The upper confidence limit of the rate is used, and every lower level must pass as well. An
`ArgumentError` is thrown when `result` contains too few cycles to show this at any level.

# Returns
- `factor`: largest acceptable factor, `0.0` when no level is acceptable.
- `noise`: the noise sources at that level.
"""
function acceptable_noise(result::EscapeRateResult, cycles::Real; probability::Real=0.05)
    0 < cycles < Inf || throw(ArgumentError("cycles must be positive and finite; got $cycles."))
    0 < probability < 1 || throw(ArgumentError("probability must lie between 0 and 1; got $probability."))
    allowed_rate = -log1p(-probability) / cycles
    # No run may be shorter than the time for which the statement is made.
    needed = max(-log1p(-result.confidence) / allowed_rate, _escape_runs(result.noise_free.period) * cycles)
    result.cycles >= needed || throw(ArgumentError("escape_rate must simulate at least " *
        "$(round(needed, RoundUp; sigdigits=4)) cycles per level to answer this; the result has " *
        "$(result.cycles)."))
    first_failure = something(findfirst(level -> level.upper > allowed_rate, result.levels),
        length(result.levels) + 1)
    factor = first_failure == 1 ? 0.0 : result.levels[first_failure - 1].factor
    return (factor=factor, noise=_scaled.(result.noise, factor))
end
