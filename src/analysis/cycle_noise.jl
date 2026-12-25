"""
    CycleNoiseResult

Result of `cycle_noise_regime`.

# Fields
- `regime`:
  - `:periodic`: the orbit of the noise-free map persists for all simulated cycles.
  - `:intermittent`: at least one escape from the orbit, but most cycles are spent on it.
  - `:chaotic`: the largest Lyapunov exponent is positive.
  - `:irregular`: no periodic orbit persists, although the exponent is negative.
  - `:undetermined`: the sign of the exponent is not certain.
  - `:diverged`, `:invalid_state`: the state exceeded `divergence_cutoff` or left the domain of the map,
    respectively.
  - `:integration_failed`: the noise-free map already left its domain. For these three regimes the
    exponent, the scatter, `away_fraction` and `border_margin` are `NaN`.
- `exponent`, `exponent_error`: largest Lyapunov exponent per cycle, the rate at which two circuits with
  the same noise move apart, and the half-width of its 95 % confidence interval.
- `escapes`: number of escapes from the orbit, including those during `transient`.
- `away_fraction`: fraction of the cycles spent away from the orbit, `NaN` without a periodic orbit.
- `orbit`: periodic orbit of the noise-free map, one column per cycle; empty when there is none.
- `scatter`: rms deviation from `orbit`, counting only the cycles spent on it.
- `predicted_scatter`: the same for the map linearised along the orbit, with the same noise.
- `border_margin`: distance of an orbit point from a switching border divided by the rms variation of that
  distance in the linearised map; the smallest value over all orbit points and borders. It is `Inf`
  when the system lists no switching events. `predicted_scatter` can be inaccurate when `border_margin` is
  below about 4, and also close to a bifurcation.
- `noise_free`: `OperatingPointResult` without noise.
- `noise`, `parameters`, `initial_point`, `config`, `cycles`, `transient`, `seed`: inputs.
- `system_name`, `library_version`, `timestamp`: provenance.
"""
struct CycleNoiseResult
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
    noise::Vector{CycleNoise}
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
  amplitudes in `noise`), `escapes`, `cycles` (number simulated), `rate` (escapes per cycle) and `lower`,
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
    noise::Vector{CycleNoise}
    parameters::Vector{Float64}
    initial_point::Vector{Float64}
    config::OperatingPointConfig
    seed::UInt64
    system_name::String
    library_version::String
    timestamp::DateTime
end

struct _NoiseSource
    index::Int
    nominal::Float64
    amplitude::Float64
    kind::Symbol
    key::UInt64
    sequence::Vector{Float64}
    offset::Int
end

_noise_vector(noise::CycleNoise) = [noise]
_noise_vector(noise::AbstractVector{CycleNoise}) = collect(noise)

_scaled(noise::CycleNoise, factor) =
    CycleNoise(noise.parameter, factor * noise.amplitude; kind=noise.kind, sequence=noise.sequence)

function _check_noise(sys, params, noise)
    isempty(noise) && throw(ArgumentError("noise must not be empty."))
    length(params) <= length(sys.param_names) || throw(ArgumentError(
        "$(length(params)) parameters given; $(sys.name) has $(length(sys.param_names))."))
    allunique((source.parameter, source.kind) for source in noise) || throw(ArgumentError(
        "noise contains the same parameter and kind twice; describe them with one CycleNoise."))
    for parameter in unique(source.parameter for source in noise)
        index = findfirst(==(parameter), sys.param_names)
        clock_hint = parameter === :T ? " boost_converter, boost_converter_description and " *
            "buck_converter_description add the clock period with clock_parameter=true." : ""
        isnothing(index) && throw(ArgumentError("$(sys.name) has no parameter $parameter; it has " *
            "$(join(sys.param_names, ", ")).$clock_hint"))
        index <= length(params) || throw(ArgumentError(
            "params must contain a value for $parameter, because its noise is relative."))
        params[index] == 0 && throw(ArgumentError("$parameter is zero, so relative noise has no effect on it."))
        sum(_largest_deviation, filter(source -> source.parameter === parameter, noise)) < 1 ||
            throw(ArgumentError("the noise sources on $parameter are too large together; " *
                "the parameter could change sign."))
    end
    return nothing
end

# Every run has its own random numbers. `offset` shifts all repeated sequences by the same number of cycles, so
# they stay aligned with each other.
function _noise_sources(sys, params, noise, seed::UInt64, run::Int=1, offset::Int=0)
    return map(noise) do source
        index = findfirst(==(source.parameter), sys.param_names)
        key = _splitmix64(_named_key(seed, Symbol(source.parameter, :_, source.kind)) ⊻ UInt64(run))
        _NoiseSource(index, params[index], source.amplitude, source.kind, key, source.sequence, offset)
    end
end

_standard_normal(key::UInt64, index::Int) = sqrt(2) * erfinv(2 * _keyed_uniform(key, index) - 1)

function _relative_deviation(source::_NoiseSource, cycle::Int)
    source.kind === :sequence &&
        return source.amplitude * source.sequence[mod1(cycle + source.offset, length(source.sequence))]
    deviation = _standard_normal(source.key, cycle)
    source.kind === :edge && (deviation -= _standard_normal(source.key, cycle - 1))
    return source.amplitude * deviation
end

function _draw_deviations!(deviations, sources, cycle::Int)
    for (k, source) in enumerate(sources)
        deviations[k] = _relative_deviation(source, cycle)
    end
    return deviations
end

function _apply_noise!(noisy, params, sources, deviations)
    copyto!(noisy, params)
    for (source, deviation) in zip(sources, deviations)
        noisy[source.index] += source.nominal * deviation
    end
    return noisy
end

# Leaving the domain of the map counts as an invalid state.
function _step_or_nan(f, state::SVector{D, Float64}, params) where {D}
    try
        return SVector{D, Float64}(f(state, params))
    catch err
        err isa DomainError || rethrow()
        return fill(NaN, SVector{D, Float64})
    end
end

# `core` is a distance from an orbit point, relative to `scale`, within which the tested states settle on
# the orbit in step with that point. `patience` is the number of cycles after which a state counts as not settled.
struct _NoiseFreeOrbit{D, F}
    step::F
    points::Vector{SVector{D, Float64}}
    scale::SVector{D, Float64}
    core::Float64
    patience::Int
    cutoff::Float64
end

_distance(state, point, scale) = norm((state - point) ./ scale)
_next_phase(phase::Int, period::Int) = phase == period ? 1 : phase + 1

const _LARGEST_CORE = 1e-2
const _SMALLEST_CORE = 1e-9
const _SMALLEST_SCALE = 1e-4
const _SHORTEST_PATIENCE = 20_000
const _LONGEST_PATIENCE = 1_000_000

function _noise_free_orbit(sys, params, point::OperatingPointResult, config)
    refined = _refine_closure(sys, params, point.final_state, point.period, config; solver=nothing)
    isnothing(refined) && throw(ArgumentError(
        "the periodic orbit of $(sys.name) could not be computed; increase iterations."))
    step(state) = _step_or_nan(sys.f, state, params)
    points = [SVector{sys.dim, Float64}(refined.point)]
    for _ in 2:point.period
        push!(points, step(last(points)))
    end
    scale = _orbit_scale(points)
    core = _verified_core(step, points, scale, point.multiplier)
    patience = max(_SHORTEST_PATIENCE, _settling_cycles(point.multiplier, core, point.period))
    return _NoiseFreeOrbit(step, points, scale, core, patience, config.divergence_cutoff)
end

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
function _verified_core(step, points::Vector{SVector{D, Float64}}, scale, multiplier) where {D}
    period = length(points)
    separation = minimum((_distance(points[i], points[j], scale) for i in 1:period for j in 1:i-1); init=Inf)
    cycles = _settling_cycles(multiplier, 1e-3, period)
    directions = _test_directions(Val(D))
    radius = min(2 * _LARGEST_CORE, separation / 4)
    while radius > _SMALLEST_CORE
        all(_settles_in_step(step, points, scale, phase, radius .* direction, cycles)
            for phase in 1:period for direction in directions) && return radius / 2
        radius /= 2
    end
    throw(ArgumentError("states next to the periodic orbit do not return to it; the orbit lies on a " *
        "switching border or another orbit is too close."))
end

function _test_directions(::Val{D}) where {D}
    axes = [SVector{D, Float64}(ntuple(i -> i == k ? sign : 0.0, Val(D))) for k in 1:D for sign in (1.0, -1.0)]
    others = [normalize(SVector{D, Float64}(ntuple(i -> _standard_normal(UInt64(k), i), Val(D)))) for k in 1:8]
    return vcat(axes, others)
end

function _settles_in_step(step, points, scale, phase, displacement, cycles::Int)
    state = points[phase] + scale .* displacement
    target = norm(displacement) / 1000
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
        cycle > 0 && _distance(state, earlier, orbit.scale) <= 1e-8 * orbit.core && return 0
        ispow2(cycle) && (earlier = state)
        state = orbit.step(state)
    end
    return 0
end

function _start_noise_analysis(sys, params, noise, config, initial_point, seed)
    seed >= 0 || throw(ArgumentError("seed must be >= 0; got $seed."))
    config.confirmation === :stability || throw(ArgumentError(
        "noise analysis needs the exact periodic orbit; use confirmation=:stability."))
    parameters = collect(Float64, params)
    noise_vector = _noise_vector(noise)
    _check_noise(sys, parameters, noise_vector)
    start = _checked_start(sys, initial_point)
    noise_free = classify_operating_point(sys, parameters, config; initial_point=start)
    orbit = noise_free.period > 0 ? _noise_free_orbit(sys, parameters, noise_free, config) : nothing
    return (parameters=parameters, noise=noise_vector, start=start, noise_free=noise_free, orbit=orbit)
end

# Derivatives with respect to the state and to the relative deviation of each noisy parameter.
function _noise_derivatives(f, params, sources, state::SVector{D}) where {D}
    perturbed(z) = f(SVector{D}(view(z, 1:D)), _perturbed_parameters(params, sources, view(z, D+1:length(z))))
    try
        return ForwardDiff.jacobian(z -> collect(perturbed(z)), vcat(state, zeros(length(sources))))
    catch err
        err isa MethodError || rethrow()
        throw(ArgumentError("the map and its switching events must accept ForwardDiff dual numbers for the " *
            "state and the parameters."))
    end
end

function _perturbed_parameters(params, sources, deviations)
    perturbed = collect(eltype(deviations), params)
    for (source, deviation) in zip(sources, deviations)
        perturbed[source.index] += source.nominal * deviation
    end
    return perturbed
end

# The map linearised along the orbit. It is simulated with the noise of the full map, so the two scatters share
# their sampling error and every kind of noise is covered. `moments` sums the products of the state
# deviations and the noise at each orbit point.
struct _LinearisedOrbit
    derivatives::Vector{Matrix{Float64}}
    deviation::Vector{Float64}
    moments::Vector{Matrix{Float64}}
    samples::Vector{Int}
end

function _LinearisedOrbit(sys, params, orbit::_NoiseFreeOrbit, sources)
    derivatives = [_noise_derivatives(sys.f, params, sources, state) for state in orbit.points]
    size_joint = sys.dim + length(sources)
    return _LinearisedOrbit(derivatives, zeros(size_joint),
        [zeros(size_joint, size_joint) for _ in orbit.points], zeros(Int, length(orbit.points)))
end

function _advance!(linear::_LinearisedOrbit, noise_deviations, phase::Int, record::Bool)
    dim = size(linear.derivatives[phase], 1)
    copyto!(linear.deviation, dim + 1, noise_deviations, 1)
    if record
        mul!(linear.moments[phase], linear.deviation, linear.deviation', 1.0, 1.0)
        linear.samples[phase] += 1
    end
    linear.deviation[1:dim] = linear.derivatives[phase] * linear.deviation
    return nothing
end

_joint_moments(linear::_LinearisedOrbit, phase) = linear.moments[phase] ./ linear.samples[phase]

_predicted_scatter(linear::_LinearisedOrbit, dim) =
    reduce(hcat, [sqrt.(diag(_joint_moments(linear, phase))[1:dim]) for phase in eachindex(linear.moments)])

function _border_margin(sys, params, orbit::_NoiseFreeOrbit, sources, linear::_LinearisedOrbit)
    margins = Float64[]
    for event in switching_events(sys), (phase, state) in enumerate(orbit.points)
        distance = abs(event.guard(state, params))
        gradient = vec(_noise_derivatives((x, p) -> SVector(event.guard(x, p)), params, sources, state))
        variation = sqrt(max(dot(gradient, _joint_moments(linear, phase), gradient), 0.0))
        isfinite(distance) && variation > 0 && push!(margins, distance / variation)
    end
    return minimum(margins; init=Inf)
end

const _EXPONENT_BATCHES = 20
const _EXPONENT_QUANTILE = 2.093    # Student t, 97.5 %, 19 degrees of freedom

function _exponent_with_error(batches)
    exponent = mean(batches)
    isfinite(exponent) || return exponent, 0.0
    return exponent, _EXPONENT_QUANTILE * std(batches) / sqrt(length(batches))
end

function _noise_regime(exponent, exponent_error, escapes, away_fraction)
    was_lost = escapes > 0 || away_fraction > 0
    was_lost && away_fraction < 0.5 && return :intermittent
    exponent - exponent_error > 0 && return :chaotic
    exponent + exponent_error < 0 && return away_fraction == 0 ? :periodic : :irregular
    return :undetermined
end

"""
    cycle_noise_regime(sys::DiscreteMap, params, noise, config=OperatingPointConfig(); initial_point,
                       cycles=100_000, transient=1_000, seed=1) -> CycleNoiseResult

Find the regime of a map whose parameters change in every cycle, such as a converter with clock jitter or a
noisy current reference.

`noise` is a `CycleNoise` or a vector of them. The operating point is first classified without noise,
starting from `initial_point`. The simulation with noise then starts on the periodic orbit, or at the last
state of the noise-free run when there is no periodic orbit.

A closure test cannot recognise a period under noise, because the orbit never returns exactly. The regime
is therefore determined from the largest Lyapunov exponent and the number of escapes from the periodic
orbit. An escape is counted when the noise-free map, started from the present state, would not settle on
the orbit again, or would settle on it shifted by one or more cycles. A large excursion that decays by
itself is not an escape.

The first `transient` cycles are not used for the exponent, the scatter and `away_fraction`. Use
`escape_rate` to find how often escapes happen when they are rare.

# Example
```julia
sys = boost_converter(clock_parameter=true)
params = [4.87, 10.0, 20.0, 0.0, 100e-6]    # Iref, E, R, Sc, T in the period-3 window
cycle_noise_regime(sys, params, CycleNoise(:T, 0.003); initial_point=[15.0, 0.8])
```
"""
function cycle_noise_regime(sys::DiscreteMap, params::AbstractVector,
                            noise::Union{CycleNoise, AbstractVector{CycleNoise}},
                            config::OperatingPointConfig=OperatingPointConfig();
                            initial_point::Union{Nothing, AbstractVector}=nothing,
                            cycles::Integer=100_000, transient::Integer=1_000, seed::Integer=1)
    cycles >= _EXPONENT_BATCHES && transient >= 0 || throw(ArgumentError(
        "cycles must be >= $_EXPONENT_BATCHES and transient >= 0; got $cycles and $transient."))
    setup = _start_noise_analysis(sys, params, noise, config, initial_point, seed)
    cycles >= _EXPONENT_BATCHES * setup.noise_free.period || throw(ArgumentError(
        "cycles must be at least $_EXPONENT_BATCHES times the period $(setup.noise_free.period); got $cycles."))
    sources = _noise_sources(sys, setup.parameters, setup.noise, UInt64(seed))
    run = _is_resolved(setup.noise_free) ?
        _run_with_noise(sys, setup, sources, config, Int(cycles), Int(transient)) :
        _run_without_scatter(sys, nothing, setup.noise_free.status)
    return CycleNoiseResult(run.regime, run.exponent, run.exponent_error, run.escapes, run.away_fraction,
        run.orbit, run.scatter, run.predicted_scatter, run.border_margin, setup.noise_free, setup.noise,
        setup.parameters, setup.start, config, Int(cycles), Int(transient), UInt64(seed), sys.name,
        _library_version(), now())
end

function _run_without_scatter(sys, orbit, regime::Symbol; exponent=NaN, exponent_error=NaN, escapes=0)
    points = isnothing(orbit) ? zeros(sys.dim, 0) : Matrix(reduce(hcat, orbit.points))
    return (regime=regime, exponent=exponent, exponent_error=exponent_error, escapes=escapes,
        away_fraction=NaN, orbit=points, scatter=fill(NaN, size(points)),
        predicted_scatter=fill(NaN, size(points)), border_margin=NaN)
end

function _run_with_noise(sys, setup, sources, config, cycles::Int, transient::Int)
    (; parameters, orbit) = setup
    tracker = isnothing(orbit) ? nothing : _OrbitTracker(sys, parameters, orbit, sources)
    start = isnothing(orbit) ? SVector{sys.dim, Float64}(setup.noise_free.final_state) : first(orbit.points)
    status, exponent, exponent_error =
        _follow_noisy_map(sys.f, parameters, sources, tracker, start, config, cycles, transient)
    status === :ok || return _run_without_scatter(sys, orbit, status;
        escapes=isnothing(tracker) ? 0 : tracker.escapes + (tracker.phase > 0))
    isnothing(tracker) && return _run_without_scatter(sys, nothing,
        _noise_regime(exponent, exponent_error, 0, NaN); exponent=exponent, exponent_error=exponent_error)
    away_fraction = tracker.away_cycles / cycles
    return (
        regime=_noise_regime(exponent, exponent_error, tracker.escapes, away_fraction),
        exponent=exponent,
        exponent_error=exponent_error,
        escapes=tracker.escapes,
        away_fraction=away_fraction,
        orbit=Matrix(reduce(hcat, orbit.points)),
        scatter=Matrix(reduce(hcat, [sqrt.(sum ./ n) for (sum, n) in zip(tracker.squares, tracker.samples)])),
        predicted_scatter=_predicted_scatter(tracker.linear, sys.dim),
        border_margin=_border_margin(sys, parameters, orbit, sources, tracker.linear),
    )
end

# No component is zero. A direction that lies entirely in the driven part of a system would stay there and miss
# the exponent of the driving part.
_generic_direction(::Val{D}) where {D} = normalize(SVector{D, Float64}(ntuple(i -> 1 / sqrt(i + 1), Val(D))))

function _follow_noisy_map(f, params, sources, tracker, state::SVector{D, Float64}, config, cycles::Int,
                           transient::Int) where {D}
    noisy = copy(params)
    deviations = zeros(length(sources))
    tangent = _generic_direction(Val(D))
    batches = zeros(_EXPONENT_BATCHES)
    batch_cycles = zeros(Int, _EXPONENT_BATCHES)
    for cycle in 1:(transient + cycles)
        recorded = cycle - transient
        _draw_deviations!(deviations, sources, cycle)
        isnothing(tracker) || _track!(tracker, state, deviations, recorded >= 1)
        _apply_noise!(noisy, params, sources, deviations)
        state, stretched = try
            _map_tangent_step(f, noisy, state, tangent)
        catch err
            err isa DomainError || rethrow()
            return :invalid_state, NaN, NaN
        end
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
    const linear::_LinearisedOrbit
    const squares::Vector{SVector{D, Float64}}
    const samples::Vector{Int}
    phase::Int
    linear_phase::Int
    escapes::Int
    away_cycles::Int
end

_OrbitTracker(sys, params, orbit::_NoiseFreeOrbit{D, F}, sources) where {D, F} =
    _OrbitTracker{D, F}(orbit, _LinearisedOrbit(sys, params, orbit, sources),
        fill(zero(SVector{D, Float64}), length(orbit.points)), zeros(Int, length(orbit.points)), 1, 1, 0, 0)

function _update_phase!(tracker::_OrbitTracker, state)
    if tracker.phase > 0 && _settling_phase(tracker.orbit, state) != tracker.phase
        tracker.escapes += 1
        tracker.phase = 0
    end
    tracker.phase == 0 && (tracker.phase = _settling_phase(tracker.orbit, state; directly=true))
    return nothing
end

function _track!(tracker::_OrbitTracker, state, noise_deviations, record::Bool)
    orbit = tracker.orbit
    period = length(orbit.points)
    _advance!(tracker.linear, noise_deviations, tracker.linear_phase, record)
    tracker.linear_phase = _next_phase(tracker.linear_phase, period)

    _update_phase!(tracker, state)
    if tracker.phase == 0
        tracker.away_cycles += record
        return nothing
    end
    if record
        tracker.squares[tracker.phase] += abs2.(state - orbit.points[tracker.phase])
        tracker.samples[tracker.phase] += 1
    end
    tracker.phase = _next_phase(tracker.phase, period)
    return nothing
end

const _ESCAPES_PER_RUN = 100

# The same number of runs for every position of the orbit relative to a repeated sequence.
_escape_runs(period::Int) = period * cld(16, period)

# After every escape the simulation restarts on the orbit, at the point expected in that cycle.
function _count_escapes(noisy_step, orbit::_NoiseFreeOrbit, phase::Int, cycles::Int, largest_count::Int)
    state = orbit.points[phase]
    escapes = 0
    for cycle in 1:cycles
        state = noisy_step(state, cycle)
        phase = _next_phase(phase, length(orbit.points))
        _settling_phase(orbit, state) == phase && continue
        escapes += 1
        escapes == largest_count && return (escapes=escapes, cycles=cycle)
        state = orbit.points[phase]
    end
    return (escapes=escapes, cycles=cycles)
end

_longest_sequence(noise) = maximum(source -> length(source.sequence), noise)

function _escape_run(sys, params, noise, orbit, seed::UInt64, run::Int, runs::Int, cycles::Int)
    sequence_length = _longest_sequence(noise)
    offset = (run - 1) * sequence_length ÷ runs
    sources = _noise_sources(sys, params, noise, seed, run, offset)
    noisy = copy(params)
    deviations = zeros(length(sources))
    noisy_step(state, cycle) = _step_or_nan(sys.f, state,
        _apply_noise!(noisy, params, sources, _draw_deviations!(deviations, sources, cycle)))
    first_phase = mod1(offset + run, length(orbit.points))
    # With a sequence the rate differs between runs, so stopping those with many escapes would bias the average.
    largest_count = sequence_length > 0 ? typemax(Int) : _ESCAPES_PER_RUN
    return _count_escapes(noisy_step, orbit, first_phase, cycles, largest_count)
end

function _poisson_rate(escapes::Int, cycles::Int, confidence::Float64)
    rate = escapes / cycles
    escapes == 0 && return (rate=rate, lower=0.0, upper=-log1p(-confidence) / cycles)
    tail = (1 - confidence) / 2
    return (rate=rate, lower=gamma_inc_inv(Float64(escapes), tail, 1 - tail) / cycles,
        upper=gamma_inc_inv(escapes + 1.0, 1 - tail, tail) / cycles)
end

"""
    escape_rate(sys::DiscreteMap, params, noise, config=OperatingPointConfig(); initial_point,
                factors=[1.0], cycles=1_000_000, confidence=0.95, seed=1, threaded=true) -> EscapeRateResult

Count how often noise drives a map out of its periodic orbit, for several noise levels.

At each level the amplitudes in `noise` are multiplied by one of the `factors`. At least one source must be
random. The orbit is the one that the noise-free map reaches from `initial_point`; an `ArgumentError` is
thrown when that orbit is not periodic. An escape is defined as in `cycle_noise_regime`, and after each one
the simulation restarts on the orbit.

The cycles of a level are divided among 16 or more independent runs, with the same number of runs starting
at each orbit point. A run ends after 100 escapes, so fewer than `cycles` cycles are simulated at high noise
levels. When `noise` contains a sequence, every run is simulated to its end, and the rate is the average over
the whole sequence and all its positions relative to the orbit. The result does not depend on the number of
threads.

`1 / rate` is the average number of cycles between escapes, provided that it is much larger than the number
of cycles the circuit needs to settle on the orbit.

`acceptable_noise` finds the largest level at which an escape within a given number of cycles is unlikely.

# Example
```julia
sys = boost_converter(clock_parameter=true)
params = [4.87, 10.0, 20.0, 0.0, 100e-6]    # Iref, E, R, Sc, T in the period-3 window
result = escape_rate(sys, params, CycleNoise(:T, 0.001); initial_point=[15.0, 0.8], factors=2:6,
                     cycles=10_000_000)
acceptable_noise(result, 100_000)
```
"""
function escape_rate(sys::DiscreteMap, params::AbstractVector,
                     noise::Union{CycleNoise, AbstractVector{CycleNoise}},
                     config::OperatingPointConfig=OperatingPointConfig();
                     initial_point::Union{Nothing, AbstractVector}=nothing,
                     factors::AbstractVector{<:Real}=[1.0], cycles::Integer=1_000_000,
                     confidence::Real=0.95, seed::Integer=1, threaded::Bool=true)
    isempty(factors) && throw(ArgumentError("factors must not be empty."))
    0 < confidence < 1 || throw(ArgumentError("confidence must lie between 0 and 1; got $confidence."))
    setup = _start_noise_analysis(sys, params, noise, config, initial_point, seed)
    isnothing(setup.orbit) && throw(ArgumentError("escape_rate needs a stable periodic orbit, and " *
        "$(sys.name) did not reach one from this initial_point (status :$(setup.noise_free.status))."))
    any(source -> source.kind !== :sequence && source.amplitude > 0, setup.noise) || throw(ArgumentError(
        "escape_rate needs at least one random noise source; use cycle_noise_regime for a sequence alone."))
    runs = _escape_runs(setup.noise_free.period)
    # Every part of the sequence has to meet every orbit point.
    shortest = max(runs, setup.noise_free.period * _longest_sequence(setup.noise))
    cycles >= shortest || throw(ArgumentError("cycles must be >= $shortest, the larger of the number of runs " *
        "and the length of the sequence times the period; got $cycles."))

    ordered = sort!(unique(Float64.(factors)))
    scaled = [_scaled.(setup.noise, factor) for factor in ordered]
    _check_noise(sys, setup.parameters, last(scaled))
    counts = Matrix{@NamedTuple{escapes::Int, cycles::Int}}(undef, runs, length(ordered))
    _foreach(vec(CartesianIndices(counts)), threaded) do index
        run, level = Tuple(index)
        counts[index] = _escape_run(sys, setup.parameters, scaled[level], setup.orbit, UInt64(seed), run, runs,
            cld(Int(cycles), runs))
    end
    levels = map(ordered, eachcol(counts)) do factor, column
        escapes, simulated = sum(run.escapes for run in column), sum(run.cycles for run in column)
        (factor=factor, escapes=escapes, cycles=simulated,
            _poisson_rate(escapes, simulated, Float64(confidence))...)
    end
    return EscapeRateResult(levels, Int(cycles), Float64(confidence), setup.noise_free, setup.noise,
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
- `noise`: the `CycleNoise` vector at that level.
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
