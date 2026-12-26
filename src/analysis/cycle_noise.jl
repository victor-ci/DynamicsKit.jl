struct _NoiseSource
    index::Int
    nominal::Float64
    amplitude::Float64
    kind::Symbol
    key::UInt64
    sequence::Vector{Float64}
    offset::Int
end

_scaled(noise::CycleNoise, factor) =
    CycleNoise(noise.parameter, factor * noise.amplitude; kind=noise.kind, sequence=noise.sequence)

function _check_noise(sys::DiscreteMap, params, noise)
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

_noise_free_step(sys::DiscreteMap, params, settings) = state -> _step_or_nan(sys.f, state, params)
_tested_state(::DiscreteMap, state) = state
_orbit_limits(settings::Nothing) = (smallest_core=1e-9, shortest_patience=20_000, resolution=0.0)

function _orbit_points(::DiscreteMap, step, start, point)
    points = [start]
    for _ in 2:point.period
        push!(points, step(last(points)))
    end
    return points
end

# `settings` holds the solver settings of a `ContinuousODE` and is `nothing` for a map.
_solver(settings::Nothing) = nothing
_noisy_settings(::DiscreteMap, params, noise_free, config, settings) = nothing
_classify_noise_free(sys::DiscreteMap, params, config, start, settings) =
    classify_operating_point(sys, params, config; initial_point=start)

# A map with its noise.
struct _NoisyMap{F}
    f::F
    params::Vector{Float64}
    sources::Vector{_NoiseSource}
    deviations::Vector{Float64}
    noisy_params::Vector{Float64}
end

function _noisy_system(sys::DiscreteMap, setup, noise, seed::UInt64, run::Int=1, offset::Int=0)
    sources = _noise_sources(sys, setup.parameters, noise, seed, run, offset)
    return _NoisyMap(sys.f, setup.parameters, sources, zeros(length(sources)), copy(setup.parameters))
end

_parameters_in_cycle!(noisy::_NoisyMap, cycle::Int) = _apply_noise!(noisy.noisy_params, noisy.params, noisy.sources,
    _draw_deviations!(noisy.deviations, noisy.sources, cycle))

_noisy_step(noisy::_NoisyMap, state, cycle::Int) = _step_or_nan(noisy.f, state, _parameters_in_cycle!(noisy, cycle))

function _noisy_tangent_step(noisy::_NoisyMap, state::SVector{D, Float64}, tangent, cycle::Int) where {D}
    try
        return _map_tangent_step(noisy.f, _parameters_in_cycle!(noisy, cycle), state, tangent)
    catch err
        err isa DomainError || rethrow()
        return fill(NaN, SVector{D, Float64}), tangent
    end
end

_restart!(::_NoisyMap) = nothing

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

function _advance!(linear::_LinearisedOrbit, noise_deviations, cycle::Int, record::Bool)
    phase = mod1(cycle, length(linear.derivatives))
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

function _linear_results(sys::DiscreteMap, setup, seed::UInt64, cycles::Int, transient::Int)
    params, sources = setup.parameters, _noise_sources(sys, setup.parameters, setup.noise, seed)
    linear = _LinearisedOrbit(sys, params, setup.orbit, sources)
    deviations = zeros(length(sources))
    for cycle in 1:(transient + cycles)
        _advance!(linear, _draw_deviations!(deviations, sources, cycle), cycle, cycle > transient)
    end
    return (predicted_scatter=_predicted_scatter(linear, sys.dim),
        border_margin=_border_margin(sys, params, setup.orbit, sources, linear))
end

_longest_sequence(noise::Vector{CycleNoise}) = maximum(source -> length(source.sequence), noise)
_is_random(noise::CycleNoise) = noise.kind !== :sequence && noise.amplitude > 0

"""
    noise_regime(sys::DiscreteMap, params, noise, config=OperatingPointConfig(); initial_point,
                 cycles=100_000, transient=1_000, seed=1) -> NoiseRegimeResult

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
noise_regime(sys, params, CycleNoise(:T, 0.003); initial_point=[15.0, 0.8])
```
"""
function noise_regime(sys::DiscreteMap, params::AbstractVector,
                      noise::Union{CycleNoise, AbstractVector{CycleNoise}},
                      config::OperatingPointConfig=OperatingPointConfig();
                      initial_point::Union{Nothing, AbstractVector}=nothing,
                      cycles::Integer=100_000, transient::Integer=1_000, seed::Integer=1)
    return _find_noise_regime(sys, params, noise, config, nothing; initial_point=initial_point,
        cycles=Int(cycles), transient=Int(transient), seed=seed, threaded=false)
end

"""
    escape_rate(sys::DiscreteMap, params, noise, config=OperatingPointConfig(); initial_point,
                factors=[1.0], cycles=1_000_000, confidence=0.95, seed=1, threaded=true) -> EscapeRateResult

Count how often noise drives a map out of its periodic orbit, for several noise levels.

At each level the amplitudes in `noise` are multiplied by one of the `factors`. At least one source must be
random. The orbit is the one that the noise-free map reaches from `initial_point`; an `ArgumentError` is
thrown when that orbit is not periodic. An escape is defined as in `noise_regime`, and after each one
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
    return _find_escape_rate(sys, params, noise, config, nothing; initial_point=initial_point, factors=factors,
        cycles=Int(cycles), confidence=confidence, seed=seed, threaded=threaded)
end
