# Solver settings of the return map of a `ContinuousODE`. `return_time` is the longest noise-free return, or
# `tspan_hint` until `_noisy_settings` has measured it.
struct _ReturnSettings{S}
    solver::S
    reltol::Float64
    abstol::Float64
    min_crossing_time::Float64
    return_time::Float64
end

_with_min_crossing_time(settings::_ReturnSettings, min_crossing_time) = _ReturnSettings(settings.solver,
    settings.reltol, settings.abstol, min_crossing_time, settings.return_time)

_solver(settings::_ReturnSettings) = settings.solver

# Solver errors must stay small compared with the distances that are tested.
function _orbit_limits(settings::_ReturnSettings)
    tolerance = max(settings.reltol, settings.abstol)
    return (smallest_core=1e4 * tolerance, shortest_patience=2_000, resolution=10 * tolerance)
end

const _LONGEST_RETURN = 8    # in units of `tspan_hint`
const _INITIAL_STEP = 1e-5    # in units of the return time

# Follows a flow from the section to its next crossing. The first `sys.dim` entries of `start` are the state.
# Returns `nothing` when there is no crossing.
function _solve_return(sys::ContinuousODE, rhs!, start, params, settings; stops=Float64[], largest_step=Inf,
                       save_steps=false)
    limit = _LONGEST_RETURN * sys.tspan_hint
    crossed = Ref(false)
    function finish!(integrator)
        _crosses_without_noise(sys, integrator.u[1:sys.dim], params) || return
        crossed[] = true
        terminate!(integrator)
    end
    callback = _make_variational_poincare_callback(sys.section, sys.dim, finish!;
        min_crossing_time=settings.min_crossing_time)
    solution = try
        solve(ODEProblem(rhs!, start, (0.0, limit), params), settings.solver; callback=callback,
            reltol=settings.reltol, abstol=settings.abstol, tstops=stops, dtmax=min(largest_step, limit),
            dt=min(_INITIAL_STEP * settings.return_time, largest_step),
            save_everystep=save_steps, save_start=save_steps, save_end=true,
            maxiters=_SOLVER_STEPS_PER_RETURN + 10 * ceil(Int, limit / largest_step))
    catch err
        err isa DomainError || rethrow()
        return nothing
    end
    return crossed[] ? solution : nothing
end

# Noise can push the state through the section in the right direction where the orbit crosses it the other way.
# Such a crossing is not a return.
function _crosses_without_noise(sys::ContinuousODE, state, params)
    speed = dot(_section_condition_gradient(sys, state, 0.0), _ode_rhs_vector(sys, state, params, 0.0))
    return sys.section.direction == 0 || speed * sys.section.direction > 0
end

# Without noise the section is crossed only once per return, so a shorter `min_crossing_time` is enough to ignore the
# crossing at the start.
function _noise_free_step(sys::ContinuousODE, params, noisy_settings)
    settings = _with_min_crossing_time(noisy_settings, 0.1 * noisy_settings.min_crossing_time)
    return function (state::SVector{D, Float64}) where {D}
        solution = _solve_return(sys, sys.f, _lift_section_state(sys.section, state, sys.dim), params, settings)
        isnothing(solution) && return fill(NaN, SVector{D, Float64})
        return SVector{D, Float64}(view(last(solution.u), sys.section.projection))
    end
end

# The periodic orbit found with this solver differs slightly from the refined one, so the state first settles on it.
function _orbit_points(sys::ContinuousODE, step, start, point)
    state = start
    for _ in 1:_settling_cycles(point.multiplier, 1e-3, point.period) ÷ point.period * point.period
        state = step(state)
    end
    points = [state]
    for _ in 2:point.period
        push!(points, step(last(points)))
    end
    return points
end

_classify_noise_free(sys::ContinuousODE, params, config, start, settings) =
    classify_operating_point(sys, params, config; initial_point=start, solver=settings.solver,
        reltol=settings.reltol, abstol=settings.abstol)

# Moves a displaced state back onto the section, which it can leave when `projection` keeps all coordinates.
function _tested_state(sys::ContinuousODE, state::SVector{D, Float64}) where {D}
    lifted = _lift_section_state(sys.section, state, sys.dim)
    for _ in 1:5    # Newton steps, for a curved section
        gradient = _section_condition_gradient(sys, lifted, 0.0)
        lifted .-= gradient .* (sys.section.condition(lifted, 0.0, nothing) / dot(gradient, gradient))
    end
    return SVector{D, Float64}(view(lifted, sys.section.projection))
end

const _RETURNS_TIMED = 100
const _SHORTEST_NOISY_RETURN = 0.1    # in units of the shortest noise-free return

# Noise on the section variable can make the trajectory cross the section several times in quick succession, which
# would count as several cycles.
function _noisy_settings(sys::ContinuousODE, params, noise_free, config, settings)
    _is_resolved(noise_free) || return settings
    state = noise_free.final_state
    shortest, longest = Inf, 0.0
    for _ in 1:(noise_free.period > 0 ? noise_free.period : _RETURNS_TIMED)
        off_section = _warmup_from_section(sys, state, params; settings.solver, settings.reltol, settings.abstol,
            settings.min_crossing_time)
        solution = _solve_return(sys, sys.f, off_section.state, params,
            _with_min_crossing_time(settings, off_section.min_crossing_time))
        isnothing(solution) && throw(ArgumentError("$(sys.name) could not be followed from one crossing of the " *
            "section to the next without noise; try another solver or a larger tspan_hint."))
        shortest, longest = min(shortest, last(solution.t)), max(longest, last(solution.t))
        state = last(solution.u)
    end
    return _ReturnSettings(settings.solver, settings.reltol, settings.abstol,
        _SHORTEST_NOISY_RETURN * shortest, longest)
end

_scaled(noise::CircuitNoise, factor) =
    CircuitNoise(noise.equation, factor * noise.density; bandwidth=noise.bandwidth)

function _check_noise(sys::ContinuousODE, params, noise)
    isempty(switching_events(sys)) || throw(ArgumentError(
        "noise analysis does not support a ContinuousODE with switching events."))
    _section_condition_gradient(sys, _default_start(sys), 0.0)    # throws when it cannot be computed
    for source in noise
        source.equation <= sys.dim || throw(ArgumentError(
            "CircuitNoise: $(sys.name) has $(sys.dim) equations; got equation $(source.equation)."))
    end
    allunique((source.equation, source.bandwidth) for source in noise) || throw(ArgumentError(
        "noise contains the same equation and bandwidth twice; use one CircuitNoise whose density is the square " *
        "root of the sum of the squared densities."))
    return nothing
end

_longest_sequence(::Vector{CircuitNoise}) = 0
_is_random(noise::CircuitNoise) = noise.density > 0

_cutoff_rate(noise::CircuitNoise) = 2π * noise.bandwidth
_noise_rms(noise::CircuitNoise) = noise.density * sqrt(_cutoff_rate(noise)) / 2

# White noise after a first-order low-pass filter: exact samples on a uniform grid, interpolated linearly.
# `start` is the time of the present section crossing, measured from the first stored sample, and `first_index`
# is the position of that sample in the sequence of random numbers.
mutable struct _FilteredNoise
    const equations::Vector{Int}
    const keys::Vector{UInt64}
    const rms::Vector{Float64}
    const decay::Vector{Float64}
    const spacing::Float64
    const samples::Vector{Vector{Float64}}
    first_index::Int
    start::Float64
end

function _FilteredNoise(noise::Vector{CircuitNoise}, seed::UInt64, run::Int, return_time::Float64)
    spacing = min(0.25 / maximum(_cutoff_rate, noise), return_time / 100)
    keys = [_splitmix64(_named_key(seed, Symbol(source.equation, :_, source.bandwidth)) ⊻ UInt64(run))
            for source in noise]
    filtered = _FilteredNoise([source.equation for source in noise], keys, _noise_rms.(noise),
        [exp(-spacing * _cutoff_rate(source)) for source in noise], spacing, [Float64[] for _ in noise], 0, 0.0)
    _restart!(filtered)
    return filtered
end

# Continues with new random numbers that do not depend on the earlier ones.
function _restart!(noise::_FilteredNoise)
    noise.first_index += length(first(noise.samples)) + 1
    noise.start = 0.0
    for (samples, key, rms) in zip(noise.samples, noise.keys, noise.rms)
        resize!(samples, 1)
        samples[1] = rms * _standard_normal(key, noise.first_index)
    end
    return nothing
end

function _noise_value(noise::_FilteredNoise, source::Int, time)
    position = (noise.start + time) / noise.spacing
    interval = floor(Int, ForwardDiff.value(position)) + 1
    samples = noise.samples[source]
    decay = noise.decay[source]
    while length(samples) <= interval
        fresh = noise.rms[source] * _standard_normal(noise.keys[source], noise.first_index + length(samples))
        push!(samples, decay * last(samples) + sqrt(1 - decay^2) * fresh)
    end
    weight = position - (interval - 1)
    return (1 - weight) * samples[interval] + weight * samples[interval + 1]
end

function _add_noise!(du, noise::_FilteredNoise, time)
    for (source, equation) in enumerate(noise.equations)
        du[equation] += _noise_value(noise, source, time)
    end
    return nothing
end

function _pass_time!(noise::_FilteredNoise, duration::Float64)
    foreach(source -> _noise_value(noise, source, duration), eachindex(noise.samples))
    noise.start += duration
    passed = floor(Int, noise.start / noise.spacing)
    foreach(samples -> deleteat!(samples, 1:passed), noise.samples)
    noise.first_index += passed
    noise.start = max(noise.start - passed * noise.spacing, 0.0)    # rounding can make it negative
    return nothing
end

struct _NoisyFlow{S, C, R, T}
    sys::S
    params::Vector{Float64}
    noise::_FilteredNoise
    settings::C
    rhs!::R
    tangent_rhs!::T
end

function _noisy_system(sys::ContinuousODE, setup, noise, seed::UInt64, run::Int=1, ::Int=0)
    params = setup.parameters
    filtered = _FilteredNoise(noise, seed, run, setup.settings.return_time)
    noise_free_tangent! = _tangent_rhs(sys, params)
    rhs!(du, u, _, t) = (sys.f(du, u, params, t); _add_noise!(du, filtered, t))
    tangent_rhs!(dz, z, p, t) = (noise_free_tangent!(dz, z, p, t); _add_noise!(dz, filtered, t))
    return _NoisyFlow(sys, params, filtered, setup.settings, rhs!, tangent_rhs!)
end

# State and one tangent vector. The system does not depend on time.
function _tangent_rhs(sys::ContinuousODE, params)
    dim = sys.dim
    _accepts_duals(sys, params, _default_start(sys)) && return function (dz, z, _, t)
        state = [ForwardDiff.Dual{Nothing}(z[k], z[dim+k]) for k in 1:dim]
        rate = similar(state)
        sys.f(rate, state, params, 0.0)
        for k in 1:dim
            dz[k] = ForwardDiff.value(rate[k])
            dz[dim+k] = ForwardDiff.partials(rate[k], 1)
        end
        return nothing
    end
    return function (dz, z, _, t)
        state, tangent = z[1:dim], z[dim+1:2dim]
        step = 1e-6 * _state_scale(state) / max(norm(tangent), floatmin())
        ahead, behind = similar(state), similar(state)
        sys.f(ahead, state .+ step .* tangent, params, 0.0)
        sys.f(behind, state .- step .* tangent, params, 0.0)
        sys.f(view(dz, 1:dim), state, params, 0.0)
        dz[dim+1:2dim] .= (ahead .- behind) ./ 2step
        return nothing
    end
end

# The slope of the interpolated noise changes at every sample, so the solver stops there.
function _solve_noisy_return(flow::_NoisyFlow, rhs!, start)
    (; sys, noise, settings) = flow
    solution = _solve_return(sys, rhs!, start, flow.params, settings; largest_step=noise.spacing,
        stops=(noise.spacing - noise.start):noise.spacing:1.5settings.return_time)
    isnothing(solution) || _pass_time!(noise, last(solution.t))
    return solution
end

function _noisy_step(flow::_NoisyFlow, state::SVector{D, Float64}, ::Int) where {D}
    solution = _solve_noisy_return(flow, flow.rhs!, _lift_section_state(flow.sys.section, state, flow.sys.dim))
    isnothing(solution) && return fill(NaN, SVector{D, Float64})
    return SVector{D, Float64}(view(last(solution.u), flow.sys.section.projection))
end

function _noisy_tangent_step(flow::_NoisyFlow, state::SVector{D, Float64}, tangent, ::Int) where {D}
    (; sys, noise) = flow
    projection = sys.section.projection
    lifted_tangent = zeros(sys.dim)
    lifted_tangent[projection] = tangent
    solution = _solve_noisy_return(flow, flow.tangent_rhs!,
        vcat(_lift_section_state(sys.section, state, sys.dim), lifted_tangent))
    isnothing(solution) && return fill(NaN, SVector{D, Float64}), tangent
    crossing = last(solution.u)[1:sys.dim]
    field = _ode_rhs_vector(sys, crossing, flow.params, 0.0)
    _add_noise!(field, noise, 0.0)
    stretched = _project_on_section(sys, crossing, field, 0.0, last(solution.u)[sys.dim+1:end, :])
    return SVector{D, Float64}(crossing[projection]), SVector{D, Float64}(stretched[projection])
end

_restart!(flow::_NoisyFlow) = _restart!(flow.noise)

# The orbit linearised with its noise, one return per orbit point. The state deviations and the outputs of the noise
# filters are taken together, because filtered noise is still correlated with itself at the next return.
function _linearised_return(sys::ContinuousODE, params, state, noise::Vector{CircuitNoise}, settings)
    dim, size_joint = sys.dim, sys.dim + length(noise)
    start = _lift_section_state(sys.section, state, dim)
    solution = _solve_return(sys, sys.f, start, params, settings; save_steps=true)
    state_jacobian = _accepts_duals(sys, params, _default_start(sys)) ?
        (u -> _ode_state_jacobian(sys, u, params, 0.0)) :
        (u -> _fd_jacobian(x -> _ode_rhs_vector(sys, x, params, 0.0), u))
    drift, diffusion = zeros(size_joint, size_joint), zeros(size_joint, size_joint)
    for (k, source) in enumerate(noise)
        drift[source.equation, dim + k] = 1
        drift[dim + k, dim + k] = -_cutoff_rate(source)
        diffusion[dim + k, dim + k] = 2 * _cutoff_rate(source) * _noise_rms(source)^2
    end
    function coefficients(time)
        drift[1:dim, 1:dim] = state_jacobian(solution(time))
        return [drift diffusion; zero(drift) -drift']
    end
    transition, covariance = Matrix{Float64}(I, size_joint, size_joint), zeros(size_joint, size_joint)
    for (from, to) in zip(solution.t, Iterators.drop(solution.t, 1))
        to > from || continue
        middle_drift = coefficients((from + to) / 2)[1:size_joint, 1:size_joint]
        substeps = max(1, ceil(Int, opnorm(middle_drift, 1) * (to - from)))
        step = (to - from) / substeps
        for k in 1:substeps
            step_transition, step_covariance = _linear_step(coefficients, from + (k - 1) * step, step)
            transition = step_transition * transition
            covariance = step_transition * covariance * step_transition' + step_covariance
        end
    end
    projector = Matrix{Float64}(I, size_joint, size_joint)
    crossing = last(solution.u)
    projector[1:dim, 1:dim] = _project_on_section(sys, crossing, _ode_rhs_vector(sys, crossing, params, 0.0), 0.0,
        Matrix{Float64}(I, dim, dim))
    return projector * transition, projector * covariance * projector'
end

# Transition matrix and noise covariance of a linear system over one step, from the exponential of
# [drift diffusion; 0 -drift'] (Van Loan, https://doi.org/10.1109/TAC.1978.1101743). The fourth-order Magnus method
# covers coefficients that change during the step.
function _linear_step(coefficients, start, step)
    early, late = (coefficients(start + step * (1 / 2 + sign * sqrt(3) / 6)) for sign in (-1, 1))
    blocks = exp(step / 2 * (early + late) + sqrt(3) / 12 * step^2 * (late * early - early * late))
    n = size(blocks, 1) ÷ 2
    transition = blocks[1:n, 1:n]
    return transition, blocks[1:n, n+1:2n] * transition'
end

function _linear_scatter(sys::ContinuousODE, params, orbit::_NoiseFreeOrbit, noise, settings)
    returns = [_linearised_return(sys, params, state, noise, settings) for state in orbit.points]
    transition, covariance = first(returns)
    for (next_transition, next_covariance) in Iterators.drop(returns, 1)
        transition = next_transition * transition
        covariance = next_transition * covariance * next_transition' + next_covariance
    end
    scatter = zeros(state_dim(sys), length(orbit.points))
    stationary = _stationary_covariance(transition, covariance)
    for (phase, (transition, covariance)) in enumerate(returns)
        scatter[:, phase] = sqrt.(max.(diag(stationary)[sys.section.projection], 0.0))
        stationary = transition * stationary * transition' + covariance
    end
    return scatter
end

# Sums the contributions of all earlier periods; every pass doubles their number.
function _stationary_covariance(transition, covariance)
    while norm(transition) > 1e-12
        covariance = covariance + transition * covariance * transition'
        transition = transition * transition
    end
    return covariance
end

_linear_results(sys::ContinuousODE, setup, ::UInt64, ::Int, ::Int) = (
    predicted_scatter=_linear_scatter(sys, setup.parameters, setup.orbit, setup.noise, setup.settings),
    border_margin=Inf)

"""
    noise_regime(sys::ContinuousODE, params, noise, config=OperatingPointConfig(); initial_point=nothing,
                 cycles=10_000, transient=100, seed=1, threaded=true, solver=select_ode_solver("auto"),
                 reltol=1e-8, abstol=1e-8) -> NoiseRegimeResult

Find the regime of a circuit with noise in its equations, such as the thermal noise of its resistors.

`noise` is a `CircuitNoise` or a vector of them, and it is added to the equations during the integration. A
cycle is one return to the section, and `orbit`, `scatter` and `exponent` refer to the coordinates kept by
its `projection`. Escapes are defined as for a map. A state also counts as escaped when the noise-free
circuit does not settle on the orbit within 2000 returns; close to a bifurcation this limit is larger.

`predicted_scatter` comes from the equations linearised along the orbit. It holds for weak noise, at any
bandwidth. Scatter close to the solver tolerance is not resolved, and an orbit in a very narrow window can
need smaller values of `reltol` and `abstol`.

The system must not depend on time or list switching events.

# Example
```julia
sys = vilnius_oscillator()
noise = CircuitNoise(2, 0.01; bandwidth=1.6)    # about 10 times the oscillation frequency
noise_regime(sys, [0.373, 30.0, 0.2], noise)
```
"""
function noise_regime(sys::ContinuousODE, params::AbstractVector,
                      noise::Union{CircuitNoise, AbstractVector{CircuitNoise}},
                      config::OperatingPointConfig=OperatingPointConfig();
                      initial_point::Union{Nothing, AbstractVector}=nothing,
                      cycles::Integer=10_000, transient::Integer=100, seed::Integer=1, threaded::Bool=true,
                      solver=select_ode_solver("auto"), reltol::Float64=1e-8, abstol::Float64=1e-8)
    settings = _ReturnSettings(solver, reltol, abstol, config.min_crossing_time, sys.tspan_hint)
    return _find_noise_regime(sys, params, noise, config, settings; initial_point=initial_point,
        cycles=Int(cycles), transient=Int(transient), seed=seed, threaded=threaded)
end

"""
    escape_rate(sys::ContinuousODE, params, noise, config=OperatingPointConfig(); initial_point=nothing,
                factors=[1.0], cycles=100_000, confidence=0.95, seed=1, threaded=true,
                solver=select_ode_solver("auto"), reltol=1e-8, abstol=1e-8) -> EscapeRateResult

Count how often noise in the equations drives a circuit out of its periodic orbit, for several noise
levels.

At each level the densities in `noise` are multiplied by one of the `factors`. A cycle is one return to the
section, and an escape is defined as in `noise_regime`. After each escape the simulation restarts on the
orbit with new noise.
"""
function escape_rate(sys::ContinuousODE, params::AbstractVector,
                     noise::Union{CircuitNoise, AbstractVector{CircuitNoise}},
                     config::OperatingPointConfig=OperatingPointConfig();
                     initial_point::Union{Nothing, AbstractVector}=nothing,
                     factors::AbstractVector{<:Real}=[1.0], cycles::Integer=100_000,
                     confidence::Real=0.95, seed::Integer=1, threaded::Bool=true,
                     solver=select_ode_solver("auto"), reltol::Float64=1e-8, abstol::Float64=1e-8)
    settings = _ReturnSettings(solver, reltol, abstol, config.min_crossing_time, sys.tspan_hint)
    return _find_escape_rate(sys, params, noise, config, settings; initial_point=initial_point, factors=factors,
        cycles=Int(cycles), confidence=confidence, seed=seed, threaded=threaded)
end
