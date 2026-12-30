# Public names for internal analysis functions. Included after the files that define them.

"""
    resolve_initial_state(sys::ContinuousODE, initial_point) -> Vector{Float64}

Return `initial_point`, or the default initial state of `sys` if it is `nothing`.
"""
const resolve_initial_state = _resolve_initial_state

"""
    sample_discrete_orbit(sys::DiscreteMap, params; iterations, transient=0, amplitude_cutoff=500.0,
                          initial_point=nothing) -> NamedTuple

Iterate a map and return the `points` after the transient, the `final_point` and the flags `valid` and `diverged`.
`params` is the full parameter vector; the defaults of the system are not used.

`iterations` includes the transient. The orbit has diverged when a state component reaches `amplitude_cutoff`.
"""
const sample_discrete_orbit = _sample_discrete_orbit

"""
    sample_continuous_poincare_orbit(sys::ContinuousODE, params; crossings, transient=0, kwargs...) -> NamedTuple

Call `collect_poincare_points` and return `points`, `final_point`, `valid`, `diverged` and `crossing_diagnostics`.

`valid` is `false` if fewer than `crossings` points were found.
"""
const sample_continuous_poincare_orbit = _sample_continuous_poincare_orbit

"""
    collect_poincare_points(sys::ContinuousODE, params; crossings, transient=0, initial_point=nothing,
                            solver=Tsit5(), reltol=1e-8, abstol=1e-8, projected=true, kwargs...)
        -> Vector{Vector{Float64}}

Integrate a flow and return its points on the Poincaré section, `crossings` of them after `transient` returns.

With `projected=false` the points are full states.
"""
const collect_poincare_points = _collect_poincare_points

"""
    detect_period(orbit, max_period, precision) -> Int

Return the smallest period up to `max_period` with which the orbit closes, or `0`. For `precision` see
`BasinsConfig`.
"""
const detect_period = _detect_period

"""
    detect_discrete_map_period(sys::DiscreteMap, params, initial_point::SVector, transient, max_period, precision,
                               divergence_cutoff) -> NamedTuple

Iterate a map and find the period of the orbit reached. `params` is the full parameter vector; the defaults of the
system are not used.

`period` is `0` if none was found; `status` then gives the reason, with the symbols listed at `map_status_code`.
`closure_candidate_period` is the period with the smallest closure error, `min_closure_error`.
"""
const detect_discrete_map_period = _detect_discrete_map_period

"""
    detect_continuous_poincare_period(sys::ContinuousODE, params; transient, max_period, precision, kwargs...)
        -> NamedTuple

Integrate a flow and find the period of its Poincaré points. The result has the fields of
`detect_discrete_map_period`, among others.
"""
const detect_continuous_poincare_period = _detect_continuous_poincare_period

"""
    estimate_discrete_map_largest_lyapunov(sys::DiscreteMap, params, initial_point::SVector, transient, steps,
                                           perturbation, divergence_cutoff; method=:two_trajectory)
        -> (; exponent, estimation_status, sample_count)

Estimate the largest Lyapunov exponent of a map per iteration, with `method` `:two_trajectory` or `:variational`.
`params` is the full parameter vector; the defaults of the system are not used.

The exponent is `NaN` if no estimate was possible. `:auto` is not accepted here; see [`LyapunovConfig`](@ref).
"""
const estimate_discrete_map_largest_lyapunov = _estimate_discrete_map_largest_lyapunov

"""
    estimate_continuous_poincare_largest_lyapunov(sys::ContinuousODE, params, initial_state, transient, steps,
                                                  perturbation, divergence_cutoff; solver, reltol, abstol,
                                                  min_crossing_time=1e-6)
        -> (; exponent, estimation_status, sample_count)

Estimate the largest Lyapunov exponent of a flow per Poincaré return from two nearby trajectories.

`perturbation` is increased where it is too small for the integration tolerances. The exponent is `NaN` if no
estimate was possible.
"""
const estimate_continuous_poincare_largest_lyapunov = _estimate_continuous_poincare_largest_lyapunov

"""
    bifurcation_map_kernel(sys, config::BifurcationMapConfig; initial_point=nothing, cells=nothing, kwargs...)
        -> (BifurcationMapResult, Dict)

Compute the map of `bifurcation_map` and return it with its diagnostics.

Cells already filled in the `MapCellGrid` `cells` are not computed again.
"""
const bifurcation_map_kernel = _bifurcation_map

"""
    atlas_hidden_period_sample_indices(samples::Vector{AtlasReconSample}, period::Int) -> Vector{Int}

Return the indices of samples that close with `period` and none of its divisors but were classified differently.
"""
const atlas_hidden_period_sample_indices = _atlas_hidden_period_sample_indices
