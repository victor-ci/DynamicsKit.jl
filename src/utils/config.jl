"""
    BruteForceConfig(; param_min, param_max, kwargs...)

Settings of a one-parameter sweep.

# Fields
- `param_min`, `param_max`, `param_steps`: sweep with `param_steps + 1` values, both ends included.
- `iterations`, `transient`: map iterations or Poincaré returns per value, and how many of them are discarded.
  `transient` must be smaller than `iterations`.
- `param_index`: position of the swept parameter in the parameter vector.
- `linked_param_indices`: further positions that take the swept value.
- `fixed_params`: full parameter vector; the swept positions are overwritten.
- `min_crossing_time`: time during which section crossings are ignored after a start that is not on the
  section, limited to 1 % of `tspan_hint`. Maps ignore it.
"""
@with_kw struct BruteForceConfig
    param_min::Float64
    param_max::Float64
    param_steps::Int = 400
    iterations::Int = 500
    transient::Int = 300
    param_index::Int = 1
    fixed_params::Vector{Float64} = Float64[]
    linked_param_indices::Vector{Int} = Int[]
    min_crossing_time::Float64 = 1e-6
    @assert isfinite(min_crossing_time) && min_crossing_time >= 0.0 "BruteForceConfig.min_crossing_time must be finite and >= 0"
end

"""
    LyapunovConfig(; param_min, param_max, kwargs...)

Settings of `lyapunov_diagram`, a one-parameter sweep of the largest Lyapunov exponent.

# Fields
- `param_min`, `param_max`, `param_steps`, `param_index`, `linked_param_indices`, `fixed_params`,
  `min_crossing_time`: see [`BruteForceConfig`](@ref).
- `transient`, `iterations`: map iterations or Poincaré returns discarded, and used for the estimate.
- `perturbation`: initial distance of the two trajectories (`:two_trajectory` only).
- `neutral_tolerance`: exponents this close to zero are classified as neutral.
- `divergence_cutoff`: state amplitude that counts as diverged; `Inf` disables the test.
- `method`: `:variational` (one tangent vector), `:two_trajectory` (two nearby trajectories, renormalised) or
  `:auto`. For a map, `:auto` takes `:variational` if the map accepts dual numbers and both methods agree in a
  short check, otherwise `:two_trajectory`. For a flow only `:auto` and `:two_trajectory` are accepted;
  `lyapunov_field` offers the variational estimate.
"""
@with_kw struct LyapunovConfig
    param_min::Float64
    param_max::Float64
    param_steps::Int = 400
    param_index::Int = 1
    linked_param_indices::Vector{Int} = Int[]
    fixed_params::Vector{Float64} = Float64[]
    transient::Int = 150
    iterations::Int = 300
    perturbation::Float64 = 1e-8
    neutral_tolerance::Float64 = 1e-3
    divergence_cutoff::Float64 = Inf
    min_crossing_time::Float64 = 1e-6
    method::Symbol = :auto
    @assert method in (:auto, :variational, :two_trajectory) "LyapunovConfig.method must be :auto, :variational, or :two_trajectory"
    @assert isfinite(param_min) && isfinite(param_max) && param_max >= param_min "LyapunovConfig requires finite param_min/param_max with param_max >= param_min"
    @assert param_steps >= 1 "LyapunovConfig.param_steps must be >= 1"
    @assert param_index >= 1 "LyapunovConfig.param_index must be >= 1"
    @assert all(>=(1), linked_param_indices) "LyapunovConfig.linked_param_indices must be positive indices"
    @assert transient >= 0 "LyapunovConfig.transient must be >= 0"
    @assert iterations >= 1 "LyapunovConfig.iterations must be >= 1"
    @assert isfinite(perturbation) && perturbation > 0.0 "LyapunovConfig.perturbation must be finite and > 0"
    @assert isfinite(neutral_tolerance) && neutral_tolerance >= 0.0 "LyapunovConfig.neutral_tolerance must be finite and >= 0"
    @assert isfinite(divergence_cutoff) || divergence_cutoff == Inf "LyapunovConfig.divergence_cutoff must be finite or Inf"
    @assert isfinite(min_crossing_time) && min_crossing_time >= 0.0 "LyapunovConfig.min_crossing_time must be finite and >= 0"
end

"""
    LyapunovSpectrumConfig(; kwargs...)

Settings of `lyapunov_spectrum`, the Lyapunov exponents at one parameter point by repeated QR factorisation.

# Fields
- `k`: number of exponents, largest first; `0` takes all, one per state variable.
- `transient`, `steps`: factorisation intervals discarded, and used for the estimate.
- `renorm_dt`: length of one interval in flow time. For a map the interval is one iteration.
- `divergence_cutoff`: see [`LyapunovConfig`](@ref).
"""
@with_kw struct LyapunovSpectrumConfig
    k::Int = 0
    transient::Int = 200
    steps::Int = 2000
    renorm_dt::Float64 = 0.5
    divergence_cutoff::Float64 = Inf
    @assert k >= 0 "LyapunovSpectrumConfig.k must be >= 0 (0 selects the full state dimension)"
    @assert transient >= 0 "LyapunovSpectrumConfig.transient must be >= 0"
    @assert steps >= 1 "LyapunovSpectrumConfig.steps must be >= 1"
    @assert isfinite(renorm_dt) && renorm_dt > 0.0 "LyapunovSpectrumConfig.renorm_dt must be finite and > 0"
    @assert isfinite(divergence_cutoff) || divergence_cutoff == Inf "LyapunovSpectrumConfig.divergence_cutoff must be finite or Inf"
end

"""
    ContinuationConfig(; p_min, p_max, kwargs...)

Settings of pseudo-arclength continuation with BifurcationKit.

`dsmin <= abs(ds) <= dsmax` must hold.

# Fields
- `p_min`, `p_max`: parameter interval of the branch. Express values above about `1e5` in a larger unit, for example
  kHz instead of Hz; otherwise rounding errors can prevent convergence to `newton_tol`.
- `ds`, `dsmin`, `dsmax`: initial, smallest and largest arclength step. A branch is followed in both directions
  from its seed, so the sign of `ds` has no effect; `CollocationConfig` with `bothside=false` is the exception.
- `max_steps`: step limit per direction.
- `newton_tol`, `newton_max_iter`: residual tolerance and iteration limit of the corrector.
- `coarse_tol`: residual tolerance of the first pass along the branch of a flow. The second pass corrects each point to
  `newton_tol`. A single pass with `newton_tol`, which takes longer, is used if `coarse_tol` is not larger than
  `newton_tol`, for example `0`. The value is reduced automatically if the start point is small or close to a
  bifurcation.
- `detect_bifurcation`: `0` off, `1` eigenvalues only, `2` bifurcations detected, `3` also located by bisection.
- `param_index`, `linked_param_indices`: see [`BruteForceConfig`](@ref).
- `a`: strength of the step-size adaptation; a larger value changes the step faster.
- `detect_fold`: record folds among the special points.
- `save_sol_every_step`: the full state is stored at every n-th point. Re-seeding reads these states.
- `ode_jacobian_method`: derivative of the Poincaré map of a flow, `:finite_difference` or `:variational`.
"""
@with_kw struct ContinuationConfig
    p_min::Float64
    p_max::Float64
    ds::Float64 = 0.01
    dsmax::Float64 = 0.05
    dsmin::Float64 = 1e-6
    max_steps::Int = 1000
    newton_tol::Float64 = 1e-10
    newton_max_iter::Int = 25
    coarse_tol::Float64 = 1e-6
    detect_bifurcation::Int = 3
    param_index::Int = 1
     linked_param_indices::Vector{Int} = Int[]
    a::Float64 = 0.5
    detect_fold::Bool = true
    save_sol_every_step::Int = 1
    ode_jacobian_method::Symbol = :finite_difference
    @assert isfinite(p_min) && isfinite(p_max) && p_max >= p_min "ContinuationConfig requires finite p_min/p_max with p_max >= p_min"
    @assert isfinite(ds) && ds != 0.0 "ContinuationConfig.ds must be finite and non-zero"
    @assert isfinite(dsmax) && dsmax > 0.0 "ContinuationConfig.dsmax must be finite and > 0"
    @assert isfinite(dsmin) && dsmin > 0.0 "ContinuationConfig.dsmin must be finite and > 0"
    @assert dsmax >= dsmin "ContinuationConfig requires dsmax >= dsmin"
    @assert max_steps >= 1 "ContinuationConfig.max_steps must be >= 1"
    @assert isfinite(newton_tol) && newton_tol > 0.0 "ContinuationConfig.newton_tol must be finite and > 0"
    @assert newton_max_iter >= 1 "ContinuationConfig.newton_max_iter must be >= 1"
    @assert isfinite(coarse_tol) && coarse_tol >= 0.0 "ContinuationConfig.coarse_tol must be finite and >= 0"
    @assert 0 <= detect_bifurcation <= 3 "ContinuationConfig.detect_bifurcation must be in 0:3"
    @assert param_index >= 1 "ContinuationConfig.param_index must be >= 1"
    @assert all(>=(1), linked_param_indices) "ContinuationConfig.linked_param_indices must be positive indices"
    @assert isfinite(a) && a > 0.0 "ContinuationConfig.a must be finite and > 0"
    @assert save_sol_every_step > 0 "ContinuationConfig.save_sol_every_step must be > 0"
    @assert ode_jacobian_method in (:finite_difference, :variational) "ContinuationConfig.ode_jacobian_method must be :finite_difference or :variational"
end

"""
    CollocationConfig(; continuation, kwargs...)

Settings of `continuation_orbit_collocation`, which continues a periodic orbit together with its period.

# Fields
- `continuation`: `ContinuationConfig` of the parameter. Its `newton_max_iter`, `coarse_tol`,
  `detect_bifurcation`, `detect_fold`, `save_sol_every_step` and `ode_jacobian_method` are ignored.
- `ntst`, `m`: number of mesh intervals, and polynomial degree on each.
- `mesh_adapt`: adapt the mesh along the branch.
- `newton_max_iter`: iteration limit of the orbit corrector.
- `settle_time`: flow time integrated before the seed orbit is taken.
- `seed_span_factor`: length of the seed trajectory in periods.
- `optimal_period`: let BifurcationKit refine the period of the seed.
- `bothside`: continue in both directions; otherwise the sign of `continuation.ds` gives the direction.
"""
@with_kw struct CollocationConfig
    continuation::ContinuationConfig
    ntst::Int = 40
    m::Int = 4
    mesh_adapt::Bool = false
    newton_max_iter::Int = 30
    settle_time::Float64 = 200.0
    seed_span_factor::Float64 = 1.3
    optimal_period::Bool = true
    bothside::Bool = true
    @assert ntst >= 5 "CollocationConfig.ntst must be >= 5"
    @assert 2 <= m <= 7 "CollocationConfig.m must be in 2:7"
    @assert newton_max_iter >= 1 "CollocationConfig.newton_max_iter must be >= 1"
    @assert isfinite(settle_time) && settle_time >= 0.0 "CollocationConfig.settle_time must be finite and >= 0"
    @assert isfinite(seed_span_factor) && seed_span_factor > 1.0 "CollocationConfig.seed_span_factor must be finite and > 1"
end

"""
    ConnectingOrbitConfig(; continuation, kwargs...)

Settings for homoclinic and heteroclinic orbits, computed on a finite time interval with projection boundary
conditions.

# Fields
- `continuation`: `ContinuationConfig` of the secondary parameter. Only `param_index`, the interval, the steps and
  the Newton settings are used, and `linked_param_indices` must be empty.
- `kind`: `:homoclinic` or `:heteroclinic` (`connecting_orbit_continuation`), `:saddle_cycle`
  (`saddle_cycle_homoclinic_continuation`) or `:cycle_connection` (`cycle_connection_continuation`).
- `n_mesh`: intervals of the uniform trapezoidal mesh.
- `epsilon_start`, `epsilon_end`: distance of the two orbit ends from the equilibrium, or from the reference point
  of the cycle; `NaN` takes the distance of the seed orbit.
- `max_return_time`: largest accepted length of the time interval; `Inf` sets no limit.
- `detect_events`: evaluate the eigenvalue test functions and record their sign changes as special points
  (`:homoclinic` and `:heteroclinic`).
- `test_orbit_flip`, `test_inclination_flip`: include the flip test functions (`:homoclinic` with `detect_events`).
  They need two eigenvalues on the tested side; otherwise the value is `NaN` with the status `:unavailable`.
- `use_fallback`, `fallback_max_iter`: damped least-squares corrector for points where Newton's method stalls, and
  its iteration limit.
- `projector_refresh`: the projections onto the stable and unstable subspaces are recomputed every n-th Newton
  iteration. `:saddle_cycle` ignores it.
- `orbit_save_stride`, `max_saved_orbits`: every n-th orbit is stored, thinned to at most this number.
- `bothside`: continue in both directions; otherwise only towards larger values of the secondary parameter.
- `source_index`: stored orbit of an `OrbitBranchResult` used as the seed; `0` takes the one with the longest
  period.
- `provenance`: free text copied to the diagnostics of the result.
"""
@with_kw struct ConnectingOrbitConfig
    continuation::ContinuationConfig
    kind::Symbol = :homoclinic
    n_mesh::Int = 120
    epsilon_start::Float64 = NaN
    epsilon_end::Float64 = NaN
    max_return_time::Float64 = Inf
    detect_events::Bool = true
    test_orbit_flip::Bool = true
    test_inclination_flip::Bool = true
    use_fallback::Bool = true
    fallback_max_iter::Int = 150
    projector_refresh::Int = 1
    orbit_save_stride::Int = 10
    max_saved_orbits::Int = 25
    bothside::Bool = false
    source_index::Int = 0
    provenance::String = ""
    @assert kind in (:homoclinic, :heteroclinic, :saddle_cycle, :cycle_connection) "ConnectingOrbitConfig.kind must be :homoclinic, :heteroclinic, :saddle_cycle, or :cycle_connection"
    @assert n_mesh >= 10 "ConnectingOrbitConfig.n_mesh must be >= 10"
    @assert isnan(epsilon_start) || (isfinite(epsilon_start) && epsilon_start > 0.0) "ConnectingOrbitConfig.epsilon_start must be a positive finite value or NaN (derive from seed)"
    @assert isnan(epsilon_end) || (isfinite(epsilon_end) && epsilon_end > 0.0) "ConnectingOrbitConfig.epsilon_end must be a positive finite value or NaN (derive from seed)"
    @assert (isfinite(max_return_time) || max_return_time == Inf) && max_return_time > 0.0 "ConnectingOrbitConfig.max_return_time must be positive and finite or Inf"
    @assert fallback_max_iter >= 1 "ConnectingOrbitConfig.fallback_max_iter must be >= 1"
    @assert projector_refresh >= 1 "ConnectingOrbitConfig.projector_refresh must be >= 1"
    @assert source_index >= 0 "ConnectingOrbitConfig.source_index must be >= 0 (0 selects the source endpoint)"
    @assert orbit_save_stride >= 1 "ConnectingOrbitConfig.orbit_save_stride must be >= 1"
    @assert max_saved_orbits >= 2 "ConnectingOrbitConfig.max_saved_orbits must be >= 2"
end

"""
    CycleConnectionSeedConfig(; kwargs...)

Settings of `cycle_connection_seed`, a search for a seed trajectory from one saddle cycle to another.

# Fields
- `source_phase_samples`, `target_phase_samples`: points on the source cycle from which trajectories start, and
  points on the target cycle to which the distance is measured.
- `perturbation`: distance of the start from the source cycle, along an unstable Floquet direction.
- `max_directions`: largest number of unstable directions tried at each source point, each with both signs.
- `min_time`, `max_time`: time window in which the approach to the target cycle is searched.
- `sample_count`: saved states per trajectory.
- `distance_tolerance`: the search succeeds if the closest approach is within this distance.
"""
@with_kw struct CycleConnectionSeedConfig
    source_phase_samples::Int = 24
    target_phase_samples::Int = 24
    perturbation::Float64 = 1e-3
    max_time::Float64 = 50.0
    min_time::Float64 = 1e-3
    sample_count::Int = 1200
    distance_tolerance::Float64 = 5e-2
    max_directions::Int = 4
    @assert source_phase_samples >= 1 "CycleConnectionSeedConfig.source_phase_samples must be >= 1"
    @assert target_phase_samples >= 1 "CycleConnectionSeedConfig.target_phase_samples must be >= 1"
    @assert isfinite(perturbation) && perturbation > 0 "CycleConnectionSeedConfig.perturbation must be finite and > 0"
    @assert isfinite(max_time) && max_time > 0 "CycleConnectionSeedConfig.max_time must be finite and > 0"
    @assert isfinite(min_time) && min_time >= 0 "CycleConnectionSeedConfig.min_time must be finite and >= 0"
    @assert min_time < max_time "CycleConnectionSeedConfig.min_time must be less than max_time"
    @assert sample_count >= 10 "CycleConnectionSeedConfig.sample_count must be >= 10"
    @assert isfinite(distance_tolerance) && distance_tolerance > 0 "CycleConnectionSeedConfig.distance_tolerance must be finite and > 0"
    @assert max_directions >= 1 "CycleConnectionSeedConfig.max_directions must be >= 1"
end

"""
    FilippovGrazingConfig(; t_stop, kwargs...)

Settings of `filippov_grazing_points`, which finds where a trajectory touches a switching boundary without crossing
it.

# Fields
- `event_name`: switching event to test; `nothing` takes the first one of the system.
- `t_start`, `t_stop`: time interval searched.
- `sample_count`, `refine_iterations`: samples in this interval, and golden-section steps around each local
  minimum.
- `guard_tolerance`, `velocity_tolerance`: largest guard value and normal velocity at a grazing point.
- `acceleration_tolerance`: a point with a smaller normal acceleration is reported as `:degenerate`.
- `derivative_step`: finite-difference step of the normal acceleration.
- `min_event_separation`: of two points closer in time than this, one is kept.
- `maxiters`: step limit of the ODE solver.
"""
@with_kw struct FilippovGrazingConfig
    event_name::Union{Nothing, String} = nothing
    t_start::Float64 = 0.0
    t_stop::Float64
    sample_count::Int = 800
    guard_tolerance::Float64 = 1e-8
    velocity_tolerance::Float64 = 1e-8
    acceleration_tolerance::Float64 = 1e-8
    derivative_step::Float64 = 1e-5
    refine_iterations::Int = 64
    min_event_separation::Float64 = 1e-5
    maxiters::Int = 10_000_000
    @assert isfinite(t_start) "FilippovGrazingConfig.t_start must be finite"
    @assert isfinite(t_stop) && t_stop > t_start "FilippovGrazingConfig.t_stop must be finite and greater than t_start"
    @assert sample_count >= 5 "FilippovGrazingConfig.sample_count must be >= 5"
    @assert isfinite(guard_tolerance) && guard_tolerance >= 0 "FilippovGrazingConfig.guard_tolerance must be finite and >= 0"
    @assert isfinite(velocity_tolerance) && velocity_tolerance >= 0 "FilippovGrazingConfig.velocity_tolerance must be finite and >= 0"
    @assert isfinite(acceleration_tolerance) && acceleration_tolerance >= 0 "FilippovGrazingConfig.acceleration_tolerance must be finite and >= 0"
    @assert isfinite(derivative_step) && derivative_step > 0 "FilippovGrazingConfig.derivative_step must be finite and > 0"
    @assert refine_iterations >= 1 "FilippovGrazingConfig.refine_iterations must be >= 1"
    @assert isfinite(min_event_separation) && min_event_separation >= 0 "FilippovGrazingConfig.min_event_separation must be finite and >= 0"
    @assert maxiters >= 1 "FilippovGrazingConfig.maxiters must be >= 1"
end

"""
    FilippovGrazingLocusConfig(; grazing, primary_min, primary_max, secondary_min, secondary_max, kwargs...)

Settings of `filippov_grazing_locus`, a grazing curve in the plane of two parameters.

At each value of the secondary parameter, the primary parameter is found by bisection. This needs a sign change of
the margin between `primary_min` and `primary_max`; without one the point is `:not_bracketed`.

# Fields
- `grazing`: `FilippovGrazingConfig` of the trajectory.
- `primary_index`, `secondary_index`: positions of the two parameters in the parameter vector.
- `primary_min`, `primary_max`: bisection interval.
- `secondary_min`, `secondary_max`, `secondary_steps`: `secondary_steps + 1` values, both ends included.
- `fixed_params`: full parameter vector.
- `margin`: which extreme value of the guard along the orbit is brought to zero, `:minimum` or `:maximum`.
- `root_tolerance`: tolerance of the margin and of the width of the bisection interval.
- `max_bisection_iterations`: limit of bisection steps.
"""
@with_kw struct FilippovGrazingLocusConfig
    grazing::FilippovGrazingConfig
    primary_index::Int = 1
    secondary_index::Int = 2
    primary_min::Float64
    primary_max::Float64
    secondary_min::Float64
    secondary_max::Float64
    secondary_steps::Int = 20
    fixed_params::Vector{Float64} = Float64[]
    margin::Symbol = :minimum
    root_tolerance::Float64 = 1e-8
    max_bisection_iterations::Int = 60
    @assert primary_index >= 1 "FilippovGrazingLocusConfig.primary_index must be >= 1"
    @assert secondary_index >= 1 "FilippovGrazingLocusConfig.secondary_index must be >= 1"
    @assert primary_index != secondary_index "FilippovGrazingLocusConfig primary and secondary indices must differ"
    @assert isfinite(primary_min) && isfinite(primary_max) && primary_max > primary_min "FilippovGrazingLocusConfig requires finite primary bounds with max > min"
    @assert isfinite(secondary_min) && isfinite(secondary_max) && secondary_max >= secondary_min "FilippovGrazingLocusConfig requires finite secondary bounds with max >= min"
    @assert secondary_steps >= 1 "FilippovGrazingLocusConfig.secondary_steps must be >= 1"
    @assert margin in (:minimum, :maximum) "FilippovGrazingLocusConfig.margin must be :minimum or :maximum"
    @assert isfinite(root_tolerance) && root_tolerance > 0 "FilippovGrazingLocusConfig.root_tolerance must be finite and > 0"
    @assert max_bisection_iterations >= 1 "FilippovGrazingLocusConfig.max_bisection_iterations must be >= 1"
end

"""
    ReseedConfig(; kwargs...)

Settings for resuming a continuation direction that ends inside the parameter interval without a fold.

The last points are extrapolated by one step, an orbit of the same period is searched there, and the continuation
starts again from it.

# Fields
- `enabled`: use re-seeding.
- `max_attempts`: attempts per direction.
- `trailing_k`: number of last points used for the extrapolation.
- `box_half_width_scale`, `box_half_width_min`: half-width of the search box in each coordinate, as a multiple of
  the standard deviation of the last points, and its lower limit.
- `min_progress_dp`, `min_progress_points`: parameter distance and number of points that a resumed segment must
  add; otherwise re-seeding stops. With `nothing` the distance is `1e-4`, or a thousandth of the
  interval if that is smaller.
- `circulus_vitiosus_frac`: re-seeding also stops when the extrapolated parameter comes back to the first seed
  within this fraction of the parameter interval.
- `n_skeleton_initial`: initial conditions of the orbit search.
"""
@with_kw struct ReseedConfig
    enabled::Bool = false
    max_attempts::Int = 3
    trailing_k::Int = 5
    box_half_width_scale::Float64 = 0.5
    box_half_width_min::Float64 = 1e-3
    min_progress_dp::Union{Nothing, Float64} = nothing
    min_progress_points::Int = 3
    circulus_vitiosus_frac::Float64 = 0.05
    n_skeleton_initial::Int = 10
    @assert max_attempts >= 0 "ReseedConfig.max_attempts must be >= 0"
    @assert trailing_k >= 2 "ReseedConfig.trailing_k must be >= 2"
    @assert isfinite(box_half_width_scale) && box_half_width_scale >= 0.0 "ReseedConfig.box_half_width_scale must be finite and >= 0"
    @assert isfinite(box_half_width_min) && box_half_width_min > 0.0 "ReseedConfig.box_half_width_min must be finite and > 0"
    @assert 0.0 <= something(min_progress_dp, 0.0) < Inf "ReseedConfig.min_progress_dp must be finite and >= 0"
    @assert min_progress_points >= 1 "ReseedConfig.min_progress_points must be >= 1"
    @assert isfinite(circulus_vitiosus_frac) && circulus_vitiosus_frac >= 0.0 "ReseedConfig.circulus_vitiosus_frac must be finite and >= 0"
    @assert n_skeleton_initial >= 1 "ReseedConfig.n_skeleton_initial must be >= 1"
end

"""
    BasinsConfig(; bif_param, x_min, x_max, y_min, y_max, kwargs...)

Settings of `basins_of_attraction`, the period reached from each point of a grid of initial conditions.

# Fields
- `bif_param`, `param_index`, `fixed_params`: parameter value, its position in the parameter vector, and the full
  vector in which it is replaced.
- `x_min`, `x_max`, `x_steps`, `y_min`, `y_max`, `y_steps`: grid of `x_steps + 1` by `y_steps + 1` initial
  conditions.
- `x_index`, `y_index`: positions of the two varied components in the state vector.
- `ic_template`: full initial state for the other components; empty takes zeros.
- `max_period`: longest period searched for.
- `iterations`: map iterations or Poincaré returns per initial condition; the last `max_period + 1` are tested.
- `precision`: largest distance between an orbit point and its return, relative to the norm of the state, and
  absolute when that norm is below one.
- `min_crossing_time`: see [`BruteForceConfig`](@ref).
- `divergence_cutoff`: state amplitude that counts as diverged; with `Inf` only a non-finite state does.
"""
@with_kw struct BasinsConfig
    bif_param::Float64
    max_period::Int = 10
    precision::Float64 = 1e-4
    iterations::Int = 1000
    x_min::Float64
    x_max::Float64
    x_steps::Int = 100
    y_min::Float64
    y_max::Float64
    y_steps::Int = 100
    fixed_params::Vector{Float64} = Float64[]
    param_index::Int = 1
    min_crossing_time::Float64 = 1e-6
    x_index::Int = 1
    y_index::Int = 2
    ic_template::Vector{Float64} = Float64[]
    divergence_cutoff::Float64 = Inf
    @assert max_period >= 1 "BasinsConfig.max_period must be >= 1"
    @assert isfinite(min_crossing_time) && min_crossing_time >= 0.0 "BasinsConfig.min_crossing_time must be finite and >= 0"
    @assert divergence_cutoff > 0.0 "BasinsConfig.divergence_cutoff must be > 0 (Inf disables the amplitude test)"
end

"""
    BifurcationMapConfig(; a_min, a_max, b_min, b_max, kwargs...)

Settings of `bifurcation_map`, `lyapunov_field` and the coarse grid of `adaptive_bifurcation_map`.

`reuse_neighbor_seeds` works only with `bifurcation_map` and without `multistability_initial_points`.

# Fields
- `a_min`, `a_max`, `a_steps`, `b_min`, `b_max`, `b_steps`: grid of `a_steps + 1` by `b_steps + 1` parameter
  points.
- `a_index`, `b_index`, `a_linked_param_indices`, `b_linked_param_indices`: positions of the two parameters in the
  parameter vector, and further positions that take the same value.
- `base_params`: full parameter vector; the swept positions are overwritten.
- `max_period`, `precision`, `iterations`: see [`BasinsConfig`](@ref), per grid point.
- `divergence_cutoff`: see [`BasinsConfig`](@ref).
- `min_crossing_time`: see [`BruteForceConfig`](@ref).
- `reuse_neighbor_seeds`: start each grid point from the final state of the previous one. The result then depends
  on the order in which the grid is traversed.
- `neighbor_transient`: shorter transient for these starts; `nothing` keeps the full one.
- `neighbor_tile_size_a`, `neighbor_tile_size_b`: size of the blocks that are traversed separately; `0` takes the
  whole grid.
- `multistability_initial_points`: further initial states per grid point. The most frequent period is stored.
- `lyapunov_enabled`: also compute the largest Lyapunov exponent in `bifurcation_map`.
- `lyapunov_transient`, `lyapunov_iterations`: steps discarded after the period test, and steps of the estimate.
  `nothing` discards 20 steps; `0` iterations takes `8 * max_period`, at least 32.
- `lyapunov_perturbation`, `lyapunov_neutral_tolerance`: see [`LyapunovConfig`](@ref).
- `lyapunov_method`: for a map as `method` in `LyapunovConfig`; the choice is made once for the whole grid. For a
  flow in `lyapunov_field`, `:auto` is `:variational` with an exponent per unit time, and `:two_trajectory` gives
  an exponent per Poincaré return on the CPU.
"""
@with_kw struct BifurcationMapConfig
    a_min::Float64
    a_max::Float64
    a_steps::Int = 100
    b_min::Float64
    b_max::Float64
    b_steps::Int = 100
    a_index::Int = 1
    b_index::Int = 2
    a_linked_param_indices::Vector{Int} = Int[]
    b_linked_param_indices::Vector{Int} = Int[]
    max_period::Int = 10
    precision::Float64 = 1e-4
    iterations::Int = 1000
    base_params::Vector{Float64} = Float64[]
    divergence_cutoff::Float64 = Inf
    reuse_neighbor_seeds::Bool = false
    neighbor_transient::Union{Nothing, Int} = nothing
    neighbor_tile_size_a::Int = 0
    neighbor_tile_size_b::Int = 0
    multistability_initial_points::Vector{Vector{Float64}} = Vector{Float64}[]
    lyapunov_enabled::Bool = false
    lyapunov_iterations::Int = 0
    lyapunov_transient::Union{Nothing, Int} = nothing
    lyapunov_perturbation::Float64 = 1e-8
    lyapunov_neutral_tolerance::Float64 = 1e-3
    lyapunov_method::Symbol = :auto
    min_crossing_time::Float64 = 1e-6
    @assert isnothing(neighbor_transient) || neighbor_transient >= 0 "BifurcationMapConfig.neighbor_transient must be nothing or >= 0"
    @assert neighbor_tile_size_a >= 0 "BifurcationMapConfig.neighbor_tile_size_a must be >= 0"
    @assert neighbor_tile_size_b >= 0 "BifurcationMapConfig.neighbor_tile_size_b must be >= 0"
    @assert isempty(multistability_initial_points) || !reuse_neighbor_seeds "BifurcationMapConfig.multistability_initial_points requires fixed-seed traversal (reuse_neighbor_seeds=false)"
    @assert all(!isempty, multistability_initial_points) "BifurcationMapConfig.multistability_initial_points cannot contain empty initial-condition vectors"
    @assert lyapunov_iterations >= 0 "BifurcationMapConfig.lyapunov_iterations must be >= 0"
    @assert isnothing(lyapunov_transient) || lyapunov_transient >= 0 "BifurcationMapConfig.lyapunov_transient must be nothing or >= 0"
    @assert isfinite(lyapunov_perturbation) && lyapunov_perturbation > 0.0 "BifurcationMapConfig.lyapunov_perturbation must be finite and > 0"
    @assert isfinite(lyapunov_neutral_tolerance) && lyapunov_neutral_tolerance >= 0.0 "BifurcationMapConfig.lyapunov_neutral_tolerance must be finite and >= 0"
    @assert lyapunov_method in (:auto, :variational, :two_trajectory) "BifurcationMapConfig.lyapunov_method must be :auto, :variational, or :two_trajectory"
    @assert isfinite(min_crossing_time) && min_crossing_time >= 0.0 "BifurcationMapConfig.min_crossing_time must be finite and >= 0"
end

"""
    PhasePortraitConfig(; kwargs...)

Settings of `phase_portrait`.

# Fields
- `time_start`, `time_stop`: integration interval.
- `tail_fraction`: last fraction of the saved states that is kept.
- `poincare_crossings`: number of section crossings, counted from `time_start`; `0` records none.
- `min_crossing_time`: see [`BruteForceConfig`](@ref).
- `max_saved_points`: number of equally spaced samples; `0` saves every solver step.
- `maxiters`: step limit of the ODE solver.
"""
@with_kw struct PhasePortraitConfig
    time_start::Float64 = 0.0
    time_stop::Float64 = 0.02
    tail_fraction::Float64 = 0.25
    poincare_crossings::Int = 50
    min_crossing_time::Float64 = 1e-6
    max_saved_points::Int = 0
    maxiters::Int = 10_000_000
end

"""
    PowerSpectrumConfig(; kwargs...)

Settings of `power_spectrum`.

# Fields
- `time_start`, `time_stop`, `dt`: integration interval and sampling interval.
- `tail_fraction`: last fraction of the samples that is transformed.
- `window`: `:hann` or `:none`.
- `state_index`: state variable that is transformed.
- `maxiters`: step limit of the ODE solver.
"""
@with_kw struct PowerSpectrumConfig
    time_start::Float64 = 0.0
    time_stop::Float64 = 100.0
    dt::Float64 = 0.05
    tail_fraction::Float64 = 0.6
    window::Symbol = :hann
    state_index::Int = 1
    maxiters::Int = 10_000_000
    @assert isfinite(time_start) && isfinite(time_stop) && time_stop > time_start "PowerSpectrumConfig requires finite time_start/time_stop with time_stop > time_start"
    @assert isfinite(dt) && dt > 0.0 "PowerSpectrumConfig.dt must be finite and > 0"
    @assert isfinite(tail_fraction) && 0.0 < tail_fraction <= 1.0 "PowerSpectrumConfig.tail_fraction must be in (0, 1]"
    @assert window in (:hann, :none) "PowerSpectrumConfig.window must be :hann or :none"
    @assert state_index >= 1 "PowerSpectrumConfig.state_index must be >= 1"
    @assert maxiters >= 1 "PowerSpectrumConfig.maxiters must be >= 1"
end

"""
    Codim2Config(; continuation, second_min, second_max, kwargs...)

Settings of `codim2_curve`, a bifurcation curve in the plane of two parameters.

# Fields
- `continuation`: `ContinuationConfig` of the primary parameter.
- `second_min`, `second_max`, `second_steps`, `second_param_index`, `second_linked_param_indices`: values and
  positions of the secondary parameter, as in `BruteForceConfig`.
- `fixed_params`: full parameter vector; the continuation starts from its entry for the primary parameter.
- `bifurcation_kind`: `:pd` (period doubling), `:fold`, or `:ns` (Neimark-Sacker; `:hopf` means the same).
- `engine`: `:slice_tracking` continues a branch in the primary parameter at each secondary value and joins the
  bifurcation points found. `:defining_system` solves for the orbit point, the critical eigenvector and the primary
  parameter together and continues this solution in the secondary parameter. For a flow it
  should be used with `ode_jacobian_method=:variational` in `continuation`; with finite differences it often fails.
- `endpoint_margin`: bifurcation points this close to the ends of the primary interval are dropped.
- `tracking_mode`: `:nearest` joins points of neighbouring slices; `:minimum` and `:maximum` take the outermost
  point of each slice (slice tracking only).
- `tracking_tolerance`: largest jump in the primary parameter between joined points; `nothing` takes a tenth of the
  primary interval (slice tracking only).
- `anchor_second`: secondary value at which the curve starts; `nothing` takes the middle.
- `anchor_candidate_index`: which bifurcation point to start from if there are several. Slice tracking counts them
  by increasing parameter, the defining system by how closely they meet the bifurcation condition.
- `primary_seed_values`, `primary_min_values`, `primary_max_values`: start value and interval of the primary
  parameter for each slice; empty takes `fixed_params` and `continuation` (slice tracking only).
- `fallback_to_stability_flips`: also take changes of stability along the branch as bifurcation points. Slice
  tracking does so only for `:pd`: it includes jumps of the multiplier across -1 on every slice, and other changes of
  stability on slices with neither a period doubling nor such a jump.
- `diagnostics_max_points`: branch points examined for these changes; `0` examines all.
- `curve_continuation`: `ContinuationConfig` of the secondary parameter for the defining system. Only the interval,
  the steps, the Newton settings, `a` and `detect_fold` are used. `nothing` derives them from the secondary range.
  If the orbit or the primary parameter changes much more than the secondary one along the curve, set larger `ds`
  and `dsmax` here; otherwise the curve can end early at `max_steps`.
- `curve_diagnostics`: store residuals and multipliers along the curve (defining system only).
- `threaded`: use Julia threads; the result is the same.
"""
@with_kw struct Codim2Config
   continuation::ContinuationConfig
   second_min::Float64
   second_max::Float64
    second_steps::Int = 40
    second_param_index::Int = 2
    second_linked_param_indices::Vector{Int} = Int[]
    fixed_params::Vector{Float64} = Float64[]
    bifurcation_kind::Symbol = :pd
    endpoint_margin::Float64 = 0.0
    tracking_tolerance::Union{Nothing, Float64} = nothing
    tracking_mode::Symbol = :nearest
    anchor_second::Union{Nothing, Float64} = nothing
    anchor_candidate_index::Int = 1
    primary_seed_values::Vector{Float64} = Float64[]
    primary_min_values::Vector{Float64} = Float64[]
    primary_max_values::Vector{Float64} = Float64[]
    diagnostics_max_points::Int = 400
    fallback_to_stability_flips::Bool = true
    threaded::Bool = false
    engine::Symbol = :slice_tracking
    curve_continuation::Union{Nothing, ContinuationConfig} = nothing
    curve_diagnostics::Bool = true
    @assert engine in (:slice_tracking, :defining_system) "Codim2Config.engine must be :slice_tracking or :defining_system"
    @assert isfinite(second_min) && isfinite(second_max) && second_max >= second_min "Codim2Config requires finite second_min/second_max with second_max >= second_min"
    @assert second_steps >= 1 "Codim2Config.second_steps must be >= 1"
    @assert second_param_index >= 1 "Codim2Config.second_param_index must be >= 1"
    @assert continuation.param_index != second_param_index "Codim2Config requires different primary and secondary parameter indices"
    @assert all(>=(1), second_linked_param_indices) "Codim2Config.second_linked_param_indices must be positive indices"
    @assert bifurcation_kind in (:pd, :fold, :ns, :hopf) "Codim2Config.bifurcation_kind must be :pd, :fold, :ns, or :hopf"
    @assert isfinite(endpoint_margin) && endpoint_margin >= 0.0 "Codim2Config.endpoint_margin must be finite and >= 0"
    @assert isnothing(tracking_tolerance) || (isfinite(tracking_tolerance) && tracking_tolerance >= 0.0) "Codim2Config.tracking_tolerance must be nothing or a finite value >= 0"
    @assert tracking_mode in (:nearest, :minimum, :maximum) "Codim2Config.tracking_mode must be :nearest, :minimum, or :maximum"
    @assert isnothing(anchor_second) || isfinite(anchor_second) "Codim2Config.anchor_second must be nothing or finite"
    @assert anchor_candidate_index >= 1 "Codim2Config.anchor_candidate_index must be >= 1"
    @assert isempty(primary_seed_values) || all(isfinite, primary_seed_values) "Codim2Config.primary_seed_values must be empty or contain only finite values"
    @assert isempty(primary_min_values) || all(isfinite, primary_min_values) "Codim2Config.primary_min_values must be empty or contain only finite values"
    @assert isempty(primary_max_values) || all(isfinite, primary_max_values) "Codim2Config.primary_max_values must be empty or contain only finite values"
    @assert isempty(primary_seed_values) || length(primary_seed_values) == second_steps + 1 "Codim2Config.primary_seed_values must be empty or have length second_steps + 1 ($(second_steps + 1))"
    @assert isempty(primary_min_values) || length(primary_min_values) == second_steps + 1 "Codim2Config.primary_min_values must be empty or have length second_steps + 1 ($(second_steps + 1))"
    @assert isempty(primary_max_values) || length(primary_max_values) == second_steps + 1 "Codim2Config.primary_max_values must be empty or have length second_steps + 1 ($(second_steps + 1))"
    @assert diagnostics_max_points >= 0 "Codim2Config.diagnostics_max_points must be >= 0"
end

"""
    AtlasConfig(; brute_force, kwargs...)

Settings of `continuation_atlas`, which finds the periodic windows of an interval and continues their branches.

A run stopped by `time_budget_s`, `max_recovery_attempts` or `max_total_windows` is incomplete and cannot support a
certificate.

# Fields
- `max_period`, `periods`: periods to search; an empty `periods` takes `1:max_period`.
- `brute_force`: `BruteForceConfig` of the interval. It must be given, although its default is `nothing`.
- `continuation`: `ContinuationConfig` of the branches; `nothing` derives one from the interval of `brute_force`.
- `recon_steps`, `recon_precision`: samples of the first sweep, and their closure tolerance (see `precision` in
  `BasinsConfig`).
- `recon_calibration`: `:fixed` uses `recon_precision`; `:auto` derives the tolerance from the closure errors of
  confirmed periodic and aperiodic samples.
- `recon_calibration_min_separation`: `:auto` is refused if the two error scales differ by a smaller factor.
- `recon_calibration_max_periodic_anchors`, `recon_calibration_max_aperiodic_anchors`: samples used for each scale.
- `recon_calibration_transient_multiplier`, `recon_calibration_newton_tol`: extra transient that confirms an
  aperiodic sample, in lengths of the tested orbit, and Newton tolerance that confirms a periodic one.
- `adaptive_recon`, `adaptive_recon_max_samples`, `adaptive_recon_max_depth`: add samples at midpoints, at most
  this many, in at most this many passes.
- `adaptive_recon_confidence_threshold`, `adaptive_recon_closure_gradient_factor`: a midpoint is added where the
  confidence is lower, or the normalised closure error of two neighbours differs by more, than this.
- `window_min_support`, `window_merge_gap`: samples needed for a window, and uncertain samples bridged inside one.
- `seed_points_per_window`, `seed_box_padding`: seeds taken from the sweep, and margin of the search box as a
  fraction of the orbit size.
- `skeleton_retry_budget`, `continuation_retry_budget`: sweep samples tried per window, and continuation attempts
  per seed, each with half the previous step.
- `max_refinement_depth`: depth to which gaps between branches are searched again.
- `max_total_windows`: largest number of windows that are searched, for the atlas and for each refined gap.
- `max_total_branches`: largest number of branches from one window search. Branch switching stops when the atlas
  has this many.
- `coverage_threshold`: fraction of a window that its branches must cover for the status `:recovered`.
- `branch_switching`: also follow branches that start at special points.
- `branch_switching_max_special_points`, `branch_switching_max_seed_candidates`, `branch_switching_max_branches`:
  limits per branch, per special point and per window.
- `branch_switching_window_fraction`, `branch_switching_perturbation_scale`, `branch_switching_max_steps`:
  half-width of the parameter interval as a fraction of the full one, search distance relative to the state, and
  step limit.
- `auto_refine_sparse_branches`, `auto_refine_max_passes`: repeat sparse stretches of a branch with smaller steps,
  in at most this many passes.
- `reuse_neighbor_seeds`: try orbits found nearby as seeds.
- `neighbor_seed_max_entries`, `neighbor_seed_max_distance_fraction`, `neighbor_seed_max_points`: stored orbits per
  period, largest parameter distance as a fraction of the interval, and orbits tried per search.
- `threaded`: use Julia threads; the result is the same.
- `cache_enabled`: allow the `cache_file` keyword of `continuation_atlas`.
- `time_budget_s`: time limit in seconds; `nothing` sets none. A run that reaches it cannot be reproduced exactly.
- `max_recovery_attempts`: limit of window searches; `nothing` sets none. A run that reaches it is reproducible.
- `reseed`: see [`ReseedConfig`](@ref).
"""
@with_kw struct AtlasConfig
    max_period::Int = 4
    periods::Vector{Int} = Int[]
    brute_force::Union{Nothing, BruteForceConfig} = nothing
    continuation::Union{Nothing, ContinuationConfig} = nothing
    recon_steps::Int = 80
    recon_precision::Float64 = 1e-3
    recon_calibration::Symbol = :fixed
    recon_calibration_min_separation::Float64 = 3.0
    recon_calibration_max_periodic_anchors::Int = 6
    recon_calibration_max_aperiodic_anchors::Int = 8
    recon_calibration_transient_multiplier::Int = 4
    recon_calibration_newton_tol::Float64 = 1e-8
    adaptive_recon::Bool = false
    adaptive_recon_max_samples::Int = 24
    adaptive_recon_max_depth::Int = 1
    adaptive_recon_confidence_threshold::Float64 = 0.35
    adaptive_recon_closure_gradient_factor::Float64 = 0.75
    window_min_support::Int = 3
    window_merge_gap::Int = 1
    seed_points_per_window::Int = 4
    seed_box_padding::Float64 = 0.15
    skeleton_retry_budget::Int = 3
    continuation_retry_budget::Int = 3
    max_refinement_depth::Int = 2
    max_total_windows::Int = 64
    max_total_branches::Int = 128
    coverage_threshold::Float64 = 0.75
    branch_switching::Bool = false
    branch_switching_max_special_points::Int = 4
    branch_switching_max_branches::Int = 4
    branch_switching_window_fraction::Float64 = 0.08
    branch_switching_perturbation_scale::Float64 = 1e-3
    branch_switching_max_steps::Int = 120
    branch_switching_max_seed_candidates::Int = 6
    auto_refine_sparse_branches::Bool = true
    auto_refine_max_passes::Int = 1
    reuse_neighbor_seeds::Bool = false
    neighbor_seed_max_entries::Int = 64
    neighbor_seed_max_distance_fraction::Float64 = 0.15
    neighbor_seed_max_points::Int = 8
    threaded::Bool = Threads.nthreads() > 1
    cache_enabled::Bool = true
    time_budget_s::Union{Nothing, Float64} = nothing
    max_recovery_attempts::Union{Nothing, Int} = nothing
    reseed::ReseedConfig = ReseedConfig(enabled=true)
    @assert isnothing(max_recovery_attempts) || max_recovery_attempts >= 0 "AtlasConfig.max_recovery_attempts must be nothing or non-negative"
    @assert recon_calibration in (:fixed, :auto) "AtlasConfig.recon_calibration must be :fixed or :auto"
    @assert isfinite(recon_calibration_min_separation) && recon_calibration_min_separation > 1.0 "AtlasConfig.recon_calibration_min_separation must be finite and > 1"
    @assert recon_calibration_max_periodic_anchors >= 0 "AtlasConfig.recon_calibration_max_periodic_anchors must be >= 0"
    @assert recon_calibration_max_aperiodic_anchors >= 1 "AtlasConfig.recon_calibration_max_aperiodic_anchors must be >= 1"
    @assert recon_calibration_transient_multiplier >= 1 "AtlasConfig.recon_calibration_transient_multiplier must be >= 1"
    @assert isfinite(recon_calibration_newton_tol) && recon_calibration_newton_tol > 0.0 "AtlasConfig.recon_calibration_newton_tol must be finite and > 0"
    @assert auto_refine_max_passes >= 0 "AtlasConfig.auto_refine_max_passes must be >= 0"
end

"""
    RefinementConfig(; from_param, to_param, kwargs...)

Settings of `refine_branch`, which repeats part of a branch with smaller steps.

# Fields
- `from_param`, `to_param`: ends of the parameter interval, in any order.
- `ds`, `dsmin`, `dsmax`, `max_steps`, `newton_tol`, `newton_max_iter`, `coarse_tol`, `detect_bifurcation`, `a`,
  `detect_fold`, `save_sol_every_step`, `ode_jacobian_method`: see [`ContinuationConfig`](@ref).
"""
@with_kw struct RefinementConfig
    from_param::Float64
    to_param::Float64
    ds::Float64 = 0.001
    dsmax::Float64 = 0.005
    dsmin::Float64 = 1e-8
    max_steps::Int = 2000
    newton_tol::Float64 = 1e-10
    newton_max_iter::Int = 25
    coarse_tol::Float64 = 1e-6
    detect_bifurcation::Int = 3
    a::Float64 = 0.5
    detect_fold::Bool = true
    save_sol_every_step::Int = 1
    ode_jacobian_method::Symbol = :finite_difference
    @assert isfinite(from_param) && isfinite(to_param) "RefinementConfig requires finite from_param/to_param"
    @assert from_param != to_param "RefinementConfig requires a non-empty parameter interval"
    @assert isfinite(ds) && ds > 0.0 "RefinementConfig.ds must be finite and > 0"
    @assert isfinite(dsmax) && dsmax > 0.0 "RefinementConfig.dsmax must be finite and > 0"
    @assert isfinite(dsmin) && dsmin > 0.0 "RefinementConfig.dsmin must be finite and > 0"
    @assert dsmax >= dsmin "RefinementConfig requires dsmax >= dsmin"
    @assert max_steps >= 1 "RefinementConfig.max_steps must be >= 1"
    @assert isfinite(newton_tol) && newton_tol > 0.0 "RefinementConfig.newton_tol must be finite and > 0"
    @assert newton_max_iter >= 1 "RefinementConfig.newton_max_iter must be >= 1"
    @assert isfinite(coarse_tol) && coarse_tol >= 0.0 "RefinementConfig.coarse_tol must be finite and >= 0"
    @assert 0 <= detect_bifurcation <= 3 "RefinementConfig.detect_bifurcation must be in 0:3"
    @assert isfinite(a) && a > 0.0 "RefinementConfig.a must be finite and > 0"
    @assert save_sol_every_step > 0 "RefinementConfig.save_sol_every_step must be > 0"
    @assert ode_jacobian_method in (:finite_difference, :variational) "RefinementConfig.ode_jacobian_method must be :finite_difference or :variational"
end

function _robust_float_repr_equal(a, b)
    a == b && return true
    a isa Real && b isa Real || return false
    af = Float64(a)
    bf = Float64(b)
    return abs(af - bf) <= 8 * eps(Float64) * max(abs(af), abs(bf), 1.0)
end

function _robust_config_base_params_match(
   lhs::AbstractVector,
   rhs::AbstractVector,
   varied_indices::AbstractVector{Int},
)
   # `NaN` stands for a value that is not given; the default of the system is not known here.
   n = max(length(lhs), length(rhs))
   varied = Set(varied_indices)
   for idx in 1:n
       idx in varied && continue
       left = idx <= length(lhs) ? lhs[idx] : NaN
       right = idx <= length(rhs) ? rhs[idx] : NaN
       isnan(left) && isnan(right) && continue
       _robust_float_repr_equal(left, right) || return false
   end
   return true
end

"""
    RobustChaosConfig(; lyapunov, atlas, basins, kwargs...)

Settings of `robust_chaos_certificate`: three analyses of one parameter interval and their acceptance limits.

The three configs must agree in the swept and linked parameters and in the values of all others. The atlas covers
the interval of `lyapunov`, and `basins.bif_param` lies inside it.

# Fields
- `lyapunov`: `LyapunovConfig` of the interval. Its method also classifies the initial conditions of `basins`.
- `atlas`: `AtlasConfig` of the search for stable windows, with `brute_force` and `continuation` set.
- `basins`: `BasinsConfig` of the grid of initial conditions.
- `min_lyapunov_resolved_fraction`, `min_basin_resolved_fraction`: fraction of samples or initial conditions that
  must give an estimate. Below it the layer is inconclusive, unless it would fail in any case.
- `min_lyapunov_positive_fraction`, `min_chaotic_basin_fraction`: fraction of the resolved ones that must be
  chaotic.
"""
@with_kw struct RobustChaosConfig
    lyapunov::LyapunovConfig
    atlas::AtlasConfig
    basins::BasinsConfig
    min_lyapunov_positive_fraction::Float64 = 1.0
    min_lyapunov_resolved_fraction::Float64 = 1.0
    min_chaotic_basin_fraction::Float64      = 1.0
    min_basin_resolved_fraction::Float64     = 1.0
    @assert 0.0 <= min_lyapunov_positive_fraction <= 1.0 "RobustChaosConfig.min_lyapunov_positive_fraction must be in [0, 1]"
    @assert 0.0 <= min_lyapunov_resolved_fraction <= 1.0 "RobustChaosConfig.min_lyapunov_resolved_fraction must be in [0, 1]"
    @assert 0.0 <= min_chaotic_basin_fraction <= 1.0 "RobustChaosConfig.min_chaotic_basin_fraction must be in [0, 1]"
    @assert 0.0 <= min_basin_resolved_fraction <= 1.0 "RobustChaosConfig.min_basin_resolved_fraction must be in [0, 1]"
    @assert !isnothing(atlas.brute_force) "RobustChaosConfig: atlas must carry a non-nothing brute_force (required to locate periodic windows)"
    @assert !isnothing(atlas.continuation) "RobustChaosConfig: atlas must carry a non-nothing continuation (required to verify the full certificate interval)"
    @assert atlas.brute_force.param_index == lyapunov.param_index "RobustChaosConfig: atlas.brute_force.param_index must match lyapunov.param_index"
    @assert atlas.continuation.param_index == lyapunov.param_index "RobustChaosConfig: atlas.continuation.param_index must match lyapunov.param_index"
    @assert basins.param_index == lyapunov.param_index "RobustChaosConfig: basins.param_index must match lyapunov.param_index"
    @assert atlas.brute_force.param_min == lyapunov.param_min && atlas.brute_force.param_max == lyapunov.param_max "RobustChaosConfig: atlas.brute_force must cover exactly the lyapunov parameter interval"
    @assert atlas.continuation.p_min <= lyapunov.param_min && atlas.continuation.p_max >= lyapunov.param_max "RobustChaosConfig: atlas.continuation must cover the full lyapunov parameter interval"
    @assert sort(unique(atlas.brute_force.linked_param_indices)) == sort(unique(lyapunov.linked_param_indices)) "RobustChaosConfig: atlas.brute_force linked parameters must match lyapunov.linked_param_indices"
    @assert sort(unique(atlas.continuation.linked_param_indices)) == sort(unique(lyapunov.linked_param_indices)) "RobustChaosConfig: atlas.continuation linked parameters must match lyapunov.linked_param_indices"
    @assert _robust_config_base_params_match(
        atlas.brute_force.fixed_params,
        lyapunov.fixed_params,
        unique(vcat([lyapunov.param_index], lyapunov.linked_param_indices)),
    ) "RobustChaosConfig: for every parameter that is not swept, atlas.brute_force and lyapunov must have the same value or both leave it out"
    @assert all(
        idx <= length(basins.fixed_params) && basins.fixed_params[idx] == basins.bif_param
        for idx in lyapunov.linked_param_indices
    ) "RobustChaosConfig: basins.fixed_params must set every linked parameter to basins.bif_param"
    @assert _robust_config_base_params_match(
        basins.fixed_params,
        lyapunov.fixed_params,
        unique(vcat([lyapunov.param_index], lyapunov.linked_param_indices)),
    ) "RobustChaosConfig: for every parameter that is not swept, basins and lyapunov must have the same value or both leave it out"
    @assert lyapunov.param_min <= basins.bif_param <= lyapunov.param_max "RobustChaosConfig: basins.bif_param must lie within [lyapunov.param_min, lyapunov.param_max]"
end

"""
    ChaosDesignSignalConfig(; kwargs...)

Settings of the signal that `design_chaos_source` measures for each candidate.

# Fields
- `state_index`: state variable that is measured.
- `discrete_transient`, `discrete_samples`, `discrete_sample_interval`: iterations discarded, number of samples and
  iterations per sample (maps only).
- `discrete_window`: see `window` in `PowerSpectrumConfig` (maps only).
- `continuous`: `PowerSpectrumConfig` for a flow; `nothing` takes the second half of 200 time units, sampled every
  0.05. Its `state_index` is replaced by the one above.
- `divergence_cutoff`: finite amplitude that counts as diverged.
"""
@with_kw struct ChaosDesignSignalConfig
    state_index::Int = 1
    discrete_transient::Int = 500
    discrete_samples::Int = 2048
    discrete_sample_interval::Int = 1
    discrete_window::Symbol = :hann
    continuous::Union{Nothing, PowerSpectrumConfig} = nothing
    divergence_cutoff::Float64 = 1e6
    @assert state_index >= 1 "ChaosDesignSignalConfig.state_index must be >= 1"
    @assert discrete_transient >= 0 "ChaosDesignSignalConfig.discrete_transient must be >= 0"
    @assert discrete_samples >= 4 "ChaosDesignSignalConfig.discrete_samples must be >= 4 for spectrum estimation"
    @assert discrete_sample_interval >= 1 "ChaosDesignSignalConfig.discrete_sample_interval must be >= 1"
    @assert discrete_window in (:hann, :none) "ChaosDesignSignalConfig.discrete_window must be :hann or :none"
    @assert isfinite(divergence_cutoff) && divergence_cutoff > 0.0 "ChaosDesignSignalConfig.divergence_cutoff must be finite and > 0"
end

"""
    ChaosDesignConfig(; operating_config, variables, target, signal, kwargs...)

Settings of `design_chaos_source`, a grid search over one to three parameters.

A design variable must not be a swept or linked parameter of `operating_config`.

# Fields
- `operating_config`: `RobustChaosConfig` evaluated for each candidate.
- `variables`: `ChaosDesignVariable`s, each with its own parameter position.
- `target`: `ChaosDesignTarget` with the limits a design must meet.
- `signal`: see [`ChaosDesignSignalConfig`](@ref).
- `samples_per_axis`: grid points per variable.
- `refinement_levels`, `survivors_per_level`: number of finer grids, and best candidates around which each is
  placed.
- `max_evaluations`: limit of evaluated candidates over all levels.
"""
@with_kw struct ChaosDesignConfig
    operating_config::RobustChaosConfig
    variables::Vector{ChaosDesignVariable}
    target::ChaosDesignTarget
    signal::ChaosDesignSignalConfig
    samples_per_axis::Int = 5
    refinement_levels::Int = 2
    survivors_per_level::Int = 5
    max_evaluations::Int = 200
    @assert 1 <= length(variables) <= 3 "ChaosDesignConfig requires 1-3 design variables"
    @assert allunique(v.param_index for v in variables) "ChaosDesignConfig: design variable param_index values must be distinct"
    @assert let lya = operating_config.lyapunov
        swept = Set{Int}(vcat([lya.param_index], lya.linked_param_indices))
        all(!(v.param_index in swept) for v in variables)
    end "ChaosDesignConfig: design variable param_index must not overlap the operating bifurcation parameter slot or its linked slots"
    @assert samples_per_axis >= 2 "ChaosDesignConfig.samples_per_axis must be >= 2"
    @assert refinement_levels >= 0 "ChaosDesignConfig.refinement_levels must be >= 0"
    @assert survivors_per_level >= 1 "ChaosDesignConfig.survivors_per_level must be >= 1"
    @assert max_evaluations >= 1 "ChaosDesignConfig.max_evaluations must be >= 1"
end

"""
    BranchReachabilityConfig(; param_samples, x_min, x_max, y_min, y_max, kwargs...)

Settings of `branch_reachability`, the fraction of initial conditions that reach each continuation branch.

# Fields
- `param_samples`: parameter values examined.
- `param_index`, `linked_param_indices`: see [`BruteForceConfig`](@ref).
- `base_params`: full parameter vector; the swept positions are overwritten.
- `x_min`, `x_max`, `x_steps`, `y_min`, `y_max`, `y_steps`, `x_index`, `y_index`, `ic_template`, `max_period`,
  `precision`, `iterations`, `divergence_cutoff`: see [`BasinsConfig`](@ref).
- `param_tolerance`: distance by which a parameter value may lie outside the range of a branch and still use it.
- `match_tolerance`: largest distance between the orbit reached and the orbit of the branch, relative to the orbit
  size, and absolute for orbits smaller than one.
- `ambiguity_ratio`: if two stable branches lie within `match_tolerance`, the nearer one is taken only when its
  distance is at most this fraction of the other. Otherwise the initial condition is `unresolved`.
- `stability_tol`: tolerance of the unit circle in the stability test of the branches.
- `newton_max_iter`, `newton_tol`: Newton solution of the branch orbit at each parameter value.
- `branch_ids`: names of the branches; empty takes `"branch-1"`, `"branch-2"` and so on.
- `threaded`: use Julia threads; the result is the same.
- `ode_solver`, `ode_reltol`, `ode_abstol`: solver name for `select_ode_solver`, and tolerances (flows only).
  Newton's method uses the default tolerances of `continuation_branch` where these are smaller.
- `ode_fd_step`: finite-difference step for the derivative of the Poincaré map (flows only).
- `ode_tmax`: time limit of one integration; `Inf` derives it from `tspan_hint` (flows only).
- `min_crossing_time`: see [`BruteForceConfig`](@ref).
"""
@with_kw struct BranchReachabilityConfig
    param_samples::Vector{Float64}
    param_index::Int = 1
    linked_param_indices::Vector{Int} = Int[]
    base_params::Vector{Float64} = Float64[]
    x_min::Float64
    x_max::Float64
    x_steps::Int = 50
    y_min::Float64
    y_max::Float64
    y_steps::Int = 50
    x_index::Int = 1
    y_index::Int = 2
    ic_template::Vector{Float64} = Float64[]
    max_period::Int = 10
    precision::Float64 = 1e-4
    iterations::Int = 1000
    divergence_cutoff::Float64 = Inf
    param_tolerance::Float64 = 1e-6
    match_tolerance::Float64 = 1e-3
    ambiguity_ratio::Float64 = 0.5
    stability_tol::Float64 = 1e-7
    newton_max_iter::Int = 25
    newton_tol::Float64 = 1e-10
    branch_ids::Vector{String} = String[]
    threaded::Bool = true
    ode_solver::String = "auto"
    ode_reltol::Float64 = 1e-8
    ode_abstol::Float64 = 1e-8
    min_crossing_time::Float64 = 1e-6
    ode_fd_step::Float64 = 1e-6
    ode_tmax::Float64 = Inf
    @assert !isempty(param_samples) "BranchReachabilityConfig.param_samples must be non-empty"
    @assert all(isfinite, param_samples) "BranchReachabilityConfig.param_samples must be finite"
    @assert param_index >= 1 "BranchReachabilityConfig.param_index must be >= 1"
    @assert all(>=(1), linked_param_indices) "BranchReachabilityConfig.linked_param_indices must be >= 1"
    @assert x_steps >= 1 "BranchReachabilityConfig.x_steps must be >= 1"
    @assert y_steps >= 1 "BranchReachabilityConfig.y_steps must be >= 1"
    @assert isfinite(x_min) && isfinite(x_max) && x_min < x_max "BranchReachabilityConfig requires finite x_min < x_max"
    @assert isfinite(y_min) && isfinite(y_max) && y_min < y_max "BranchReachabilityConfig requires finite y_min < y_max"
    @assert x_index >= 1 && y_index >= 1 && x_index != y_index "BranchReachabilityConfig requires distinct positive grid indices"
    @assert max_period >= 1 "BranchReachabilityConfig.max_period must be >= 1"
    @assert isfinite(precision) && precision > 0.0 "BranchReachabilityConfig.precision must be finite and > 0"
    @assert iterations >= max_period + 1 "BranchReachabilityConfig.iterations must be at least max_period + 1"
    @assert !isnan(divergence_cutoff) && divergence_cutoff > 0.0 "BranchReachabilityConfig.divergence_cutoff must be > 0 (use Inf to disable)"
    @assert isfinite(param_tolerance) && param_tolerance >= 0.0 "BranchReachabilityConfig.param_tolerance must be finite and >= 0"
    @assert isfinite(match_tolerance) && match_tolerance > 0.0 "BranchReachabilityConfig.match_tolerance must be finite and > 0"
    @assert 0.0 < ambiguity_ratio < 1.0 "BranchReachabilityConfig.ambiguity_ratio must lie in (0, 1)"
    @assert isfinite(stability_tol) && stability_tol >= 0.0 "BranchReachabilityConfig.stability_tol must be finite and >= 0"
    @assert newton_max_iter >= 1 "BranchReachabilityConfig.newton_max_iter must be >= 1"
    @assert isfinite(newton_tol) && newton_tol > 0.0 "BranchReachabilityConfig.newton_tol must be finite and > 0"
    @assert !isempty(ode_solver) "BranchReachabilityConfig.ode_solver must be a non-empty solver key (resolved by select_ode_solver)"
    @assert isfinite(ode_reltol) && ode_reltol > 0.0 "BranchReachabilityConfig.ode_reltol must be finite and > 0"
    @assert isfinite(ode_abstol) && ode_abstol > 0.0 "BranchReachabilityConfig.ode_abstol must be finite and > 0"
    @assert isfinite(min_crossing_time) && min_crossing_time >= 0.0 "BranchReachabilityConfig.min_crossing_time must be finite and >= 0"
    @assert isfinite(ode_fd_step) && ode_fd_step > 0.0 "BranchReachabilityConfig.ode_fd_step must be finite and > 0"
    @assert !isnan(ode_tmax) && ode_tmax > 0.0 "BranchReachabilityConfig.ode_tmax must be > 0 (use Inf for the tspan_hint-scaled horizon)"
end

"""
    RegimeBoundaryConfig(; kwargs...)

Settings of `regime_boundary_distances`.

# Fields
- `edge_policy`: treatment of the edge of the map.
  - `:censored`: the distance to the edge limits the margin, and such margins are flagged as lower bounds.
  - `:boundary`: the edge counts as a regime boundary.
  - `:ignore`: the edge has no effect; the margin is `Inf` where the map has no boundary.
- `aperiodic_is_regime`, `diverged_is_regime`: treat aperiodic or diverged cells as known regimes. This needs a map
  with status codes; without them such cells are unknown.
"""
@with_kw struct RegimeBoundaryConfig
    edge_policy::Symbol = :censored
    aperiodic_is_regime::Bool = true
    diverged_is_regime::Bool = true
    @assert edge_policy in (:censored, :boundary, :ignore) "RegimeBoundaryConfig.edge_policy must be :censored, :boundary, or :ignore"
end

"""
    AbstractTolerance

Supertype of the parameter tolerances used by `tolerance_regime_map`: `UniformTolerance` and `GaussianTolerance`.
"""
abstract type AbstractTolerance end

"""
    UniformTolerance(half_width)

Parameter deviation with a uniform distribution between `-half_width` and `half_width`, in the unit of the
parameter; `0` means no deviation.
"""
struct UniformTolerance <: AbstractTolerance
    half_width::Float64
    function UniformTolerance(half_width::Real)
        (isfinite(half_width) && half_width >= 0) || throw(ArgumentError(
            "UniformTolerance half_width must be finite and >= 0; got $half_width."))
        return new(Float64(half_width))
    end
end

"""
    GaussianTolerance(std)

Parameter deviation with a normal distribution of standard deviation `std`, in the unit of the parameter; `0` means
no deviation.
"""
struct GaussianTolerance <: AbstractTolerance
    std::Float64
    function GaussianTolerance(std::Real)
        (isfinite(std) && std >= 0) || throw(ArgumentError(
            "GaussianTolerance std must be finite and >= 0; got $std."))
        return new(Float64(std))
    end
end

"""
    ToleranceConfig(; kwargs...)

Settings of `tolerance_regime_map`, the probability of each regime when the two map parameters vary.

# Fields
- `tolerance_a`, `tolerance_b`: `UniformTolerance` or `GaussianTolerance` of each parameter. If both are zero, no
  samples are drawn.
- `n_samples`: random samples per cell.
- `seed`: start value of the random numbers. The result does not depend on the number of threads.
- `threaded`: use Julia threads.
- `aperiodic_is_regime`, `diverged_is_regime`: see [`RegimeBoundaryConfig`](@ref).
"""
@with_kw struct ToleranceConfig
    tolerance_a::AbstractTolerance = UniformTolerance(0.0)
    tolerance_b::AbstractTolerance = UniformTolerance(0.0)
    n_samples::Int = 2000
    seed::UInt64 = 0x00000000004469df
    threaded::Bool = true
    aperiodic_is_regime::Bool = true
    diverged_is_regime::Bool = true
    @assert n_samples >= 1 "ToleranceConfig.n_samples must be >= 1"
end

"""
    OperatingPointConfig(; kwargs...)

Settings of `classify_operating_point`.

# Fields
- `max_period`, `iterations`: see [`BasinsConfig`](@ref), per run.
- `precision`: closure tolerance as in `BasinsConfig`. Rescale a system whose states are very small.
- `confirmation`: how a closure is confirmed as a stable period.
  - `:stability`: the exact periodic orbit is computed near the closure and must be stable. Otherwise the system is
    run again from the start for `rerun_iterations` and tested once more. A `DiscreteMap` must accept ForwardDiff
    dual numbers. A `ContinuousODE` must not depend on time, and the `projection` and `template` of its section
    must determine the full state on the section. Use `:rerun` for systems that do not meet these conditions.
  - `:rerun`: an orbit that closes with a period above `rerun_above` must close again in the second run.
  - `:none`: the first closure is accepted.
- `rerun_iterations`: length of the second run; `0` means twice `iterations`.
- `rerun_tolerance`: relative and absolute ODE tolerance of the second run and of the periodic-orbit computation.
- `rerun_above`: with `:rerun`, periods up to this value are accepted without a second run; `0` checks every
  period.
- `divergence_cutoff`: see [`BasinsConfig`](@ref).
- `min_crossing_time`: see [`BruteForceConfig`](@ref).
"""
@with_kw struct OperatingPointConfig
    max_period::Int = 32
    iterations::Int = 1440
    precision::Float64 = 1e-4
    confirmation::Symbol = :stability
    rerun_iterations::Int = 0
    rerun_tolerance::Float64 = 1e-10
    rerun_above::Int = 0
    divergence_cutoff::Float64 = 1e8
    min_crossing_time::Float64 = 1e-6
    @assert max_period >= 1 "OperatingPointConfig.max_period must be >= 1"
    @assert iterations > max_period "OperatingPointConfig.iterations must exceed max_period"
    @assert precision > 0 "OperatingPointConfig.precision must be > 0"
    @assert confirmation in (:stability, :rerun, :none) "OperatingPointConfig.confirmation must be :stability, :rerun, or :none"
    @assert rerun_iterations == 0 || rerun_iterations > max_period "OperatingPointConfig.rerun_iterations must be 0 or exceed max_period"
    @assert rerun_tolerance > 0 "OperatingPointConfig.rerun_tolerance must be > 0"
    @assert rerun_above >= 0 "OperatingPointConfig.rerun_above must be >= 0"
end

"""
    CircuitPart(name, nominal, tolerance; distribution=:uniform, excluded=0.0, lot=nothing, lot_tolerance=0.0)

A circuit part with a nominal value and a relative tolerance (`0.05` for ±5 %).

- `distribution`:
  - `:uniform`: every deviation within the tolerance is equally likely.
  - `:gaussian`: standard deviation of half the tolerance, cut at the tolerance.
  - `:loguniform`: between `nominal / (1 + tolerance)` and `nominal * (1 + tolerance)`, for values
    known only to a factor, such as a diode saturation current.
- `excluded`: deviations below this value do not occur. Use it for parts from which a tighter
  grade has already been removed (`:uniform` only).
- `lot`, `lot_tolerance`: parts with the same `lot` share one additional uniform deviation within
  `lot_tolerance`. In PSpice terms, `lot_tolerance` is LOT and `tolerance` is DEV. The datasheet limit
  is then the sum `tolerance + lot_tolerance`. With `:loguniform` the two factors are multiplied.

The random values depend on the name, so renaming a part changes them.
"""
struct CircuitPart
    name::Symbol
    nominal::Float64
    tolerance::Float64
    distribution::Symbol
    excluded::Float64
    lot::Union{Nothing, Symbol}
    lot_tolerance::Float64
    function CircuitPart(name::Symbol, nominal::Real, tolerance::Real; distribution::Symbol=:uniform,
                  excluded::Real=0.0, lot::Union{Nothing, Symbol}=nothing, lot_tolerance::Real=0.0)
        isfinite(nominal) || throw(ArgumentError("CircuitPart $name: nominal must be finite; got $nominal."))
        distribution in (:uniform, :gaussian, :loguniform) || throw(ArgumentError(
            "CircuitPart $name: distribution must be :uniform, :gaussian, or :loguniform; got :$distribution."))
        (isfinite(tolerance) && tolerance >= 0) || throw(ArgumentError(
            "CircuitPart $name: tolerance must be finite and >= 0; got $tolerance."))
        (isfinite(lot_tolerance) && lot_tolerance >= 0) || throw(ArgumentError(
            "CircuitPart $name: lot_tolerance must be finite and >= 0; got $lot_tolerance."))
        if distribution === :loguniform
            nominal > 0 || throw(ArgumentError("CircuitPart $name: :loguniform needs a positive nominal value."))
            lot_tolerance < 1 || throw(ArgumentError("CircuitPart $name: lot_tolerance must be below 1."))
        else
            tolerance + lot_tolerance < 1 || throw(ArgumentError(
                "CircuitPart $name: tolerances are relative and must add up to less than 1 (0.05 means 5 %)."))
        end
        0 <= excluded <= tolerance || throw(ArgumentError(
            "CircuitPart $name: excluded must lie between 0 and the tolerance; got $excluded."))
        (excluded == 0 || distribution === :uniform) || throw(ArgumentError(
            "CircuitPart $name: excluded is available for the :uniform distribution only."))
        (lot_tolerance == 0 || !isnothing(lot)) || throw(ArgumentError(
            "CircuitPart $name: lot_tolerance needs a lot name."))
        return new(name, nominal, tolerance, distribution, excluded, lot, lot_tolerance)
    end
end

"""
    CycleNoise(parameter, amplitude; kind=:independent, sequence=Float64[])

Relative deviation of one `DiscreteMap` parameter, with a new value in every cycle, for example of the clock
period or the current reference of a converter.

- `amplitude`: size of the deviation relative to the nominal value (`0.001` for 0.1 %), as defined for each
  `kind`. It must be below about 0.12 for `:independent` and 0.06 for `:edge`, so that the parameter cannot
  change sign.
- `kind`:
  - `:independent`: every cycle has its own Gaussian deviation, with the standard deviation `amplitude`. For
    the clock period this is the rms period jitter divided by the period; the rms cycle-to-cycle jitter is
    √2 times this value. Use it for a free-running oscillator.
  - `:edge`: every clock edge has its own Gaussian timing error, so a long period tends to be followed by a
    short one. Use it for a clock that is locked to a stable reference. `amplitude` is the rms error of one edge
    divided by the period; the rms period jitter is √2 times this error and the rms cycle-to-cycle jitter √6 times.
  - `:sequence`: the deviation in cycle `n` is `amplitude * sequence[n]`, and the sequence is repeated. Use
    it for spread-spectrum clocks and slow wander. This kind is selected when a `sequence` is given.
    `noise_regime` starts the sequence at the first point of the orbit; shift it with `circshift` to test another
    start. `escape_rate` averages over all of them.

A deviation that is the same in every cycle is a part tolerance; describe it with `CircuitPart`.
"""
struct CycleNoise
    parameter::Symbol
    amplitude::Float64
    kind::Symbol
    sequence::Vector{Float64}
    function CycleNoise(parameter::Symbol, amplitude::Real; sequence::AbstractVector{<:Real}=Float64[],
                        kind::Symbol=isempty(sequence) ? :independent : :sequence)
        kind in (:independent, :edge, :sequence) || throw(ArgumentError(
            "CycleNoise $parameter: kind must be :independent, :edge, or :sequence; got :$kind."))
        (kind === :sequence) == !isempty(sequence) || throw(ArgumentError(
            "CycleNoise $parameter: a sequence is required for kind=:sequence and not used otherwise."))
        all(isfinite, sequence) || throw(ArgumentError("CycleNoise $parameter: the sequence must be finite."))
        (isfinite(amplitude) && amplitude >= 0) || throw(ArgumentError(
            "CycleNoise $parameter: amplitude must be finite and >= 0; got $amplitude."))
        limit = 1 / _largest_unit_deviation(kind, sequence)
        amplitude < limit || throw(ArgumentError("CycleNoise $parameter: amplitude $amplitude is too large. It " *
            "is relative (0.001 means 0.1 %) and must be below $(round(limit, RoundDown; sigdigits=2)) here, so that the " *
            "parameter cannot change sign."))
        return new(parameter, amplitude, kind, collect(Float64, sequence))
    end
end

# Largest magnitude that `_standard_normal` returns.
const _LARGEST_NORMAL = 8.3

function _largest_unit_deviation(kind::Symbol, sequence)
    kind === :sequence && return maximum(abs, sequence)
    return kind === :edge ? 2 * _LARGEST_NORMAL : _LARGEST_NORMAL
end

_largest_deviation(noise::CycleNoise) = noise.amplitude * _largest_unit_deviation(noise.kind, noise.sequence)

"""
    CircuitNoise(equation, density; bandwidth)

Random noise added to one equation of a `ContinuousODE`, for example the thermal noise of a resistor.

- `equation`: index of the state variable whose derivative receives the noise.
- `density`: one-sided spectral density of the noise at low frequencies, as a datasheet gives it: the unit
  of the derivative per √Hz. A noise current of `i` A/√Hz into a capacitor `C` gives the voltage equation the
  density `i / C`. In an equation with the dimensionless time `t / T0` and voltage `v / V0`, it is
  `i * √T0 / (C * V0)`.
- `bandwidth`: frequency at which the noise has fallen by 3 dB (first-order low-pass filter), in cycles per
  unit of time. The spectrum of thermal noise is flat far beyond the frequencies of the circuit. For such
  noise choose about ten times the oscillation frequency and check that doubling it does not change the
  result.

The noise does not depend on the state of the circuit, so the shot noise of a diode, which follows its
current, is not covered. Combine two sources of densities `d₁` and `d₂` with the same equation and bandwidth into
one of density `√(d₁² + d₂²)`. A simulation should last many times `1 / bandwidth`.
"""
struct CircuitNoise
    equation::Int
    density::Float64
    bandwidth::Float64
    function CircuitNoise(equation::Integer, density::Real; bandwidth::Real)
        equation >= 1 || throw(ArgumentError("CircuitNoise: equation must be >= 1; got $equation."))
        (isfinite(density) && density >= 0) || throw(ArgumentError(
            "CircuitNoise: density must be finite and >= 0; got $density."))
        (isfinite(bandwidth) && bandwidth > 0) || throw(ArgumentError(
            "CircuitNoise: bandwidth must be finite and > 0; got $bandwidth."))
        return new(equation, density, bandwidth)
    end
end

const _ADAPTIVE_MAP_MAX_DEPTH = 30

"""
    AdaptiveMapConfig(; kwargs...)

Settings of `adaptive_bifurcation_map`, which divides the cells of a coarse map into four where their corners
differ.

# Fields
- `total_budget`: limit of evaluated parameter points, including the coarse grid, which must fit into it.
- `max_depth`: how often a coarse cell may be divided.
- `refine_on_period_disagreement`, `refine_on_status_disagreement`: divide a cell whose corners have different
  periods, or different status codes.
- `min_confidence`: divide a cell with a corner of lower closure confidence; `0` turns this off.
- `confidence_delta`: divide a cell whose corner confidences differ by at least this much; `0` turns this off.
"""
@with_kw struct AdaptiveMapConfig
    total_budget::Int = 1024
    max_depth::Int = 4
    refine_on_period_disagreement::Bool = true
    refine_on_status_disagreement::Bool = true
    min_confidence::Float64 = 0.0
    confidence_delta::Float64 = 0.0
    @assert total_budget >= 1 "AdaptiveMapConfig.total_budget must be >= 1"
    @assert 0 <= max_depth <= _ADAPTIVE_MAP_MAX_DEPTH "AdaptiveMapConfig.max_depth must be in [0, $(_ADAPTIVE_MAP_MAX_DEPTH)]"
    @assert isfinite(min_confidence) && min_confidence >= 0.0 && min_confidence <= 1.0 "AdaptiveMapConfig.min_confidence must be in [0, 1]"
    @assert isfinite(confidence_delta) && confidence_delta >= 0.0 && confidence_delta <= 1.0 "AdaptiveMapConfig.confidence_delta must be in [0, 1]"
    @assert refine_on_period_disagreement || refine_on_status_disagreement || min_confidence > 0.0 || confidence_delta > 0.0 "AdaptiveMapConfig: at least one refinement trigger must be active"
end

const _ROBUST_REGION_ALLOWED_MAP_STATUSES = (
    :unknown,
    :periodic,
    :aperiodic_or_high_period,
    :diverged,
    :insufficient_crossings,
    :integration_failed,
    :invalid_state,
)

"""
    RobustChaosRegionConfig(; map, adaptive, lyapunov_field, atlas, basins, kwargs...)

Settings of `robust_chaos_region_certificate`, the test of `robust_chaos_certificate` for regions of a parameter
plane.

`map` and `lyapunov_field` must cover the same rectangle with the same parameters. `atlas` and `basins` must use
the parameter of `slice_axis`; `atlas` has `brute_force` and `continuation` set.

# Fields
- `map`, `adaptive`: `BifurcationMapConfig` and `AdaptiveMapConfig` of the map in which the regions are found.
- `lyapunov_field`: `BifurcationMapConfig` of the Lyapunov exponents.
- `atlas`, `basins`: `AtlasConfig` and `BasinsConfig` used as templates; intervals and parameter values are filled
  in for each region.
- `slice_axis`: axis along which the atlas searches for stable windows, `:a` or `:b`.
- `candidate_statuses`: status symbols of the map cells that can form a region.
- `min_region_area`: smaller regions are rejected.
- `min_lyapunov_positive_fraction`, `min_lyapunov_resolved_fraction`, `min_chaotic_basin_fraction`,
  `min_basin_resolved_fraction`: see [`RobustChaosConfig`](@ref).
- `min_atlas_slice_fraction`: fraction of slices that must be searched completely without a stable window. A stable
  window in any slice fails the region.
- `max_atlas_slices_per_region`, `max_basin_knots_per_region`: atlas slices and basin grids per region.
- `boundary_edge_policy`: see `edge_policy` in `RegimeBoundaryConfig`.
"""
@with_kw struct RobustChaosRegionConfig
    map::BifurcationMapConfig
    adaptive::AdaptiveMapConfig
    lyapunov_field::BifurcationMapConfig
    atlas::AtlasConfig
    basins::BasinsConfig
    slice_axis::Symbol = :a
    candidate_statuses::Vector{Symbol} = [:aperiodic_or_high_period]
    min_region_area::Float64 = 0.0
    min_lyapunov_positive_fraction::Float64 = 1.0
    min_lyapunov_resolved_fraction::Float64 = 1.0
    min_atlas_slice_fraction::Float64 = 1.0
    min_chaotic_basin_fraction::Float64 = 1.0
    min_basin_resolved_fraction::Float64 = 1.0
    max_atlas_slices_per_region::Int = 3
    max_basin_knots_per_region::Int = 3
    boundary_edge_policy::Symbol = :censored
    @assert slice_axis in (:a, :b) "RobustChaosRegionConfig.slice_axis must be :a or :b"
    @assert !isempty(candidate_statuses) "RobustChaosRegionConfig.candidate_statuses must not be empty"
    @assert isempty(setdiff(candidate_statuses, _ROBUST_REGION_ALLOWED_MAP_STATUSES)) "RobustChaosRegionConfig.candidate_statuses contains unknown map status(es): $(join(string.(setdiff(candidate_statuses, _ROBUST_REGION_ALLOWED_MAP_STATUSES)), ", ")). Allowed: $(join(string.(_ROBUST_REGION_ALLOWED_MAP_STATUSES), ", "))"
    @assert isfinite(min_region_area) && min_region_area >= 0.0 "RobustChaosRegionConfig.min_region_area must be finite and >= 0"
    @assert 0.0 <= min_lyapunov_positive_fraction <= 1.0 "RobustChaosRegionConfig.min_lyapunov_positive_fraction must be in [0, 1]"
    @assert 0.0 <= min_lyapunov_resolved_fraction <= 1.0 "RobustChaosRegionConfig.min_lyapunov_resolved_fraction must be in [0, 1]"
    @assert 0.0 <= min_atlas_slice_fraction <= 1.0 "RobustChaosRegionConfig.min_atlas_slice_fraction must be in [0, 1]"
    @assert 0.0 <= min_chaotic_basin_fraction <= 1.0 "RobustChaosRegionConfig.min_chaotic_basin_fraction must be in [0, 1]"
    @assert 0.0 <= min_basin_resolved_fraction <= 1.0 "RobustChaosRegionConfig.min_basin_resolved_fraction must be in [0, 1]"
    @assert max_atlas_slices_per_region >= 1 "RobustChaosRegionConfig.max_atlas_slices_per_region must be >= 1"
    @assert max_basin_knots_per_region >= 1 "RobustChaosRegionConfig.max_basin_knots_per_region must be >= 1"
    @assert boundary_edge_policy in (:censored, :boundary, :ignore) "RobustChaosRegionConfig.boundary_edge_policy must be :censored, :boundary, or :ignore"
    @assert map.a_index == lyapunov_field.a_index && map.b_index == lyapunov_field.b_index "RobustChaosRegionConfig: map and lyapunov_field parameter axes must match"
    @assert map.a_linked_param_indices == lyapunov_field.a_linked_param_indices && map.b_linked_param_indices == lyapunov_field.b_linked_param_indices "RobustChaosRegionConfig: map and lyapunov_field linked parameter axes must match"
    @assert map.a_min == lyapunov_field.a_min && map.a_max == lyapunov_field.a_max && map.b_min == lyapunov_field.b_min && map.b_max == lyapunov_field.b_max "RobustChaosRegionConfig: lyapunov_field must cover the same parameter rectangle as map"
    @assert _robust_config_base_params_match(map.base_params, lyapunov_field.base_params, unique(vcat([map.a_index, map.b_index], map.a_linked_param_indices, map.b_linked_param_indices))) "RobustChaosRegionConfig: map and lyapunov_field base parameters must match outside swept axes"
    @assert !isnothing(atlas.brute_force) "RobustChaosRegionConfig: atlas must carry a non-nothing brute_force template"
    @assert !isnothing(atlas.continuation) "RobustChaosRegionConfig: atlas must carry a non-nothing continuation template"
    @assert atlas.brute_force.param_index == (slice_axis == :a ? map.a_index : map.b_index) "RobustChaosRegionConfig: atlas.brute_force.param_index must match slice_axis"
    @assert atlas.continuation.param_index == (slice_axis == :a ? map.a_index : map.b_index) "RobustChaosRegionConfig: atlas.continuation.param_index must match slice_axis"
    @assert basins.param_index == (slice_axis == :a ? map.a_index : map.b_index) "RobustChaosRegionConfig: basins.param_index must match slice_axis"
end

"""
    HardwareAcceptanceConfig(; kwargs...)

Settings of `hardware_acceptance_test`, which compares a measured mode sequence with a robust-chaos certificate.

# Fields
- `axis_calibration`: conversion of the measured to the model parameter. `:provided` uses the scale and offset of a
  given `ModeAssimilationConfig`, `:identity` keeps the measured values, and `:transition_affine` fits both to at
  least two transitions that occur in the measurement and in the model.
- `min_overall_score`, `min_transition_f1`: lowest accepted scores of the alignment; `nothing` turns off the
  second.
- `accepted_certificate_verdicts`: certificate verdicts that allow acceptance.
- `margin_slack`: amount by which a required parameter shift may exceed the local margin.
"""
@with_kw struct HardwareAcceptanceConfig
    axis_calibration::Symbol = :provided
    min_overall_score::Float64 = 0.0
    min_transition_f1::Union{Nothing, Float64} = nothing
    accepted_certificate_verdicts::Vector{Symbol} = [:certified]
    margin_slack::Float64 = 0.0
    @assert axis_calibration in (:provided, :identity, :transition_affine) "HardwareAcceptanceConfig.axis_calibration must be :provided, :identity, or :transition_affine"
    @assert isfinite(min_overall_score) && 0.0 <= min_overall_score <= 1.0 "HardwareAcceptanceConfig.min_overall_score must be in [0, 1]"
    @assert min_transition_f1 === nothing || (isfinite(min_transition_f1) && 0.0 <= min_transition_f1 <= 1.0) "HardwareAcceptanceConfig.min_transition_f1 must be nothing or a value in [0, 1]"
    @assert !isempty(accepted_certificate_verdicts) "HardwareAcceptanceConfig.accepted_certificate_verdicts must not be empty"
    @assert isfinite(margin_slack) && margin_slack >= 0.0 "HardwareAcceptanceConfig.margin_slack must be finite and >= 0"
end
