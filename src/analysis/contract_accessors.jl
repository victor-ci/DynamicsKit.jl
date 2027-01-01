# Public names for internal result and diagnostics functions. Included after the files that define them.

"""
    map_effective_settings(config::BifurcationMapConfig; na=config.a_steps + 1, nb=config.b_steps + 1,
                           full_transient=...) -> NamedTuple

Return the settings that a map sweep uses, with the automatic values of `config` replaced by the numbers derived from
them.

`na` and `nb` are the grid dimensions, used for `tile_sizes` and `tile_count`.
"""
function map_effective_settings(config::BifurcationMapConfig;
                                na::Integer = config.a_steps + 1,
                                nb::Integer = config.b_steps + 1,
                                full_transient::Integer = _map_transient_budget(config))
    seed_mode = _map_seed_mode(config, full_transient)
    return (
        seed_mode = seed_mode,
        lyapunov_enabled = _map_lyapunov_enabled(config),
        lyapunov_iterations = _map_lyapunov_iterations(config),
        lyapunov_transient = _map_lyapunov_transient(config),
        multistability_enabled = _map_multistability_enabled(config),
        transient_budget = full_transient,
        neighbor_transient = _map_effective_neighbor_transient(config, full_transient),
        tile_sizes = _map_effective_tile_sizes(config, na, nb, seed_mode),
        tile_count = _map_tile_count(config, na, nb, seed_mode),
    )
end

"""
    map_status_code(status::Symbol) -> Int

Return the code stored in map results for a status:
`:unknown` 0, `:periodic` 1, `:aperiodic_or_high_period` 2, `:diverged` 3, `:insufficient_crossings` 4,
`:integration_failed` 5, `:invalid_state` 6. Any other symbol gives 0.
"""
const map_status_code = _map_status_code

"""
    map_status_label(code::Integer) -> String

Return the status name of a code from `map_status_code`; unknown codes give `"unknown"`.
"""
const map_status_label = _map_status_label

"""
    map_lyapunov_diagnostics(storage, config::BifurcationMapConfig, method::Symbol) -> Dict

Summarise the Lyapunov exponents and status codes of a map sweep.
"""
const map_lyapunov_diagnostics = _map_lyapunov_diagnostics

"""
    map_neighbor_seed_diagnostics(config::BifurcationMapConfig; kwargs...) -> Dict

Summarise how a map sweep reused final states as initial states.
"""
const map_neighbor_seed_diagnostics = _map_neighbor_seed_diagnostics

"""
    poincare_crossing_diagnostics_summary(diagnostics) -> Dict

Combine the section-crossing records of all grid points of a sweep.
"""
const poincare_crossing_diagnostics_summary = _poincare_crossing_diagnostics_summary

"""
    orbit_geometry_summary(points::AbstractVector) -> NamedTuple

Return the `center`, `span`, `minima` and `maxima` of an orbit in each coordinate; all are empty without points.
"""
const orbit_geometry_summary = _orbit_geometry_summary

"""
    branch_points(result::BranchResult) -> Vector

Return the recorded points of a continuation branch.
"""
const branch_points = _branch_points

"""
    trim_branch_to_period(sys, branch::BranchResult, base_params, linked_param_indices; kwargs...)
        -> BranchResult or nothing

Remove the points of a branch whose smallest period is a proper divisor of `branch.period`.

`nothing` means that no point is left.
"""
const trim_branch_to_period = _trim_branch_to_period

"""
    collect_distinct_period_branches(candidate_sets, max_branches, param_tol, state_tol) -> Vector{BranchResult}

Return up to `max_branches` branches without duplicates in the sense of `is_duplicate_branch`.
"""
const collect_distinct_period_branches = _collect_distinct_period_branches

"""
    branch_stability(sys, state, params, period::Int; tol, kwargs...) -> (stable, multipliers)

Compute the multipliers of a periodic orbit and test whether all lie inside the unit circle.
"""
const branch_stability = _map_stability

"""
    branches_for_skeleton_param(sys::ContinuousODE, config::ContinuationConfig, period, skeleton_param,
                                base_params; kwargs...) -> Vector{BranchResult}

Search periodic orbits at the parameter value `skeleton_param` and continue a branch from each.
"""
const branches_for_skeleton_param = _branches_for_skeleton_param

"""
    is_duplicate_branch(candidate::BranchResult, existing::Vector{BranchResult}, param_tol, state_tol) -> Bool

Test whether a branch has the period, the parameter range and nearly the same states as an existing one.

Only the first state variable at up to three points along each branch is compared.
"""
const is_duplicate_branch = _is_duplicate_branch

"""
    poincare_projected(sys::ContinuousODE, point, params; period=1, kwargs...) -> (point, found)

Return the section point after `period` Poincaré returns; `found` is `false` if a return was missed.
"""
poincare_projected(sys::ContinuousODE, point, params; kwargs...) =
    _poincare_projected(sys, point, _resolve_params(sys, params); kwargs...)

"""
    splice_refined_continuous_branches(original::BranchResult, refined_segments::Vector{BranchResult};
                                       param_tol, state_tol=1e-7) -> BranchResult

Insert refined segments into the branch they were computed from. Of two neighbouring points that differ by at most
`param_tol` in the parameter and `state_tol` in the state, only the first is kept. `param_tol` defaults to `1e-10` times
the largest absolute parameter value of `original`.
"""
const splice_refined_continuous_branches = _splice_refined_continuous_branches
