# [Building blocks for other programs](@id api-building-blocks)

These functions are for programs that use the library to build their own sweeps or displays. The analyses use them
internally, and scripts rarely need them.

## Orbits, periods and exponents at one parameter point

```@docs
resolve_initial_state
sample_discrete_orbit
sample_continuous_poincare_orbit
collect_poincare_points
poincare_projected
detect_period
detect_discrete_map_period
detect_continuous_poincare_period
estimate_discrete_map_largest_lyapunov
estimate_continuous_poincare_largest_lyapunov
```

## Two-parameter maps with diagnostics

```@docs
map_effective_settings
map_lyapunov_diagnostics
map_neighbor_seed_diagnostics
poincare_crossing_diagnostics_summary
orbit_geometry_summary
```

## Partly computed grids

```@docs
MapCellGrid
LyapunovCellGrid
BasinsCellGrid
```

## Parameter vectors and initial states of a sweep

```@docs
inject_param
build_sweep_params
build_basins_params
basins_ic_template
build_map_params
map_param_template
map_a_write_indices
map_b_write_indices
map_params_from_template
map_params_from_buffer!
```

## Branch processing

```@docs
trim_branch_to_period
collect_distinct_period_branches
is_duplicate_branch
splice_refined_continuous_branches
branches_for_skeleton_param
atlas_hidden_period_sample_indices
```

## Data behind the plots

```@docs
branch_plot_traces
branch_point_state
resolve_plot_params
orbit_phase_alignment_shift
phase_jump_break_indices
trace_breaks
codim2_curve_label
codim2_valid_runs
```

## The module

```@docs
DynamicsKit
```
