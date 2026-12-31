"""
    DynamicsKit

Bifurcation analysis of maps and ordinary differential equations by parameter sweeps and by continuation with
BifurcationKit.jl. Flows are studied through their Poincaré map.
"""
module DynamicsKit

using StaticArrays
using LinearAlgebra
using Statistics
using ForwardDiff
using DifferentialEquations
using BifurcationKit
using FFTW
using JLD2
using Dates
using SHA
using Unicode
using Parameters
using Setfield
using Accessors
using UUIDs
using Random
using KernelAbstractions
using DiffEqGPU
using CSV
using SpecialFunctions: beta_inc_inv, erf, erfinv, gamma_inc_inv

# Types and built-in systems
include("systems/types.jl")
include("systems/henon.jl")
include("systems/vilnius.jl")
include("systems/buck.jl")
include("systems/buck_voltage_mode.jl")
include("systems/boost.jl")
include("systems/colpitts.jl")
include("systems/ikeda.jl")
include("systems/rossler.jl")
include("systems/memristive_diode_bridge.jl")
include("systems/switching_map.jl")

# Utilities (the analysis files use the config types)
include("utils/config.jl")
include("utils/io.jl")
include("utils/coercion.jl")
include("utils/dynamicalsystems_interop.jl")

# Analysis
include("analysis/parameter_mapping.jl")  # before the sweeps
include("analysis/solvers.jl")
include("analysis/cache_inputs.jl")  # before the skeleton and atlas files
include("analysis/compute_backend.jl")  # before the sweeps
include("analysis/variational.jl")  # before the Lyapunov and continuation files
include("analysis/brute_force.jl")
include("analysis/lyapunov.jl")
include("analysis/lyapunov_spectrum.jl")
include("analysis/spectrum.jl")
include("analysis/phase_portrait.jl")
include("analysis/continuation.jl")
include("analysis/collocation.jl")
include("analysis/homoclinic.jl")
include("analysis/codim2.jl")
include("analysis/skeleton.jl")
include("analysis/normal_forms.jl")
include("analysis/map_special_points.jl")
include("analysis/codim2_special_points.jl")
include("analysis/border_collision.jl")
include("analysis/border_scenario.jl")
include("analysis/filippov.jl")
include("analysis/atlas.jl")
include("analysis/contract_kernels.jl")  # after the functions it names
include("analysis/contract_accessors.jl")  # after the functions it names
include("analysis/branch_families.jl")
include("analysis/branch_reachability.jl")
include("analysis/tolerance_fields.jl")
include("analysis/operating_point.jl")
include("analysis/component_tolerance.jl")
include("analysis/widest_tolerance.jl")
include("analysis/component_drift.jl")
include("analysis/noise_regime.jl")
include("analysis/cycle_noise.jl")
include("analysis/circuit_noise.jl")
include("analysis/mode_assimilation.jl")
include("analysis/robust_chaos.jl")  # after the atlas
include("analysis/hardware_acceptance.jl")
include("analysis/chaos_design.jl")
include("utils/result_serialization.jl")  # after all result types

# Visualization
include("visualization/plots.jl")

# Exports: types
export DynamicalSystem, DiscreteMap, ContinuousODE, PoincareSection, SwitchingEvent
export BifurcationResult, BranchResult, BruteForceResult, LyapunovDiagramResult, BasinsResult, LyapunovFieldResult, LyapunovSpectrumResult, BifurcationMapResult, PhasePortraitResult, PowerSpectrumResult, Codim2CurveResult, OrbitBranchResult, HomoclinicOrbitRecord, HomoclinicSpecialPoint, HomoclinicBranchResult, CycleConnectionSeedResult, MapNormalForm, Codim2NormalForm, MapSpecialPoint, Codim2SpecialPoint
export StableWindowEvidence, RobustChaosCertificate, RobustChaosEvidence
export RobustChaosRegion, RobustChaosRegionResult
export ChaosDesignVariable, ChaosDesignTarget, ChaosDesignCandidate, ChaosDesignResult
export BorderCollisionClassification, BorderCollisionPoint
export BorderScenarioRung, BorderScenarioPrediction, BorderScenarioVerification
export FilippovGuardDiagnostic, FilippovGrazingPoint, FilippovGrazingResult, FilippovGrazingLocusResult, FilippovSlidingSegment, FilippovSlidingResult
export AffineModeSpec, SwitchingCircuitDescription
export AdaptiveMapSample, AdaptiveMapLeafCell, AdaptiveMapSegment, AdaptiveMapResult

# Exports: system accessors
export state_dim, switching_events

# Exports: built-in systems
export henon_map, vilnius_oscillator, buck_converter, buck_voltage_mode, boost_converter
export cuk_converter, sepic_converter
export colpitts_simple_oscillator, colpitts_exponential_oscillator, colpitts_dynamic_beta_oscillator
export ikeda_map, rossler_oscillator, memristive_diode_bridge

# Exports: switching map generator
export switching_map, buck_converter_description, boost_converter_description
export cuk_converter_description, sepic_converter_description

# Exports: parameter mapping
export inject_param, build_sweep_params, build_basins_params, basins_ic_template
export map_param_template, map_a_write_indices, map_b_write_indices
export map_params_from_template, map_params_from_buffer!, build_map_params

# Exports: cell grids for the `cells` keyword of the sweeps
export MapCellGrid, LyapunovCellGrid, BasinsCellGrid

# Exports: GPU backends
export ComputeBackend, CPUBackend, AutoBackend, GPUBackend
export cpu_backend, auto_backend, gpu_backend, gpu_vendor
export gpu_backend_available, available_gpu_backends

# Exports: orbit sampling, period detection and Lyapunov estimates at one parameter point
export resolve_initial_state, sample_discrete_orbit, sample_continuous_poincare_orbit, collect_poincare_points
export detect_period, detect_discrete_map_period, detect_continuous_poincare_period
export estimate_discrete_map_largest_lyapunov, estimate_continuous_poincare_largest_lyapunov
export bifurcation_map_kernel, atlas_hidden_period_sample_indices

# Exports: branch processing, robustness analyses and diagnostics
export trim_branch_to_period, collect_distinct_period_branches, branch_stability,
       branches_for_skeleton_param, is_duplicate_branch, poincare_projected
export branch_points, splice_refined_continuous_branches
export BranchFamilyAssignment, BranchBasinAssignment, branch_family_assignments, branch_basin_assignments
export BranchReachabilityResult, BranchReachabilitySample, branch_reachability
export reachability_category_counts, reachability_category_fractions, branch_reachability_fractions, branch_reachability_status_label
export RegimeBoundaryResult, ToleranceMapResult, regime_boundary_distances, tolerance_regime_map
export regime_boundary_summary, tolerance_regime_summary
export AbstractTolerance, UniformTolerance, GaussianTolerance
export OperatingPointConfig, OperatingPointResult, classify_operating_point
export CircuitPart, ComponentMonteCarloResult, component_monte_carlo, accepted_fraction, part_values, part_influence
export ToleranceGradeTest, WidestToleranceResult, widest_tolerance, widest_tolerance_summary
export ComponentDriftResult, component_drift, surviving_fraction, first_failures
export CycleNoise, CircuitNoise, NoiseRegimeResult, noise_regime, EscapeRateResult, escape_rate, acceptable_noise
export ModeSequence, OperatingMapCrossSection, ModeTransition, ModeTransitionComparison, ModeSequenceAlignment
export ModeAssimilationConfig, load_mode_sequence_csv, operating_map_cross_section
export mode_sequence_transitions, assimilate_mode_sequence, mode_assimilation_summary
export HardwareAcceptanceConfig, HardwareAcceptanceMismatch, HardwareAcceptanceResult
export hardware_acceptance_test, hardware_acceptance_summary
export map_effective_settings
export map_status_code, map_status_label
export map_lyapunov_diagnostics, map_neighbor_seed_diagnostics, poincare_crossing_diagnostics_summary, orbit_geometry_summary

# Exports: helpers for scripts
export select_ode_solver, collect_trajectory_seed_points
export to_dynamicalsystem

# Exports: analysis
export brute_force_diagram, continuation_branch, continuation_branches, continuation_branch_diagnostics, continuation_atlas, atlas_branches, find_periodic_skeleton
export continuation_orbit_collocation
export orbit_branch_parameters, orbit_branch_periods, orbit_branch_orbit, orbit_branch_amplitude, orbit_branch_multipliers, orbit_branch_stability
export homoclinic_orbit_continuation
export connecting_orbit_continuation, heteroclinic_orbit_continuation, saddle_cycle_homoclinic_continuation
export cycle_connection_seed, cycle_connection_continuation
export homoclinic_orbit, homoclinic_special_point_label
export map_normal_form, codim2_normal_form, map_special_points, codim2_special_points
export border_collision_classify, border_collision_at_cycle, border_collision_points
export border_period_adding_order, border_scenario_predict, border_scenario_verify
export filippov_guard_diagnostic, filippov_grazing_points, filippov_grazing_locus, filippov_sliding_segments
export basins_of_attraction, bifurcation_map, adaptive_bifurcation_map, phase_portrait, refine_branch, auto_refine_branch
export lyapunov_diagram, lyapunov_field, lyapunov_spectrum, power_spectrum, codim2_curve
export switching_event_diagnostics
export robust_chaos_certificate, robust_chaos_evidence, robust_chaos_region_certificate
export design_chaos_source, chaos_design_summary, spectral_flatness

# Exports: atlas + combined-branch results
export AtlasResult, AtlasWindow, AtlasGap, AtlasReconSample, AtlasBranchRecord
export CombinedBranchResult
export Codim2ContinuationResult

# Exports: config
export BruteForceConfig, LyapunovConfig, LyapunovSpectrumConfig, ContinuationConfig, CollocationConfig, ConnectingOrbitConfig, CycleConnectionSeedConfig, BasinsConfig, BifurcationMapConfig, AdaptiveMapConfig, PhasePortraitConfig, PowerSpectrumConfig, Codim2Config, RefinementConfig, AtlasConfig, ReseedConfig
export RobustChaosConfig, RobustChaosRegionConfig
export ChaosDesignSignalConfig, ChaosDesignConfig
export BranchReachabilityConfig
export RegimeBoundaryConfig, ToleranceConfig
export FilippovGrazingConfig, FilippovGrazingLocusConfig

# Exports: I/O
export save_result, load_result

# Exports: conversion of results to plain JSON values
export serialize_bruteforce_result, deserialize_bruteforce_result
export serialize_branch_result, deserialize_branch_result
export serialize_atlas_result, deserialize_atlas_result
export serialize_codim2_continuation_result, deserialize_codim2_continuation_result
export serialize_robust_chaos_certificate, deserialize_robust_chaos_certificate
export serialize_robust_chaos_evidence, deserialize_robust_chaos_evidence
export serialize_robust_chaos_region_result, deserialize_robust_chaos_region_result
export serialize_chaos_design_result, deserialize_chaos_design_result
export serialize_branch_reachability_result, deserialize_branch_reachability_result
export serialize_regime_boundary_result, deserialize_regime_boundary_result
export serialize_tolerance_map_result, deserialize_tolerance_map_result
export serialize_component_monte_carlo_result, deserialize_component_monte_carlo_result
export serialize_widest_tolerance_result, deserialize_widest_tolerance_result
export serialize_component_drift_result, deserialize_component_drift_result
export serialize_noise_regime_result, deserialize_noise_regime_result
export serialize_escape_rate_result, deserialize_escape_rate_result
export serialize_mode_sequence_alignment, deserialize_mode_sequence_alignment
export serialize_hardware_acceptance_result, deserialize_hardware_acceptance_result
export serialize_map_normal_form, deserialize_map_normal_form
export serialize_codim2_normal_form, deserialize_codim2_normal_form
export serialize_map_special_point, deserialize_map_special_point
export serialize_border_collision_classification, deserialize_border_collision_classification
export serialize_border_collision_point, deserialize_border_collision_point
export serialize_border_scenario_prediction, deserialize_border_scenario_prediction
export serialize_border_scenario_verification, deserialize_border_scenario_verification
export serialize_filippov_grazing_result, deserialize_filippov_grazing_result
export serialize_filippov_grazing_locus_result, deserialize_filippov_grazing_locus_result
export serialize_filippov_sliding_result, deserialize_filippov_sliding_result
export serialize_codim2_special_point, deserialize_codim2_special_point
export serialize_homoclinic_branch_result, deserialize_homoclinic_branch_result
export serialize_bifurcation_map_result, deserialize_bifurcation_map_result
export serialize_adaptive_map_result, deserialize_adaptive_map_result
export adaptive_map_summary

# Exports: visualization
export plot_brute_force, plot_lyapunov_diagram, plot_lyapunov_spectrum, plot_branches, plot_overlay, plot_basins, plot_bifurcation_map, plot_lyapunov_field, plot_codim2, plot_phase_portrait, plot_power_spectrum
export plot_overlay_heatmap, plot_panel_grid, plot_seed_pair_composite
export plot_mode_sequence_alignment

# Exports: data behind the plots
export branch_plot_traces, resolve_plot_params, branch_point_state, orbit_phase_alignment_shift
export phase_jump_break_indices, trace_breaks, codim2_curve_label, codim2_valid_runs

end # module
