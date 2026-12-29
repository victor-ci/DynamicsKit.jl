using Test
using DynamicsKit
using Aqua
using StaticArrays
using LinearAlgebra

include("support/fixtures.jl")
using .TestFixtures

const ALL_TEST_FILES = [
    "test_quality.jl",
    "test_systems.jl",
    "test_parameter_mapping.jl",
    "test_result_accessors_contract.jl",
    "test_kernels_contract.jl",
    "test_cache_hook_contract.jl",
    "test_public_api_promotions.jl",
    "test_brute_force.jl",
    "test_lyapunov.jl",
    "test_lyapunov_spectrum.jl",
    "test_codim2.jl",
    "test_spectrum.jl",
    "test_continuation.jl",
    "test_collocation.jl",
    "test_homoclinic.jl",
    "test_map_special_points.jl",
    "test_border_collision.jl",
    "test_filippov.jl",
    "test_branch_families.jl",
    "test_branch_reachability.jl",
    "test_tolerance_fields.jl",
    "test_component_tolerance.jl",
    "test_widest_tolerance.jl",
    "test_component_drift.jl",
    "test_cycle_noise.jl",
    "test_circuit_noise.jl",
    "test_mode_assimilation.jl",
    "test_hardware_acceptance.jl",
    "test_skeleton.jl",
    "test_atlas.jl",
    "test_adaptive_map.jl",
    "test_basins_map_refine.jl",
    "test_robust_chaos.jl",
    "test_chaos_design.jl",
    "test_switching_map.jl",
    "test_gpu_backend.jl",
    "test_gpu_continuous.jl",
    "test_gpu_extensions.jl",
    "test_dynamicalsystems_crossvalidation.jl",
]

const TEST_TARGETS = Dict(
    "compile" => String[],
    "quality" => ["test_quality.jl"],
    "dynamicalsystems" => ["test_dynamicalsystems_crossvalidation.jl"],
    "systems" => ["test_systems.jl"],
    "parameter-mapping" => ["test_parameter_mapping.jl"],
    "parameter_mapping" => ["test_parameter_mapping.jl"],
    "accessors-contract" => ["test_result_accessors_contract.jl"],
    "accessors_contract" => ["test_result_accessors_contract.jl"],
    "kernels-contract" => ["test_kernels_contract.jl"],
    "kernels_contract" => ["test_kernels_contract.jl"],
    "cache-hook" => ["test_cache_hook_contract.jl"],
    "cache_hook" => ["test_cache_hook_contract.jl"],
    "public-api" => ["test_public_api_promotions.jl"],
    "public_api" => ["test_public_api_promotions.jl"],
    "brute-force" => ["test_brute_force.jl"],
    "brute_force" => ["test_brute_force.jl"],
    "lyapunov" => ["test_lyapunov.jl"],
    "lyapunov-spectrum" => ["test_lyapunov_spectrum.jl"],
    "lyapunov_spectrum" => ["test_lyapunov_spectrum.jl"],
    "codim2" => ["test_codim2.jl"],
    "spectrum" => ["test_spectrum.jl"],
    "continuation" => ["test_continuation.jl"],
    "collocation" => ["test_collocation.jl"],
    "homoclinic" => ["test_homoclinic.jl"],
    "map-special-points" => ["test_map_special_points.jl"],
    "map_special_points" => ["test_map_special_points.jl"],
    "border-collision" => ["test_border_collision.jl"],
    "border_collision" => ["test_border_collision.jl"],
    "filippov" => ["test_filippov.jl"],
    "branch-families" => ["test_branch_families.jl"],
    "branch_families" => ["test_branch_families.jl"],
    "branch-reachability" => ["test_branch_reachability.jl"],
    "branch_reachability" => ["test_branch_reachability.jl"],
    "tolerance-fields" => ["test_tolerance_fields.jl"],
    "tolerance_fields" => ["test_tolerance_fields.jl"],
    "component-tolerance" => ["test_component_tolerance.jl"],
    "component_tolerance" => ["test_component_tolerance.jl"],
    "widest-tolerance" => ["test_widest_tolerance.jl"],
    "widest_tolerance" => ["test_widest_tolerance.jl"],
    "component-drift" => ["test_component_drift.jl"],
    "component_drift" => ["test_component_drift.jl"],
    "cycle-noise" => ["test_cycle_noise.jl"],
    "cycle_noise" => ["test_cycle_noise.jl"],
    "circuit-noise" => ["test_circuit_noise.jl"],
    "circuit_noise" => ["test_circuit_noise.jl"],
    "mode-assimilation" => ["test_mode_assimilation.jl"],
    "mode_assimilation" => ["test_mode_assimilation.jl"],
    "hardware-acceptance" => ["test_hardware_acceptance.jl"],
    "hardware_acceptance" => ["test_hardware_acceptance.jl"],
    "skeleton" => ["test_skeleton.jl"],
    "atlas" => ["test_atlas.jl"],
    "adaptive-map" => ["test_adaptive_map.jl"],
    "adaptive_map" => ["test_adaptive_map.jl"],
    "basins-map-refine" => ["test_basins_map_refine.jl"],
    "basins_map_refine" => ["test_basins_map_refine.jl"],
    "robust-chaos" => ["test_robust_chaos.jl"],
    "robust_chaos" => ["test_robust_chaos.jl"],
    "chaos-design" => ["test_chaos_design.jl"],
    "chaos_design" => ["test_chaos_design.jl"],
    "switching-map" => ["test_switching_map.jl"],
    "switching_map" => ["test_switching_map.jl"],
    "gpu-backend" => ["test_gpu_backend.jl"],
    "gpu_backend" => ["test_gpu_backend.jl"],
    "gpu-continuous" => ["test_gpu_continuous.jl"],
    "gpu_continuous" => ["test_gpu_continuous.jl"],
    "gpu-extensions" => ["test_gpu_extensions.jl"],
    "gpu_extensions" => ["test_gpu_extensions.jl"],
    "gpu" => ["test_gpu_backend.jl", "test_gpu_continuous.jl", "test_gpu_extensions.jl"],
)

# Groups that run in parallel in CI, balanced by duration.
const CI_GROUPS = [
    ["test_codim2.jl", "test_component_tolerance.jl"],
    ["test_circuit_noise.jl", "test_cycle_noise.jl", "test_component_drift.jl", "test_widest_tolerance.jl",
     "test_border_collision.jl"],
    ["test_continuation.jl", "test_collocation.jl", "test_homoclinic.jl", "test_robust_chaos.jl", "test_atlas.jl",
     "test_switching_map.jl"],
]
push!(CI_GROUPS, setdiff(ALL_TEST_FILES, CI_GROUPS...))
@assert length(CI_GROUPS) == 4 "CI_GROUPS must match the group matrix in .github/workflows/CI.yml."
for (i, files) in enumerate(CI_GROUPS)
    TEST_TARGETS["ci-$i"] = files
end

function _selected_test_files(args)
    isempty(args) && return copy(ALL_TEST_FILES)
    selected = String[]
    for arg in args
        if arg in ("all", "full")
            return copy(ALL_TEST_FILES)
        end
        key = lowercase(String(arg))
        if !haskey(TEST_TARGETS, key)
            valid = join(sort(collect(keys(TEST_TARGETS))), ", ")
            error("Unknown test target '$arg'. Valid targets: $valid")
        end
        append!(selected, TEST_TARGETS[key])
    end
    return unique!(selected)
end

@testset verbose = true "DynamicsKit" begin
    for file in _selected_test_files(ARGS)
        @testset "$file" begin
            include(file)
        end
    end
end
