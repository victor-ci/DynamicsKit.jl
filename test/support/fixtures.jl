module TestFixtures

using DynamicsKit

export flip_oscillator, henon_atlas_payload, henon_two_cycle, radial_oscillator, with_temp_workbench_dirs

function henon_atlas_payload(; run_config=Dict{String, Any}(), payload=Dict{String, Any}())
    base_run_config = Dict{String, Any}(
        "analysisParams" => Dict{String, Any}("a" => 0.3),
        "bifurcationParam" => "a",
        "paramMin" => 0.0,
        "paramMax" => 0.35,
        "periods" => [1],
        "bfSteps" => 12,
        "bfIterations" => 120,
        "bfTransient" => 80,
        "ds" => 0.01,
        "dsmax" => 0.03,
        "dsmin" => 1e-6,
        "maxSteps" => 160,
        "newtonTol" => 1e-10,
        "newtonMaxIter" => 40,
        "atlasReconSteps" => 20,
        "atlasReconPrecision" => 1e-4,
        "atlasWindowMinSupport" => 2,
        "atlasSeedPointsPerWindow" => 4,
        "atlasCoverageThreshold" => 0.2,
        "atlasMaxRefinementDepth" => 1,
        "threaded" => false,
        "cacheSalt" => string(time_ns())
    )
    merge!(base_run_config, run_config)

    base_payload = Dict{String, Any}(
        "analysisType" => "atlas",
        "systemKey" => "henon",
        "systemOptions" => Dict{String, Any}(),
        "runConfig" => base_run_config
    )
    merge!(base_payload, payload)
    return base_payload
end

# One point of the period-2 orbit of the Hénon map at b = 0.3; `side = -1` gives the other one.
function henon_two_cycle(a, side=1)
    half_gap = sqrt(4a - 3 * 0.7^2) / 2a
    return (0.7 / 2a + side * half_gap, 0.3 * (0.7 / 2a - side * half_gap))
end

function radial_oscillator(; speed=1.0, direction=:up, level=0.0)
    function f!(du, u, p, t)
        μ = p[1]
        r2 = u[1]^2 + u[2]^2
        du[1] = speed * (u[2] + u[1] * (μ - r2))
        du[2] = speed * (-u[1] + u[2] * (μ - r2))
        nothing
    end

    section = PoincareSection(
        (u, t, integrator) -> u[2] - level;
        direction,
        projection=[1],
        template=[0.0, level]
    )

    ContinuousODE(
        f!, 2, section, [:μ], "Radial Oscillator";
        tspan_hint=8.0 / speed,
        default_initial_state=[1.0, 0.1],
        default_params=[0.25]
    )
end

# The period-1 orbit at y = z = 0 doubles its period at p = 0. The period-2 orbit has y^2 + z^2 = p on the section.
function flip_oscillator(; strength=0.1, damping=0.3)
    function f!(du, u, p, t)
        c, s, y, z = u
        du[1] = -s + c * (1 - c^2 - s^2)
        du[2] = c + s * (1 - c^2 - s^2)
        along = y^2 * (1 + c) / 2 + z^2 * (1 - c) / 2 + y * z * s
        growth = strength * (p[1] - along)
        growth /= sqrt(1 + growth^2)
        du[3] = -z / 2 + (growth * (1 + c) - damping * (1 - c)) / 2 * y + (growth + damping) * s / 2 * z
        du[4] = y / 2 + (growth + damping) * s / 2 * y + (growth * (1 - c) - damping * (1 + c)) / 2 * z
        nothing
    end
    section = PoincareSection((u, t, integrator) -> u[2]; direction=:up, projection=[1, 3, 4], template=zeros(4))
    return ContinuousODE(f!, 4, section, [:p], "Flip Oscillator"; tspan_hint=7.0)
end

function with_temp_workbench_dirs(f::Function)
    mktempdir() do temp_root
        sandbox_var = joinpath(temp_root, "var")
        sandbox_log_dir = joinpath(sandbox_var, "output", "workbench_logs")
        sandbox_result_dir = joinpath(sandbox_var, "output", "workbench_results")
        sandbox_cache_dir = joinpath(sandbox_var, "cache")
        sandbox_grid_cache_dir = joinpath(sandbox_cache_dir, "grid_results")
        paths = (
            root=temp_root,
            var=sandbox_var,
            logs=sandbox_log_dir,
            results=sandbox_result_dir,
            skeleton_cache=sandbox_cache_dir,
            grid_cache=sandbox_grid_cache_dir,
        )

        withenv(
            "BIFURCATIONEXPLORER_WORKBENCH_VAR_DIR" => sandbox_var,
            "BIFURCATIONEXPLORER_WORKBENCH_LOG_DIR" => sandbox_log_dir,
            "BIFURCATIONEXPLORER_WORKBENCH_RESULT_DIR" => sandbox_result_dir,
            "BIFURCATIONEXPLORER_WORKBENCH_SKELETON_CACHE_DIR" => sandbox_cache_dir,
            "BIFURCATIONEXPLORER_WORKBENCH_GRID_CACHE_DIR" => sandbox_grid_cache_dir,
        ) do
            f(paths)
        end
    end
end

end
