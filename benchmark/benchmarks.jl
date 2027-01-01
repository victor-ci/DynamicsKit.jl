"""
Benchmark suite for comparing two versions of DynamicsKit with PkgBenchmark.

Run:

    julia --project=benchmark benchmark/benchmarks.jl
"""

using BenchmarkTools, DynamicsKit

const HENON = henon_map()
const ROSSLER = rossler_oscillator()
const SUITE = BenchmarkGroup()

const LINE = BruteForceConfig(param_min=0.0, param_max=1.4, param_steps=120, iterations=200, transient=100)
SUITE["sweep"] = @benchmarkable brute_force_diagram(HENON, LINE)

const PLANE = BifurcationMapConfig(a_min=0.0, a_max=1.4, a_steps=50, b_min=0.0, b_max=0.3, b_steps=50,
                                   a_index=1, b_index=2, base_params=[1.0, 0.3], max_period=16, iterations=200)
SUITE["two-parameter map"] = @benchmarkable bifurcation_map(HENON, PLANE)

const REFINED = adaptive_bifurcation_map(HENON, PLANE, AdaptiveMapConfig(total_budget=10_000, max_depth=3))
SUITE["convert a map for saving and back"] = @benchmarkable deserialize_adaptive_map_result(
    serialize_adaptive_map_result(REFINED))

SUITE["periodic orbits"] = @benchmarkable find_periodic_skeleton(
    HENON, 1:5, 1.2; n_initial=8, search_min=[-2.0, -1.0], search_max=[2.0, 1.0], params=[1.2])

const MAP_BRANCH = ContinuationConfig(p_min=0.0, p_max=1.4, dsmax=0.05)
SUITE["branch of a map"] = @benchmarkable continuation_branch(
    HENON, MAP_BRANCH; initial_point=[0.6, 0.2], params=[0.3])

const FLOW_BRANCH = ContinuationConfig(p_min=2.0, p_max=4.0, dsmax=0.05, param_index=3)
SUITE["branch of a differential equation"] = @benchmarkable continuation_branch(
    ROSSLER, FLOW_BRANCH; params=[0.2, 0.2, 2.5])

if abspath(PROGRAM_FILE) == @__FILE__
    results = run(SUITE; verbose=true)
    for (name, trial) in results
        println(rpad(name, 36), BenchmarkTools.prettytime(median(trial).time))
    end
end
