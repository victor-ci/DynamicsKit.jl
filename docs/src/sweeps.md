# Sweeps and two-parameter maps

A sweep simulates the system at many values of one parameter and records the motion on which it settles. A two-parameter
map does the same on a grid of two parameters. These are usually the first analyses of a new system.

## One parameter

The example is a boost converter with peak-current control. Its control parameter is the reference current at which the
switch opens:

```@example sweeps
using DynamicsKit, Plots

sys = boost_converter()
params = [1.0, 10.0, 20.0, 0.0]    # Iref (A), E (V), R (Ω), slope Sc (A/s)
start = [15.0, 0.8]                # output voltage (V), inductor current (A)

sweep = BruteForceConfig(param_min=1.0, param_max=5.5, param_steps=600,
                         iterations=340, transient=300, fixed_params=params)
diagram = brute_force_diagram(sys, sweep; initial_point=start)
plot_brute_force(diagram; title="", xlabel="reference current (A)",
                 ylabel="output voltage (V)")
savefig("sweeps-boost.png"); nothing # hide
```

![Output voltage of the boost converter against the reference current](sweeps-boost.png)

The diagram shows the output voltage at the start of each clock period. Up to 1.7 A it repeats in every period, which is
the normal operation. Then the period doubles several times, and above about 2.7 A the converter is chaotic. From about
4.8 A there is a window with a period of three clock cycles.

## Two parameters

Slope compensation lowers the current reference steadily during each clock period. This moves the period doubling to
higher currents. [`bifurcation_map`](@ref) shows by how much. It detects the period at each point of a grid of two
parameters:

```@example sweeps
plane = BifurcationMapConfig(a_min=1.0, a_max=4.0, a_steps=150, a_index=1,
                             b_min=0.0, b_max=4000.0, b_steps=100, b_index=4,
                             base_params=params, max_period=8, iterations=600)
periods = bifurcation_map(sys, plane; initial_point=start)
plot_bifurcation_map(periods; title="", xlabel="reference current (A)",
                     ylabel="slope compensation (A/s)")
savefig("sweeps-map.png"); nothing # hide
```

![Period of the boost converter over reference current and slope compensation](sweeps-map.png)

The converter runs in period 1 to the left of the first boundary. With a slope of 4000 A/s this region reaches
about 3.6 A.

Period `0` means that no period up to `max_period` was found. Here the orbits are chaotic or have a longer period. In
other systems they can also have diverged, and [`bifurcation_map_kernel`](@ref) returns a status that tells these cases
apart.

## Fewer simulations

Most points of such a map lie inside a region where nothing changes. [`adaptive_bifurcation_map`](@ref) starts from a
coarse grid and adds points only where neighbours differ:

```@example sweeps
coarse = BifurcationMapConfig(a_min=1.0, a_max=4.0, a_steps=24, a_index=1,
                              b_min=0.0, b_max=4000.0, b_steps=16, b_index=4,
                              base_params=params, max_period=8, iterations=600)
refined = adaptive_bifurcation_map(sys, coarse,
                                   AdaptiveMapConfig(total_budget=10_000, max_depth=4);
                                   initial_point=start)
summary = adaptive_map_summary(refined)
println(summary.budget_used, " points instead of ", (24 * 16 + 1) * (16 * 16 + 1))
```

With four refinements the cells at the boundaries are 16 times smaller than in the coarse grid. If
`summary.budget_exhausted` is `true`, the limit `total_budget` was reached first and some boundaries are coarser. A
narrow region inside a coarse cell is missed if all corners and the centre of the cell show the same period.

## Settings that matter

- **`transient` and `iterations`.** `iterations` is the total number, and the first `transient` of them are discarded. A
  two-parameter map has no `transient` setting and uses most of its `iterations` to settle. Near a bifurcation the
  system settles slowly. If a boundary moves when you double these values, they were too small.
- **`initial_point`.** Every parameter value starts from the same point, so a sweep shows one attractor, the motion
  reached from there. Where several exist, compute the [basins of attraction](coexistence.md).
- **`reuse_neighbor_seeds`** starts each point of a map from the final state of its neighbour. The map then follows one
  attractor as long as it exists, and the result depends on the direction in which the grid is traversed.
- **`precision`** decides how closely an orbit must return to count as periodic. A large value turns weak chaos into a
  false period.

## Limits

A sweep cannot show unstable orbits, and it misses windows that are narrower than the parameter step. To follow an orbit
past its loss of stability, use [continuation](continuation.md). To search an interval for windows, use the
[atlas](atlas.md). Running large maps on several threads or on a GPU is covered in [Performance](performance.md). All
functions and settings are in the [reference](@ref api-sweeps).
