# Basins of attraction and coexisting attractors

The same system with the same parameters can settle on different motions, depending on where it starts. The set of
starting points that lead to one attractor is its basin of attraction. For a circuit, a second attractor means that
it may settle on the wrong motion.

## Which starting point leads where

The Ikeda map describes light in an optical resonator. At the parameter value used here, a stable fixed point coexists
with a chaotic attractor:

```@example coexistence
using DynamicsKit, Plots

sys = ikeda_map()
params = [0.9, 0.4, 6.0]    # u, a, b
grid = BasinsConfig(bif_param=0.9, fixed_params=params, max_period=8, iterations=2000,
                    x_min=-2.0, x_max=6.0, x_steps=300,
                    y_min=-4.0, y_max=6.0, y_steps=300)
basins = basins_of_attraction(sys, grid)
plot_basins(basins; title="", xlabel="x", ylabel="y")
savefig("coexistence-basins.png"); nothing # hide
```

![Basins of attraction of the Ikeda map](coexistence-basins.png)

Each starting point is coloured by the period of the motion it leads to: `1` is the fixed point, and `0` the
chaotic attractor. A sweep from a starting point near the origin would show only the chaos.

The colours show periods, so two attractors with the same period look alike. The next section separates them.

## How likely each orbit is

[`branch_reachability`](@ref) starts from such a grid at several parameter values and finds out which of the given
branches each point reaches:

```@example coexistence
orbit = only(filter(found -> found.stable,
                    find_periodic_skeleton(sys, [1], 0.9; params,
                                           search_min=[-5.0, -5.0], search_max=[6.0, 6.0])))
branch = continuation_branch(sys, ContinuationConfig(p_min=0.72, p_max=0.99, dsmax=0.02), 1;
                             initial_point=orbit.point, params)
grid = BranchReachabilityConfig(param_samples=0.75:0.05:0.95, base_params=params,
                                max_period=8, iterations=2000,
                                x_min=-2.0, x_max=6.0, x_steps=60,
                                y_min=-4.0, y_max=6.0, y_steps=60)
for sample in branch_reachability(sys, [branch], grid).samples
    shares = reachability_category_fractions(sample)
    println("u = ", sample.param, ": fixed point ", round(100 * shares.matched; digits=1),
            " %, chaos ", round(100 * shares.aperiodic; digits=1), " %")
end
```

The basin of the fixed point grows with ``u``. At ``u = 0.95`` all tested starting points lead to the fixed point, and
none reaches a chaotic attractor.

Each starting point falls into one of seven categories, listed at [`BranchReachabilitySample`](@ref). Two of them show
that a branch may be missing. For `outside_coverage`, none of the branches has the period of the final orbit at this
parameter value. For `unmatched`, a branch has this period, but the orbit does not lie on it.

The shares depend on the region that you choose. Read them as probabilities only if your system starts at random points
spread evenly over this region.

## Settings that matter

- **`iterations`.** Close to a basin boundary orbits take long to settle. If the picture changes with more iterations,
  it was not finished.
- **`x_index`, `y_index` and `ic_template`** choose the two varied state variables and the values of the others. For a
  system with more than two variables, the picture is a cut through the basins.
- **`divergence_cutoff`** marks orbits that leave this range as diverged (`-1`, black). It is off by default.
- **`match_tolerance`** is the largest distance at which a final orbit belongs to a branch.

## Limits

- A narrow basin can lie between the grid points.
- If a branch turns back at a fold, it has two orbits at the same parameter value, and the comparison can pick the
  unstable one. End the branch before the fold, as `p_min=0.72` does above.
- For a differential equation, the starting points are full states and the orbits are compared at the section.

[`branch_family_assignments`](@ref) groups branches that belong together, and [`branch_basin_assignments`](@ref) tells
which branches a sweep has reached. All functions and settings are in the [reference](@ref api-coexistence).
