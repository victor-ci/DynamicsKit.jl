# Getting started

The Hénon map is a standard example of chaos:

```math
x_{n+1} = 1 + y_n - a x_n^2, \qquad y_{n+1} = b x_n
```

We compute its bifurcation diagram for ``b = 0.3`` and then the periodic orbits behind it, stable and unstable.

## A parameter sweep

```@example henon
using DynamicsKit, Plots

sys = henon_map()
sweep = BruteForceConfig(param_min=0.0, param_max=1.4, param_steps=600)
diagram = brute_force_diagram(sys, sweep)
plot_brute_force(diagram; title="", xlabel="a", ylabel="x")
savefig("henon-sweep.png"); nothing # hide
```

![Bifurcation diagram of the Hénon map](henon-sweep.png)

At each value of ``a`` the map is iterated from the same starting point. The first iterates are discarded as a
transient and the rest are drawn. One point means a fixed point and two points a period-2 orbit. Many scattered points
indicate chaos or a very long period.

Most analyses follow this pattern: a system, a configuration with the settings, and a result that can be plotted or
saved. The reference describes the settings, here [`BruteForceConfig`](@ref).

## The branch of fixed points

A sweep shows only attractors, which are the stable motions that the iteration settles on. Continuation follows the
fixed point itself, even after it has lost its stability. The curve that it traces is called a branch:

```@example henon
settings = ContinuationConfig(p_min=0.0, p_max=1.4, dsmax=0.02)
params = [0.2, 0.3]    # a and b; the branch starts at a = 0.2
period1 = continuation_branch(sys, settings; params)
flip = only(map_special_points(sys, period1, params))
(flip.kind, round(flip.param; digits=4))
```

The fixed point loses its stability in a period doubling (`:pd`, also called a flip) at ``a = 0.3675``. This is the
exact value ``3(1-b)^2/4`` for ``b = 0.3``.

## The period-2 orbit

A branch of higher period needs a starting point. [`find_periodic_skeleton`](@ref) searches for orbits of the requested
periods at one parameter value:

```@example henon
orbit = only(find_periodic_skeleton(sys, [2], 0.8; params=[0.8, 0.3]))
period2 = continuation_branch(sys, settings, 2;
                              initial_point=orbit.point, params=[0.8, 0.3])
plot_overlay(diagram, [period1, period2]; system=sys, params=[0.8, 0.3],
             title="", xlabel="a", ylabel="x")
savefig("henon-branches.png"); nothing # hide
```

![The sweep with the period-1 and period-2 branches](henon-branches.png)

The stable parts (blue) lie on the points of the sweep. The unstable parts (red) continue through the chaotic region,
where no simulation shows them. If a sweep and a stable branch disagree, see [Reading the results](reading-results.md).

## Saving

```julia
save_result("henon.jld2", diagram)
diagram = load_result("henon.jld2")
```

Next: [describe your own system](your-own-system.md).
