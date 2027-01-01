# Continuation of periodic orbits

Continuation solves for a periodic orbit and follows it step by step through the parameter range, even after the orbit
has become unstable and has disappeared from a sweep. The curve that it traces is called a branch.

## Branches of a differential equation

The Rössler system goes through a series of period doublings as its parameter ``c`` increases. For a differential
equation the library follows the points where the orbit crosses a chosen surface, the [Poincaré
section](your-own-system.md#A-differential-equation):

```@example continuation
using DynamicsKit, Plots

sys = rossler_oscillator()
params = [0.2, 0.2, 2.5]    # a, b, c
sweep = BruteForceConfig(param_min=2.0, param_max=5.7, param_steps=300, param_index=3,
                         fixed_params=params, iterations=200, transient=100)
diagram = brute_force_diagram(sys, sweep)
last_crossing(c) = diagram.points[findlast(<=(c), diagram.params), :]

settings = ContinuationConfig(p_min=2.0, p_max=5.7, param_index=3, dsmax=0.05)
period1 = continuation_branch(sys, settings, 1; initial_point=last_crossing(2.5), params)
flip = only(map_special_points(sys, period1, params))
println(flip.kind, " at c = ", round(flip.param; digits=4))
```

Each branch needs a starting point near its orbit. Here the sweep provides it: at ``c = 2.5`` it has settled on the
period-1 orbit. This orbit loses its stability in a period doubling (`:pd`).

The second branch starts from the sweep at ``c = 3.5``, where the orbit has period 2. At the period doubling this branch
meets the period-1 orbit, and `trim_to_minimal_period` removes the points that belong to the latter:

```@example continuation
period2 = continuation_branch(sys, settings, 2; initial_point=last_crossing(3.5),
                              params=[0.2, 0.2, 3.5], trim_to_minimal_period=true)
plot_overlay(diagram, [period1, period2]; system=sys, params, title="",
             xlabel="c", ylabel="x at the section")
savefig("continuation-rossler.png"); nothing # hide
```

![Sweep of the Rössler system with the period-1 and period-2 branches](continuation-rossler.png)

The stable parts of the branches lie on the points of the sweep. The unstable parts run through the chaotic region.

If you have no starting point, [`find_periodic_skeleton`](@ref) searches for orbits of given periods at one parameter
value, unstable ones included. To find orbits over a whole interval, use the [atlas](atlas.md).

## Checking a branch

[`continuation_branch_diagnostics`](@ref) computes every orbit again and measures how well it closes:

```@example continuation
check = continuation_branch_diagnostics(sys, period1, params)
println("status: ", check["status"])
println("largest residual: ", round(check["maxResidualNorm"]; sigdigits=1))
println("stable points: ", check["stableCount"], " of ", check["pointCount"])
```

The residual is the distance between an orbit point and its return. It should be small compared with the orbit. The
status becomes `warning` if it exceeds `1e-6`.

## A second method

[`continuation_orbit_collocation`](@ref) solves for the complete orbit and its period at once. It does not use a
section, which makes it an independent check:

```@example continuation
orbits = continuation_orbit_collocation(sys, CollocationConfig(continuation=settings);
                                        params)
shortest, longest = extrema(orbit_branch_periods(orbits))
println("one turn takes ", round(shortest; digits=3), " to ", round(longest; digits=3),
        " time units")
```

The method also helps where orbits are so unstable that an integration over one period loses accuracy. Choose `params`
where the orbit is stable, because the computation starts from a simulated orbit.

## Settings that matter

- **`dsmax`** limits the step along the branch. Choose it small where the branch has folds or where you need an accurate
  plot.
- **`p_min` and `p_max`.** Choose units in which the parameter has values of ordinary size, for example kHz for a
  switching frequency.
- **`param_index`** is the position of the parameter in the vector. It is 1 by default.
- **`reseed`** lets a branch continue after a step that failed. See [`ReseedConfig`](@ref).
- **`on_error`** takes a function that receives a message if a branch of a differential equation ends early. Without it,
  the only sign is that the branch is shorter than the interval.

## Limits

- A branch shows one family of orbits. Other orbits of the same period can exist.
- Where a map switches between different equations, a branch can end at the switching boundary. See
  [Border collisions](nonsmooth.md).
- In a differential equation, a branch that rises almost vertically over a very small part of the interval can be cut
  there. Use a smaller `dsmax`, or `coarse_tol=0`.

Branches of maps and differential equations are computed with
[BifurcationKit.jl](https://github.com/bifurcationkit/BifurcationKit.jl). The two passes that make branches of
differential equations faster are explained in [Performance](performance.md). Orbits that connect equilibria or cycles
are covered in [Connecting orbits](@ref api-connecting-orbits). All functions and settings are in the
[reference](@ref api-continuation).
