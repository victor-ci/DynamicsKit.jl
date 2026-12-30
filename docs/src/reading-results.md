# Reading the results

## Sweep or continuation

| | Parameter sweep | Continuation |
| :--- | :--- | :--- |
| Shows | the attractor reached from one starting point | a periodic orbit, stable or not |
| Misses | other attractors, unstable orbits, windows narrower than the parameter step | orbits that no starting point led to |
| Is limited by | transient and number of iterations | convergence of Newton's method |

Use both. Where a stable branch lies on the points of the sweep, the two confirm each other. A stable branch without
sweep points usually means that another attractor coexists or that the transient was too short. Sweep points without a
branch mean that a branch is missing or that the motion is not periodic.

## Period 0

A detected period is the smallest number of steps after which the orbit returns to itself within the tolerance
`precision`. Period `0` means only that no such period was found up to `max_period`. The reason is one of these
statuses:

| Status | Meaning | What to do |
| :--- | :--- | :--- |
| `aperiodic_or_high_period` | chaos, quasiperiodic motion, a period above `max_period`, or an unfinished transient | compute a Lyapunov exponent, increase `max_period` or the transient |
| `diverged` | the state exceeded `divergence_cutoff`, which is off by default | try other starting points; if all diverge, there may be no attractor here |
| `insufficient_crossings` | a flow did not cross its section often enough, or the solver stopped early | check section, direction and `tspan_hint`; set a `divergence_cutoff`; pass a stiff `solver` from [`select_ode_solver`](@ref) |
| `integration_failed` | the equations threw an error, for example the square root of a negative number | check the equations |
| `invalid_state` | the state became `NaN` or infinite, in a map also by escaping while `divergence_cutoff` is off | set a `divergence_cutoff`, try other starting points, check the equations |

[`bifurcation_map`](@ref) returns only the period; the statuses are in the diagnostics of
[`bifurcation_map_kernel`](@ref). In a result of [`basins_of_attraction`](@ref) the label `-1` marks orbits that
diverged or became infinite, and `0` covers the other cases. For a flow set a `divergence_cutoff`: without it an
escaping orbit usually ends the integration and is labelled `0`.

## Multipliers

The (Floquet) multipliers of a period-``N`` orbit are the eigenvalues of the derivative of the ``N``-fold map. For a
flow the map is the Poincaré map.

| Multipliers | Meaning |
| :--- | :--- |
| all inside the unit circle | the orbit attracts its neighbourhood |
| one passes ``-1`` | period doubling (flip) |
| one passes ``+1`` | usually a fold (saddle-node), where two orbits meet and disappear; in a symmetric system also a pitchfork, reported as `:fold` |
| a complex pair crosses the circle | Neimark-Sacker bifurcation, the start of quasiperiodic motion on a torus |

[`map_special_points`](@ref) locates these points on a branch. A multiplier describes only small perturbations: a stable
orbit can have a small basin of attraction. In a map or circuit that switches between different equations, an orbit can
appear or change at the switching boundary without any multiplier reaching the unit circle.
[`border_collision_points`](@ref) looks for these border collisions.

## Lyapunov exponents

The largest exponent ``\lambda`` measures how fast neighbouring orbits separate, as a natural logarithm per iteration of
a map. For a flow, [`lyapunov_diagram`](@ref) counts per return to the section, while [`lyapunov_spectrum`](@ref) and,
by default, [`lyapunov_field`](@ref) count per unit of time.

| Classification | Exponent | Meaning |
| :--- | :--- | :--- |
| `:chaotic_candidate` | above the neutral tolerance | chaos, unless the transient was too short |
| `:quasiperiodic_neutral_candidate` | near zero | quasiperiodic motion or a point close to a bifurcation |
| `:periodic` | negative | a periodic orbit, possibly of a long period |
| `:unresolved` | no valid estimate | see the estimation status |

An exponent is an average over a finite orbit at one parameter value. A positive value does not exclude a periodic
window right beside it. [`robust_chaos_certificate`](@ref) examines a whole interval.

## Before you rely on a result

1. Repeat it with a longer transient and more iterations.
2. Repeat it from other starting points, or compute the [basins of attraction](@ref api-coexistence).
3. Check the residuals of a branch with [`continuation_branch_diagnostics`](@ref).
4. For a switching circuit that declares its `events`, as the built-in converters do, check the distance to the
   switching boundaries with [`switching_event_diagnostics`](@ref).
5. Record the versions of Julia and DynamicsKit, all parameters and settings, the starting point and the solver
   tolerances.
