# Reading the results

This page explains the numbers and labels that the analyses return, and how to check them before you rely on them.


## Sweep or continuation

| | Parameter sweep | Continuation |
| :--- | :--- | :--- |
| Shows | the stable motion (attractor) reached from one starting point | a periodic orbit, stable or not |
| Misses | other attractors, unstable orbits, windows narrower than the parameter step | orbits that no starting point led to |
| Is limited by | transient and number of iterations | convergence of Newton's method |

A window is a range of parameter values inside a chaotic region where the motion is periodic.

The two methods check each other, so it is worth using both. They agree where a stable branch lies on the points of
the sweep. If a stable branch has no sweep points on it, another attractor usually coexists, or the transient was too
short. Where the sweep shows points but no branch, either a branch is missing or the motion is not periodic.

## Period 0

A detected period is the smallest number of iterations, or of section crossings for a differential equation, after which
the orbit returns to itself to within `precision`. Period `0` means only that no such period was found up to
`max_period`. The reason is one of the following statuses. [`bifurcation_map_kernel`](@ref) returns them for a map of
two parameters, and the tolerance, drift and noise functions report them as `status`:

| Status | Meaning | What to do |
| :--- | :--- | :--- |
| `aperiodic_or_high_period` | chaos, quasiperiodic motion, a period above `max_period`, or an unfinished transient | compute a Lyapunov exponent, increase `max_period` or the transient |
| `diverged` | the state exceeded `divergence_cutoff`, which is off by default in most settings | try other starting points; if all diverge, there may be no attractor here |
| `insufficient_crossings` | the orbit did not cross the section often enough | check section, direction and `tspan_hint` |
| `integration_failed` | the solver stopped early, or the equations threw an error, for example the square root of a negative number | set a `divergence_cutoff`; pass a stiff `solver` from [`select_ode_solver`](@ref); check the equations |
| `steady_state` | the oscillation died out (reported by the tolerance, drift and noise functions) | check the operating point and the starting point |
| `invalid_state` | the state became `NaN` or infinite; a diverging map also gives this status if `divergence_cutoff` is off | set a `divergence_cutoff`, try other starting points, check the equations |

[`basins_of_attraction`](@ref) uses only two labels: `-1` for orbits that diverged and `0` for all other cases without
a period. For a differential equation set a `divergence_cutoff`, because a diverging orbit is usually labelled `0`
without it.

## Multipliers

Multipliers tell whether a periodic orbit is stable. Each one is the factor by which a small disturbance grows or
shrinks over one period of the orbit, so the disturbance dies out if all of them are smaller than 1 in magnitude. In
mathematical terms they are the eigenvalues of the derivative of the ``N``-fold map for an orbit of period ``N``. For a
differential equation the map is the Poincaré map, and they are also called Floquet multipliers. Every periodic orbit of
a differential equation also has a multiplier ``+1`` in the direction of motion, which is left out here.

| Multipliers | Meaning |
| :--- | :--- |
| all inside the unit circle | the orbit is stable |
| one passes ``-1`` | period doubling (flip) |
| one passes ``+1`` | usually a fold (saddle-node), where two orbits meet and disappear; in a symmetric system also a pitchfork, reported as `:fold` |
| a complex pair crosses the circle | Neimark-Sacker bifurcation, the start of quasiperiodic motion |

[`map_special_points`](@ref) locates these points on a branch. Multipliers describe only small disturbances. A stable
orbit can still have a small basin of attraction, so that a larger disturbance leads to another motion.

In a map or circuit that switches between different equations, an orbit can appear or change at the switching boundary
without any multiplier reaching the unit circle. [`border_collision_points`](@ref) looks for these border collisions.

## Lyapunov exponents

The largest Lyapunov exponent tells whether two neighbouring orbits move apart (positive) or together (negative), and
how fast.

For a map it is the natural logarithm of the growth factor, averaged over the iterations. For a differential equation,
[`lyapunov_diagram`](@ref) gives it per return to the section, while [`lyapunov_spectrum`](@ref) and, by default,
[`lyapunov_field`](@ref) give it per unit of time.

| Classification | Exponent | Meaning |
| :--- | :--- | :--- |
| `:chaotic_candidate` | above `neutral_tolerance` (0.001 by default) | chaos; if the exponent is very small, repeat with more iterations |
| `:quasiperiodic_neutral_candidate` | near zero | quasiperiodic motion or a point close to a bifurcation |
| `:periodic` | negative | a periodic orbit, possibly of a long period |
| `:unresolved` | no valid estimate | see the estimation status |

An exponent belongs to one parameter value, so a positive one does not exclude a periodic window right beside it. To
examine a whole interval, see [Robust chaos](robust-chaos.md).

## Before you rely on a result

1. Repeat it with a longer transient and more iterations.
2. Repeat it from other starting points, or compute the [basins of attraction](@ref api-coexistence).
3. Check how accurately the orbits of a branch close (their residuals) with [`continuation_branch_diagnostics`](@ref).
4. For a switching circuit, check the distance to the switching boundaries with [`switching_event_diagnostics`](@ref).
5. Record the versions of Julia and DynamicsKit, all parameters and settings, the starting point and the accuracy of
   the solver.
