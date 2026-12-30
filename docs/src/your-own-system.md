# Your own system

A system is a map, a differential equation with a Poincaré section, or a switching circuit described by its modes.
All analyses accept any of them unless their reference says otherwise.

## A map

A [`DiscreteMap`](@ref) needs a function that takes the state and the parameter vector and returns the next state as an
`SVector`:

```@example logistic
using DynamicsKit, Plots, StaticArrays

logistic_step(x, p) = SVector(p[1] * x[1] * (1 - x[1]))
logistic = DiscreteMap(logistic_step, 1, [:r], "Logistic map")

sweep = BruteForceConfig(param_min=2.8, param_max=4.0)
diagram = brute_force_diagram(logistic, sweep; initial_point=[0.4])
plot_brute_force(diagram; title="", xlabel="r", ylabel="x")
savefig("logistic-sweep.png"); nothing # hide
```

![Bifurcation diagram of the logistic map](logistic-sweep.png)

The remaining arguments are the number of state variables, the names of the parameters and a label. The sweep of a map
starts from the origin unless `initial_point` is given. Here the origin is a fixed point of the map, so another point is
needed.

A sweep changes the first parameter or the one chosen with `param_index`. The other values come from `fixed_params`, a
full parameter vector in which the entry of the swept parameter is replaced. Entries that are `NaN` or missing at
the end of the vector are taken from the `default_params` of the system. An error names the parameters that have no
default either.

## A differential equation

Continuous time is reduced to a map of successive crossings of a surface, the Poincaré section. We take the Lorenz
system with the section ``z = 165``, crossed downwards:

```@example lorenz
using DynamicsKit, Plots

function lorenz!(du, u, p, t)
    x, y, z = u
    du[1] = 10 * (y - x)
    du[2] = x * (p[1] - z) - y
    du[3] = x * y - 8 / 3 * z
    return nothing
end

section = PoincareSection((u, t, integrator) -> u[3] - 165;
    direction=:down,
    projection=[1, 2],
    template=[0.0, 0.0, 165.0],
)
lorenz = ContinuousODE(lorenz!, 3, section, [:ρ], "Lorenz system";
    tspan_hint=1.0,
    default_initial_state=[10.0, 10.0, 165.0],
    default_params=[160.0],
)

sweep = BruteForceConfig(param_min=150.0, param_max=170.0, param_steps=200,
                         iterations=200, transient=120)
diagram = brute_force_diagram(lorenz, sweep)
plot_brute_force(diagram; title="", xlabel="ρ", ylabel="x on the section")
savefig("lorenz-sweep.png"); nothing # hide
```

![Bifurcation diagram of the Lorenz system](lorenz-sweep.png)

Periods count crossings of the section. For ``\rho`` between 154.4 and 166 the orbit closes after four crossings, so it
has period 4. Below that interval two mirror-image orbits coexist, and the sweep shows one or the other. Above it the
motion is chaotic.

Three choices in [`PoincareSection`](@ref) and [`ContinuousODE`](@ref) decide whether such an analysis works:

- **Section.** Every orbit of interest must cross it, and at a clear angle. A plane through the middle of the attractor
  is a good first try. The surface may depend on the state only.
- **Direction.** Choose `:up` or `:down`, so that one turn gives one crossing.
- **`tspan_hint`.** Give a time a little above the longest one between two crossings, in the time unit of your
  equations. Time limits are derived from it. If it is far too small, crossings are lost. If it is far too large, the
  first crossings of a very fast system can be skipped.

The analyses of periodic orbits assume that the right-hand side does not depend on time. Replace a drive
``\cos\omega t`` by a state ``u`` with a second state ``w``:

```math
\dot u = u - \omega w - u\,(u^2 + w^2), \qquad \dot w = w + \omega u - w\,(u^2 + w^2)
```

Their stable solution is ``u = \cos\omega t``, ``w = \sin\omega t``. The section ``w = 0``, crossed upwards, then gives
one point per period of the drive. Start with ``u = 1`` and ``w = 0``, because the drive stays zero from ``u = w = 0``.
If `projection` leaves out ``u``, set ``u = 1`` in the `template` as well.

### Continuing the periodic orbit

```@example lorenz
settings = ContinuationConfig(p_min=150.0, p_max=170.0, ds=0.05, dsmax=0.05,
                              newton_tol=1e-8, ode_jacobian_method=:variational)
start = diagram.points[findlast(==(160.0), diagram.params), :]
branch = continuation_branch(lorenz, settings, 4; initial_point=start, params=[160.0],
                             reltol=1e-12, abstol=1e-12)
plot_overlay(diagram, [branch]; title="", xlabel="ρ", ylabel="x on the section")
savefig("lorenz-branch.png"); nothing # hide
```

![The sweep with the period-4 branch](lorenz-branch.png)

At ``\rho = 166.06`` the branch turns back: the stable orbit meets an unstable one in a fold, and both disappear. The
sweep becomes chaotic at this value. This transition is the intermittent route to chaos of [Manneville and Pomeau
(1979)](https://doi.org/10.1016/0375-9601(79)90255-X). Below 154.4 the orbit is unstable, and the sweep shows one of the
two mirror-image orbits.

The plot shows one of the four points of the orbit. The branch is followed from ``\rho = 160`` in both directions, and
each part stays on its side of this value. The unstable orbit beyond the fold is therefore drawn only down
to ``\rho = 160``.

!!! tip "If a flow does not converge"
    Newton's method stops when the orbit closes to within `newton_tol`, by default `1e-10`. This limit must stay well
    above the error of the integration, whose tolerances are `1e-8` by default. The example therefore sets `reltol` and
    `abstol` to `1e-12` and `newton_tol` to `1e-8`. Smaller steps (`ds`, `dsmax`) keep the branch from jumping to
    another orbit.

## A switching circuit

In every clock period a switching converter passes through the same sequence of linear circuits, called modes. Each mode
is an [`AffineModeSpec`](@ref) with the matrix ``A`` and the vector ``b`` of ``\dot x = A x + b`` and a duration.
[`switching_map`](@ref) turns the modes into a map from one clock pulse to the next. In this boost converter the switch
turns off when the inductor current reaches the reference:

```@example boost
using DynamicsKit, Plots, StaticArrays

function boost(parts)
    (; L, C) = parts
    source(p) = SVector(0.0, p[2] / L)
    A_on(p) = @SMatrix [-1/(p[3]*C) 0.0; 0.0 0.0]
    A_off(p) = @SMatrix [-1/(p[3]*C) 1/C; -1/L 0.0]
    time_to_reference(x, p) = (p[1] - x[2]) * L / p[2]

    modes = (AffineModeSpec(A_on, source; duration=time_to_reference),
             AffineModeSpec(A_off, source))
    circuit = SwitchingCircuitDescription(modes, 100e-6;
        param_names=[:Iref, :E, :R], name="Boost converter", state_dim=2)
    return switching_map(circuit)
end

converter = boost((L=1e-3, C=12e-6))
sweep = BruteForceConfig(param_min=1.0, param_max=5.5, fixed_params=[1.0, 10.0, 20.0])
diagram = brute_force_diagram(converter, sweep; initial_point=[17.0, 1.0])
plot_brute_force(diagram; title="", xlabel="reference current (A)",
                 ylabel="output voltage (V)")
savefig("boost-sweep.png"); nothing # hide
```

![Bifurcation diagram of a boost converter](boost-sweep.png)

The state is `[V, I]`, output voltage and inductor current at the start of a clock period. Durations are limited to
the clock period automatically, and the last mode lasts until the end of the period.

[`component_monte_carlo`](@ref) simulates many such circuits, with component values drawn at random from their
tolerances. It needs a function that returns the system and its parameters, here `parts -> (boost(parts), [1.5, 10.0,
20.0])`, and for a map also `initial_points`.

This circuit is included as [`boost_converter`](@ref), together with [further converters](@ref api-systems).

## Use with DynamicalSystems.jl

After `using DynamicalSystemsBase`, [`to_dynamicalsystem`](@ref) converts a system for ChaosTools, Attractors and the
other packages of DynamicalSystems.jl.

Next: [how to read the results](reading-results.md).
