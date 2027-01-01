# Your own system

This page shows how to describe your own system. It can be a map, which gives the next state from the present one, a
differential equation, or a switching circuit given as a sequence of linear circuits. You need only the section that
fits your system.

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
starts from the origin unless `initial_point` is given. Here the origin is a fixed point of the map, so another point
is needed. States of 500 or more are not drawn; raise `amplitude_cutoff` if yours are larger, for example voltages.

A sweep changes the first parameter, or the one chosen with `param_index`. If the system has parameters without
default values, give all values in `fixed_params`. The sweep replaces the value of the swept one.

## A differential equation

The analyses record the solution of a differential equation only where it crosses a chosen surface, the Poincaré
section. This gives a map from one crossing to the next. We take the Lorenz system with the section ``z = 165``,
crossed downwards:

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

`projection` lists the state variables that are kept at a crossing, and `template` gives the values of the others. The
section function must accept `t` and `integrator`, but its value may depend on the state only.

If an analysis fails, check these settings of [`PoincareSection`](@ref) and [`ContinuousODE`](@ref) first:

- **Section.** Every orbit of interest must cross it, and at a clear angle. A plane through the middle of the attractor
  is a good first try.
- **Direction.** Choose `:up` or `:down`, so that one turn gives one crossing.
- **`tspan_hint`.** Give a time a little above the longest one between two crossings, in the time unit of your
  equations. Crossings are lost if it is far too small, and sometimes also if it is far too large.

### Continuing the periodic orbit

```@example lorenz
settings = ContinuationConfig(p_min=150.0, p_max=170.0, ds=0.05, dsmax=0.05)
start = diagram.points[findlast(==(160.0), diagram.params), :]
branch = continuation_branch(lorenz, settings, 4; initial_point=start, params=[160.0])
plot_overlay(diagram, [branch]; title="", xlabel="ρ", ylabel="x on the section")
savefig("lorenz-branch.png"); nothing # hide
```

![The sweep with the period-4 branch](lorenz-branch.png)

At ``\rho = 166.06`` the branch turns back: the stable orbit meets an unstable one in a fold, and both disappear. The
sweep becomes chaotic at this value. This transition is the intermittent route to chaos of [Manneville and Pomeau
(1979)](https://doi.org/10.1016/0375-9601(79)90255-X).

The plot shows one of the four points of the orbit. The unstable orbit ends at ``\rho = 160`` only because the branch
was started there.

!!! tip "If the branch does not converge"
    Newton's method stops when the orbit closes to within `newton_tol`, by default `1e-10`. The integration must be
    more accurate than this limit, which the default `reltol` and `abstol` ensure. If you set them yourself, make them
    about a hundred times smaller than `newton_tol`, and not larger than `1e-8`. Smaller steps (`ds`, `dsmax`) keep
    the branch from jumping to another orbit.

### A circuit with a periodic drive

If your equations contain a drive ``\cos\omega t``, generate it with two extra states, because the analyses of
periodic orbits need equations that do not depend on time:

```math
\dot u = u - \omega w - u\,(u^2 + w^2), \qquad \dot w = w + \omega u - w\,(u^2 + w^2)
```

Started from ``u = 1`` and ``w = 0``, these states give ``u = \cos\omega t`` and ``w = \sin\omega t``. Use ``u`` as
the drive and take the section ``w = 0``, crossed upwards, which gives one point per period of the drive. If the
`projection` of the section leaves out ``u``, set ``u = 1`` in its `template`.

## A switching circuit

In every clock period a switching converter passes through the same sequence of linear circuits, called modes. Each
mode is an [`AffineModeSpec`](@ref) with the matrix ``A`` and the vector ``b`` of ``\dot x = A x + b`` and a duration.
[`switching_map`](@ref) turns the modes into a map from one clock pulse to the next.

The example is a boost converter whose switch turns off when the inductor current reaches a reference value. The state
is `[V, I]`, the output voltage and the inductor current. The parameters are the reference current, the supply voltage
and the load resistance:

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

Durations are limited to the clock period automatically, and the last mode lasts until the end of the period.

Because the function takes the component values, you can also simulate many such circuits with random values, as
described in [Component tolerances](tolerances.md).

This circuit is included as [`boost_converter`](@ref), together with [further converters](@ref api-systems).

## Running on several threads

When Julia runs with [several threads](@ref "Use all threads"), the analyses evaluate your equations for several
orbits at the same time. Apart from `du`, the function must therefore not change any array or variable defined outside
it. For example, this version of the Lorenz equations is not safe:

```julia
using LinearAlgebra

const A = [-10 10 0; 0 -1 0; 0 0 -8/3]
const products = zeros(3)    # shared by all threads

function unsafe_lorenz!(du, u, p, t)
    mul!(products, A, u)
    du[1] = products[1]
    du[2] = products[2] + u[1] * (p[1] - u[3])
    du[3] = products[3] + u[1] * u[2]
    return nothing
end
```

One thread can overwrite `products` while another still needs it. The results can then be wrong without any error
message. Keep intermediate values in local variables, as `lorenz!` does in the example above, or write them to `du`.
Arrays that are only read, such as `A`, are safe.

The same rule applies to every function you supply: the function of a map, the Poincaré section, and the matrices and
durations of a switching circuit.

To check your equations, run an analysis once with one thread and once with several. The results should agree.

## Use with DynamicalSystems.jl

After `using DynamicalSystemsBase`, [`to_dynamicalsystem`](@ref) converts a system for ChaosTools, Attractors and the
other packages of DynamicalSystems.jl.

Next: [how to read the results](reading-results.md).
