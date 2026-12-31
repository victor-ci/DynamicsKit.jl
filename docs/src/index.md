# DynamicsKit.jl

DynamicsKit.jl shows how the behaviour of a nonlinear system changes with its parameters: where it is periodic, where
it is chaotic, and at which values the behaviour changes (the bifurcations). It works with iterated maps, differential
equations and switching circuits, and is written for research in nonlinear dynamics and for the design of circuits
such as switching converters and chaotic oscillators.

You can sweep a parameter to see what the system does, and follow its periodic orbits even where they are unstable.
Following an orbit in this way is called continuation and is built on
[BifurcationKit.jl](https://github.com/bifurcationkit/BifurcationKit.jl). For circuits you can also test whether a
result survives component tolerances, drift with temperature and noise.

## Install

```julia
using Pkg
Pkg.add(["DynamicsKit", "Plots", "StaticArrays"])
```

Julia 1.11 or newer is needed. Start Julia with several threads, for example `julia --threads auto`, to shorten large
computations.

## Where to start

| Page | Read it to |
| :--- | :--- |
| [Getting started](getting-started.md) | compute a first bifurcation diagram and the periodic orbits behind it |
| [Your own system](your-own-system.md) | describe your map, differential equation or switching circuit |
| [Reading the results](reading-results.md) | know what a period, a multiplier or an exponent tells you |
| [Robust chaos](robust-chaos.md) | check an interval for periodic windows and design a chaos source |
| [Component tolerances](tolerances.md) | find how many circuits work with real parts |
| [Drift](drift.md) | check whether circuits keep working as they warm up and age |
| [Noise](noise.md) | find how much clock jitter or circuit noise is acceptable |
| [Performance](performance.md) | shorten long computations |

## Find a function

| Question | Function |
| :--- | :--- |
| What does the system do as one parameter changes? | [`brute_force_diagram`](@ref) |
| Which period occurs where in a plane of two parameters? | [`bifurcation_map`](@ref) |
| Is the motion chaotic? | [`lyapunov_diagram`](@ref) |
| Which starting points lead to which attractor? | [`basins_of_attraction`](@ref) |
| Which periodic windows does an interval contain? | [`continuation_atlas`](@ref) |
| Where does a branch bifurcate, and in which way? | [`map_special_points`](@ref) |
| How does a bifurcation point move with a second parameter? | [`codim2_curve`](@ref) |
| Is an interval chaotic without periodic windows? | [`robust_chaos_certificate`](@ref) |
| How many circuits work with real component tolerances? | [`component_monte_carlo`](@ref), [`accepted_fraction`](@ref) |
| Does the circuit still work after heating or ageing? | [`component_drift`](@ref) |
| How much clock jitter or circuit noise is acceptable? | [`escape_rate`](@ref), [`acceptable_noise`](@ref) |
| Does a measured sequence of regimes agree with the model? | [`assimilate_mode_sequence`](@ref) |

The reference in the sidebar has all functions by topic.

Longer method guides with worked examples are in the [`docs`
folder](https://github.com/victor-ci/DynamicsKit.jl/tree/main/docs) of the repository.

## Citing

Please cite the article that introduces the library, [A Bifurcation-Based Design Procedure for Operationally Robust
Chaos in the Vilnius Oscillator](https://doi.org/10.3390/electronics0004707946), Electronics 16 (2027).
