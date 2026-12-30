# DynamicsKit.jl

DynamicsKit.jl analyses the bifurcations and chaos of iterated maps and of differential equations with a Poincaré
section. It is written for research in nonlinear dynamics and for the design of circuits such as switching converters
and chaotic oscillators.

It combines three views of a system. Parameter sweeps show what the simulated system does. Continuation, built on
[BifurcationKit.jl](https://github.com/bifurcationkit/BifurcationKit.jl), follows periodic orbits even where they are
unstable. Robustness analyses show whether a result still holds when components have tolerances, drift with temperature
or add noise.

## Install

```julia
using Pkg
Pkg.add(["DynamicsKit", "Plots", "StaticArrays"])
```

Julia 1.11 or newer is needed. Start Julia with several threads, for example `julia --threads auto`: parameter sweeps,
maps and basins use all of them.

## Where to start

| Page | Read it to |
| :--- | :--- |
| [Getting started](getting-started.md) | compute a first bifurcation diagram and the branches behind it |
| [Your own system](your-own-system.md) | describe your map, differential equation or switching circuit |
| [Reading the results](reading-results.md) | know what a period, a multiplier or an exponent tells you |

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

Method guides with worked examples are still in the
[`docs` folder](https://github.com/victor-ci/DynamicsKit.jl/tree/main/docs) of the repository.

## Citing

Please cite the article that introduces the library,
[A Bifurcation-Based Design Procedure for Operationally Robust Chaos in the Vilnius
Oscillator](https://doi.org/10.3390/electronics0004707946), Electronics 16 (2027).
