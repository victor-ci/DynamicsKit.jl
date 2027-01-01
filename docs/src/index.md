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
| [Sweeps and two-parameter maps](sweeps.md) | see what the system does as parameters change |
| [Lyapunov exponents and spectra](lyapunov.md) | decide whether the motion is chaotic |
| [Continuation](continuation.md) | follow periodic orbits, stable or not |
| [Finding periodic windows](atlas.md) | search an interval for periodic motion |
| [Basins of attraction](coexistence.md) | find out which starting point leads where |
| [Bifurcation points](bifurcation-points.md) | locate bifurcations and follow them in two parameters |
| [Border collisions, grazing and sliding](nonsmooth.md) | analyse systems that switch |
| [Robust chaos](robust-chaos.md) | check an interval for periodic windows and design a chaos source |
| [Component tolerances](tolerances.md) | find how many circuits work with real parts |
| [Drift](drift.md) | check whether circuits keep working as they warm up and age |
| [Noise](noise.md) | find how much clock jitter or circuit noise is acceptable |
| [Performance](performance.md) | shorten long computations |
| [Built-in systems](systems.md) | pick a ready-made map, converter or oscillator |
| [Validation](validation.md) | see how the results are checked |

## Find a function

| Question | Function |
| :--- | :--- |
| What does the system do as one parameter changes? | [`brute_force_diagram`](@ref) |
| Where in a plane of two parameters does each period occur? | [`bifurcation_map`](@ref) |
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

The reference in the sidebar has all functions by topic. It also covers orbits that [connect equilibria or
cycles](@ref api-connecting-orbits) and the [comparison with measurements](@ref api-measurements).

## Complete scripts

Longer studies are available as scripts in
[`docs/examples`](https://github.com/victor-ci/DynamicsKit.jl/tree/main/docs/examples):

| Script | Study |
| :--- | :--- |
| `atlas_continuation.jl` | periodic orbits of a boost converter between 1 and 3 A |
| `boost_converter_overview.jl` | orbits, Lyapunov exponent and two-parameter map of a boost converter (figure of the README) |
| `colpitts_map_and_phase_portrait.jl` | two-parameter map and phase portrait of a Colpitts oscillator |
| `vilnius_oscillator_reference_figures.jl` | published bifurcation diagrams of the Vilnius oscillator |
| `component_drift.jl` | oscillator between 0 and 60 °C, converter with an ageing capacitor |
| `cycle_noise.jl` | boost converter with clock jitter and a noisy reference |
| `circuit_noise.jl` | Vilnius oscillator with amplifier noise |
| `henon_complete.jl` | Hénon map from the sweep to the periodic orbits |
| `lyapunov_diagnostics.jl` | Lyapunov exponents of a map and of a differential equation |

## Citing

If you use DynamicsKit.jl in your work, please cite:

> V. C. Iheanacho et al., "A Bifurcation-Based Design Procedure for Operationally Robust Chaos in the Vilnius
> Oscillator", *Electronics* **16**(1), 208 (2027).
> [doi:10.3390/electronics0004707946](https://doi.org/10.3390/electronics0004707946)
