# DynamicsKit.jl

[![Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://victor-ci.github.io/DynamicsKit.jl/stable/)
[![CI](https://github.com/victor-ci/DynamicsKit.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/victor-ci/DynamicsKit.jl/actions/workflows/CI.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21327845-blue.svg)](https://doi.org/10.5281/zenodo.21327845)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

DynamicsKit.jl shows how the behaviour of a nonlinear system changes with its parameters: where it is periodic, where it
is chaotic, and at which values the behaviour changes (the bifurcations). It works with iterated maps, differential
equations and switching circuits.

![Periodic orbits, Lyapunov exponent and two-parameter map of a boost converter](docs/src/assets/boost-converter.png)

A boost converter. Left: simulated output voltage (grey) with the stable (thick) and unstable (thin) orbits of period 1
to 6, and below it the Lyapunov exponent, which is positive (red) where the converter is chaotic. Right: the period when
slope compensation is added. The figure was drawn by the script
[`boost_converter_overview.jl`](docs/examples/boost_converter_overview.jl).

A few lines find the orbits at one current and follow them as the current changes:

```julia
using DynamicsKit, Plots

sys = boost_converter()
params = [2.5, 10.0, 20.0, 0.0]    # Iref (A), E (V), R (Ω), slope (A/s)
sweep = BruteForceConfig(param_min=1.0, param_max=5.5, param_steps=600,
                         iterations=330, transient=300, fixed_params=params)
diagram = brute_force_diagram(sys, sweep; initial_point=[15.0, 0.8])

orbits = find_periodic_skeleton(sys, 1:4, 2.5; params,
                                search_min=[5.0, 0.0], search_max=[45.0, 2.5])
settings = ContinuationConfig(p_min=1.0, p_max=5.5, dsmax=0.05)
branches = [continuation_branch(sys, settings, orbit.period; initial_point=orbit.point,
                                params, trim_to_minimal_period=true) for orbit in orbits]
plot_overlay(diagram, branches; system=sys, params, title="",
             xlabel="reference current (A)", ylabel="output voltage (V)")
```

A message "Failure to converge" means that a branch ended inside the range.

## Install

```julia
using Pkg
Pkg.add(["DynamicsKit", "Plots"])
```

Julia 1.11 or newer is needed.

## What it does

- [Sweeps and two-parameter maps](https://victor-ci.github.io/DynamicsKit.jl/stable/sweeps/), also on a GPU
- [Lyapunov exponents](https://victor-ci.github.io/DynamicsKit.jl/stable/lyapunov/), phase portraits and power spectra
- [Continuation](https://victor-ci.github.io/DynamicsKit.jl/stable/continuation/) of stable and unstable periodic orbits
- [Bifurcation points](https://victor-ci.github.io/DynamicsKit.jl/stable/bifurcation-points/) and their curves in two
  parameters
- [Border collisions, grazing and sliding](https://victor-ci.github.io/DynamicsKit.jl/stable/nonsmooth/) in systems that
  switch
- [Robust chaos](https://victor-ci.github.io/DynamicsKit.jl/stable/robust-chaos/): intervals without periodic windows
- [Component tolerances](https://victor-ci.github.io/DynamicsKit.jl/stable/tolerances/), drift and noise of real circuits

To begin, see [Getting started](https://victor-ci.github.io/DynamicsKit.jl/stable/getting-started/).

## Citing

If you use DynamicsKit.jl in your work, please cite:

> V. C. Iheanacho et al., "A Bifurcation-Based Design Procedure for Operationally Robust Chaos in the Vilnius
> Oscillator", *Electronics* **16**(1), 208 (2027).
> [doi:10.3390/electronics0004707946](https://doi.org/10.3390/electronics0004707946)

## Related

[DynamicsKitWorkbench.jl](https://github.com/victor-ci/DynamicsKitWorkbench.jl) is a graphical interface for this
library that runs in the browser. To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

[MIT](LICENSE) © Victor Iheanacho
