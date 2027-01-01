"""
Vilnius oscillator for ε = 0.2: sweep of the parameter a with the orbits of periods 1 and 2, as in
https://doi.org/10.3390/electronics12132861.

Run (about a minute on 4 threads):

    julia --threads auto --project=. docs/examples/vilnius_oscillator.jl
"""

using DynamicsKit, Plots
using Plots.Measures: mm

const OSCILLATOR = vilnius_oscillator()
const A = (param_min=0.05, param_max=0.6)
parameters(a) = [a, 30.0, 0.2]    # a, b, ε

sweep = brute_force_diagram(OSCILLATOR, BruteForceConfig(; A..., param_steps=300, iterations=360, transient=300,
                                                         fixed_params=parameters(0.3)))

settings = ContinuationConfig(p_min=A.param_min, p_max=A.param_max, dsmax=0.1)
stable_orbits = (1 => 0.1, 2 => 0.15)    # period => a value of a where it is stable
branches = [continuation_branch(OSCILLATOR, settings, period; params=parameters(a)) for (period, a) in stable_orbits]

figure = plot_overlay(sweep, branches; system=OSCILLATOR, params=parameters(0.3), title="", xlabel="a",
                      ylabel="x on the section", size=(1000, 600), margin=5mm)
savefig(figure, "vilnius-oscillator.png")
