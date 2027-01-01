"""
Colpitts oscillator with the exponential transistor model: periods over its two capacitors, and a phase portrait.

Run (about a minute on 4 threads):

    julia --threads auto --project=. docs/examples/colpitts_oscillator.jl
"""

using DynamicsKit, Plots
using Plots.Measures: mm

const OSCILLATOR = colpitts_exponential_oscillator()
const PARAMS = [40e-9, 40e-9, 265.0, 1.95, 1.95]    # C1 (F), C2 (F), β, V1 (V), V2 (V)
const TOLERANCES = (reltol=1e-7, abstol=1e-7)

plane = BifurcationMapConfig(a_min=30e-9, a_max=55e-9, a_steps=100, a_index=1,
                             b_min=30e-9, b_max=60e-9, b_steps=100, b_index=2,
                             base_params=PARAMS, max_period=8, precision=1e-3, iterations=150)
periods = bifurcation_map(OSCILLATOR, plane; TOLERANCES...)
left = plot_bifurcation_map(periods; xscale=1e9, yscale=1e9, title="", xlabel="C1 (nF)", ylabel="C2 (nF)")

window = PhasePortraitConfig(time_stop=0.02, tail_fraction=0.1, poincare_crossings=0,
                             max_saved_points=200_000)
portrait = phase_portrait(OSCILLATOR, window; params=PARAMS, TOLERANCES...)
right = plot_phase_portrait(portrait; x_index=1, y_index=2, title="C1 = C2 = 40 nF", legend=false,
                            xlabel="voltage of C1 (V)", ylabel="voltage of C2 (V)")

savefig(plot(left, right; size=(1200, 480), margin=6mm), "colpitts-oscillator.png")
