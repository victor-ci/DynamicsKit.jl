"""
Overview of a boost converter with peak-current control (the figure of the README).

Left: simulated output voltage with the stable (thick) and unstable (thin) orbits of periods 1 to 6, and the largest
Lyapunov exponent. Right: period over reference current and slope compensation.

Run:

    julia --threads auto --project=. docs/examples/boost_converter_overview.jl
"""

using DynamicsKit, Plots, StaticArrays
using Logging: NullLogger, with_logger
using Plots.Measures: mm

const CONVERTER = boost_converter()
const START = [15.0, 0.8]
const COLORS = ["#1b6ca8", "#2a9d4e", "#d1495b", "#e08e1a", "#8e44ad", "#12a5a5"]
operating_point(Iref) = [Iref, 10.0, 20.0, 0.0]

function orbit(x, Iref, period)
    points = [SVector{2}(x)]
    while length(points) < period
        push!(points, CONVERTER.f(points[end], operating_point(Iref)))
    end
    return points
end

function lies_on(branch, found, Iref)
    branch.period == found.period || return false
    points = branch_points(branch)
    return any(zip(points, Iterators.drop(points, 1))) do (a, b)
        min(a.param, b.param) <= Iref <= max(a.param, b.param) &&
            any(x -> maximum(abs, x - SVector(a.x1, a.x2)) < 0.15, orbit(found.point, Iref, found.period))
    end
end

function periodic_branches()
    settings = ContinuationConfig(p_min=1.0, p_max=5.5, dsmax=0.02, max_steps=2000)
    branches = BranchResult[]
    for Iref in (1.5, 2.0, 2.5, 3.0, 3.5, 4.9, 5.2)
        params = operating_point(Iref)
        for found in find_periodic_skeleton(CONVERTER, 1:6, Iref; params,
                                            search_min=[5.0, 0.0], search_max=[45.0, Iref])
            any(branch -> lies_on(branch, found, Iref), branches) && continue
            push!(branches, continuation_branch(CONVERTER, settings, found.period; initial_point=found.point,
                                                params, trim_to_minimal_period=true))
        end
    end
    return branches
end

function plot_branch!(panel, branch)
    points = branch_points(branch)
    orbits = [orbit((p.x1, p.x2), p.param, branch.period) for p in points]
    for k in 1:branch.period, stable in (false, true)
        voltage = [p.stable == stable ? o[k][1] : NaN for (p, o) in zip(points, orbits)]
        plot!(panel, [p.param for p in points], voltage; color=COLORS[branch.period], lw=stable ? 3.5 : 1.2, label="")
    end
end

line = (param_min=1.0, param_max=5.5, param_steps=1400, fixed_params=operating_point(1.0), transient=1000)
sweep = brute_force_diagram(CONVERTER, BruteForceConfig(; line..., iterations=1130); initial_point=START)
exponents = lyapunov_diagram(CONVERTER, LyapunovConfig(; line..., iterations=4000); initial_point=START)
plane = BifurcationMapConfig(a_min=1.0, a_max=5.5, a_steps=450, a_index=1,
                             b_min=0.0, b_max=5000.0, b_steps=400, b_index=4,
                             base_params=operating_point(1.0), max_period=6, iterations=3000)
periods = bifurcation_map(CONVERTER, plane; initial_point=START)
branches = with_logger(periodic_branches, NullLogger())

default(grid=false, framestyle=:box, tickfontsize=11, guidefontsize=13, legendfontsize=11)
top = scatter(sweep.params, sweep.points[:, 1]; ms=0.6, msw=0, color=:gray35, alpha=0.35, label="",
              xlims=(1, 5.5), ylims=(12, 46), xformatter=_ -> "", legend=:topleft,
              left_margin=13mm, bottom_margin=-3mm)
foreach(branch -> plot_branch!(top, branch), sort(branches; by=b -> b.period, rev=true))
for period in 1:6
    plot!(top, [NaN], [NaN]; color=COLORS[period], lw=3.5, label="period $period")
end
bottom = plot(; xlims=(1, 5.5), yticks=-0.5:0.5:0.5, xlabel="reference current (A)", legend=false,
              left_margin=13mm, bottom_margin=8mm)
plot!(bottom, exponents.params, max.(exponents.exponents, 0); fillrange=0, lw=0, fillalpha=0.55, color=COLORS[3])
plot!(bottom, exponents.params, min.(exponents.exponents, 0); fillrange=0, lw=0, fillalpha=0.55, color=COLORS[1])
plot!(bottom, exponents.params, exponents.exponents; lw=0.7, color=:black)
for (panel, name) in ((top, "output voltage (V)"), (bottom, "exponent"))
    annotate!(panel, ((-0.125, 0.5), text(name, 13, :center, rotation=90)))
end
right = heatmap(periods.a_grid, periods.b_grid ./ 1000, permutedims(Float64.(periods.periodicity));
                color=cgrad(["#f1ede4"; COLORS], 7; categorical=true), clims=(-0.5, 6.5), colorbar=false,
                xlims=(1, 5.5), ylims=(0, 5), xlabel="reference current (A)", ylabel="slope compensation (A/ms)",
                left_margin=7mm, bottom_margin=8mm)
annotate!(right, 4.45, 1.9, text("chaos or\nlonger period", 12))

figure = plot(top, bottom, right; layout=@layout([[a{0.72h}; b] c{0.4w}]), size=(1150, 560), dpi=120,
              right_margin=3mm, top_margin=2mm)
savefig(figure, joinpath(@__DIR__, "..", "src", "assets", "boost-converter.png"))
