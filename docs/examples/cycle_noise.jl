# Clock jitter and current-reference noise in a peak-current boost converter (runs in under a minute on 8 threads).
#
# The noise levels are assumed. Replace them with the clock jitter and the current-reference noise of
# your circuit.
#
# Run from the repository root: julia -t auto --project=. docs/examples/cycle_noise.jl

using DynamicsKit
using Plots
using Printf

converter = boost_converter(clock_parameter=true)
operating_point(Iref, slope) = [Iref, 10.0, 20.0, slope, 100e-6]    # Iref (A), E (V), R (Ω), Sc (A/s), T (s)
start = [15.0, 0.8]

# 1. Deviation of the output voltage from the period-1 orbit with 0.1 % clock jitter, just before the first
#    period doubling. Slope compensation moves the converter away from the period doubling and reduces this deviation.
println("Period 1 at 1.7 A, 0.1 % clock jitter")
for slope in (0.0, 2000.0)
    result = noise_regime(converter, operating_point(1.7, slope), CycleNoise(:T, 0.001); initial_point=start)
    @printf("  slope compensation %4.0f A/s: %s, multiplier %.3f, rms voltage deviation %.1f mV\n",
        slope, result.regime, result.noise_free.multiplier, 1000 * result.scatter[1, 1])
end

# 2. Time between escapes from the period-3 orbit at 4.87 A, in a window inside the chaotic range.
println("Period 3 at 4.87 A, average number of cycles between escapes")
window = operating_point(4.87, 0.0)
figure = plot(; xlabel="rms noise (%)", ylabel="cycles between escapes", xscale=:log10, yscale=:log10,
              xticks=([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"]), xlims=(0.03, 1.2), size=(700, 420), dpi=120,
              margin=4Plots.mm, legend=:outertop, legend_columns=2)
for (name, noise) in (("clock period", CycleNoise(:T, 0.001)), ("current reference", CycleNoise(:Iref, 0.0001)))
    result = escape_rate(converter, window, noise; initial_point=start, factors=[3, 4, 5, 6, 8, 10], cycles=8_000_000)
    println("  noise on the ", name)
    for level in result.levels
        interval = level.escapes == 0 ? @sprintf("more than %.1e", 1 / level.upper) : @sprintf("%.1e", 1 / level.rate)
        @printf("    %.2f %%: %s\n", 100 * level.factor * noise.amplitude, interval)
    end
    escaped = filter(level -> level.escapes >= 5, result.levels)
    plot!(figure, [100 * level.factor * noise.amplitude for level in escaped], [1 / level.rate for level in escaped];
          marker=:circle, label=name)
    safe = acceptable_noise(result, 100_000)
    @printf("    acceptable for 100,000 cycles: %.2f %%\n", 100 * only(safe.noise).amplitude)
end
savefig(figure, joinpath(@__DIR__, "..", "src", "assets", "cycle-noise.png"))

# 3. Chaotic operation at 2.9 A with a spread-spectrum clock: a triangular sweep of ±5 % over 100 cycles.
sweep = [abs(4 * n / 100 - 2) - 1 for n in 0:99]
spread_spectrum = CycleNoise(:T, 0.05; sequence=sweep)
println("Chaos at 2.9 A")
for (name, noise) in (("fixed clock", CycleNoise(:T, 0.0)), ("spread-spectrum clock", spread_spectrum))
    result = noise_regime(converter, operating_point(2.9, 0.0), noise; initial_point=start)
    @printf("  %s: %s, exponent %.3f ± %.3f per cycle\n", name, result.regime, result.exponent, result.exponent_error)
end
