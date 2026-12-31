# Noise of the operational amplifier in the Vilnius oscillator (runs in about a minute on 8 threads).
#
# The part values are assumed. Replace them, and the amplifier noise, with those of your circuit.
#
# Run from the repository root: julia -t auto --project=. docs/examples/circuit_noise.jl

using DynamicsKit
using Plots
using Printf

inductance, capacitance = 100e-3, 10e-9     # H, F
thermal_voltage = 26e-3                     # V
amplifier_noise = 18e-9                     # V/√Hz at the input, typical of a TL082
gain = 1.4

# The model uses the time unit √(LC) and the voltage unit thermal_voltage. The amplifier drives the inductor, so
# its noise enters the equation of the inductor current, which is the second one.
time_unit = sqrt(inductance * capacitance)
density = gain * amplifier_noise / (thermal_voltage * sqrt(time_unit))
bandwidth = 1.6                             # ten times the oscillation frequency of 1 / 2π
noise = CircuitNoise(2, density; bandwidth=bandwidth)
@printf("amplifier noise in the model: %.1e (dimensionless density)\n", density)

oscillator = vilnius_oscillator()
operating_point(a) = [a, 30.0, 0.2]

# 1. Scatter in a period-4 window, and its linear prediction.
result = noise_regime(oscillator, operating_point(0.373), noise; cycles=1500)
@printf("a = 0.373: %s with period %d\n", result.regime, result.noise_free.period)
for (point, simulated, predicted) in zip(result.orbit[1, :], result.scatter[1, :], result.predicted_scatter[1, :])
    @printf("  x = %7.2f, rms deviation %.1e (predicted %.1e)\n", point, simulated, predicted)
end

# 2. How much stronger the noise must be to drive the oscillator out of a wide and a narrow window.
figure = plot(; xlabel="noise relative to the amplifier", ylabel="cycles between escapes", xscale=:log10, yscale=:log10,
              size=(700, 420), dpi=120, margin=4Plots.mm, legend=:outertop, legend_columns=2)
for (a, factors) in ((0.373, [1000, 1500, 2000, 3000, 5000]), (0.361854, [10, 20, 30, 50, 100]))
    rates = escape_rate(oscillator, operating_point(a), noise; factors=factors, cycles=4_000)
    @printf("a = %.6f, period %d\n", a, rates.noise_free.period)
    for level in rates.levels
        interval = level.escapes == 0 ? @sprintf("more than %.0f", 1 / level.upper) : @sprintf("%.0f", 1 / level.rate)
        @printf("  %4.0f times the amplifier noise: %s cycles between escapes\n", level.factor, interval)
    end
    escaped = filter(level -> level.escapes >= 5, rates.levels)
    plot!(figure, [level.factor for level in escaped], [1 / level.rate for level in escaped]; marker=:circle,
          label="period $(rates.noise_free.period), a = $a")
end
savefig(figure, joinpath(@__DIR__, "..", "src", "assets", "circuit-noise.png"))
