"""
Share of the circuits that still work in service, among those that work when they are built.

  1. A Vilnius oscillator that must stay chaotic between 0 and 60 °C.
  2. A boost converter that must stay in period 1 while its output capacitor ages.

Temperature coefficients and ageing limits come from the datasheets cited beside them. Values marked as assumed have no
datasheet source. The part tolerances are typical grades, and the settings of the trimmer and of the supply are assumed.

Run (about 5 minutes on 8 threads; the environment variable DRIFT_CIRCUITS sets the number of oscillators, default 60):

    julia --threads auto --project=. docs/examples/component_drift.jl
"""

using DynamicsKit
using Plots
using Printf

function report(title, accept, result)
    built = accepted_fraction(accept, result.at_reference)
    in_service = surviving_fraction(result)
    println("\n", title)
    @printf("  accepted when built: %d of %d\n", built.accepted, built.circuits)
    @printf("  still accepted at every condition: %d of %d, %.1f %% (95 %% interval %.1f to %.1f %%)\n",
        in_service.survived, in_service.circuits, 100 * in_service.fraction, 100 * in_service.lower,
        100 * in_service.upper)
    for (condition, fraction) in zip(result.conditions, in_service.by_condition)
        @printf("    accepted at every condition from the reference to %8.1f: %5.1f %%\n", condition, 100 * fraction)
    end
    println("  parts that differ most between failed and surviving circuits:")
    for entry in Iterators.take(part_influence(result), 3)
        @printf("    %-8s separation %.2f, chance level %.2f\n", entry.part, entry.separation, entry.chance_level)
    end
end

# ---- Vilnius oscillator, 0 to 60 °C ----

const BUILD_TEMPERATURE = 25.0    # °C, at which the gain is trimmed
const R1 = 1.0e3                  # Ω
const BANDWIDTH = 4.0e6           # Hz, typical, TI LF353-N: https://www.ti.com/lit/ds/symlink/lf353-n.pdf
# Assumed inductor losses at the oscillation frequency; measure them for a real design. Together with the thermal
# voltage of the diode, their increase with temperature causes the failures near 60 °C at the second operating point.
const LOSS_RESISTANCE = 50.0      # Ω

# Tolerances are relative to the nominal value, so a temperature coefficient α (1/K) is drawn as 1 + α.
coefficient(name, limit; mean=0.0) = CircuitPart(name, 1.0 + mean, limit)
drift(factor, ΔT) = 1 + (factor - 1) * ΔT

oscillator_parts(ε) = [
    CircuitPart(:C1, 1e-9, 0.05),
    CircuitPart(:C2, ε * 1e-9, 0.05),
    CircuitPart(:trim, 1.0, 0.01),
    # C0G: ±30 ppm/K, https://content.kemet.com/datasheets/KEM_C1003_C0G_SMD.pdf
    coefficient(:tc_C1, 30e-6),
    coefficient(:tc_C2, 30e-6),
    # Metal film: ±50 ppm/K, https://www.vishay.com/docs/28766/mbxsma.pdf
    coefficient(:tc_R1, 50e-6),
    coefficient(:tc_R2, 50e-6),
    # Cermet trimmer: ±100 ppm/K, https://www.bourns.com/docs/Product-Datasheets/3296.pdf
    coefficient(:tc_R3, 100e-6),
    # Ferrite inductor: 700 ppm/K or more is possible, with no figure for this part; 0 to 700 ppm/K is assumed.
    # https://www.coilcraft.com/getmedia/ac56eabb-8678-4ca2-9604-c609886d68c1/Doc1287_Inductor_specifications.pdf
    coefficient(:tc_L1, 350e-6; mean=350e-6),
]

# The diode saturation current is left out: a change of it only shifts x and z by a constant.
function build_oscillator(a)
    return function (v, temperature)
        ΔT = temperature - BUILD_TEMPERATURE
        gain = a * v.trim + LOSS_RESISTANCE / R1
        # The finite bandwidth delays the feedback, which acts like an extra inductance in series with L1.
        # The bandwidth falls by about 0.3 %/K (read from Fig. 12 of the LF353-N datasheet).
        amplifier_inductance(T) = (1 + gain)^2 * R1 / (2π * BANDWIDTH * (1 - 0.003 * T))
        L1 = 1e-3
        inductance_ratio = (L1 * drift(v.tc_L1, ΔT) + amplifier_inductance(ΔT)) / (L1 + amplifier_inductance(0.0))
        capacitance_ratio = drift(v.tc_C1, ΔT)
        admittance_ratio = sqrt(capacitance_ratio / inductance_ratio)
        gain_ratio = drift(v.tc_R1, ΔT) * drift(v.tc_R3, ΔT) / drift(v.tc_R2, ΔT)
        # Copper: +0.385 %/K, https://www.coilcraft.com/pdfs/Doc361_Current_Temp.pdf. Applied to all losses.
        loss = LOSS_RESISTANCE / R1 * (1 + 0.00385 * ΔT)
        thermal_voltage_ratio = (273.15 + temperature) / (273.15 + BUILD_TEMPERATURE)
        return vilnius_oscillator(), [
            (gain * gain_ratio - loss) * admittance_ratio,
            30.0 * sqrt(1e-9 / v.C1) / (admittance_ratio * thermal_voltage_ratio),
            v.C2 * drift(v.tc_C2, ΔT) / (v.C1 * capacitance_ratio),
        ]
    end
end

chaotic(point) = point.period == 0
circuits = parse(Int, get(ENV, "DRIFT_CIRCUITS", "60"))
figure = plot(; xlabel="temperature (°C)", ylabel="still chaotic (%)", ylims=(0, 105), size=(700, 420), dpi=120,
              margin=4Plots.mm, legend=:bottomleft)
for (a, ε) in ((0.363, 0.2), (0.4588, 0.13))
    result = component_drift(build_oscillator(a), oscillator_parts(ε), [0, 12.5, 25, 42.5, 60];
        reference=BUILD_TEMPERATURE, accept=chaotic, n=circuits, max_halvings=1)
    report("Vilnius oscillator, a = $a, ε = $ε, temperature in °C", chaotic, result)
    plot!(figure, result.conditions, 100 .* surviving_fraction(result).by_condition; marker=:circle,
          label="a = $a, ε = $ε")
end
savefig(figure, joinpath(@__DIR__, "..", "src", "assets", "component-drift.png"))

# ---- Boost converter with an ageing output capacitor ----

# Aluminium electrolytic, 12 µF: ±20 %, and at most 25 % loss after 6000 h at 105 °C.
# https://www.rubycon.co.jp/wp-content/uploads/catalog-aluminum/ZLH.pdf
# The life doubles for every 10 °C below the rated temperature.
# https://www.nichicon.co.jp/english/products/pdf/aluminum.pdf
# The datasheets do not state how the loss grows with time; a linear increase is assumed.
const CAPACITOR_TEMPERATURE = 65.0
const CAPACITOR_LIFE = 6000 * 2^((105 - CAPACITOR_TEMPERATURE) / 10)    # hours

converter_parts = [
    CircuitPart(:C, 12e-6, 0.20),
    CircuitPart(:loss, 0.125, 0.999),    # 0 to 25 % at the end of life
    CircuitPart(:L, 1e-3, 0.10),
    CircuitPart(:Iref, 1.5, 0.10),       # ±10 %, from the 0.9 to 1.1 V current-sense threshold: https://www.ti.com/lit/ds/symlink/ucc28c43.pdf
    CircuitPart(:E, 10.0, 0.02),
    CircuitPart(:R, 20.0, 0.05),
]

build_converter(slope) = (v, hours) ->
    (boost_converter(L=v.L, C=v.C * (1 - v.loss * hours / CAPACITOR_LIFE)), [v.Iref, v.E, v.R, slope])

period_one(point) = point.period == 1
for slope in (0.0, 2000.0)
    result = component_drift(build_converter(slope), converter_parts, range(0, CAPACITOR_LIFE; length=7);
        accept=period_one, initial_points=[[15.0, 1.0]])
    report("Boost converter, slope compensation $slope A/s, time in hours", period_one, result)
end
