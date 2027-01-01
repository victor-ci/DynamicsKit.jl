"""
Validation of `switching_map`, which builds a map from the circuit equations of each switch state.

  1. The solution within one switch state agrees with Julia's matrix exponential (`exp`) to rounding error.
  2. The maps built from `buck_converter_description()` and `boost_converter_description()` agree to rounding error with
     `buck_converter()` and `boost_converter()`, which were written by hand.
  3. The Ćuk and SEPIC converters lose period 1 in a period doubling close to the published reference currents.

References:
  Ćuk converter:   M. B. Debbat, A. El Aroudi, R. Bouyadjra, "Bifurcation
                   Analysis of Current Mode Control Ćuk DC-DC Converter",
                   International Journal of Computer Applications 55 (2012),
                   https://doi.org/10.5120/8735-2810
  SEPIC converter: M. B. Debbat, A. El Aroudi, R. Giral, L. Martinez-Salamero,
                   "Stability analysis and bifurcations of SEPIC DC-DC converter
                   using a discrete-time model", IEEE ICIT (2002),
                   https://doi.org/10.1109/ICIT.2002.1189317

Run:

    julia --project=. docs/validation/switching_maps.jl
"""

using DynamicsKit
using StaticArrays
using ForwardDiff
using LinearAlgebra

include(joinpath(@__DIR__, "common.jl"))

gates = ValidationGate[]

# ── Section 1: n-dimensional affine-flow analytic fixtures ──────────────────
# One mode without a `duration` fills the whole clock period, so the map is the solution of that mode alone.
function affine_flow_reference(x0::AbstractVector, A::AbstractMatrix, b::AbstractVector, tau)
    n = length(x0)
    M = [Matrix(A) collect(b); zeros(1, n) 0.0]
    return (exp(M * tau) * [collect(x0); 1.0])[1:n]
end

function one_mode_map(A::SMatrix{N,N}, b::SVector{N}, tau) where {N}
    desc = SwitchingCircuitDescription(
        (AffineModeSpec(A, b),), tau; name="One-mode affine-flow fixture", state_dim=N)
    return switching_map(desc)
end

affine_fixtures = (
    ("3D defective triangular",
     SMatrix{3,3}(-1.0, 0.0, 0.0, 2.0, -2.0, 0.0, 0.0, 3.0, -3.0),
     SVector(1.0, -0.5, 0.25), SVector(0.1, 0.2, 0.3), 0.7),
    ("4D nilpotent chain",
     SMatrix{4,4}(0.0, 0.0, 0.0, 0.0,
                  1.0, 0.0, 0.0, 0.0,
                  0.0, 1.0, 0.0, 0.0,
                  0.0, 0.0, 1.0, 0.0),
     SVector(1.0, 2.0, 3.0, 4.0), SVector(0.0, 0.1, -0.2, 0.3), 0.125),
    ("6D mixed rotation and Jordan",
     SMatrix{6,6}(-0.2, -1.0, 0.0, 0.0, 0.0, 0.0,
                   1.0, -0.2, 0.0, 0.0, 0.0, 0.0,
                   0.0, 0.0, -0.5, 0.0, 0.0, 0.0,
                   0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
                   0.0, 0.0, 0.0, 1.0, -1.0, 0.0,
                   0.0, 0.0, 0.0, 0.0, 1.0, -1.0),
     SVector(1.0, 0.0, -1.0, 0.5, -0.5, 0.25), SVector(0.3, -0.1, 0.2, 0.0, 0.4, -0.2), 0.4),
)

for (label, A, b, x0, tau) in affine_fixtures
    sys = one_mode_map(A, b, tau)
    y = sys.f(x0, Float64[])
    ref = affine_flow_reference(x0, A, b, tau)
    err = maximum(abs.(collect(y) .- ref))
    record_gate!(gates, "$label affine flow matches exp() reference", err <= 1e-13,
        "max_err=$(err)")

    n = length(x0)
    J_ad = ForwardDiff.jacobian(x -> collect(sys.f(SVector{n}(x), Float64[])), collect(x0))
    J_ref = Matrix(exp(Matrix(A) * tau))
    jerr = maximum(abs.(J_ad .- J_ref))
    record_gate!(gates, "$label ForwardDiff Jacobian matches exp(A*tau)", jerr <= 1e-12,
        "max_err=$(jerr)")
end

# ── Section 2: generator vs. hand-coded buck/boost regression ──────────────
buck_legacy = buck_converter()
buck_gen = switching_map(buck_converter_description())
buck_cases = ([2.0, 15.0], [0.5, 15.0], [3.5, 20.0])
buck_states = (SVector(2.0, 1.0), SVector(0.1, 0.05), SVector(5.0, 3.0))
buck_err = maximum(
    maximum(abs.(collect(buck_legacy.f(x, p)) .- collect(buck_gen.f(x, p))))
    for (x, p) in zip(buck_states, buck_cases)
)
record_gate!(gates, "buck generator matches hand-coded map", buck_err <= 1e-12,
    "max_err=$(buck_err) over $(length(buck_cases)) cases")

boost_legacy = boost_converter()
boost_gen = switching_map(boost_converter_description())
boost_cases = ([1.5, 10.0, 20.0, 0.0], [2.5, 10.0, 20.0, 0.0], [1.0, 12.0, 25.0, 0.02])
boost_states = (SVector(10.0, 1.0), SVector(9.0, 2.5), SVector(11.0, 0.5))
boost_err = maximum(
    maximum(abs.(collect(boost_legacy.f(x, p)) .- collect(boost_gen.f(x, p))))
    for (x, p) in zip(boost_states, boost_cases)
)
record_gate!(gates, "boost generator matches hand-coded map", boost_err <= 1e-12,
    "max_err=$(boost_err) over $(length(boost_cases)) cases")

# ── Section 3: Cuk/SEPIC exact-map flip location ────────────────────────────
function settle_to_fixed_point(sys, p, x0; iters=4000)
    x = SVector{sys.dim}(x0)
    for _ in 1:iters
        x = sys.f(x, p)
    end
    return x
end

function locate_flip(sys, iref_seed, iref_min, iref_max, other_params, x0; iters=4000)
    p0 = vcat(iref_seed, other_params)
    seed = settle_to_fixed_point(sys, p0, x0; iters=iters)
    cont = ContinuationConfig(
        p_min=iref_min, p_max=iref_max, param_index=1,
        ds=0.01, dsmax=0.02, dsmin=1e-6, max_steps=80, newton_tol=1e-11, newton_max_iter=30)
    branch = continuation_branch(sys, cont; initial_point=Vector{Float64}(seed), params=p0)
    points = map_special_points(sys, branch, p0; detect=(:pd,), attach_normal_forms=false)
    isempty(points) && error("locate_flip: no period-doubling point found on [$iref_min, $iref_max]")
    return points[1]
end

cuk = cuk_converter()
cuk_pd = locate_flip(cuk, 3.8, 3.7, 4.2, [20.0, 10.0], SVector(18.0, 1.8, 33.0, 2.2))
record_gate!(gates, "Cuk published first flip matches the source (~4.0 A)",
    cuk_pd.converged && abs(real(cuk_pd.critical_multiplier) + 1) <= 2e-6 &&
        abs(imag(cuk_pd.critical_multiplier)) <= 1e-6 && abs(cuk_pd.param - 4.0) <= 0.05,
    "Iref=$(round(cuk_pd.param, digits=6)) A, multiplier=$(cuk_pd.critical_multiplier)")

sepic = sepic_converter()
sepic_pd = locate_flip(sepic, 5.0, 5.0, 5.5, [24.0, 10.0], SVector(24.0, 3.0, 0.0, 3.0))
record_gate!(gates, "SEPIC published first flip matches the source (~5.25 A)",
    sepic_pd.converged && abs(real(sepic_pd.critical_multiplier) + 1) <= 2e-6 &&
        abs(imag(sepic_pd.critical_multiplier)) <= 1e-6 && abs(sepic_pd.param - 5.25) <= 0.05,
    "Iref=$(round(sepic_pd.param, digits=6)) A, multiplier=$(sepic_pd.critical_multiplier)")

conclude(gates, "switching-map generator validation")
