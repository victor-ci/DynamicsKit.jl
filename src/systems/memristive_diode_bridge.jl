"""
    memristive_diode_bridge(; c=6.02e-6, k=0.05) -> ContinuousODE

Create a band-pass filter circuit with a memristive diode bridge, in dimensionless form.

The state is `[x, y, z] = ρ [v_C1, v_C2, R i_L]` with `ρ = 1/(2 n V_T)`, where `n` is the
emission coefficient of the diodes and `V_T` the thermal voltage.

    dx/dt = (c + z) tanh(y - x)
    dy/dt = k y - (k + 1) x - (c + z) tanh(y - x)
    dz/dt = a (ln(c cosh(y - x)) - ln(c + z))

The parameters are `[a, c, k]`: `a = R²C/L`, `c = 2ρR I_S` with the saturation current `I_S` of the diodes, and
the resistor ratio `k = R_i/R_f` of the filter. `c` and `k` can be left out and then take the values of the
keywords. These and `a = 0.005` belong to `R = R_i = 50 Ω`, `R_f = 1 kΩ`, `C = 20 nF`, `L = 10 mH` and 1N4148
diodes. The section is `y = 0` with upward crossings and keeps `(x, z)`.

From the default initial state `(0, 0.01, 0)` the orbit has period 1 at `a = 0.014`, period 2 at 0.022, is
chaotic at 0.028 and has period 3 at 0.031. Other initial states can lead to coexisting attractors. The system
is stiff near the origin, with the eigenvalue `-a/c`, so use a solver for stiff problems, such as
`select_ode_solver("auto")`.

# References
- Q. Xu, Q. Zhang, N. Wang, H. Wu, B. Bao, "An Improved Memristive Diode Bridge-Based Band Pass Filter
  Chaotic Circuit", Mathematical Problems in Engineering (2017), <https://doi.org/10.1155/2017/2461964>
"""
function memristive_diode_bridge(; c::Float64=6.02e-6, k::Float64=0.05)
    c > 0 || throw(ArgumentError("memristive_diode_bridge requires c > 0 (got c=$c); c = 2ρRI_S is a positive diode-bridge scale."))
    f! = function(du, u, p, t)
        x, y, z = u[1], u[2], u[3]
        a  = p[1]
        cp = length(p) >= 2 ? p[2] : c
        kp = length(p) >= 3 ? p[3] : k
        w = y - x
        g = tanh(w)
        # A trial step of the solver can overshoot to c + z <= 0, where the logarithm is undefined. The floor is used
        # in every equation, so that such a step does not reverse the sign of the first two.
        cz = max(cp + z, 1e-12)
        # ln(cosh w) without overflow: cosh itself overflows for |w| > 710, which Newton steps can reach.
        aw = abs(w)
        logcosh = aw + log1p(exp(-2 * aw)) - log(2)
        du[1] = cz * g
        du[2] = kp * y - (kp + 1) * x - cz * g
        du[3] = a * (log(cp) + logcosh - log(cz))
        nothing
    end
    section = PoincareSection(
        (u, t, integrator) -> u[2];
        direction = :up,
        projection = [1, 3],
        template = [0.0, 0.0, 0.0],
        constant_normal = [0.0, 1.0, 0.0]
    )
    # Out-of-place form for the GPU, which needs an `SVector` right-hand side.
    f_oop = function(u::SVector{S, T}, p, t) where {S, T}
        x = u[1]; y = u[2]; z = u[3]
        a  = p[1]
        cp = length(p) >= 2 ? p[2] : c
        kp = length(p) >= 3 ? p[3] : k
        w = y - x
        g = tanh(w)
        cz = max(cp + z, 1e-12)
        aw = abs(w)
        logcosh = aw + log1p(exp(-2 * aw)) - log(2)
        return SVector{S, T}(
            cz * g,
            kp * y - (kp + 1) * x - cz * g,
            a * (log(cp) + logcosh - log(cz)),
        )
    end
    ContinuousODE(
        f!, 3, section, [:a, :c, :k], "Memristive Diode Bridge";
        tspan_hint = 50.0,            # one return takes about 26 to 30
        default_initial_state = [0.0, 0.01, 0.0],
        default_params = [0.005, c, k],
        f_svector = f_oop
    )
end
