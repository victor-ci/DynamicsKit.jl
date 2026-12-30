function _vilnius_ode!(du, u, p, t; b0, ε0)
    x, y, z = u
    a = p[1]
    b = length(p) >= 2 ? p[2] : b0
    ε = length(p) >= 3 ? p[3] : ε0
    du[1] = y
    du[2] = a * y - x - z
    du[3] = (b + y - 4e-9 * (exp(min(z, 500.0)) - 1)) / ε    # a trial step of the solver can overflow exp(z)
    nothing
end

# Out-of-place form for the GPU, which needs an `SVector` right-hand side.
@inline function _vilnius_svector(u::SVector{S, T}, p, t; b0, ε0) where {S, T}
    x = u[1]; y = u[2]; z = u[3]
    a = p[1]
    b = length(p) >= 2 ? p[2] : b0
    ε = length(p) >= 3 ? p[3] : ε0
    return SVector{S, T}(
        y,
        a * y - x - z,
        (b + y - 4e-9 * (exp(min(z, 500.0)) - 1)) / ε,
    )
end

"""
    vilnius_oscillator(; b=30.0, ε=0.2) -> ContinuousODE

Create the Vilnius oscillator, a chaotic RLC circuit with one amplifier and one diode, in dimensionless form.

    dx/dt = y
    dy/dt = a y - x - z
    ε dz/dt = b + y - 4e-9 (exp(z) - 1)

The parameters are `[a, b, ε]`: the negative damping set by the amplifier gain, the bias current of the diode
and the ratio of the two capacitances. The keywords set the default parameter vector and the values of entries left
out of a vector that is passed to an analysis. The section is `y = 0` with upward crossings and keeps `(x, z)`.

At the default `b` and `ε`, the orbit has period 1 at `a = 0.1`. Period doublings lead to chaos near 0.22, with
periodic windows up to about 0.5, and the orbit returns to period 1 near 0.6.

# References
- A. Tamaševičius, G. Mykolaitis, V. Pyragas, K. Pyragas, "A simple chaotic oscillator for educational
  purposes", European Journal of Physics 26 (2005), <https://doi.org/10.1088/0143-0807/26/1/007>
- A. Ipatovs, C. Iheanacho, D. Pikuļins, S. Tjukovs, A. Litviņenko, "Complete Bifurcation Analysis of the
  Vilnius Chaotic Oscillator", Electronics 12 (2023), <https://doi.org/10.3390/electronics12132861>
"""
function vilnius_oscillator(; b::Float64=30.0, ε::Float64=0.2)
    section = PoincareSection(
        (u, t, integrator) -> u[2];
        direction = :up,
        projection = [1, 3],
        template = [0.0, 0.0, 0.0],
        constant_normal = [0.0, 1.0, 0.0]
    )
    ContinuousODE(
        (du, u, p, t) -> _vilnius_ode!(du, u, p, t; b0=b, ε0=ε), 3, section, [:a, :b, :ε], "Vilnius";
        tspan_hint = 20.0,
        default_initial_state = [0.0, 0.1, 0.0],
        default_params = [0.2, b, ε],
        f_svector = (u, p, t) -> _vilnius_svector(u, p, t; b0=b, ε0=ε)
    )
end
