"""
    rossler_oscillator(; a=0.2, b=0.2, c=5.7) -> ContinuousODE

Create the Rössler oscillator. The parameters are `[a, b, c]`; `b` and `c` can be left out and then take the
values of the keywords.

    dx/dt = -y - z
    dy/dt = x + a y
    dz/dt = b + z (x - c)

The section is `y = 0` with upward crossings and keeps `(x, z)`.

At `a = b = 0.2` the orbit has period 1 at `c = 2.5`, period 2 at 3.5 and period 4 at 4.0. The cascade ends in
chaos near 4.20. A period-3 window lies between about 5.2 and 5.36, and `c = 5.7` gives the well-known chaotic
attractor.

# References
- O. E. Rössler, "An equation for continuous chaos", Phys. Lett. A 57 (1976),
  <https://doi.org/10.1016/0375-9601(76)90101-8>
"""
function rossler_oscillator(; a::Float64=0.2, b::Float64=0.2, c::Float64=5.7)
    f! = function(du, u, p, t)
        ap = p[1]
        bp = length(p) >= 2 ? p[2] : b
        cp = length(p) >= 3 ? p[3] : c
        du[1] = -u[2] - u[3]
        du[2] = u[1] + ap * u[2]
        du[3] = bp + u[3] * (u[1] - cp)
        nothing
    end
    # Out-of-place form for the GPU, which needs an `SVector` right-hand side.
    f_oop = function(u::SVector{S, T}, p, t) where {S, T}
        ap = p[1]
        bp = length(p) >= 2 ? p[2] : b
        cp = length(p) >= 3 ? p[3] : c
        return SVector{S, T}(-u[2] - u[3], u[1] + ap * u[2], bp + u[3] * (u[1] - cp))
    end
    section = PoincareSection(
        (u, t, integrator) -> u[2];
        direction = :up,
        projection = [1, 3],
        template = [0.0, 0.0, 0.0],
        constant_normal = [0.0, 1.0, 0.0]
    )
    ContinuousODE(
        f!, 3, section, [:a, :b, :c], "Rössler";
        tspan_hint = 6.5,             # one return takes about 2π
        default_initial_state = [1.0, 1.0, 1.0],
        default_params = [a, b, c],
        f_svector = f_oop
    )
end
