"""
    ikeda_map(; a=0.4, b=6.0) -> DiscreteMap

Create the Ikeda map of the light field in an optical ring cavity. The state `[x, y]` is the complex field
amplitude.

    t  = a - b/(1 + x² + y²)
    x' = 1 + u (x cos t - y sin t)
    y' = u (x sin t + y cos t)

The parameters are `[u, a, b]`: the feedback per round trip and two phase constants, which can be left out and
then take the values of the keywords.

At the default constants the fixed point, `(1, 0)` at `u = 0`, doubles its period near `u = 0.40`. The cascade
ends in chaos near 0.65, and `u = 0.9` gives the well-known chaotic attractor.

# References
- S. M. Hammel, C. K. R. T. Jones, J. V. Moloney, "Global dynamical behavior of the optical field in a ring
  cavity", J. Opt. Soc. Am. B 2 (1985), <https://doi.org/10.1364/JOSAB.2.000552>
"""
function ikeda_map(; a::Float64=0.4, b::Float64=6.0)
    f = function(x, p)
        u = p[1]
        ap = length(p) >= 2 ? p[2] : a
        bp = length(p) >= 3 ? p[3] : b
        denom = 1 + x[1]^2 + x[2]^2
        t = ap - bp / denom
        ct = cos(t)
        st = sin(t)
        SVector(1 + u * (x[1] * ct - x[2] * st),
                u * (x[1] * st + x[2] * ct))
    end
    DiscreteMap(f, 2, [:u, :a, :b], "Ikeda"; default_params=[NaN, a, b])
end
