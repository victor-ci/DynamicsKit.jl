function _henon_rule(x, p)
    a = p[1]
    b = length(p) > 1 ? p[2] : 0.3
    SVector(1 + x[2] - a * x[1]^2, b * x[1])
end

"""
    henon_map(; b=0.3) -> DiscreteMap

Create the Hénon map. The parameters are `[a, b]`; `b` can be left out and then takes the value of the keyword.

    x' = 1 + y - a x²
    y' = b x

At `b = 0.3` the period doublings begin near `a = 0.37` and end in chaos near 1.06. The classical chaotic
attractor is at `a = 1.4`; above about 1.43 the orbits diverge.

# References
- M. Hénon, "A two-dimensional mapping with a strange attractor", Commun. Math. Phys. 50 (1976),
  <https://doi.org/10.1007/BF01608556>
"""
function henon_map(; b::Float64=0.3)
    f = (x, p) -> SVector(1 + x[2] - p[1] * x[1]^2, (length(p) >= 2 ? p[2] : b) * x[1])
    DiscreteMap(f, 2, [:a, :b], "Hénon"; default_params=[NaN, b])
end
