# [Component tolerances and yield](@id api-tolerances)

## Monte Carlo yield for given tolerances

```@docs
component_monte_carlo
CircuitPart
AbstractTolerance
UniformTolerance
GaussianTolerance
ComponentMonteCarloResult
accepted_fraction
part_influence
part_values
```

## Widest acceptable tolerances

```@docs
widest_tolerance
WidestToleranceResult
ToleranceGradeTest
widest_tolerance_summary
```

## Regime of one circuit

```@docs
classify_operating_point
OperatingPointConfig
OperatingPointResult
```

## Tolerances read from a two-parameter map

```@docs
regime_boundary_distances
RegimeBoundaryConfig
RegimeBoundaryResult
regime_boundary_summary
tolerance_regime_map
ToleranceConfig
ToleranceMapResult
tolerance_regime_summary
```
