# Validation

The test suite compares the results with exact solutions and with DynamicalSystems.jl. It runs for every change of the
code, on the oldest supported and the newest version of Julia. The comparisons with MatContM, with published converters
and between a graphics card and the processor were made separately.

## Exact solutions

| Analysis | Compared with |
| :--- | :--- |
| Bifurcation points | fold and period doubling of the Hénon map, known as formulas |
| Lyapunov exponents | logistic map at ``r = 4`` (``\ln 2``), Arnold's cat map, sum of the exponents of the Hénon, Ikeda and Lorenz systems |
| Periodic orbits of differential equations | an oscillator with known period, amplitude and multipliers |
| Reachability of branches | a map with two symmetric fixed points, each reached from exactly half of the starting points |
| Border collisions | the four cases of [Simpson (2016)](https://doi.org/10.1137/15M1006982) with known outcome |
| Grazing and sliding | oscillators for which the time of contact is known |
| Connecting orbits | a travelling front with a known solution |
| Component tolerances and drift | circuits whose share of failures can be calculated |
| Noise | scatter of linear systems, and escape rates from a separate numerical solution |
| Switching circuits | the matrix exponential, and converter maps derived by hand |

## Other software

[DynamicalSystems.jl](https://juliadynamics.github.io/DynamicalSystemsDocs.jl/dynamicalsystems/stable/) computes some of
the same quantities. Lyapunov exponents of maps agree to ``10^{-10}``, and so do the crossings of a Poincaré section.

For two test maps with a known cusp and a known generalized flip, the positions computed by DynamicsKit and MatContM 5.4
agree to within ``10^{-6}``.

## Published circuits

The first period doubling of the SEPIC converter lies near 5.25 A, as published by [Debbat et al.
(2002)](https://doi.org/10.1109/ICIT.2002.1189317). For the Ćuk converter it lies at 3.99 A with an input of 20 V, and
[Debbat et al. (2012)](https://doi.org/10.5120/8735-2810) report about 4.0 A.

## Graphics cards

Maps, basins and Lyapunov fields were computed on an NVIDIA RTX 4090 and on the processor. The periods were identical,
and the Lyapunov results met the tolerance of the test. AMD cards use the same code, but it has not been tested on such
a card.

## Limits

The tests check the numerical methods. To find out whether the equations describe your circuit, compare them with a
measurement. [`assimilate_mode_sequence`](@ref) and [`hardware_acceptance_test`](@ref) do this for a measured sequence
of regimes.

Larger examples are checked by the scripts in
[`docs/validation`](https://github.com/victor-ci/DynamicsKit.jl/tree/main/docs/validation). The checks that you should
make yourself are listed in [Reading the results](reading-results.md#Before-you-rely-on-a-result).
