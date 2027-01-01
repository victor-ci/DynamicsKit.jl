# Benchmarks

The scripts compare settings of the library on your computer. Run them from the root of the repository. The first run
includes compilation, so use the times of a second run. Note the number of threads with every result.

## GPU

Script:

```sh
julia --project=docs/benchmarks -e 'using Pkg; Pkg.instantiate()'
JULIA_NUM_THREADS=4 julia --project=docs/benchmarks docs/benchmarks/gpu_operating_maps.jl
```

This benchmark needs an NVIDIA graphics card. It times five computations on the CPU and on the GPU: a two-parameter map,
basins of attraction and a Lyapunov field of the Hénon map, and a two-parameter map and basins of the memristive diode
bridge. The script stops with an error if the results of the two differ.

Environment controls:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU_BENCH_RESOLUTIONS` | `64,128,256,512` | Points per side of the square grids for the Hénon map, separated by commas |
| `GPU_BENCH_CONTINUOUS_RESOLUTIONS` | `4,8,16` | The same for the memristive diode bridge |
| `GPU_BENCH_REPEATS` | `3` | Timed repetitions for the Hénon map, after a warm-up run |
| `GPU_BENCH_CONTINUOUS_REPEATS` | `2` | The same for the memristive diode bridge |
| `GPU_BENCH_ITERATIONS` | `500` | Iterations per grid cell |
| `GPU_BENCH_LYAPUNOV_ITERATIONS` | `500` | Iterations per grid cell for the Lyapunov exponent |
| `GPU_BENCH_CONTINUOUS_ITERATIONS` | `250` | Poincaré crossings per grid cell for the memristive diode bridge |
| `GPU_BENCH_CUDA_HEAP_MB` | `256` | Memory reserved on the card for the trajectories, in MiB |
| `GPU_BENCH_OUT` | `var/output/gpu_operating_maps.jld2` | JLD2 output path; a CSV is written alongside it |

The output contains the minimum and median times, the speedup and the grid cells per second. On small grids the
transfer to the GPU takes most of the time.

Differential equations need additional memory on the card for every trajectory. The library reserves at least 256 MiB.
Set `DYNAMICSKIT_CUDA_HEAP_MB` to change this value.

### Results on an RTX 4090

Julia 1.11.9, CUDA.jl 6.2.1, four Julia threads, default settings. The results agreed with the CPU on every grid.

| Workload | Grid | Median CPU | Median GPU | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Hénon bifurcation map | `256²` | 0.0264 s | 0.0140 s | 1.88× |
| Hénon bifurcation map | `512²` | 0.1068 s | 0.0436 s | 2.45× |
| Hénon basins | `512²` | 0.1609 s | 0.0385 s | 4.18× |
| Hénon Lyapunov field | `256²` | 0.1204 s | 0.0724 s | 1.66× |
| Hénon Lyapunov field | `512²` | 0.4817 s | 0.0315 s | 15.28× |
| Memristive diode bridge, two-parameter map | `16²` | 4.3212 s | 6.9012 s | 0.63× |
| Memristive diode bridge, basins | `16²` | 1.5259 s | 5.4337 s | 0.28× |

The GPU helps for large grids of a map, most of all for Lyapunov exponents. For the two small grids of a differential
equation the CPU was faster. One reason is that this card is 64 times slower in double precision than in single
precision. Another is that the trajectories take different numbers of steps, so some of them wait for the others. The
GPU time of the Lyapunov field on the 256² grid looks like an outlier, because it is longer than on the larger grid.

## Re-seeding and step control of continuation

Re-seeding lets a branch continue after a step that failed. This script shows what it gains and what it costs.

Script:

```sh
julia --threads auto --project=. docs/benchmarks/reseed_benchmark.jl
```

Without the slow Colpitts oscillator:

```sh
BENCH_SKIP_COLPITTS=1 julia --project=. docs/benchmarks/reseed_benchmark.jl
```

What it compares:

| Comparison | Expected result |
| --- | --- |
| Re-seeding off and on, for a branch that stops inside the interval | With re-seeding the branch should cover much more of the interval |
| Re-seeding off and on, for a branch that reaches the end | Both should give the same branch in about the same time |
| Small and large steps | A larger maximum step (`dsmax`) and faster step adaptation (`a`) should save points and time at the same coverage |

Printed columns:

| Column | Meaning |
| --- | --- |
| `time(s)` | Minimum wall time over repeated samples |
| `points` | Recorded branch points |
| `coverage` | Fraction of the requested parameter interval that the branch covers |
| `reseeds` | Number of successful restarts after a failed step |

## Starting from the neighbour in a two-parameter map

Each point of a map can start from the final state of its neighbour, which shortens the transient. This script measures
the time saved and the number of points that change.

Script:

```sh
julia --threads auto --project=. docs/benchmarks/neighbor_seed_acceleration.jl
```

Environment controls:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SYSTEM` | `memristive_diode_bridge` | One of `ikeda`, `rossler`, `memristive_diode_bridge` |
| `GRID_STEPS` | `50` | Produces a `(GRID_STEPS + 1)^2` grid |
| `NEIGHBOR_TRANSIENTS` | `0,2,5,10,20` | Accelerated transient values to compare |
| `NEIGHBOR_TILE_SIZE_A` | `0` | Block size along the first parameter axis; `0` takes the whole grid |
| `NEIGHBOR_TILE_SIZE_B` | `0` | Block size along the second parameter axis; `0` takes the whole grid |
| `SAVE_RESULTS` | `false` | Write JSON summary if true |
| `OUTPUT_DIR` | empty | Directory for JSON summary; also enables saving |

Example:

```sh
SYSTEM=ikeda GRID_STEPS=80 NEIGHBOR_TRANSIENTS=0,5,20 \
JULIA_NUM_THREADS=8 julia --project=. docs/benchmarks/neighbor_seed_acceleration.jl
```

What it compares:

| Mode | Meaning |
| --- | --- |
| `fixed` | Every point starts from the same fixed state |
| `neighbor_full` | Every point starts from its neighbour's final state, with the full transient |
| `neighbor_accelerated` | As above, with a shorter transient |
| `neighbor_accelerated_tiled` | As above, with the map divided into blocks that start anew |

Metrics:

| Column | Meaning |
| --- | --- |
| `runtime_s` | Runtime for the map |
| `speedup_vs_fixed` | Fixed runtime divided by current runtime |
| `mismatch_count` / `mismatch_fraction` | Number and fraction of points whose period differs from `fixed` |
| `mismatch_vs_neighbor_full` | Number of points whose period differs from `neighbor_full` |
| `unique_periods` | Periods that occur in the map |
| `resets`, `invalid_resets`, `tile_count` | Points restarted from the fixed state, those restarted because the neighbour's state was invalid, and number of blocks |

A point can differ from the map with fixed starting points for two reasons: a numerical error, or a second attractor
that the point reached because it started from its neighbour's state.

With `NEIGHBOR_TILE_SIZE_A` or `NEIGHBOR_TILE_SIZE_B` set, the map is divided into blocks that run on separate threads.
Each block starts anew, so the result can change at the edges of the blocks.

## Diagnostics

Script:

```sh
julia --project=. docs/benchmarks/scientific_diagnostics_benchmark.jl
```

Environment controls:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DIAGNOSTICS_BENCH_REPEATS` | `1` | Number of repetitions |
| `SAVE_RESULTS` | `false` | Write JSON summary if true |
| `OUTPUT_DIR` | empty | Directory for JSON summary; also enables saving |

What it runs:

| System | What is computed |
| --- | --- |
| Hénon map | periods and a narrow periodic window |
| Ikeda map | several attractors and their Lyapunov exponents |
| Rössler system | a branch and its multipliers |
| Boost converter | distance to the switching boundaries |
| Memristive diode bridge | a map with several attractors |

## Other scripts

`adaptive_map_benchmark.jl` measures how long it takes to save and load an adaptive map. `benchmarks.jl` defines a suite
for PkgBenchmark, which compares two versions of the library. Both use the environment in this folder:

```sh
julia --project=docs/benchmarks docs/benchmarks/adaptive_map_benchmark.jl
```
