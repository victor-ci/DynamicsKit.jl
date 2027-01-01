# Benchmarks

Run the scripts from the root of the repository, and note the number of threads with every result.

| Script | Measures |
| --- | --- |
| [`benchmarks.jl`](benchmarks.jl) | typical computations, for comparing two versions of the library |
| [`neighbor_seeds.jl`](neighbor_seeds.jl) | time and accuracy of a map whose points start from their neighbours |
| [`gpu/gpu_operating_maps.jl`](gpu/gpu_operating_maps.jl) | GPU against CPU |

## Comparing two versions

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark benchmark/benchmarks.jl
```

The printed times are medians for your working copy. Two commits are compared with
[PkgBenchmark](https://juliaci.github.io/PkgBenchmark.jl/stable/). Commit your changes first, and replace `main` with the
branch, tag or commit to compare with. It must contain the folder `benchmark`, which was added after version 0.7.0.

```sh
julia --project=benchmark -e '
    using PkgBenchmark
    export_markdown("benchmark/result.md", judge("DynamicsKit", "main"))'
```

## Starting from the neighbour

```sh
julia --threads 4 --project=. benchmark/neighbor_seeds.jl
```

Each point of a two-parameter map can start from the final state of its neighbour and then needs a shorter transient.
Results on an Apple M1 Pro with four threads, memristive diode bridge, 51 × 51 points:

| Start of a point | Transient | Time | Changed points |
| --- | ---: | ---: | ---: |
| the same for all points | full | 12.6 s | – |
| state of the neighbour | full | 37.0 s | 11.4 % |
| state of the neighbour | 20 | 11.6 s | 14.1 % |
| state of the neighbour | 10 | 6.9 s | 16.8 % |
| state of the neighbour | 5 | 4.8 s | 23.8 % |
| state of the neighbour | 2 | 3.5 s | 35.3 % |
| state of the neighbour | 0 | 3.2 s | 59.9 % |

A short transient saves time, but many points get a different period. Some of these are errors, because the state had not
settled. Others lie on a second attractor that the point reached from its neighbour's state. With the full transient the
map is slower, because its points are then computed one after the other. To use all threads, divide the map into blocks
with `neighbor_tile_size_a` and `neighbor_tile_size_b`.

## GPU

```sh
julia --project=benchmark/gpu -e 'using Pkg; Pkg.instantiate()'
julia --threads 4 --project=benchmark/gpu benchmark/gpu/gpu_operating_maps.jl
```

An NVIDIA graphics card is needed. Five computations are timed on the CPU and on the GPU: a two-parameter map, basins of
attraction and a Lyapunov field of the Hénon map, and a two-parameter map and basins of the memristive diode bridge.
The run ends with an error if the results of the two differ.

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

Differential equations need additional memory on the card for every trajectory. In your own scripts, set it with
`DYNAMICSKIT_CUDA_HEAP_MB` (default 256 MiB). In this benchmark, the larger of the two settings applies.

### Results on an RTX 4090

Julia 1.11.9, CUDA.jl 6.2.1, four Julia threads, default settings. The results agreed with the CPU on every grid.

| Workload | Grid | Median CPU | Median GPU | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Hénon map, two-parameter map | `256²` | 0.0264 s | 0.0140 s | 1.88× |
| Hénon map, two-parameter map | `512²` | 0.1068 s | 0.0436 s | 2.45× |
| Hénon map, basins | `512²` | 0.1609 s | 0.0385 s | 4.18× |
| Hénon map, Lyapunov field | `256²` | 0.1204 s | 0.0724 s | 1.66× |
| Hénon map, Lyapunov field | `512²` | 0.4817 s | 0.0315 s | 15.28× |
| Memristive diode bridge, two-parameter map | `16²` | 4.3212 s | 6.9012 s | 0.63× |
| Memristive diode bridge, basins | `16²` | 1.5259 s | 5.4337 s | 0.28× |

The GPU helps for large grids of a map, most of all for Lyapunov exponents. For the differential equation, on a small
grid, the CPU was faster. One reason is that this card is 64 times slower in double precision than in single precision.
Another is that the trajectories take different numbers of steps, so some of them wait for the others. The GPU time of
the Lyapunov field on the 256² grid looks like an outlier, because it is longer than on the larger grid.
