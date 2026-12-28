# Include order matters: later files use definitions from earlier ones.
include("brute_force/sweep_poincare.jl")   # brute_force_diagram, section crossings, orbit sampling
include("brute_force/basins.jl")           # basins_of_attraction
include("brute_force/map_diagnostics.jl")  # status codes, largest Lyapunov exponent, recorders, diagnostics
include("brute_force/map_compute.jl")      # period detection, bifurcation_map
include("brute_force/map_adaptive.jl")     # adaptive_bifurcation_map
include("brute_force/gpu_kernels.jl")      # GPU kernels of the discrete-map sweeps
include("brute_force/gpu_continuous.jl")   # GPU sweeps of flows
