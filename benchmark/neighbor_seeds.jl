"""
Two-parameter map in which every point starts from the final state of its neighbour (`reuse_neighbor_seeds`): time saved
with a short transient, and share of points whose period changes.

Run (about two minutes on 4 threads):

    julia --threads 4 --project=. benchmark/neighbor_seeds.jl
"""

using DynamicsKit, Printf

const SYSTEM = memristive_diode_bridge()
const TRANSIENTS = (20, 10, 5, 2, 0)

function timed_map(; options...)
    plane = BifurcationMapConfig(; a_min=0.013, a_max=0.03, a_steps=50, a_index=1,
                                 b_min=0.035, b_max=0.075, b_steps=50, b_index=3,
                                 base_params=[0.0155, 6.02e-6, 0.05], max_period=6, precision=1e-3, iterations=80,
                                 options...)
    started = time()
    periods = bifurcation_map(SYSTEM, plane; solver=select_ode_solver("auto"), reltol=1e-8, abstol=1e-8).periodicity
    return periods, time() - started
end

timed_map(a_steps=2, b_steps=2)
reference, reference_time = timed_map()

println("start                       transient   time (s)   speedup   changed points")
@printf("%-26s  %9s   %8.2f   %7.1f   %13.1f%%\n", "same state", "full", reference_time, 1, 0)
for transient in (nothing, TRANSIENTS...)
    options = isnothing(transient) ? (;) : (; neighbor_transient=transient)
    periods, elapsed = timed_map(; reuse_neighbor_seeds=true, options...)
    @printf("%-26s  %9s   %8.2f   %7.1f   %13.1f%%\n", "state of the neighbour", something(transient, "full"), elapsed,
            reference_time / elapsed, 100 * count(periods .!= reference) / length(reference))
end
