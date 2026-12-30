"""
    BasinsCellGrid(nx, ny)

Grid that `basins_of_attraction` fills in place when it is passed as `cells`. Cells already marked in `known` are
skipped and keep their value.
"""
mutable struct BasinsCellGrid
    periodicity::Matrix{Int}
    known::Matrix{Bool}   # a BitMatrix would race: threads write different cells of one 64-bit word
end
BasinsCellGrid(nx::Int, ny::Int) = BasinsCellGrid(zeros(Int, nx, ny), fill(false, nx, ny))

function _basins_periodicity(cells::Union{Nothing, BasinsCellGrid}, nx::Int, ny::Int)
    cells === nothing && return zeros(Int, nx, ny)
    size(cells.periodicity) == (nx, ny) || throw(ArgumentError(
        "cells grid size $(size(cells.periodicity)) does not match the ($nx, $ny) basins grid."))
    return cells.periodicity
end

@inline _basin_label(period::Int, status::Int) =
    (status == _MAP_STATUS_DIVERGED || status == _MAP_STATUS_INVALID_STATE) ? -1 : period
_basin_label(period::Int, status::Symbol) = _basin_label(period, _map_status_code(status))

"""
    basins_of_attraction(sys, config::BasinsConfig; cells=nothing, backend=CPUBackend(), kwargs...) -> BasinsResult

Detect the period of the attractor reached from every point of a grid of initial conditions, at one parameter
value. For a flow the period is counted in Poincaré returns.

Label `0` means that no period up to `config.max_period` was found: chaos, quasiperiodicity or a longer period,
and for a flow also a failed integration or too few section crossings. Label `-1` means that the orbit passed
`config.divergence_cutoff` or became non-finite.

`cells` takes a `BasinsCellGrid`. `backend` runs the sweep on a GPU, see [`ComputeBackend`](@ref).
"""
function basins_of_attraction(sys::DiscreteMap, config::BasinsConfig;
                              cells::Union{Nothing, BasinsCellGrid}=nothing,
                              backend::ComputeBackend=CPUBackend())
    x_vals = collect(range(config.x_min, config.x_max, length=config.x_steps + 1))
    y_vals = collect(range(config.y_min, config.y_max, length=config.y_steps + 1))
    nx, ny = length(x_vals), length(y_vals)

    periodicity = _basins_periodicity(cells, nx, ny)
    # Period `max_period` needs `max_period + 1` points.
    orbit_len = config.max_period + 1
    config.iterations >= orbit_len || throw(ArgumentError(
        "BasinsConfig.iterations ($(config.iterations)) must be at least max_period + 1 ($(orbit_len)); " *
        "otherwise the function would silently iterate more times than requested in order to fill the orbit window."
    ))
    points_to_drop = config.iterations - orbit_len

    p = build_basins_params(sys, config)
    base_ic = basins_ic_template(sys, config)

    ka_backend, compute_backend_used = _resolve_gpu_backend(
        backend, true, "basins_of_attraction", "a DiscreteMap system (always true; this message should be unreachable)"
    )

    if ka_backend !== nothing
        x_vals_dev = _gpu_upload(ka_backend, x_vals)
        y_vals_dev = _gpu_upload(ka_backend, y_vals)
        p_sv = SVector{length(p), Float64}(p)
        _gpu_run_2d_sweep!(
            ka_backend, nx, ny, (periodicity,), _basins_gpu_kernel!, cells,
            x_vals_dev, y_vals_dev,
            sys.f, p_sv, base_ic, config.x_index, config.y_index, points_to_drop, config.max_period, config.precision,
            config.divergence_cutoff
        )
    else
        Threads.@threads for i in 1:nx
            for j in 1:ny
                (cells !== nothing && cells.known[i, j]) && continue
                x0 = setindex(base_ic, x_vals[i], config.x_index)
                x0 = setindex(x0, y_vals[j], config.y_index)

                core = _detect_discrete_map_period_core(sys.f, p, x0, points_to_drop, config.max_period,
                                                        config.precision, config.divergence_cutoff)
                periodicity[i, j] = _basin_label(core.period, core.status)
                cells !== nothing && (cells.known[i, j] = true)
            end
        end
    end

    BasinsResult(
        x_vals,
        y_vals,
        periodicity,
        config.bif_param,
        config.max_period,
        sys.name,
        now(),
        config.x_index,
        config.y_index,
        collect(Float64, base_ic);
        compute_backend=compute_backend_used
    )
end

function basins_of_attraction(sys::ContinuousODE, config::BasinsConfig;
                              solver=Tsit5(), reltol::Float64=1e-8, abstol::Float64=1e-8,
                              cells::Union{Nothing, BasinsCellGrid}=nothing,
                              backend::ComputeBackend=CPUBackend())
    x_vals = collect(range(config.x_min, config.x_max, length=config.x_steps + 1))
    y_vals = collect(range(config.y_min, config.y_max, length=config.y_steps + 1))
    nx, ny = length(x_vals), length(y_vals)

    crossings_needed = config.max_period + 1
    config.iterations >= crossings_needed || throw(ArgumentError(
        "BasinsConfig.iterations ($(config.iterations)) must be at least max_period + 1 ($(crossings_needed)); " *
        "otherwise the function would silently take more Poincaré crossings than requested to fill the orbit window."
    ))
    points_to_drop = max(config.iterations - crossings_needed, 0)

    p = build_basins_params(sys, config)
    base_ic = collect(Float64, basins_ic_template(sys, config))
    periodicity = _basins_periodicity(cells, nx, ny)

    ka_backend, compute_backend_used = _resolve_continuous_gpu_backend(
        backend, sys, true, config.precision, "basins_of_attraction (ContinuousODE)",
        "a system with a GPU out-of-place right-hand side"
    )

    if ka_backend !== nothing
        cells_to_do = Tuple{Int, Int}[]
        for j in 1:ny, i in 1:nx
            (cells !== nothing && cells.known[i, j]) && continue
            push!(cells_to_do, (i, j))
        end
        if !isempty(cells_to_do)
            u0_list = Vector{Vector{Float64}}(undef, length(cells_to_do))
            for (k, (i, j)) in enumerate(cells_to_do)
                u0 = copy(base_ic)
                u0[config.x_index] = x_vals[i]
                u0[config.y_index] = y_vals[j]
                u0_list[k] = u0
            end
            p_list = [copy(p) for _ in cells_to_do]
            warmed = _continuous_gpu_warmup_states(sys, u0_list, p_list;
                solver=solver, reltol=reltol, abstol=abstol, min_crossing_time=config.min_crossing_time)
            results = _continuous_poincare_gpu_sweep(sys, warmed, p_list, ka_backend;
                transient=points_to_drop, max_period=config.max_period, precision=config.precision,
                reltol=reltol, abstol=abstol, min_crossing_time=config.min_crossing_time,
                divergence_cutoff=config.divergence_cutoff)
            for (k, (i, j)) in enumerate(cells_to_do)
                periodicity[i, j] = _basin_label(results[k].period, results[k].status)
                cells !== nothing && (cells.known[i, j] = true)
            end
        end
    else
        Threads.@threads for i in 1:nx
            for j in 1:ny
                (cells !== nothing && cells.known[i, j]) && continue
                u0 = copy(base_ic)
                u0[config.x_index] = x_vals[i]
                u0[config.y_index] = y_vals[j]
                sample = _collect_poincare_points(
                    sys,
                    p;
                    initial_point=u0,
                    crossings=crossings_needed,
                    transient=points_to_drop,
                    solver=solver,
                    reltol=reltol,
                    abstol=abstol,
                    projected=true,
                    min_crossing_time=config.min_crossing_time,
                    divergence_cutoff=config.divergence_cutoff,
                    return_diagnostics=true
                )
                final_status = Symbol(String(get(sample.diagnostics, "finalStatus", "unknown")))
                orbit = [SVector{length(point), Float64}(point) for point in sample.points]
                # Matches the GPU path, which stops at the first closure.
                period = length(orbit) >= 2 ? _detect_period(orbit, config.max_period, config.precision) : 0
                periodicity[i, j] = if period > 0 && (length(orbit) == crossings_needed || final_status in (:diverged, :invalid_state))
                    period
                elseif final_status in (:diverged, :invalid_state)
                    -1
                else
                    0
                end
                cells !== nothing && (cells.known[i, j] = true)
            end
        end
    end

    BasinsResult(
        x_vals,
        y_vals,
        periodicity,
        config.bif_param,
        config.max_period,
        sys.name,
        now(),
        config.x_index,
        config.y_index,
        collect(Float64, base_ic);
        compute_backend=compute_backend_used
    )
end
