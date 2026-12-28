# KernelAbstractions kernels of the discrete-map sweeps. They call the same numerical cores as the CPU sweeps.
# Flows run as DiffEqGPU ensembles, see gpu_continuous.jl. `ComputeBackend` lists the conditions for a GPU run.

@kernel function _bifurcation_map_gpu_kernel!(periodicity, status_codes, closure_errors,
                                              closure_candidate_periods, observed_points, closure_confidence,
                                              @Const(a_vals), @Const(b_vals), @Const(known),
                                              f::F, template::SVector{N, Float64}, a_index::Int, b_index::Int,
                                              x0::SVector{D, Float64}, transient::Int, max_period::Int,
                                              precision::Float64, divergence_cutoff::Float64) where {F, N, D}
    i, j = @index(Global, NTuple)
    @inbounds if !known[i, j]
        p = setindex(setindex(template, a_vals[i], a_index), b_vals[j], b_index)
        core = _detect_discrete_map_period_core(f, p, x0, transient, max_period, precision, divergence_cutoff)
        periodicity[i, j] = core.period
        status_codes[i, j] = core.status
        closure_errors[i, j] = core.min_closure_error
        closure_candidate_periods[i, j] = core.closure_candidate_period
        observed_points[i, j] = core.observed_points
        closure_confidence[i, j] = _map_detection_confidence(core.min_closure_error, core.closure_threshold)
    end
end

@kernel function _bifurcation_map_gpu_kernel_lyapunov!(periodicity, status_codes, closure_errors,
                                                       closure_candidate_periods, observed_points, closure_confidence,
                                                       lyap_exponents, lyap_status_codes, lyap_estimation_status_codes, lyap_sample_counts,
                                                       @Const(a_vals), @Const(b_vals), @Const(known),
                                                       f::F, template::SVector{N, Float64}, a_index::Int, b_index::Int,
                                                       x0::SVector{D, Float64}, transient::Int, max_period::Int,
                                                       precision::Float64, divergence_cutoff::Float64,
                                                       lyap_transient::Int, lyap_iterations::Int,
                                                       lyap_perturbation::Float64, lyap_neutral_tolerance::Float64,
                                                       lyap_method::Val{M}) where {F, N, D, M}
    i, j = @index(Global, NTuple)
    @inbounds if !known[i, j]
        p = setindex(setindex(template, a_vals[i], a_index), b_vals[j], b_index)
        core = _detect_discrete_map_period_core(f, p, x0, transient, max_period, precision, divergence_cutoff)
        periodicity[i, j] = core.period
        status_codes[i, j] = core.status
        closure_errors[i, j] = core.min_closure_error
        closure_candidate_periods[i, j] = core.closure_candidate_period
        observed_points[i, j] = core.observed_points
        closure_confidence[i, j] = _map_detection_confidence(core.min_closure_error, core.closure_threshold)

        estimate = _map_lyapunov_core(lyap_method, f, p, core.final_point, lyap_transient, lyap_iterations, lyap_perturbation, divergence_cutoff)
        exponent = Float64(estimate.exponent)
        lyap_exponents[i, j] = exponent
        lyap_status_codes[i, j] = _map_lyapunov_classification(core.period, core.status, exponent, estimate.estimation_status, lyap_neutral_tolerance)
        lyap_estimation_status_codes[i, j] = estimate.estimation_status
        lyap_sample_counts[i, j] = estimate.sample_count
    end
end

@kernel function _lyapunov_field_gpu_kernel!(exponents, status_codes, estimation_status_codes, sample_counts,
                                             @Const(a_vals), @Const(b_vals), @Const(known),
                                             f::F, template::SVector{N, Float64}, a_index::Int, b_index::Int,
                                             x0::SVector{D, Float64}, transient::Int, iterations::Int,
                                             perturbation::Float64, divergence_cutoff::Float64,
                                             neutral_tolerance::Float64, method::Val{M}) where {F, N, D, M}
    i, j = @index(Global, NTuple)
    @inbounds if !known[i, j]
        p = setindex(setindex(template, a_vals[i], a_index), b_vals[j], b_index)
        estimate = _map_lyapunov_core(method, f, p, x0, transient, iterations, perturbation, divergence_cutoff)
        exponent = Float64(estimate.exponent)
        exponents[i, j] = exponent
        status_codes[i, j] = _lyapunov_point_classification(exponent, estimate.estimation_status, neutral_tolerance)
        estimation_status_codes[i, j] = estimate.estimation_status
        sample_counts[i, j] = estimate.sample_count
    end
end

@kernel function _basins_gpu_kernel!(periodicity, @Const(x_vals), @Const(y_vals), @Const(known),
                                     f::F, p::SVector{P, Float64}, base_ic::SVector{D, Float64},
                                     x_index::Int, y_index::Int, transient::Int, max_period::Int,
                                     precision::Float64, divergence_cutoff::Float64) where {F, P, D}
    i, j = @index(Global, NTuple)
    @inbounds if !known[i, j]
        x0 = setindex(setindex(base_ic, x_vals[i], x_index), y_vals[j], y_index)
        core = _detect_discrete_map_period_core(f, p, x0, transient, max_period, precision, divergence_cutoff)
        periodicity[i, j] = _basin_label(core.period, core.status)
    end
end

_gpu_known_mask(cells::Nothing, na::Int, nb::Int) = fill(false, na, nb)
_gpu_known_mask(cells, na::Int, nb::Int) = cells.known

# Without `cells` the output arrays start uninitialised on the device, so a kernel must write every element.
function _gpu_run_2d_sweep!(ka_backend, na::Int, nb::Int, host_arrays::Tuple,
                            kernel_fn, cells, extra_args...)
    known_host = _gpu_known_mask(cells, na, nb)
    known_dev = _gpu_upload(ka_backend, known_host)
    dev_arrays = cells === nothing ?
                 map(arr -> _gpu_allocate_like(ka_backend, arr), host_arrays) :
                 map(arr -> _gpu_upload(ka_backend, arr), host_arrays)

    a_vals_dev, b_vals_dev = extra_args[1], extra_args[2]
    kernel_fn(ka_backend)(dev_arrays..., a_vals_dev, b_vals_dev, known_dev, extra_args[3:end]...; ndrange=(na, nb))
    KernelAbstractions.synchronize(ka_backend)

    for (host, dev) in zip(host_arrays, dev_arrays)
        copyto!(host, dev)
    end
    cells !== nothing && fill!(cells.known, true)
    return nothing
end
