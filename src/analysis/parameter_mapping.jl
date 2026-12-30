"""
    inject_param(base_params, index, value, linked_param_indices=Int[]) -> Vector{Float64}

Copy `base_params` and write `value` at `index` and at every linked index.
"""
function inject_param(base_params::AbstractVector{<:Real}, index::Int, value,
                      linked_param_indices::AbstractVector{<:Integer}=Int[])
    p = Vector{Float64}(base_params)
    p[index] = value
    for linked_index in linked_param_indices
        p[linked_index] = value
    end
    return p
end

function _check_param_indices(sys::DynamicalSystem, indices, n::Int)
    all(in(1:n), indices) || throw(ArgumentError(
        "$(sys.name): parameter index $(first(filter(!in(1:n), indices))) is outside the $n parameters of the system."))
end

# `NaN` counts as missing. Most callers overwrite the positions `written`, so these need no value. The continuation of
# a map starts from `placeholder` there.
function _resolve_params(sys::DynamicalSystem, given::AbstractVector{<:Real}, written=Int[]; placeholder=0.0)
    n = max(length(sys.param_names), length(sys.default_params), length(given))
    isempty(sys.param_names) && (n = max(n, maximum(written; init=0)))
    _check_param_indices(sys, written, n)
    params = fill(NaN, n)
    copyto!(params, sys.default_params)
    for (idx, value) in pairs(given)
        isnan(value) || (params[idx] = value)
    end
    for idx in written
        isnan(params[idx]) && (params[idx] = placeholder)
    end
    label(idx) = idx <= length(sys.param_names) ? String(sys.param_names[idx]) : "p[$idx]"
    missing_ones = [label(idx) for idx in 1:n if isnan(params[idx])]
    isempty(missing_ones) || throw(ArgumentError(
        "$(sys.name): no value for $(join(missing_ones, ", ")). Give the full parameter vector " *
        "[$(join(label.(1:n), ", "))] or define `default_params` in the system."))
    return params
end

"""
    build_sweep_params(sys, config, varied_value) -> Vector{Float64}

Return the parameter vector at `varied_value` for a `BruteForceConfig` or `LyapunovConfig`. Values missing in
`config.fixed_params` are taken from `sys.default_params`; an `ArgumentError` names those without a default. `NaN`
counts as missing.
"""
function build_sweep_params(sys::DynamicalSystem, config::Union{BruteForceConfig, LyapunovConfig},
                            varied_value::Real)
    written = [config.param_index; config.linked_param_indices]
    params = _resolve_params(sys, config.fixed_params, written)
    params[written] .= varied_value
    return params
end

"""
    build_basins_params(sys, config::BasinsConfig) -> Vector{Float64}

Return the parameter vector of a basin computation, with `config.bif_param` at `config.param_index`. Missing values
are treated as in [`build_sweep_params`](@ref).
"""
function build_basins_params(sys::DynamicalSystem, config::BasinsConfig)
    params = _resolve_params(sys, config.fixed_params, [config.param_index])
    params[config.param_index] = config.bif_param
    return params
end

"""
    basins_ic_template(sys, config::BasinsConfig) -> SVector

Return the full initial state whose two grid components `basins_of_attraction` overwrites: `config.ic_template`, or
zeros if it is empty. Throws an `ArgumentError` if the template or the grid indices do not fit `sys.dim`.
"""
function basins_ic_template(sys::DynamicalSystem, config::BasinsConfig)
    d = sys.dim
    (1 <= config.x_index <= d && 1 <= config.y_index <= d) ||
        throw(ArgumentError("Basins grid indices ($(config.x_index), $(config.y_index)) must lie in 1:$(d)."))
    config.x_index != config.y_index ||
        throw(ArgumentError("Basins grid indices must differ; both x_index and y_index are $(config.x_index), which would collapse the grid onto a 1-D line."))
    if isempty(config.ic_template)
        return zeros(SVector{d, Float64})
    end
    length(config.ic_template) == d ||
        throw(ArgumentError("BasinsConfig.ic_template has length $(length(config.ic_template)) but the system state dim is $(d)."))
    return SVector{d, Float64}(config.ic_template)
end

"""
    map_param_template(sys, config::BifurcationMapConfig) -> Vector{Float64}

Return the parameter vector of a two-parameter map; its swept entries are overwritten at every grid point. Missing
values are treated as in [`build_sweep_params`](@ref).
"""
function map_param_template(sys::DynamicalSystem, config::BifurcationMapConfig)
    return _resolve_params(sys, config.base_params, [map_a_write_indices(config); map_b_write_indices(config)])
end

"""
    map_a_write_indices(config::BifurcationMapConfig) -> Vector{Int}

Return the parameter positions that take the value of the first map axis.
"""
map_a_write_indices(config::BifurcationMapConfig) = [config.a_index; config.a_linked_param_indices]
"""
    map_b_write_indices(config::BifurcationMapConfig) -> Vector{Int}

Return the parameter positions that take the value of the second map axis.
"""
map_b_write_indices(config::BifurcationMapConfig) = [config.b_index; config.b_linked_param_indices]

function _inject_map_params!(p::Vector{Float64}, a_indices::Vector{Int}, b_indices::Vector{Int}, a_val::Float64, b_val::Float64)
    @inbounds for idx in a_indices
        p[idx] = a_val
    end
    @inbounds for idx in b_indices
        p[idx] = b_val
    end
    return p
end

"""
    map_params_from_template(template, a_indices, b_indices, a_val, b_val) -> Vector{Float64}

Copy `template` and write `a_val` and `b_val` at their indices.
"""
function map_params_from_template(template::Vector{Float64},
                                  a_indices::Vector{Int},
                                  b_indices::Vector{Int},
                                  a_val::Float64,
                                  b_val::Float64)
    return _inject_map_params!(copy(template), a_indices, b_indices, a_val, b_val)
end

"""
    map_params_from_buffer!(buffer, template, a_indices, b_indices, a_val, b_val) -> buffer

Do the same as `map_params_from_template` in `buffer`, without allocation.
"""
function map_params_from_buffer!(buffer::Vector{Float64},
                                 template::Vector{Float64},
                                 a_indices::Vector{Int},
                                 b_indices::Vector{Int},
                                 a_val::Float64,
                                 b_val::Float64)
    copyto!(buffer, template)
    return _inject_map_params!(buffer, a_indices, b_indices, a_val, b_val)
end

"""
    build_map_params(sys, config::BifurcationMapConfig, a_val, b_val) -> Vector{Float64}

Return the parameter vector of the map point `(a_val, b_val)`.
"""
function build_map_params(sys::DynamicalSystem, config::BifurcationMapConfig, a_val::Real, b_val::Real)
    return map_params_from_template(
        map_param_template(sys, config),
        map_a_write_indices(config),
        map_b_write_indices(config),
        Float64(a_val),
        Float64(b_val)
    )
end
