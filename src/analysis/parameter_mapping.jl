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

"""
    build_sweep_params(config::BruteForceConfig, varied_value) -> Vector{Float64}

Return the parameter vector of a one-parameter sweep at `varied_value`. If `config.fixed_params` is empty,
the vector ends at the last swept index, and the entries that are not swept are zero.
"""
function build_sweep_params(config::BruteForceConfig, varied_value::Float64)
    required = max(config.param_index, maximum(config.linked_param_indices; init=0))
    p = isempty(config.fixed_params) ? zeros(Float64, required) : copy(config.fixed_params)
    required <= length(p) || throw(ArgumentError(
        "build_sweep_params: param_index/linked_param_indices reference parameter slot $required, " *
        "but fixed_params has length $(length(p)). Provide a longer fixed_params or check the indices."))
    p[config.param_index] = varied_value
    for idx in config.linked_param_indices
        p[idx] = varied_value
    end
    return p
end

"""
    build_basins_params(config::BasinsConfig) -> Vector{Float64}

Return `config.fixed_params` with `config.bif_param` written at `config.param_index`. If `fixed_params` is empty, the
result is `[config.bif_param]` and `param_index` has no effect.
"""
function build_basins_params(config::BasinsConfig)
    if isempty(config.fixed_params)
        return [config.bif_param]
    else
        p = copy(config.fixed_params)
        p[config.param_index] = config.bif_param
        return p
    end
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

function _map_required_param_len(config::BifurcationMapConfig)
    required_len = max(config.a_index, config.b_index, length(config.base_params))
    for idx in config.a_linked_param_indices
        required_len = max(required_len, idx)
    end
    for idx in config.b_linked_param_indices
        required_len = max(required_len, idx)
    end
    return required_len
end

"""
    map_param_template(config::BifurcationMapConfig) -> Vector{Float64}

Return `config.base_params`, extended with zeros up to the highest parameter index that the map writes.
"""
function map_param_template(config::BifurcationMapConfig)
    required_len = _map_required_param_len(config)
    p = isempty(config.base_params) ? zeros(required_len) : copy(config.base_params)
    if length(p) < required_len
        old_len = length(p)
        resize!(p, required_len)
        fill!(@view(p[(old_len + 1):required_len]), 0.0)
    end
    return p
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
    build_map_params(config::BifurcationMapConfig, a_val, b_val) -> Vector{Float64}

Return the parameter vector of the map point `(a_val, b_val)`.
"""
function build_map_params(config::BifurcationMapConfig, a_val::Float64, b_val::Float64)
    return map_params_from_template(
        map_param_template(config),
        map_a_write_indices(config),
        map_b_write_indices(config),
        a_val,
        b_val
    )
end
