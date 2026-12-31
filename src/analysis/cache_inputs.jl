# Comparison of the inputs of a stored result with those of a new call.

# These fields do not change a stored result.
const _CACHE_IGNORED_FIELDS = (:threaded, :cache_enabled)

# Printed in `Main`, the name of a type would depend on the packages that are loaded there.
_stable_text(value) = sprint(show, value; context=:module => Core)

const _PlainReal = Union{AbstractFloat, Integer, Rational, AbstractIrrational}

# The fields of a function are the values it captures, such as the component values of a circuit. Arrays that compute
# their elements, such as interpolations, are recorded by their fields as well.
function _record_input!(inputs::Dict{String, Any}, name::String, value, seen=Base.IdSet{Any}())
    if value isa _PlainReal
        inputs[name] = Float64(value)
    elseif value isa Union{Nothing, Missing, Symbol, AbstractString, AbstractChar, Module}
        inputs[name] = string(value)
    elseif value isa DenseArray{<:_PlainReal} && isbitstype(eltype(value))
        inputs[name] = collect(Float64, value)
    elseif value isa Union{Enum, Type} || (Base.issingletontype(typeof(value)) && !(value isa Function))
        inputs[name] = _stable_text(value)
    elseif !(value isa Ptr) && !(value in seen)
        ismutable(value) && push!(seen, value)
        # The names of anonymous functions differ between sessions.
        if value isa Function && !startswith(string(nameof(value)), '#')
            inputs["name of $name"] = string(nameof(value))
        end
        if value isa DenseArray
            inputs["size($name)"] = collect(Float64, size(value))
            for i in eachindex(value)
                isassigned(value, i) && _record_input!(inputs, "$name[$i]", value[i], seen)
            end
        elseif value isa AbstractDict
            foreach(((key, item),) -> _record_input!(inputs, "$name[$key]", item, seen), pairs(value))
        else
            for field in fieldnames(typeof(value))
                field in _CACHE_IGNORED_FIELDS || !isdefined(value, field) ||
                    _record_input!(inputs, "$name.$field", getfield(value, field), seen)
            end
        end
    end
    return inputs
end

function _value_or_error(f)
    try
        return collect(Float64, f())
    catch err
        err isa InterruptException && rethrow()
        return string(nameof(typeof(err)))
    end
end

_equation_values(sys::DiscreteMap, state, params) = [_value_or_error(() -> sys.f(SVector{sys.dim}(state), params))]

function _equation_values(sys::ContinuousODE, state, params)
    derivative = zero(state)
    return [_value_or_error(() -> (sys.f(derivative, state, params, 0.0); derivative)),
            _value_or_error(() -> [sys.section.condition(state, 0.0, nothing)])]
end

# The code of a function cannot be compared between sessions, so the values of the equations are recorded at a few
# states. Returns `nothing` if the inputs cannot be recorded.
function _cache_inputs(sys::DynamicalSystem, param_sets::Vector{Vector{Float64}}; solver=nothing, others...)
    try
        inputs = Dict{String, Any}("solver type" => _stable_text(typeof(solver)))
        states = [[scale * (1 + 0.1 * i) for i in 1:sys.dim] for scale in (-1.0, 0.1, 1.0, 10.0)]
        # Evaluated before the system is recorded, so that its work buffers hold the same values in every call.
        values = [_equation_values(sys, state, params) for state in states for params in param_sets]
        _record_input!(inputs, "equations", values)
        _record_input!(inputs, "system", sys)
        _record_input!(inputs, "solver", solver)
        _record_input!(inputs, "params", param_sets)
        foreach(((name, value),) -> _record_input!(inputs, String(name), value), pairs(others))
        return inputs
    catch err
        err isa InterruptException && rethrow()
        @warn "The definition of $(sys.name) or the settings of this call cannot be recorded, so `cache_file` " *
              "is not used." exception=err
        return nothing
    end
end

function _changed_inputs(stored::AbstractDict, current::AbstractDict)
    names = union(keys(stored), keys(current))
    return sort!([name for name in names if !isequal(get(stored, name, missing), get(current, name, missing))])
end
