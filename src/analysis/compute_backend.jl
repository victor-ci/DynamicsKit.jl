# CPU or GPU selection for the grid sweeps. A vendor extension in `ext/` adds methods for its `Val{vendor}` to
# `_dynamicskit_gpu_available`, `_dynamicskit_gpu_unavailable_reason` and `_dynamicskit_gpu_backend`.

"""
    ComputeBackend

Supertype of the values of the `backend` keyword: `CPUBackend()` (default), `AutoBackend()` and
`GPUBackend(vendor)`.

A sweep can run on a GPU if the vendor package is loaded, reports a working device, and:

- `bifurcation_map`: `reuse_neighbor_seeds=false`, no linked parameter indices, no `multistability_initial_points`
  and no switching events; for a flow also `lyapunov_enabled=false`.
- `lyapunov_field`: no linked parameter indices for a map; the variational method and a constant section normal for
  a flow.
- Every flow: an out-of-place right-hand side `f_svector`, and for period detection a `precision` of at least
  `100 * eps(Float32)`, the tolerance with which DiffEqGPU locates section crossings.

The `compute_backend` field of a result is `:cpu` or the vendor that ran the sweep.
"""
abstract type ComputeBackend end

"""
    CPUBackend()

Run on the CPU with Julia threads.
"""
struct CPUBackend <: ComputeBackend end

"""
    AutoBackend()

Run on the first available GPU if the call meets the conditions listed at `ComputeBackend`, otherwise on the CPU.
"""
struct AutoBackend <: ComputeBackend end

"""
    GPUBackend(vendor::Symbol)

Run on a GPU of `vendor` (`:cuda` or `:amdgpu`). Throws an `ArgumentError` if no such device is available or the
call does not meet the conditions listed at `ComputeBackend`.
"""
struct GPUBackend{Vendor} <: ComputeBackend end
GPUBackend(vendor::Symbol) = GPUBackend{vendor}()

"""
    cpu_backend() -> CPUBackend

Return `CPUBackend()`.
"""
cpu_backend() = CPUBackend()

"""
    auto_backend() -> AutoBackend

Return `AutoBackend()`.
"""
auto_backend() = AutoBackend()

"""
    gpu_backend(vendor::Symbol) -> GPUBackend

Return `GPUBackend(vendor)`. Availability is checked when a sweep starts.
"""
gpu_backend(vendor::Symbol) = GPUBackend(vendor)

"""
    gpu_vendor(backend::GPUBackend) -> Symbol

Return the vendor of a GPU backend.
"""
gpu_vendor(::GPUBackend{Vendor}) where Vendor = Vendor

_dynamicskit_gpu_available(::Val) = false
_dynamicskit_gpu_unavailable_reason(::Val) = "no matching DynamicsKit GPU extension is loaded"
function _dynamicskit_gpu_backend(::Val{Vendor}) where Vendor
    throw(ArgumentError("No DynamicsKit GPU extension is loaded or available for vendor :$(Vendor)."))
end

# Called before a DiffEqGPU ensemble starts. The CUDA extension enlarges the device heap here.
_prepare_continuous_gpu_backend(ka_backend, trajectories::Int) = nothing

# Vendors that `available_gpu_backends` and `AutoBackend` try, in this order. `:metal` never reports a device, see its
# extension.
const _KNOWN_GPU_VENDORS = (:cuda, :amdgpu, :metal)

"""
    gpu_backend_available(vendor::Symbol) -> Bool
    gpu_backend_available(backend::GPUBackend) -> Bool

Return whether the package of the GPU vendor is loaded and reports a working device.
"""
gpu_backend_available(vendor::Symbol) = _dynamicskit_gpu_available(Val(vendor))
gpu_backend_available(::GPUBackend{Vendor}) where Vendor = gpu_backend_available(Vendor)

"""
    available_gpu_backends() -> Vector{Symbol}

Return the GPU vendors for which `gpu_backend_available` is true.
"""
available_gpu_backends() = Symbol[vendor for vendor in _KNOWN_GPU_VENDORS if gpu_backend_available(vendor)]

function _first_available_gpu_vendor()
    for vendor in _KNOWN_GPU_VENDORS
        gpu_backend_available(vendor) && return vendor
    end
    return nothing
end

# Validate serialized provenance before `Symbol` conversion because interned symbols are never collected.
const _SERIALIZABLE_COMPUTE_BACKEND_NAMES = Set{String}(String.((:cpu, _KNOWN_GPU_VENDORS..., :_ka_cpu_test)))

function _compute_backend_symbol(name::AbstractString)
    name in _SERIALIZABLE_COMPUTE_BACKEND_NAMES || throw(ArgumentError(
        "Unknown computeBackend value $(repr(name)); expected one of " *
        "$(sort(collect(_SERIALIZABLE_COMPUTE_BACKEND_NAMES)))."
    ))
    return Symbol(name)
end

# Runs the GPU kernels on the CPU, for tests without a device. It is not in `_KNOWN_GPU_VENDORS`, so `AutoBackend`
# never selects it.
_dynamicskit_gpu_available(::Val{:_ka_cpu_test}) = true
_dynamicskit_gpu_backend(::Val{:_ka_cpu_test}) = KernelAbstractions.CPU()

# Returns the KernelAbstractions backend and its vendor, or `(nothing, :cpu)` for the CPU sweep. `eligible` is the
# condition of the calling sweep; `requirement_text` describes it in the error message.
_resolve_gpu_backend(::CPUBackend, eligible::Bool, analysis_name::AbstractString, requirement_text::AbstractString) = (nothing, :cpu)

function _resolve_gpu_backend(::AutoBackend, eligible::Bool, analysis_name::AbstractString, requirement_text::AbstractString)
    eligible || return (nothing, :cpu)
    vendor = _first_available_gpu_vendor()
    vendor === nothing && return (nothing, :cpu)
    return (_dynamicskit_gpu_backend(Val(vendor)), vendor)
end

function _resolve_gpu_backend(backend::GPUBackend{Vendor}, eligible::Bool, analysis_name::AbstractString, requirement_text::AbstractString) where Vendor
    eligible || throw(ArgumentError(
        "GPU backend :$(Vendor) was explicitly requested for $(analysis_name), but this call is not " *
        "GPU-eligible: $(analysis_name) GPU acceleration requires $(requirement_text). " *
        "Use backend=CPUBackend() (the default) for this call."
    ))
    gpu_backend_available(Vendor) || throw(ArgumentError(
        "GPU backend :$(Vendor) was explicitly requested for $(analysis_name), but is not available " *
        "($(_dynamicskit_gpu_unavailable_reason(Val(Vendor)))). " *
        "Available GPU vendors in this session: $(available_gpu_backends())."
    ))
    return (_dynamicskit_gpu_backend(Val(Vendor)), Vendor)
end

# DiffEqGPU fixes the root-finding tolerance of a section crossing at this value when it converts the callback.
# With a smaller `precision` the closure test would respond to the error of the crossing, and the period could
# differ from the CPU result.
const _CONTINUOUS_GPU_ROOTFIND_ABSTOL = 100 * eps(Float32)

_continuous_gpu_precision_ok(precision::Real) = precision >= _CONTINUOUS_GPU_ROOTFIND_ABSTOL

function _resolve_continuous_gpu_backend(backend::ComputeBackend, sys::ContinuousODE,
                                         structural_eligible::Bool, precision::Real,
                                         analysis_name::AbstractString,
                                         structural_requirement_text::AbstractString)
    has_rhs = has_continuous_gpu_rhs(sys)
    precision_ok = _continuous_gpu_precision_ok(precision)
    eligible = structural_eligible && has_rhs && precision_ok
    requirement = string(
        structural_requirement_text,
        "; a GPU out-of-place StaticArray right-hand side on the system (built-in continuous systems ",
        "provide one — imported/user systems that supply only an in-place RHS do not)",
        "; and a closure precision ≥ $(_CONTINUOUS_GPU_ROOTFIND_ABSTOL) (the fixed GPU section-crossing ",
        "localization floor, below which closure-based period detection cannot be guaranteed to match the CPU path)",
    )
    return _resolve_gpu_backend(backend, eligible, analysis_name, requirement)
end

function _resolve_variational_lyapunov_gpu_backend(backend::ComputeBackend, sys::ContinuousODE,
                                                    analysis_name::AbstractString)
    normal = sys.section.constant_normal
    has_normal = length(normal) == sys.dim && all(isfinite, normal) && any(x -> !iszero(x), normal)
    # The variational estimate has no closure test, so 1.0 meets the condition on `precision`.
    return _resolve_continuous_gpu_backend(backend, sys, has_normal, 1.0, analysis_name,
        "a constant section normal on the system's PoincareSection " *
        "(built-in continuous systems provide this; user-defined systems without constant_normal " *
        "can still run the variational estimator on the CPU, backend=CPUBackend())")
end

function _gpu_allocate_like(ka_backend, arr::AbstractArray{T}) where T
    return KernelAbstractions.allocate(ka_backend, T, size(arr)...)
end

function _gpu_upload(ka_backend, arr::AbstractArray{T}) where T
    dev = _gpu_allocate_like(ka_backend, arr)
    copyto!(dev, arr)
    return dev
end
