# Metal has no Float64, and Float32 would change results near regime boundaries. The extension exists so that a
# request for `:metal` fails with this reason.
module DynamicsKitMetalExt

using DynamicsKit
using Metal

DynamicsKit._dynamicskit_gpu_available(::Val{:metal}) = false

DynamicsKit._dynamicskit_gpu_unavailable_reason(::Val{:metal}) =
    "Apple/Metal GPUs have no double-precision (Float64) hardware support, which this library " *
    "requires for scientifically valid period/Lyapunov closure comparisons; DynamicsKit does not " *
    "offer a reduced-precision (Float32) fallback. Use :cuda or :amdgpu (both FP64-capable) instead."

function DynamicsKit._dynamicskit_gpu_backend(::Val{:metal})
    throw(ArgumentError(
        "GPU backend :metal is not offered by DynamicsKit: " *
        DynamicsKit._dynamicskit_gpu_unavailable_reason(Val(:metal))
    ))
end

end # module
