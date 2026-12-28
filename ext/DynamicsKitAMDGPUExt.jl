module DynamicsKitAMDGPUExt

using DynamicsKit
using AMDGPU

DynamicsKit._dynamicskit_gpu_available(::Val{:amdgpu}) = AMDGPU.functional()

DynamicsKit._dynamicskit_gpu_unavailable_reason(::Val{:amdgpu}) =
    "AMDGPU.jl is loaded but reports no functional ROCm device (AMDGPU.functional() == false): check " *
    "the ROCm stack and that a supported AMD GPU is present."

DynamicsKit._dynamicskit_gpu_backend(::Val{:amdgpu}) = AMDGPU.ROCBackend()

end # module
