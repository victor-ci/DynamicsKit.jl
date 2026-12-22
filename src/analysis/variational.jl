# First variational equation of a flow, shared by the Lyapunov estimators, the Lyapunov
# spectrum and the Poincaré multipliers.

# Augmented right-hand side for the flow plus its first variational equation. The state
# occupies the first `dim` slots; the tangent block Q (dim × k) is stored flattened after
# it. Two execution paths share one closure: plain Float64 evaluations reuse a
# preallocated ForwardDiff JacobianConfig and work buffers (no per-call allocation), and
# an element-type-generic fallback handles the Dual numbers that stiff Rosenbrock
# W-methods (e.g. `select_ode_solver("auto")`) push through the RHS when differentiating
# it.
function _flow_variational_rhs(sys::ContinuousODE, dim::Int, k::Int, pv::Vector{Float64})
    state_buffer = Vector{Float64}(undef, dim)
    field_buffer = Vector{Float64}(undef, dim)
    jacobian = Matrix{Float64}(undef, dim, dim)
    time_ref = Ref(0.0)
    field! = (out, x) -> (sys.f(out, x, pv, time_ref[]); nothing)
    jac_config = ForwardDiff.JacobianConfig(field!, field_buffer, state_buffer)
    return function (dz, z, p, t)
        T = promote_type(eltype(z), eltype(dz), typeof(t))
        if T === Float64
            time_ref[] = t
            copyto!(state_buffer, 1, z, 1, dim)
            # `jacobian!` also writes the primal f(u) into `field_buffer`, reused as the state derivative.
            ForwardDiff.jacobian!(jacobian, field!, field_buffer, state_buffer, jac_config)
            copyto!(dz, 1, field_buffer, 1, dim)
            Q = reshape(@view(z[(dim + 1):(dim + dim * k)]), dim, k)
            dQ = reshape(@view(dz[(dim + 1):(dim + dim * k)]), dim, k)
            mul!(dQ, jacobian, Q)
        else
            u = collect(T, @view z[1:dim])
            du = Vector{T}(undef, dim)
            sys.f(du, u, pv, t)
            copyto!(dz, 1, du, 1, dim)
            field_ad = x -> begin
                out = similar(x)
                sys.f(out, x, pv, t)
                out
            end
            J = ForwardDiff.jacobian(field_ad, u)
            Q = reshape(@view(z[(dim + 1):(dim + dim * k)]), dim, k)
            dQ = reshape(@view(dz[(dim + 1):(dim + dim * k)]), dim, k)
            mul!(dQ, J, Q)
        end
        return nothing
    end
end
