function generate_raw_moment_eqs(
        drift_eqs::AbstractVector{Equation}, diff::AbstractArray,
        m_order::Int, vars, name, ps, iv
    )

    N = length(drift_eqs)
    drift = [e.rhs for e in drift_eqs]
    diff_mat = diff * transpose(diff)
    smap = Dict(Pair.(vars, 1:length(vars)))

    drift_factors, drift_powers, drift_order = polynomial_propensities(drift, smap)
    diff_factors, diff_powers, diff_order = polynomial_propensities(value.(diff_mat), smap)
    q_order = m_order + max(drift_order - 1, diff_order - 2, 0)

    iter_all = construct_iter_all(N, q_order)
    iter_m = filter(x -> 1 < sum(x) <= m_order, iter_all)
    iter_q = filter(x -> m_order < sum(x) <= q_order, iter_all)
    iter_1 = filter(x -> sum(x) == 1, iter_all)

    μ = define_μ(iter_all, iv)
    eqs = Equation[]

    for i in 1:N
        poly = sum(drift_factors[i][j] * μ[Tuple(drift_powers[i][j])] for j in 1:length(drift_factors[i]))
        push!(eqs, Differential(iv)(μ[iter_1[i]]) ~ expand(poly))
    end

    for iter in iter_m

        term1 = 0
        for i in 1:N
            iszero(iter[i]) ? continue :
                gradf = iter[i]
            gradh = iter .- iter_1[i]
            term1 += gradf * sum(
                μ[gradh .+ Tuple(drift_powers[i][j])] * drift_factors[i][j]
                    for j in 1:length(drift_factors[i])
            )
        end

        term2 = 0
        for i in 1:N
            for j in 1:N
                (i == j && isone(iter[i])) || (iszero(iter[i]) || iszero(iter[j])) ? continue :
                    hji = iter .- (iter_1[i] .+ iter_1[j])
                hji_factor = i == j ? iter[i] * (iter[i] - 1) : iter[i] * iter[j]
                term2 += hji_factor * sum(
                    μ[hji .+ Tuple(diff_powers[i, j][k])] * diff_factors[i, j][k]
                        for k in 1:length(diff_factors[i, j])
                )
            end
        end

        push!(eqs, Differential(iv)(μ[iter]) ~ expand(term1 + term2 / 2))
    end

    odename = Symbol(name, "_raw_moment_eqs_m", m_order)
    odes = System(eqs, iv, extract_variables(eqs, μ), ps; name = odename)

    return RawMomentEquations(odes, smap, μ, N, m_order, q_order, iter_all, iter_m, iter_q, iter_1)
end

"""
    generate_raw_moment_eqs(sys::System, m_order::Int)

Given an SDE [`System`](https://docs.sciml.ai/ModelingToolkit/stable/systems/System/),
return the [`RawMomentEquations`](@ref) of the system generated up to `m_order`.
"""
function generate_raw_moment_eqs(sys::System, m_order::Int)
    eqs, noise, vars, iv = sde_parts(sys)
    return generate_raw_moment_eqs(eqs, noise, m_order, vars, nameof(sys), parameters(sys), iv)
end

# Drift equations, noise matrix, state variables and time variable of an SDE System
function sde_parts(sys::System)
    iv = get_iv(sys)
    iv === nothing && error("the system has no independent variable")
    noise = get_noise_eqs(sys)
    noise === nothing && error("expected an SDE System with noise equations")
    # a noise vector is diagonal noise: each equation has its own Wiener process
    if noise isa AbstractVector
        noise = Num[i == j ? noise[i] : 0 for i in eachindex(noise), j in eachindex(noise)]
    end
    # order the equations and noise rows as the unknowns, which then index the moments
    vars = unknowns(sys)
    lhs = [derivative_variable(eq.lhs) for eq in equations(sys)]
    perm = [findfirst(isequal(v), lhs) for v in vars]
    any(isnothing, perm) && error("expected one differential equation per unknown")
    return equations(sys)[perm], noise[perm, :], vars, iv
end

#=
function generate_raw_moment_eqs(drift_eqs::AbstractVector{Equation}, diff::AbstractArray{T}, 
                                 m_order::Int, vars, name, ps, iv) where T <: Union{Sym, Num}

    N = length(drift_eqs)
    drift = [e.rhs for e in drift_eqs]
    diff_mat = diff*transpose(diff)

    q_order = m_order + max(maximum(degree(eq, vars) for eq in drift) - 1, maximum(degree(eq, vars) for eq in diff_mat) - 2)
    iter_all = construct_iter_all(N, q_order)
    iter_m = filter(x -> 1 < sum(x) <= m_order, iter_all)
    iter_q = filter(x -> m_order < sum(x) <= q_order, iter_all)
    iter_1 = filter(x -> sum(x) == 1, iter_all)

    μ = define_μ(iter_all, iv)
    mono_to_moment = OrderedDict(prod(vars.^iter) => μ[iter] for iter in iter_all)
    mom_eqs = Equation[]
    moms = []
    for iter in vcat(iter_1, iter_m)
        mono = prod(vars.^iter)
        H = hessian(mono, vars)
        poly = sum(drift .* gradient(mono, vars)) + 1/2*sum(diff_mat[i,:]'*H[:,i] for i in 1:N )
        push!(mom_eqs, Differential(iv)(mono_to_moment[mono]) ~ poly_subs(poly, mono_to_moment, ps, true))
    end

    odename = Symbol(name, "_raw_moment_eqs_m", m_order)
    odes = System(mom_eqs, iv, moms, ps; name=odename)

    RawMomentEquations(odes, μ, N, m_order, q_order, iter_all, iter_m, iter_q, iter_1)
end

=#
