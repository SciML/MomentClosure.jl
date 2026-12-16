function generate_central_moment_eqs(
        drift_eqs::AbstractVector{Equation}, diff::AbstractArray,
        m_order::Int, q_order::Int, vars, name, ps, iv; system_kwargs = (;)
    )

    m_order >= 1 || throw(ArgumentError("m_order must be at least 1"))
    N = length(drift_eqs)
    drift = [e.rhs for e in drift_eqs]
    diff_mat = diff * transpose(diff)
    smap = Dict(Pair.(vars, 1:length(vars)))

    if iszero(q_order)
        try
            _, _, drift_order = polynomial_propensities(drift, smap)
            _, _, diff_order = polynomial_propensities(value.(diff_mat), smap)
            q_order = m_order + max(drift_order - 1, diff_order - 2, 0)
        catch e
            error("non-polynomial rates (OR A BUG): please specify q_order.\n" * string(e))
        end
    end
    q_order >= m_order || throw(ArgumentError("q_order = $q_order must be at least m_order = $m_order"))

    iter_all = construct_iter_all(N, q_order)
    iter_m = filter(x -> 1 < sum(x) <= m_order, iter_all)
    iter_q = filter(x -> m_order < sum(x) <= q_order, iter_all)
    iter_1 = filter(x -> sum(x) == 1, iter_all)

    μ = define_μ(iter_1, iv)
    M = define_M(iter_all, iv)

    dict_vars_to_μ = Dict(zip(vars, values(μ)))

    Df = Vector{Dict}(undef, N)
    derivs = Dict()
    for i in 1:N
        for iter in iter_all
            derivs[iter] = drift[i]
            for j in 1:N
                for d in 1:iter[j]
                    derivs[iter] = expand_derivatives(Differential(vars[j])(derivs[iter]), true)
                end
            end
            derivs[iter] = substitute(derivs[iter], dict_vars_to_μ)
        end
        Df[i] = copy(derivs)
    end

    Dg = Matrix{Dict}(undef, N, N)
    derivs = Dict()
    for i in 1:N
        for j in 1:N
            for iter in iter_all
                derivs[iter] = diff_mat[i, j]
                for k in 1:N
                    for d in 1:iter[k]
                        derivs[iter] = expand_derivatives(Differential(vars[k])(derivs[iter]), true)
                    end
                end
                derivs[iter] = substitute(derivs[iter], dict_vars_to_μ)
            end
            Dg[i, j] = copy(derivs)
        end
    end

    eqs = Equation[]
    for i in 1:N
        poly = sum(Df[i][j] * M[j] * (1 // multi_factorial(j)) for j in iter_all)
        push!(eqs, Differential(iv)(μ[iter_1[i]]) ~ tidy_numbers(expand(poly)))
    end

    for iter in iter_m

        iterq2 = filter(x -> sum(x) <= q_order - sum(iter) + 2, iter_all)
        iterq1 = filter(x -> sum(x) <= q_order - sum(iter) + 1, iterq2)

        term1 = 0
        for i in 1:N
            iszero(iter[i]) ? continue :
                gradf = iter[i]
            gradh = iter .- iter_1[i]
            term1 += sum(gradf * Df[i][j] * M[gradh .+ j] * (1 // multi_factorial(j)) for j in iterq1)
            term1 -= sum(gradf * Df[i][j] * M[gradh] * M[j] * (1 // multi_factorial(j)) for j in iter_all)
        end

        term2 = 0
        for i in 1:N
            for j in 1:N
                (i == j && isone(iter[i])) || (iszero(iter[i]) || iszero(iter[j])) ? continue :
                    hji = iter .- (iter_1[i] .+ iter_1[j])
                hji_factor = i == j ? iter[i] * (iter[i] - 1) : iter[i] * iter[j]

                term2 += hji_factor * sum(Dg[i, j][k] * M[hji .+ k] * (1 // multi_factorial(k)) for k in iterq2)
            end
        end

        push!(eqs, Differential(iv)(M[iter]) ~ tidy_numbers(expand(term1 + term2 / 2)))

    end

    odename = Symbol(name, "_central_moment_eqs_m", m_order, "_q", q_order)
    odes = complete(System(eqs, iv, lhs_variables(eqs), ps; name = odename, system_kwargs...))

    return CentralMomentEquations(odes, smap, μ, M, N, m_order, q_order, iter_all, iter_m, iter_q, iter_1, Dict())
end

"""
    generate_central_moment_eqs(sys::System, m_order::Int, q_order::Int=0)

Given an SDE [`System`](https://docs.sciml.ai/ModelingToolkit/stable/systems/System/),
return the [`CentralMomentEquations`](@ref) of the system generated up to `m_order`.

# Notes
- Noise terms of the form ``ν\\sqrt{|a|}``, which `Catalyst.sde_model` adds for the
  chemical Langevin equation by default, are supported by replacing ``|a|`` with ``a``,
  which assumes that the propensities ``a`` are non-negative.
- Systems with brownians are first converted using `mtkcompile`.
"""
function generate_central_moment_eqs(sys::System, m_order::Int, q_order::Int = 0)
    order = unknowns(sys)
    sys = noise_form(sys)
    check_supported(sys)
    eqs, noise, vars, iv = sde_parts(sys, order)
    return generate_central_moment_eqs(
        eqs, noise, m_order, q_order, vars, nameof(sys), all_parameters(sys), iv;
        system_kwargs = forwarded_kwargs(sys)
    )
end
