function generate_raw_moment_eqs(
        drift_eqs::AbstractVector{Equation}, diff_mat::AbstractMatrix,
        m_order::Int, vars, name, ps, iv; system_kwargs = (;)
    )

    m_order >= 1 || throw(ArgumentError("m_order must be at least 1"))
    N = length(drift_eqs)
    drift = [e.rhs for e in drift_eqs]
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
        push!(eqs, Differential(iv)(μ[iter_1[i]]) ~ tidy_numbers(expand(poly)))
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

        push!(eqs, Differential(iv)(μ[iter]) ~ tidy_numbers(expand(term1 + term2 / 2)))
    end

    odename = Symbol(name, "_raw_moment_eqs_m", m_order)
    odes = complete(System(eqs, iv, lhs_variables(eqs), ps; name = odename, system_kwargs...))

    return RawMomentEquations(odes, smap, μ, N, m_order, q_order, iter_all, iter_m, iter_q, iter_1, Dict())
end

"""
    generate_raw_moment_eqs(sys::System, m_order::Int)

Given an SDE [`System`](https://docs.sciml.ai/ModelingToolkit/stable/systems/System/),
return the [`RawMomentEquations`](@ref) of the system generated up to `m_order`.

# Notes
- Noise terms of the form ``ν\\sqrt{|a|}``, which `Catalyst.sde_model` adds for the
  chemical Langevin equation by default, are supported by replacing ``|a|`` with ``a``,
  which assumes that the propensities ``a`` are non-negative.
- Systems with brownians are first converted using `mtkcompile`.
"""
function generate_raw_moment_eqs(sys::System, m_order::Int)
    order = unknowns(sys)
    sys = noise_form(sys)
    check_supported(sys)
    eqs, noise, vars, iv = sde_parts(sys, order)
    return generate_raw_moment_eqs(
        eqs, noise * transpose(noise), m_order, vars, nameof(sys), all_parameters(sys), iv;
        system_kwargs = forwarded_kwargs(sys)
    )
end

# Rewrite sqrt(|a|) as sqrt(a) so that sqrt(a)^2 = a.
# Dropping |·| assumes a ≥ 0, as for the propensities of a chemical Langevin equation.
function polynomial_sqrt(expr)
    ex = value(expr)
    iscall(ex) || return ex
    args = arguments(ex)
    if operation(ex) === sqrt && length(args) == 1
        a = only(args)
        if iscall(a) && operation(a) === abs && length(arguments(a)) == 1
            return sqrt(polynomial_sqrt(only(arguments(a))))
        end
    end
    new_args = map(polynomial_sqrt, args)
    return all(splat(===), zip(args, new_args)) ? ex :
        maketerm(typeof(ex), operation(ex), new_args, metadata(ex))
end

# Decompose chemical Langevin equation into drift and diffusion terms
function langevin_parts(rn, S, a)
    N, R = size(S)
    η = noise_scalings(rn)
    ES = [expected_coeff(S[i, r], 1) for i in 1:N, r in 1:R]
    # treat species as independent for the second moments
    ESS(i, j, r) = i == j ? expected_coeff(S[i, r], 2) : ES[i, r] * ES[j, r]
    # fᵢ = Σᵣ E[Sᵢᵣ] aᵣ
    drift = Num[sum(ES[i, r] * a[r] for r in 1:R) for i in 1:N]
    # Dᵢⱼ = Σᵣ E[Sᵢᵣ Sⱼᵣ] ηᵣ² aᵣ
    diff_mat = Num[sum(ESS(i, j, r) * η[r]^2 * a[r] for r in 1:R) for i in 1:N, j in 1:N]
    return drift, diff_mat
end

# Drift equations, noise matrix, state variables and time variable of an SDE System
# NOTE: state variables follow `order` (`mtkcompile` may reorder them)
function sde_parts(sys::System, order = unknowns(sys))
    iv = get_iv(sys)
    iv === nothing && error("the system has no independent variable")
    noise = get_noise_eqs(sys)
    noise === nothing && error("expected an SDE System with noise equations")
    # a noise vector is diagonal noise: each equation has its own Wiener process
    if noise isa AbstractVector
        noise = Num[i == j ? noise[i] : 0 for i in eachindex(noise), j in eachindex(noise)]
    end
    # Ensure ν⋅sqrt(|a|) becomes ν⋅sqrt(a), so that GGᵀ = ν²⋅a is polynomial
    noise = Num.(polynomial_sqrt.(value.(noise)))
    # order the equations and noise rows as the unknowns, which then index the moments
    vars = sort(unknowns(sys); by = v -> something(findfirst(isequal(v), order), length(order) + 1))
    lhs = [derivative_variable(eq.lhs) for eq in equations(sys)]
    perm = [findfirst(isequal(v), lhs) for v in vars]
    any(isnothing, perm) && error("expected one differential equation per unknown")
    return equations(sys)[perm], noise[perm, :], vars, iv
end
