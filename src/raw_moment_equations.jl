"""
    generate_raw_moment_eqs(rn::ReactionSystem, m_order::Int;
                            langevin::Bool=false,
                            combinatoric_ratelaws::Bool=get_combinatoric_ratelaws(rn),
                            smap=speciesmap(rn))

Given a [`ReactionSystem`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.ReactionSystem)
return the [`RawMomentEquations`](@ref) of the system generated up to `m_order`.

Notes:
- `rn` must be complete, as returned by `@reaction_network` or `complete(rn)`. Non-reaction
  equations, events and spatial networks are not supported.
- The expansion order ``q``, denoted by `q_order` throughout the docs, is automatically
  determined from the given polynomial form of the propensity functions, see the
  [tutorial](@ref main_tutorial) and the [theory section](@ref raw_moment_eqs) for
  more details on how `q_order` is obtained.
- The unknowns of the returned system of ODEs are the moments up to order `m_order`. The
  equations can also contain moments of order up to `q_order`, which can be closed using
  [`moment_closure`](@ref).
- if `langevin=true`, instead of the Chemical Master Equation the Chemical Langevin
  Equation (diffusion approximation) is considered, and the moment equations are
  constructed from the corresponding SDE formulation.
- `combinatoric_ratelaws` sets whether binomials are used in calculating the propensity functions
  of a `ReactionSystem`, see the notes for
  [`Catalyst.jumpratelaw`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.jumpratelaw). By default it follows
  the setting of the `ReactionSystem` (`true` unless `rn` was defined with
  `@combinatoric_ratelaws false`).
- `smap` sets the variable ordering in the moment equations (which index corresponds to which species
  in the reaction network). By default, this is consistent with the internal system ordering
  accessible with [`Catalyst.speciesmap`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.speciesmap).

# Examples
```julia
using Catalyst, MomentClosure

rn = @reaction_network begin
    k, X --> 2X
end
raw_eqs = generate_raw_moment_eqs(rn, 2)
```
"""
function generate_raw_moment_eqs(
        rn::ReactionSystem, m_order::Int;
        langevin::Bool = false,
        combinatoric_ratelaws::Bool = get_combinatoric_ratelaws(rn),
        smap = speciesmap(rn)
    )

    m_order >= 1 || throw(ArgumentError("m_order must be at least 1"))
    check_supported(rn)
    smap = copy(smap) # speciesmap(rn) is Catalyst's cache (can get emptied)
    iv = get_iv(rn)
    N = numspecies(rn)
    S = get_stoichiometry(rn, smap)
    a = propensities(rn; combinatoric_ratelaws)

    if langevin
        drift = S * a
        η = noise_scalings(rn)
        diff = Num[S[i, k] * η[k] * a[k]^(1 // 2) for i in 1:N, k in eachindex(a)]
        n = first.(sort(collect(smap), by = last)) # species in the order set by smap

        return generate_raw_moment_eqs(
            Equation[Differential(iv)(s) ~ d for (s, d) in zip(n, drift)],
            diff, m_order, n, nameof(rn), parameters(rn), iv;
            system_kwargs = forwarded_kwargs(rn)
        )

    end

    term_factors, term_powers, poly_order = polynomial_propensities(a, smap)

    q_order = m_order + max(poly_order - 1, 0)

    # iterator over all moments from lowest to highest moment order
    iter_all = construct_iter_all(N, q_order)
    # iterator over raw moments up to order m
    iter_m = filter(x -> 1 < sum(x) <= m_order, iter_all)
    # iterator over raw moments of order greater than m up to q_order
    iter_q = filter(x -> m_order < sum(x) <= q_order, iter_all)
    # iterator over the first order moments
    iter_1 = filter(x -> sum(x) == 1, iter_all)

    μ = define_μ(iter_all, iv)

    dμ = Dict()
    for i in vcat(iter_1, iter_m)
        dμ[i] = 0
        for r in 1:numreactions(rn)
            iter_j = filter(x -> all(x .<= i) && sum(x) <= sum(i) - 1, iter_all)
            for j in iter_j
                factor_j = 1
                for k in 1:N
                    factor_j *= expected_coeff(S[k, r], i[k] - j[k]) * binomial(i[k], j[k])
                end
                suma = 0
                for k in 1:length(term_factors[r])
                    suma += term_factors[r][k] * μ[j .+ Tuple(term_powers[r][k])]
                end
                dμ[i] += factor_j * suma
            end
        end
        dμ[i] = collect_moments(dμ[i], values(μ))
    end

    D = Differential(iv)
    eqs = Equation[]
    for i in vcat(iter_1, iter_m)
        push!(eqs, D(μ[i]) ~ dμ[i])
    end

    vars = lhs_variables(eqs)
    odename = Symbol(nameof(rn), "_raw_moment_eqs_m", m_order)
    odes = complete(System(eqs, iv, vars, get_ps(rn); name = odename, forwarded_kwargs(rn)...))

    return RawMomentEquations(
        odes,
        smap,
        μ,
        N,
        m_order,
        q_order,
        iter_all,
        iter_m,
        iter_q,
        iter_1,
        Dict(),
    )

end
