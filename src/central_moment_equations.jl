#= An assembly of functions enabling the generation of moment
   equations for any chemical reaction network with any type of
   (infinitely differentiable) propensities up to arbitrary order =#

# Multivariate factorial of a moment index i, e.g. i = (a, b, c) gives a!b!c!
multi_factorial(i) = prod(factorial, i; init = 1)

# Return true if `expr` contains a division whose denominator depends on `species_set`.
function _has_species_denominator(expr, species_set)
    ex = value(expr)
    if isdiv(ex)
        num, den = arguments(ex)
        query(x -> x in species_set, den) && return true
        return _has_species_denominator(num, species_set)
    elseif iscall(ex)
        return any(a -> _has_species_denominator(a, species_set), arguments(ex))
    end
    return false
end

"""
    generate_central_moment_eqs(rn::ReactionSystem, m_order::Int, q_order::Int=0;
                                langevin::Bool=false,
                                combinatoric_ratelaws::Bool=get_combinatoric_ratelaws(rn),
                                smap=speciesmap(rn))

Given a [`ReactionSystem`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.ReactionSystem)
return the [`CentralMomentEquations`](@ref) of the system generated up to `m_order`.

Notes:
- `rn` must be complete, as returned by `@reaction_network` or `complete(rn)`. Non-reaction
  equations, events and spatial networks are not supported.
- if `q_order` is not specified by the user, it is assumed that the reaction network
  contains *only* polynomial propensity functions and hence `q_order` is determined
  automatically as in [`generate_raw_moment_eqs`](@ref). However, `q_order` must
  be specified if non-polynomial propensities are included. Note that the expansion
  order ``q`` denotes the highest order of central moments which will be included
  in the ODEs [(due to the Taylor expansion of propensity functions)](@ref central_moment_eqs).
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
central_eqs = generate_central_moment_eqs(rn, 2)
```
"""
function generate_central_moment_eqs(
        rn::ReactionSystem, m_order::Int, q_order::Int = 0;
        langevin::Bool = false,
        combinatoric_ratelaws::Bool = get_combinatoric_ratelaws(rn),
        smap = speciesmap(rn)
    )

    m_order >= 1 || throw(ArgumentError("m_order must be at least 1"))
    check_supported(rn)
    smap = copy(smap) # speciesmap(rn) is Catalyst's cache (can get emptied)
    N = numspecies(rn)   # no. of molecular species in the network
    R = numreactions(rn) # no. of reactions in the network
    iv = get_iv(rn)      # independent variable (usually time)
    a = propensities(rn; combinatoric_ratelaws) # propensity functions of all reactions in the network
    S = get_stoichiometry(rn, smap) # net stoichiometric matrix
    # define the number of molecules of each species as a variable (required for the differentiation),
    # ordered as in smap so that index i refers to the same species as in S and the moments
    n = first.(sort(collect(smap), by = last))

    if langevin
        drift, diff_mat = langevin_parts(rn, S, a)

        return generate_central_moment_eqs(
            Equation[Differential(iv)(s) ~ d for (s, d) in zip(n, drift)],
            diff_mat, m_order, q_order, n, nameof(rn), parameters(rn), iv;
            system_kwargs = forwarded_kwargs(rn)
        )

    end

    # quite messy way to check whether all propensity functions are polynomials
    # and extract the moment expansion order automatically (if not set by the user)
    if iszero(q_order)
        try
            _, _, poly_order = polynomial_propensities(a, smap)
            q_order = m_order + max(poly_order - 1, 0)
        catch e
            error("non-polynomial rates (OR A BUG): please specify q_order.\n" * string(e))
        end
    end
    q_order >= m_order || throw(ArgumentError("q_order = $q_order must be at least m_order = $m_order"))

    # iterator over all moments from lowest to highest moment order
    iter_all = construct_iter_all(N, q_order)
    # iterator over central moments up to order m
    iter_m = filter(x -> 1 < sum(x) <= m_order, iter_all)
    # iterator over central moments of order greater than m up to q_order
    iter_q = filter(x -> m_order < sum(x) <= q_order, iter_all)
    # iterator over the first order central moments
    iter_1 = filter(x -> sum(x) == 1, iter_all)

    #= Define the first order raw moments μ and
       central moments Mᵢ as symbolic variables
       using the functionality of ModelingToolkit.jl =#

    μ = define_μ(iter_1, iv)
    M = define_M(iter_all, iv)
    moments = [collect(values(μ)); collect(values(M))]

    #= Obtain all derivatives of the propensity functions with respect
    to all molecular species up to order defined by q_order.
    For example, Da[2][(1, 2)] is equivalent to (∂³/∂n₁∂n₂²) a₂(μ) =#

    Da = []
    dict_n_to_μ = Dict(zip(n, values(μ)))

    # Differentiate by reusing lower-order derivatives; only invoke fraction cancellation when a
    # denominator depends on the species (avoids compiling multivariate polynomial GCD for mass-action).
    species_set = Set(unwrap.(n))
    for r in 1:R
        derivs = Dict{Any, Any}(iter_all[1] => a[r])
        for k in iter_all[2:end]
            i = findlast(!iszero, k)
            dk = expand_derivatives(Differential(n[i])(derivs[k .- iter_1[i]]))
            derivs[k] = _has_species_denominator(dk, species_set) ? simplify_fractions(dk) : dk
        end
        push!(Da, Dict(k => substitute(d, dict_n_to_μ) for (k, d) in derivs))
    end

    # generate the equations for the first raw moments (means)
    du = []
    for r in 1:R
        suma = 0
        for j in iter_all
            suma = suma + Da[r][j] * M[j] * 1 // multi_factorial(j)
            # here // gives fractions (otherwise it's a float number)
        end

        for i in 1:N
            # mean stoichiometry, as S can contain random variables
            ES = expected_coeff(S[i, r], 1)
            if r == 1
                push!(du, ES * suma)
            else
                du[i] = ES * suma + du[i]
            end
        end
    end
    du = [collect_moments(d, moments) for d in du]

    # generate the equations for the central moments up to order m

    dM = Dict()
    for i in iter_m
        dM[i] = 0
        for r in 1:R
            iter_j = filter(x -> all(x .<= i) && sum(x) <= sum(i) - 1, iter_all)
            for j in iter_j
                factor_j = 1
                for k in 1:N
                    factor_j *= expected_coeff(S[k, r], i[k] - j[k]) * binomial(i[k], j[k])
                end
                # m+1 -> MA_order
                iter_k = filter(x -> sum(x) <= q_order - sum(j), iter_all)
                suma = 0
                for k in iter_k
                    suma += Da[r][k] * M[j .+ k] * 1 // multi_factorial(k)
                end
                dM[i] += factor_j * suma
            end
        end
        for j in 1:N
            if i[j] > 0
                dM[i] -= i[j] * du[j] * M[i .- iter_1[j]]
            end
        end
        dM[i] = collect_moments(dM[i], moments)
    end

    D = Differential(iv)
    eqs = Equation[]
    for i in 1:N
        push!(eqs, D(μ[iter_1[i]]) ~ du[i])
    end
    for i in iter_m
        push!(eqs, D(M[i]) ~ dM[i])
    end

    vars = lhs_variables(eqs)
    odename = Symbol(nameof(rn), "_central_moment_eqs_m", m_order, "_q", q_order)
    odes = complete(System(eqs, iv, vars, get_ps(rn); name = odename, forwarded_kwargs(rn)...))

    return CentralMomentEquations(
        odes,
        smap,
        μ,
        M,
        N,
        m_order,
        q_order,
        iter_all,
        iter_m,
        iter_q,
        iter_1,
        Dict()
    )
end
