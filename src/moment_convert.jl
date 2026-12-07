"""
    cumulants_to_raw_moments(N::Int, max_order::Int; μ=nothing, iv=nothing)

Express all `N`-variate cumulants ``κ`` up to order given by `max_order`
in terms of raw moments ``μ``. Return a Dictionary mapping from
vector ``\\mathbf{i}`` (that indicates the cumulant ``κ_{\\mathbf{i}}``)
to the corresponding raw moment expressions. The raw moments are the given `μ`, or
moment variables of the time variable `iv`.

# Example

```julia
cumulants_to_raw_moments(2, 2; iv = default_t())

Dict{Any,Any} with 5 entries:
  (1, 0) => μ₁₀(t)
  (2, 0) => μ₂₀(t) - ((μ₁₀(t))^2)
  (0, 1) => μ₀₁(t)
  (0, 2) => μ₀₂(t) - ((μ₀₁(t))^2)
  (1, 1) => μ₁₁(t) - ((μ₀₁(t))*(μ₁₀(t)))
```
"""
function cumulants_to_raw_moments(N::Int, max_order::Int; μ = nothing, iv = nothing)

    # following Smith (1995)

    iter_all = construct_iter_all(N, max_order)
    iter_1 = filter(x -> sum(x) == 1, iter_all)

    if isnothing(μ)
        μ = define_μ(iter_all, required_iv(iv))
    else
        (μ isa AbstractDict) && length(μ) == length(iter_all) ||
            throw(ArgumentError("passed arguments are inconsistent (μ vs N & order)"))
    end

    K = Dict()
    μ_star = Dict()

    μ_star[Tuple(fill(0, N))] = 1
    for i in 1:N
        eᵢ = iter_1[i]
        K[eᵢ] = μ[eᵢ]
        μ_star[eᵢ] = -μ[eᵢ]
    end

    for order in 2:max_order

        iter_order = filter(x -> sum(x) == order, iter_all)
        for r in iter_order

            ind = findall(x -> x != 0, r)[end]
            r_sub = r .- iter_1[ind]
            iter_i = filter(x -> all(x .<= r_sub), iter_all)

            suma = 0
            for i in iter_i
                factor = 1
                for j in 1:N
                    factor *= binomial(r_sub[j], i[j])
                end
                suma += factor * μ[r .- i] * μ_star[i]
            end
            K[r] = expand(suma)

            suma = 0
            for i in iter_i
                factor = 1
                for j in 1:N
                    factor *= binomial(r_sub[j], i[j])
                end
                suma += factor * (-K[r .- i]) * μ_star[i]
            end
            μ_star[r] = expand(suma)
        end

    end

    return K

end

"""
    cumulants_to_central_moments(N::Int, max_order::Int; iv)

Express all `N`-variate cumulants ``κ`` up to order given by `max_order`
in terms of central moments ``M``. Return a Dictionary mapping from vector 
``\\mathbf{i}`` (that indicates the cumulant ``κ_{\\mathbf{i}}``) to the 
corresponding central moment expressions.
"""
function cumulants_to_central_moments(N::Int, max_order::Int; iv)

    # obtain cumulants up to (m_order)^th order in terms of
    # central moments using formula from Balakrishnan et al. (1998)

    K = Dict()
    M_star = Dict()

    iter_all = construct_iter_all(N, max_order)
    iter_1 = filter(x -> sum(x) == 1, iter_all)
    μ = define_μ(iter_1, iv)
    M = define_M(iter_all, iv)

    M_star[ntuple(_ -> 0, N)] = 1
    for i in 1:N
        eᵢ = iter_1[i]
        K[eᵢ] = μ[eᵢ]
        M_star[eᵢ] = 0
    end

    for order in 2:max_order
        # going up through the orders iteratively to build up the expressions (could do recursively?)

        iter_order = filter(x -> sum(x) == order, iter_all)
        for r in iter_order

            ind = findall(x -> x != 0, r)[end]
            r_sub = r .- iter_1[ind]
            iter_i = filter(x -> all(x .<= r_sub), iter_all)
            # find the cumulant \kappa_{\bm{r}}
            suma = 0
            for i in iter_i
                factor = 1
                for j in 1:N
                    factor *= binomial(r_sub[j], i[j])
                end
                suma += factor * M[r .- i] * M_star[i]
            end
            K[r] = expand(suma)

            # Find the central moment M^*_{\bm{r}}
            suma = 0
            for i in iter_i
                factor = 1
                for j in 1:N
                    factor *= binomial(r_sub[j], i[j])
                end
                suma += factor * (-K[r .- i]) * M_star[i]
            end
            suma -= -μ[iter_1[ind]] * M_star[r_sub]
            M_star[r] = expand(suma)

        end

    end

    return K

end


function raw_to_central_moments(N::Int, order::Int; μ = nothing, bernoulli = false, iv = nothing)

    # Return a dictionary of central moments expressed in terms of raw moments
    # example use:
    # 1 raw_to_central = raw_to_central_moments(2, 3; iv = t)
    # 2 M₁₂ = raw_to_central[(1,2)] = 2 μ₁₀ μ₀₁² - 2μ₁₁μ₀₁ - μ₀₂μ₁₀ + μ₁₂
    # note that μ is an optional argument which can be used to pass
    # arbitrary values/symbols for each raw moment (different from default μᵢ)

    iter_all = construct_iter_all(N, order)
    iter_μ = filter(x -> sum(x) == 1, iter_all)

    # a passed μ may contain rational expressions whose compact form should be simplified carefully
    tidy = isnothing(μ) ? expand : x -> simplify(x; simplify_fractions = false)
    if isnothing(μ)
        μ = define_μ(iter_all, required_iv(iv))
    elseif !(μ isa AbstractDict) || length(μ) != length(iter_all)
        if bernoulli
            iter_all = keys(μ)
        else
            error("passed arguments are inconsistent (μ vs N & order)")
        end
    else
        iter_all = construct_iter_all(N, order)
    end
    raw_to_central = Dict()
    for i in iter_all
        raw_to_central[i] = tidy(raw_to_central_moment(i, μ, iter_μ, iter_all))
    end

    return raw_to_central

end

# Central moment i expressed in terms of raw moments μ
function raw_to_central_moment(i, μ, iter_μ, iter_j = lower_indices(i))
    suma = 0
    for j in Iterators.filter(x -> all(x .<= i), iter_j)
        term = μ[i .- j]
        for (k, e_k) in enumerate(iter_μ)
            term *= (-1)^(j[k]) * binomial(i[k], j[k]) * μ[e_k]^j[k]
        end
        suma += term
    end
    return suma
end

# Raw moment i expressed in terms of the central moments M and the means μ
function central_to_raw_moment(i, M, μ, iter_μ, iter_j = lower_indices(i))
    suma = 0
    for j in Iterators.filter(x -> all(x .<= i), iter_j)
        term = M[i .- j]
        for (k, e_k) in enumerate(iter_μ)
            term *= binomial(i[k], j[k]) * μ[e_k]^j[k]
        end
        suma += term
    end
    return suma
end

# All index tuples j with j ≤ i component-wise
lower_indices(i) = vec(collect(Iterators.product((0:n for n in i)...)))

# The time variable is needed to define symbolic moments
required_iv(iv) = isnothing(iv) ? throw(ArgumentError("the time variable `iv` is required when `μ` is not given")) : iv

function central_to_raw_moments(N::Int, order::Int; iv)

    # Return a dictionary of raw moments expressed in terms of central moments
    # example use:
    # 1 central_to_raw = central_to_raw_moments(2, 3; iv = t)
    # 2 μ₁₂ = central_to_raw[(1,2)] = 2 M₁₁ μ₀₁ + M₀₂μ₁₀ + M₁₂ + μ₁₀ μ₀₁²

    iter_all = construct_iter_all(N, order)
    iter_μ = filter(x -> sum(x) == 1, iter_all)

    M = define_M(iter_all, iv)
    μ = define_μ(iter_μ, iv)

    central_to_raw = Dict()

    central_to_raw[iter_all[1]] = 1
    for i in iter_all[2:end]
        central_to_raw[i] = expand(central_to_raw_moment(i, M, μ, iter_μ, iter_all))
    end

    return central_to_raw

end
