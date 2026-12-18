function close_eqs(
        sys::MomentEquations, closure_exp::OrderedDict,
        closure::OrderedDict, polynorm::Bool
    )

    closed_eqs = Equation[]
    moments = moment_vars(sys)
    for eq in get_eqs(sys.odes)
        closed_rhs = substitute(eq.rhs, closure_exp)
        # apply binomial expansion on polynomial closures before collecting terms
        polynorm && (closed_rhs = expand(closed_rhs))
        closed_rhs = collect_moments(closed_rhs, moments)
        push!(closed_eqs, Equation(eq.lhs, closed_rhs))
    end

    iv = get_iv(sys)
    ps = all_parameters(get_odes(sys))

    vars = unknowns(sys)[1:(length(sys.iter_1) + length(sys.iter_m))]

    # check for any non-closed moments
    open = setdiff(intersect(mapreduce(eq -> Set(get_variables(eq.rhs)), union, closed_eqs), moments), value.(vars))
    isempty(open) || error("the closure left the moments $(collect(open)) open")

    odename = Symbol(nameof(sys), "_closed")
    odes = complete(System(closed_eqs, iv, vars, ps; name = odename, forwarded_kwargs(get_odes(sys))...))

    return ClosedMomentEquations(odes, closure, sys, compose_resolved(sys.resolved, closure_exp))

end

# Apply `sub` after `resolved`, keeping the existing keys of `resolved`
function compose_resolved(resolved::AbstractDict, sub::AbstractDict)
    composed = Dict{Any, Any}(k => value(substitute(v, sub)) for (k, v) in resolved)
    for (k, v) in sub
        get!(composed, value(k), value(v))
    end
    return composed
end

# Closures are symmetric in the indices: the closure of a moment also gives the closures of
# its permutations. This does not hold when some species are binary.
iters_to_close(iters, binary_vars) = isempty(binary_vars) ? unique(Tuple(sort(collect(i))) for i in iters) : iters
closure_perms(r, binary_vars) = isempty(binary_vars) ? collect(multiset_permutations(r, length(r)))[2:end] : ()

# Conditional closures require m_order to exceed the number of binary species
function check_conditional_order(r, binary_vars)
    # closure needs |r| ≥ 2 (otherwise the conditional moment is undetermined)
    sum(r) < 2 && throw(
        ArgumentError("conditional closures need m_order ≥ $(length(binary_vars) + 1) with $(length(binary_vars)) binary species")
    )
    return nothing
end

"""
    moment_closure(sys::MomentEquations, closure::AbstractString, binary_vars::AbstractVector{<:Integer}=Int[])

Given `MomentEquations`, apply the specified moment closure approximation and return
the [`ClosedMomentEquations`](@ref).

The supported `closure` options are:
- [`"zero"`](@ref zero_closure)
- [`"normal"`](@ref normal_closure)
- [`"log-normal"`](@ref log-normal_closure)
- [`"poisson"`](@ref poisson_closure)
- [`"gamma"`](@ref gamma_closure)
- [`"derivative matching"`](@ref derivative_matching)
- [`"conditional gaussian"`](@ref conditional_gaussian_closure)
- [`"conditional derivative matching"`](@ref conditional_derivative_matching)

# Notes
- `binary_vars` *must* be specified for conditional closures as an array of indices of all species
  (as in [`Catalyst.speciesmap`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.speciesmap))
  whose molecule number is a Bernoulli variable. This way, the properties of Bernoulli variables
  will be used to remove the redundant moment equations and simplify the symbolic expressions. Note that
  `binary_vars` can also be specified for other closures, although the resulting closure will be conceptually
  different from the original (but not necessarily worse).

# Examples
```julia
using Catalyst, MomentClosure

rn = @reaction_network begin
    k, X --> 2X
end
raw_eqs = generate_raw_moment_eqs(rn, 2)
closed_eqs = moment_closure(raw_eqs, "normal")
```
"""
function moment_closure(sys::MomentEquations, closure::AbstractString, binary_vars::AbstractVector{<:Integer} = Int[])
    binary_vars = collect(Int, binary_vars)

    return if closure == "zero"
        zero_closure(sys, binary_vars)
    elseif closure == "normal"
        normal_closure(sys, binary_vars)
    elseif closure == "log-normal"
        log_normal_closure(sys, binary_vars)
    elseif closure == "poisson"
        poisson_closure(sys, binary_vars)
    elseif closure == "gamma"
        gamma_closure(sys, binary_vars)
    elseif closure == "derivative matching"
        derivative_matching(sys, binary_vars)
    elseif closure == "conditional gaussian"
        conditional_gaussian_closure(sys, binary_vars)
    elseif closure == "conditional derivative matching"
        conditional_derivative_matching(sys, binary_vars)
    else
        error(closure * " closure does not exist")
    end

end
