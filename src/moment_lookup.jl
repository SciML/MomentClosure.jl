"""
    raw_moment(eqs::MomentEquations, moment)

Return the raw moment ``⟨X^{n_1} Y^{n_2} \\cdots⟩``, written in the variables of the moment
equations `eqs`. The `moment` is given by a monomial `X^n₁ * Y^n₂ * ⋯` or by an index `(n₁, n₂, …)`,
with the species ordered as in `speciesmap(eqs)`. This can be used to index a solution of `eqs`,
e.g. `sol[raw_moment(eqs, X^2)]`.

The result depends on how `eqs` represents the moment:
- an unknown of `eqs` is returned as it is;
- a raw moment of central moment equations is converted exactly;
- a moment eliminated by [`bernoulli_moment_eqs`](@ref) is replaced by its reduced form;
- in closed equations, a higher-order moment is replaced by the closure expression;
- in open equations, a higher-order moment is returned as a variable (see
  [`open_moments`](@ref)).

# Notes
- A moment above the expansion order `q_order` raises an `ArgumentError`.
- Indexing a solution with a constant, such as `raw_moment(eqs, 1)`, returns the constant.

# Example
```julia
using Catalyst, MomentClosure

rn = @reaction_network begin
    k, X + Y --> 0
    a, 0 --> X
    b, 0 --> Y
end
X, Y = species(rn)
eqs = moment_closure(generate_raw_moment_eqs(rn, 2), "normal")

raw_moment(eqs, X^2 * Y)    # normal closure of ⟨X²Y⟩
raw_moment(eqs, (2, 1))     # the same moment
central_moment(eqs, X * Y)  # covariance μ₁₁ - μ₁₀μ₀₁
```
"""
raw_moment(eqs::MomentEquations, moment) = lookup_moment(eqs, moment, :raw)

"""
    central_moment(eqs::MomentEquations, moment)

Return the central moment ``⟨(X - ⟨X⟩)^{n_1} (Y - ⟨Y⟩)^{n_2} \\cdots⟩``, written in the
variables of the moment equations `eqs`. The `moment` is given by a monomial
`X^n₁ * Y^n₂ * ⋯` or by an index `(n₁, n₂, …)`. See [`raw_moment`](@ref) for more details.
"""
central_moment(eqs::MomentEquations, moment) = lookup_moment(eqs, moment, :central)

"""
    raw_moment(monomial)

Return a reference to the raw moment given by `monomial = X^n₁ * Y^n₂ * ⋯` in the species.
A problem or solution built with `ODEProblem(eqs, …)` can be indexed with it, giving the same
values as `raw_moment(eqs, monomial)`, e.g. `sol[raw_moment(X^2)]` or
`sol(t; idxs = raw_moment(X^2))`.

# Notes
- Collections used as an index must contain only references, e.g.
  `[raw_moment(X^2), raw_moment(X)]` rather than `[raw_moment(X^2), μ₁₀]`."""
raw_moment(monomial::Union{Num, BasicSymbolic}) = MomentRef(monomial, :raw)

"""
    central_moment(monomial)

Return a reference to the central moment given by `monomial = X^n₁ * Y^n₂ * ⋯` in the
species. See [`raw_moment`](@ref) for more details.
"""
central_moment(monomial::Union{Num, BasicSymbolic}) = MomentRef(monomial, :central)

"""
    moments(eqs::MomentEquations, species = all species; order = m_order, moment_type = :raw)

Return all moments up to `order` involving only the given `species`, written in the variables
of `eqs` as by [`raw_moment`](@ref) and [`central_moment`](@ref). Species can be given as
variables or names (Symbols). The `order` cannot exceed `m_order`, the order of the moment equations.

Selecting several species returns all of their moments, including mixed moments such as ``⟨XZ⟩``.

# Notes
- Each moment appears only once, so for a Bernoulli species `g`, ``⟨g^2⟩`` is left out as it
  equals ``⟨g⟩``.
- For `moment_type = :central`, the first-order moments are the means.

# Example
```julia
using Catalyst, MomentClosure

rn = @reaction_network begin
    (a, b), 0 <--> X
    k, X --> X + Z
    d, Z --> 0
end
X, Z = species(rn)
eqs = generate_raw_moment_eqs(rn, 2)

moments(eqs, [X, Z])                    # ⟨X⟩, ⟨Z⟩, ⟨X²⟩, ⟨XZ⟩, ⟨Z²⟩
[moments(eqs, [X]); moments(eqs, [Z])]  # ⟨X⟩, ⟨X²⟩, ⟨Z⟩, ⟨Z²⟩
moments(eqs; moment_type = :central)    # means, variances and covariance
```
"""
function moments(eqs::MomentEquations, species = ordered_species(eqs); order = nothing, moment_type::Symbol = :raw)
    check_moment_type(moment_type)
    sys = eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs
    order = something(order, sys.m_order)
    (order isa Integer && 1 <= order <= sys.m_order) || throw(
        ArgumentError("order must be an integer from 1 to $(sys.m_order), got $order")
    )
    species isa Union{Symbol, Num, BasicSymbolic} && (species = (species,))
    selected = Set(species_position(sys, s) for s in species)
    indices = filter(i -> sum(i) > 0 && all(iszero(n) for (k, n) in enumerate(i) if !(k in selected)), construct_iter_all(sys.N, order))
    return unique(Num[lookup_moment(eqs, i, sum(i) == 1 ? :raw : moment_type) for i in indices])
end

"""
    raw_moments(eqs::MomentEquations, species = all species; order = m_order)

Return the raw moments up to `order` involving only the given `species`. See
[`moments`](@ref) for details, and [`get_raw_moments`](@ref) for sample moments of ensemble simulations.
"""
raw_moments(eqs::MomentEquations, species = ordered_species(eqs); order = nothing) =
    moments(eqs, species; order, moment_type = :raw)

"""
    central_moments(eqs::MomentEquations, species = all species; order = m_order)

Return the means of the given `species` and their central moments up to `order`. See
[`moments`](@ref) for details, and [`get_central_moments`](@ref) for sample moments of ensemble
simulations.
"""
central_moments(eqs::MomentEquations, species = ordered_species(eqs); order = nothing) =
    moments(eqs, species; order, moment_type = :central)

# Position of a species in speciesmap(eqs)
function species_position(eqs::MomentEquations, s)
    for (x, k) in speciesmap(eqs)
        (s isa Symbol ? getname(x) === s : isequal(value(x), value(s))) && return k
    end
    throw(ArgumentError("$s is not a species of the moment equations"))
end

check_moment_type(moment_type::Symbol) = moment_type in (:raw, :central) ||
    throw(ArgumentError("moment_type must be :raw or :central, got :$moment_type"))

function moment_index(eqs::MomentEquations, moment)
    moment isa Tuple || return Tuple(monomial_powers(moment, value.(ordered_species(eqs))))
    N = length(speciesmap(eqs))
    (length(moment) == N && all(n -> n isa Integer && n >= 0, moment)) || throw(
        ArgumentError("expected an index tuple of $N non-negative integers, got $moment")
    )
    return Int.(moment)
end

function lookup_moment(eqs::MomentEquations, moment, moment_type::Symbol)
    check_moment_type(moment_type)
    moment isa AbstractVector && throw(
        ArgumentError("expected a single moment, got a vector; use $(moment_type)_moments(eqs, species) for a collection")
    )
    open_eqs = eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs
    i = moment_index(open_eqs, moment)
    order = sum(i)
    order > open_eqs.q_order && throw(
        ArgumentError(
            "$moment is a moment of order $order, above the expansion order " *
                "q_order = $(open_eqs.q_order)"
        )
    )
    order == 0 && return Num(1) # Num ensures this will not be interpreted as an index
    if moment_type === :central
        order == 1 && return Num(0)
        open_eqs isa CentralMomentEquations && return Num(resolve_moment(eqs, open_eqs.M[i]))
        expr = raw_to_central_moment(i, open_eqs.μ, open_eqs.iter_1)
    else
        (open_eqs isa RawMomentEquations || order == 1) && return Num(resolve_moment(eqs, open_eqs.μ[i]))
        expr = central_to_raw_moment(i, open_eqs.M, open_eqs.μ, open_eqs.iter_1)
    end
    return Num(collect_moments(substitute(expr, eqs.resolved), moment_vars(open_eqs)))
end

# The expression that replaces moment m in the equations, or m itself
resolve_moment(eqs::MomentEquations, m) = get(eqs.resolved, value(m), value(m))

"""
    open_moments(eqs::MomentEquations)

Return the open higher-order moments present in the moment equations.
"""
open_moments(::ClosedMomentEquations) = Num[]
function open_moments(eqs::MomentEquations)
    used = rhs_variables(eqs)
    ms = eqs isa CentralMomentEquations ? eqs.M : eqs.μ
    return [Num(ms[i]) for i in eqs.iter_q if value(ms[i]) in used]
end

# Variables on the RHS of the moment equations
rhs_variables(eqs::MomentEquations) = mapreduce(eq -> Set(get_variables(eq.rhs)), union, get_eqs(eqs); init = Set{Any}())
