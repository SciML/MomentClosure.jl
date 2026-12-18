"""
    propensities(rn::ReactionSystem; combinatoric_ratelaws=get_combinatoric_ratelaws(rn))
Return a vector of propensity functions of all reactions in the given
[`ReactionSystem`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.ReactionSystem).

Notes:
- `combinatoric_ratelaws` sets whether binomials are used in calculating the propensity functions
  of a `ReactionSystem`, see the notes for
  [`Catalyst.jumpratelaw`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.jumpratelaw). By default it follows
  the setting of the `ReactionSystem` (`true` unless `rn` was defined with
  `@combinatoric_ratelaws false`).
"""
function propensities(
        rn::ReactionSystem; combinatoric_ratelaws::Bool = get_combinatoric_ratelaws(rn)
    )
    return simplify.(jumpratelaw.(reactions(rn); combinatoric_ratelaw = combinatoric_ratelaws))
end

# Noise scaling for the Chemical Langevin Equation
noise_scalings(rn::ReactionSystem) =
    [Catalyst.hasnoisescaling(rx) ? Catalyst.getnoisescaling(rx) : 1 for rx in reactions(rn)]

# Check for any non-supported features in the reaction system
function check_supported(sys)
    # network must be complete to flatten its subsystems
    sys isa ReactionSystem && !iscomplete(sys) && throw(
        ArgumentError(
            "the ReactionSystem `$(nameof(sys))` must be `complete` before generating moment equations"
        )
    )
    unsupported = String[]
    sys isa ReactionSystem && isspatial(sys) && push!(unsupported, "spatial networks")
    sys isa ReactionSystem && iszero(numreactions(sys)) && push!(unsupported, "networks without reactions")
    israndom(x) = query(y -> iscall(y) && isequal(operation(y), rand), value(x))
    sys isa ReactionSystem && any(israndom, s for rx in reactions(sys) for s in rx.substoich) &&
        push!(unsupported, "random substrate stoichiometry")
    sys isa ReactionSystem && !isempty(nonreactions(sys)) &&
        push!(unsupported, "non-reaction equations (e.g. `@equations`)")
    isempty(continuous_events(sys)) && isempty(discrete_events(sys)) || push!(unsupported, "events")
    isempty(brownians(sys)) || push!(unsupported, "brownians")
    isempty(jumps(sys)) || push!(unsupported, "jumps")
    isempty(poissonians(sys)) || push!(unsupported, "poissonians")
    isempty(unsupported) && return nothing
    throw(ArgumentError("moment equations do not support $(join(unsupported, ", ", " or ")), found in `$(nameof(sys))`"))
end

# Collect brownians into noise equations
noise_form(sys) = isempty(brownians(sys)) ? sys : mtkcompile(sys)

all_parameters(sys) = sys isa System && iscomplete(sys) ? [parameters(sys); collect(bound_parameters(sys))] : parameters(sys)

# Forwarded parameter information from the reaction system
function forwarded_kwargs(sys)
    ps = all_parameters(sys)
    of_parameters(d) = Dict(k => v for (k, v) in d if any(isequal(k), ps))
    return (;
        tstops = get_tstops(sys), metadata = get_metadata(sys),
        bindings = of_parameters(get_bindings(sys)),
        initial_conditions = of_parameters(initial_conditions(sys)),
    )
end

"""
    get_stoichiometry(rn::ReactionSystem, smap::AbstractDict)
Return the net stoichiometry matrix using the specified mapping of species to their indices.

Notes:
- This is a modification of [`Catalyst.netstoichmat`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.netstoichmat)
  that is used internally to deal with reactions involving symbolic stoichiometry coefficients.
- The function also allows custom `smap`, so it is not limited to the default
  [`Catalyst.speciesmap`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.speciesmap) ordering.
- TODO: remove once [this Catalyst issue](https://github.com/SciML/Catalyst.jl/issues/489)
  is resolved.
"""
function get_stoichiometry(rn::ReactionSystem, smap::AbstractDict)
    nmat = Matrix(undef, numspecies(rn), numreactions(rn))
    fill!(nmat, 0)
    for (k, rx) in pairs(reactions(rn))
        for (spec, coef) in rx.netstoich
            Catalyst.isconstant(spec) && continue  # constant species are parameters
            nmat[smap[spec], k] = coef
        end
    end
    return nmat
end
