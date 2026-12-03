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
