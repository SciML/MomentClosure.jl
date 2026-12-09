module MomentClosure

import ModelingToolkitBase
using PrecompileTools: @compile_workload, @setup_workload
using ModelingToolkitBase: System, bound_parameters, brownians, complete, continuous_events, discrete_events,
    equations, get_bindings, get_eqs, get_iv, get_metadata, get_noise_eqs, get_ps, get_tstops,
    getmetadata, initial_conditions, iscomplete, jumps, mtkcompile, parameters, poissonians, setmetadata,
    unknowns
import SymbolicIndexingInterface as SII
using SymbolicIndexingInterface: getname
import Catalyst
using Catalyst: ReactionSystem, get_combinatoric_ratelaws, isspatial, jumpratelaw,
    nonreactions, numreactions, numspecies, reactions, speciesmap, substoichmat
import SciMLBase
using SciMLBase: EnsembleSolution, NullParameters, ODEProblem, ODESolution
using SciMLBase.EnsembleAnalysis: componentwise_vectors_timestep
using Distributions: Geometric

import Symbolics
using Symbolics: Differential, Equation, Num, @variables, expand_derivatives, get_variables, map_subscripts, polynomial_coeffs, simplify_fractions, unwrap, value
import SymbolicUtils.Rewriters: Chain, Fixpoint, PassThrough, Prewalk
using SymbolicUtils: @acrule, @rule, BasicSymbolic, _iszero, expand, isadd, isdiv, ismul, ispow,
    isterm, query, simplify, sorted_arguments, substitute
using TermInterface: arguments, arity, iscall, operation

using DataStructures: OrderedDict
using Combinatorics: multiexponents, multiset_permutations
using Cumulants: cumulants, naivecumulant, naivemoment
import Latexify
using Latexify: @latexrecipe
using StatsBase: moment

using DocStringExtensions: FIELDS, TYPEDEF

export generate_central_moment_eqs, generate_raw_moment_eqs, bernoulli_moment_eqs,
    propensities, get_stoichiometry, moment_closure, deterministic_IC,
    get_raw_moments, get_central_moments, get_cumulants, get_moments_FSP,
    linear_mapping_approximation, get_odes, get_closure,
    raw_moment, central_moment, open_moments, moments, raw_moments, central_moments

include("reaction_systems.jl")
include("moment_equations.jl")
include("symbolic.jl")
include("moment_convert.jl")
include("stochastic_stoichiometry.jl")
include("central_moment_equations.jl")
include("central_moment_equations_SDE.jl")
include("raw_moment_equations.jl")
include("raw_moment_equations_SDE.jl")
include("closure_methods/closure.jl")
include("bernoulli.jl")
include("moment_display.jl")
include("utils.jl")
include("moment_lookup.jl")
include("moment_refs.jl")
include("closure_methods/zero_closure.jl")
include("closure_methods/normal_closure.jl")
include("closure_methods/log_normal_closure.jl")
include("closure_methods/poisson_closure.jl")
include("closure_methods/gamma_closure.jl")
include("closure_methods/derivative_matching.jl")
include("closure_methods/conditional_gaussian.jl")
include("closure_methods/conditional_derivative_matching.jl")
include("closure_methods/linear_mapping_approximation.jl")
include("precompile.jl")

end
