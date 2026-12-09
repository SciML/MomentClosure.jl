# [MomentClosure.jl API](@id api)
```@meta
CurrentModule = MomentClosure
```

## Model Definition

MomentClosure is fully compatible with reaction network models defined using [Catalyst](https://github.com/SciML/Catalyst.jl) and stored as a [`Catalyst.ReactionSystem`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.ReactionSystem). Note that previously we had implemented our own `ReactionSystemMod`, that allowed us to consider systems containing reactions whose products are independent geometrically distributed random variables. However, it has since been removed, as Catalyst has added support for such parametric stoichiometries offering a much more complete and efficient feature set.

## [Basic Model Properties](@id api-basic-network-properties)

Moreover, we include a couple of tiny extensions to the Catalyst API:

```@docs
propensities
get_stoichiometry
```

## Moment Equations

```@docs
generate_raw_moment_eqs
RawMomentEquations
generate_central_moment_eqs
CentralMomentEquations
bernoulli_moment_eqs
```

## Moment Closure

```@docs
moment_closure
ClosedMomentEquations
```

## Solving Moment Equations

```@docs
deterministic_IC
ODEProblem(::MomentEquations, ::Tuple, ::Tuple, ::Tuple)
```

## Accessing Moments

```@docs
raw_moment
central_moment
moments
raw_moments
central_moments
open_moments
```

## Basic Accessor Functions

We also define two accessor functions that return system information from the given `MomentEquations`:

```@docs
get_odes
get_closure
```

Moment equation systems also implement the standard `ModelingToolkitBase.get_eqs`,
`ModelingToolkitBase.get_iv`, `ModelingToolkitBase.get_ps`, `ModelingToolkitBase.unknowns`,
and `Catalyst.speciesmap` accessors. Import those functions from their owning packages.

## [Displaying Equations and Closures](@id visualisation_api)

The generated moment equations can be converted into LaTeX expressions using [Latexify](https://github.com/korsbo/Latexify.jl) as:
```julia
using Latexify
latexify(moment_eqs)
```
Moments are written in terms of the species by default, e.g. $\langle X^2 Y \rangle$ and $M_{X^2,Y}$. Using `notation = "multi-index"`, they can instead be written as $\mu_{21}$ and $M_{21}$, with the indices in the order of [`Catalyst.speciesmap`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.speciesmap). Passing `definitions = true` adds lines at the end that define the used moment symbols:
```julia
latexify(moment_eqs; notation = "multi-index", definitions = true)
```
A [`ModelingToolkit.System`](https://docs.sciml.ai/ModelingToolkit/stable/API/System/) of the moment equations (accessed by `get_odes(moment_eqs)`) can also be passed to `latexify` function directly but the output will be different as we apply additional formatting to the symbolic expressions.

Given [`ClosedMomentEquations`](@ref), the closure functions can be visualised in the same way by adding a `:closure` argument:
```julia
latexify(moment_eqs, :closure)
```
Note that this will print out only those higher order moments which are found in the given moment equations. It is possible to print the closure functions of *all* higher order moments using `print_all=true` argument:
```julia
latexify(moment_eqs, :closure, print_all=true)
```
A selected moment, or a vector of moments, can be printed together with its expression in the variables of the moment equations:
```julia
latexify(moment_eqs, X^2 * Y)  # or latexify(moment_eqs, (2, 1))
```
Moments above the expansion order are printed with their closure functions, as returned by [`raw_moment`](@ref) and [`central_moment`](@ref). The moments are of the same type as the moment equations by default, and `moment_type = :raw` or `moment_type = :central` can be used to change the type.

## Linear Mapping Approximation

```@docs
linear_mapping_approximation
```

## [Stochastic Simulation Utilities](@id stochastic_simulation_utilities)

We provide functions for higher-order moment extraction from SSA and FSP data:
```@docs
get_raw_moments
get_central_moments
get_cumulants
get_moments_FSP
```
