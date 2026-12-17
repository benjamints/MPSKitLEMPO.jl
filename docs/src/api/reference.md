# API Reference

`MPSKitLEMPO.jl` adds methods to the generic functions of `MPSKit.jl`
(`environments`, `expectation_value`, `find_groundstate`, `excitations`, ...) for the
types below, so the usual `MPSKit.jl` workflow applies to LEMPOs unchanged. This page
documents what the package adds on top of that.

## LEMPO Hamiltonians

```@docs
FiniteLEMPOHamiltonian
InfiniteLEMPOHamiltonian
MPSKit.expectation_value(::FiniteMPS, ::FiniteLEMPOHamiltonian)
MPSKit.expectation_value(::InfiniteMPS, ::InfiniteLEMPOHamiltonian)
Base.:*(::FiniteLEMPOHamiltonian, ::FiniteMPS)
```

## Link observables and states

```@docs
link_expectation
attenuateLinks
```

## Quasiparticles

```@docs
expectation_gap
qp_matrix_element
```

## Staggered fermions

```@docs
isodd_site
staggered_c⁺cN
staggered_c⁺cSUN
```

## Internals and options

```@docs
LinkTransferMatrix
MPSKitLEMPO.set_prepare_derivatives!
```
