# MPSKitLEMPO.jl

Documentation for [MPSKitLEMPO.jl](https://github.com/benjamints/MPSKitLEMPO.jl).

## Overview

`MPSKitLEMPO.jl` is a Julia package that extends [MPSKit.jl](https://github.com/QuantumKitHub/MPSKit.jl) to support Link-Enhanced Matrix Product Operator (LEMPO) Hamiltonians, following the construction in [this paper](https://arxiv.org/abs/2508.16363). 

## Features

Using `MPSKitLEMPO.jl`, you can take a (finite or infinite) MPO from `MPSKit.jl` and add to it a sum of link operators, each acting on a single bond of a symmetric MPS as a function of the charge flowing through that bond. The resulting LEMPO works with the standard `MPSKit.jl` algorithms:

- ground states: `DMRG` and `DMRG2` (finite), `VUMPS` and `GradientGrassmann` (infinite);
- quasiparticle excitations: `QuasiparticleAnsatz` (infinite);
- expectation values, and exact application of a finite LEMPO to a finite MPS (`H * ψ`).

On top of these, the package provides:

- [`link_expectation`](@ref), for expectation values of link operators and their products;
- [`expectation_gap`](@ref) and [`qp_matrix_element`](@ref), for energies and matrix elements of quasiparticle states;
- [`staggered_c⁺cN`](@ref) and [`staggered_c⁺cSUN`](@ref), operators for staggered fermions with U(1) or U(1) × SU(N) symmetry.

The Hamiltonian types and the `MPSKit.jl` algorithms above work for any symmetry supported by `TensorKit.jl`, including fermionic (`FermionParity`-graded) ones. [`qp_matrix_element`](@ref) and the multi-link form of [`link_expectation`](@ref) use non-planar contractions and have only been tested for bosonic symmetries.

## Installation

`MPSKitLEMPO.jl` is currently under development. You can install it from the repository:

```julia
using Pkg
Pkg.add(url="https://github.com/benjamints/MPSKitLEMPO.jl")
```

Or for development:

```julia
using Pkg
Pkg.develop(url="https://github.com/benjamints/MPSKitLEMPO.jl")
```

## Table of Contents

```@contents
Pages = [
    "guide/getting_started.md",
    "guide/finite_lempo.md",
    "guide/infinite_lempo.md",
    "guide/quasiparticles.md",
    "guide/fermions.md",
    "api/reference.md"
]
```

## Index

```@index
```
