# MPSKitLEMPO.jl

[![CI](https://github.com/benjamints/MPSKitLEMPO.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/benjamints/MPSKitLEMPO.jl/actions/workflows/CI.yml)
[![Documentation](https://github.com/benjamints/MPSKitLEMPO.jl/actions/workflows/Documentation.yml/badge.svg)](https://github.com/benjamints/MPSKitLEMPO.jl/actions/workflows/Documentation.yml)
[![docs: stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://benjamints.github.io/MPSKitLEMPO.jl/stable/)
[![docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://benjamints.github.io/MPSKitLEMPO.jl/dev/)

`MPSKitLEMPO.jl` extends [MPSKit.jl](https://github.com/QuantumKitHub/MPSKit.jl) with
link-enhanced matrix product operators (LEMPOs; [arXiv:2508.16363](https://arxiv.org/abs/2508.16363)):
an MPO plus link operators that act on the bonds of a symmetric MPS as functions of the
charge flowing through them. This is the natural form of a lattice gauge theory
Hamiltonian after Gauss's law is imposed, with the electric energy as a link term.

```julia
using MPSKit, TensorKit, MPSKitLEMPO

F(c::SU2Irrep) = c.j * (c.j + 1) / 2          # electric energy on a bond
H = InfiniteLEMPOHamiltonian(H_matter, fill(F, length(H_matter)))
ψ, = find_groundstate(ψ₀, H, VUMPS())
```

DMRG, DMRG2, VUMPS, GradientGrassmann and the quasiparticle ansatz work with LEMPOs
unchanged. The [documentation](https://benjamints.github.io/MPSKitLEMPO.jl/stable/) has
details and worked examples: finite and infinite LEMPOs, quasiparticles, and fermions. To
build it locally:

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/benjamints/MPSKitLEMPO.jl")
```
