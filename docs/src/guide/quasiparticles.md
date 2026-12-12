# Quasiparticles

For an `InfiniteLEMPOHamiltonian`, the quasiparticle ansatz of `MPSKit.jl` works exactly as for an ordinary MPO: `excitations(H, QuasiparticleAnsatz(), k, ψ)` returns the excitation energies above the ground state $\psi$ and the corresponding quasiparticle states. This page shows how to compute a dispersion relation, and then two tools provided by `MPSKitLEMPO.jl` for working with quasiparticle states: [`expectation_gap`](@ref) and [`qp_matrix_element`](@ref).

## A ℤ₂ lattice gauge theory

Our example is a ℤ₂ gauge theory with ℤ₂-charged matter on the sites. After imposing Gauss's law, the ℤ₂ electric field on a bond equals the total ℤ₂ charge to its left, which is exactly the sector `c` flowing through that bond of a ℤ₂-symmetric MPS. The electric energy $-g\,\sigma^x$ of a bond thus becomes the link function $F(c) = -g$ for $c = 0$ and $F(c) = +g$ for $c = 1$. The matter has an on-site term $h Z_n$, with $Z = \mp 1$ for an uncharged/charged site, and a hopping term $J X_n X_{n+1}$ that moves charge between neighbouring sites:
```math
H = \sum_n \left( h Z_n + J X_n X_{n+1} \right) + \sum_n F(c_n).
```
We use a two-site unit cell. The operators are built as ℤ₂-symmetric tensors; `XX` changes the charge of both sites, so it is built from two tensors joined by a charged virtual leg.
```@example qp
using MPSKit, MPSKitModels, MPSKitLEMPO, TensorKit

function z2_terms(; g = 1.0, J = 1.0, h = 1.0)
    P = ℤ₂Space(0 => 1, 1 => 1)
    SL = ones(ℤ₂Space(0 => 1) ⊗ P ← P ⊗ ℤ₂Space(1 => 1))
    SR = ones(ℤ₂Space(1 => 1) ⊗ P ← P ⊗ ℤ₂Space(0 => 1))
    SZ = ones(ℤ₂Space(0 => 1) ⊗ P ← P ⊗ ℤ₂Space(0 => 1))
    block(SZ, Irrep[ℤ₂](0)) .= -1.0

    SLr = MPSKit.removeunit(SL, 1)
    SRr = MPSKit.removeunit(SR, 4)
    @tensor XX[-1 -2; -3 -4] := SLr[-1; -3 v] * SRr[v -2; -4]
    Z = MPSKit.removeunit(MPSKit.removeunit(SZ, 4), 1)

    F(c::Z2Irrep) = c.n == 0 ? -g : g
    return P, J * XX, h * Z, F
end

P, XX, Z, F = z2_terms()
lattice = InfiniteChain(2)
H_matter = @mpoham sum(XX{i, j} + Z{i} for (i, j) in nearest_neighbours(lattice))
H = InfiniteLEMPOHamiltonian(H_matter, fill(F, 2))

ψ₀ = InfiniteMPS(physicalspace(H), fill(ℤ₂Space(0 => 8, 1 => 8), 2))
ψ, envs = find_groundstate(ψ₀, H, VUMPS(; verbosity = 0, tol = 1.0e-12, maxiter = 500))
expectation_value(ψ, H, envs)
```

## Dispersion relation

`MPSKit.jl` labels quasiparticles by the phase they pick up per *site*. For a unit cell of two sites, a phase $\kappa$ per site corresponds to the crystal momentum $k = 2\kappa$ per unit cell, so $\kappa \in [0, \pi]$ covers the Brillouin zone.
```@example qp
κs = range(0, π; length = 9)
Es, ϕs = excitations(H, QuasiparticleAnsatz(), κs, ψ; num = 1)

using Plots, LaTeXStrings
plot(2 .* κs, real.(Es); xlabel = L"k", ylabel = L"E(k) - E_0", marker = :circle, label = "")
```

## Energies of quasiparticle states

[`expectation_gap`](@ref) evaluates $\langle\phi|(H - E_0)|\phi\rangle/\langle\phi|\phi\rangle$ for a quasiparticle state $\phi$. For an eigenstate returned by `excitations`, this reproduces its eigenvalue:
```@example qp
expectation_gap(ϕs[1], H), Es[1]
```
For any other quasiparticle state, e.g. one built by hand or obtained for a different Hamiltonian, it gives the variational energy of that state.

## Matrix elements of local operators

[`qp_matrix_element`](@ref) computes the connected matrix element $\langle\phi(k')|\mathcal{O}|\phi(k)\rangle_c$ of a local operator $\mathcal{O}$ between two quasiparticles on the same ground state. The operator is given as a `FiniteLEMPOHamiltonian` supported on sites $1, \dots, W$. Its MPO part contains the local terms, and its link functions the terms that are diagonal in the charge on a bond, such as the electric energy. These cannot be written as an ordinary MPO acting on the physical sites.

A natural choice is the energy density: the part of $H$ belonging to one unit cell. Here it consists of the on-site terms of sites 1 and 2, the hopping terms on bonds (1, 2) and (2, 3), and the electric energy of bonds 1 and 2. It is supported on $W = 3$ sites, because the second hopping term reaches site 3. Summed over all unit cells it reproduces $H$. The last link function must be `missing`, because the operator is closed at the right edge of its support.
```@example qp
mpo = FiniteMPOHamiltonian(fill(P, 3), (1,) => Z, (2,) => Z, (1, 2) => XX, (2, 3) => XX)
O = FiniteLEMPOHamiltonian(mpo, Union{Missing, Function}[F, F, missing])
nothing # hide
```
Because the energy density sums to $H$, its forward matrix element must equal the excitation energy, $\langle\phi(k)|\mathcal{O}|\phi(k)\rangle_c / \langle\phi(k)|\phi(k)\rangle = E(k) - E_0$, with norms taken per unit cell. With `normalize = true`, `qp_matrix_element` divides by these norms, and the two numbers agree to the accuracy of the linear solvers:
```@example qp
qp_matrix_element(ϕs[1], ϕs[1], O; normalize = true), Es[1]
```
At nonzero momentum transfer we get the energy-density form factor. A quasiparticle eigenvector is only defined up to a phase, so only the modulus of an off-diagonal matrix element is meaningful:
```@example qp
form_factor = [abs(qp_matrix_element(ϕs[i], ϕs[1], O; normalize = true)) for i in eachindex(κs)]
plot(2 .* κs, form_factor; xlabel = L"k'", ylabel = L"|\langle k'|\mathcal{O}|0\rangle_c|", marker = :circle, label = "")
```
By default the connected part is taken with respect to the vacuum expectation value $\langle\Omega|\mathcal{O}|\Omega\rangle$. Only non-topological quasiparticles are supported, and both states must share the same ground-state object.
