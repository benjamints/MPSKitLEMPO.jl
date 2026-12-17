# Fermions

Gauge theories with fermionic matter are handled by giving the MPS a fermionic symmetry: the sectors include a `FermionParity` factor, and `TensorKit.jl` takes care of the signs from exchanging fermions. No Jordan–Wigner transformation is needed. `MPSKitLEMPO.jl` provides operators for staggered fermions, and LEMPOs work with fermionic sectors like any other symmetry.

## Staggered fermion operators

In the Kogut–Susskind (staggered) discretization, a Dirac fermion is split over two sites: particles live on even sites and antiparticles on odd sites. For $N$ flavors with a U(1) symmetry, [`staggered_c⁺cN`](@ref) builds the operators for flavor $k$ in the symmetry `FermionParity ⊠ U1Irrep`:

- `staggered_c⁺cN(k, N, isodd_site(i), isodd_site(j))` is the hopping $c^\dagger_{k}(i)\, c_{k}(j)$;
- `staggered_c⁺cN(k, N, isodd_site(i))` is the number operator $c^\dagger_k c_k$ on site $i$.

The U(1) charge of a mode is its occupation $n$ on even sites and $n - 1$ on odd sites. The bare vacuum, with odd sites filled and even sites empty, therefore has zero charge everywhere. When the flavor symmetry should be kept explicit, [`staggered_c⁺cSUN`](@ref) builds the flavor-summed operators $\sum_a c^\dagger_a(i) c_a(j)$ and $\sum_a c^\dagger_a c_a$ in `FermionParity ⊠ U1Irrep ⊠ SUNIrrep{N}`.

In the `@mpoham` macro of `MPSKitModels.jl`, the indices are lattice points. [`isodd_site`](@ref) tests whether the sum of their coordinates is odd. On a chain this is the parity of the site number.

## The Schwinger model

The lattice Schwinger model (QED in 1+1 dimensions) with one flavor of staggered fermions, in lattice units, is
```math
H = -\frac{i}{2}\sum_n \left(c^\dagger_n c_{n+1} - c^\dagger_{n+1} c_n\right) + m \sum_n (-1)^n c^\dagger_n c_n + \frac{g^2}{2} \sum_n E_n^2.
```
Gauss's law fixes the electric field $E_n$ on bond $n$ to the total charge to its left (with no background field). That is precisely the U(1) charge flowing through bond $n$ of the symmetric MPS, so the electric energy is a link function that reads the U(1) factor of the bond sector:
```@example fermions
using MPSKit, MPSKitModels, MPSKitLEMPO, TensorKit

function schwinger(; m = 0.0, g = 1.0)
    lattice = InfiniteChain(2)
    H_matter = @mpoham sum(
        -0.5im * (staggered_c⁺cN(1, 1, isodd_site(i), isodd_site(j)){i, j} -
                  staggered_c⁺cN(1, 1, isodd_site(i), isodd_site(j))'{i, j}) +
            m * (isodd_site(i) ? -1 : 1) * staggered_c⁺cN(1, 1, isodd_site(i)){i}
            for (i, j) in nearest_neighbours(lattice)
    )
    E²(c) = c[2].charge^2      # c = FermionParity ⊠ U1Irrep
    return InfiniteLEMPOHamiltonian(H_matter, fill(c -> g^2 / 2 * E²(c), 2))
end
nothing # hide
```

The virtual spaces of the MPS hold the possible electric fields. Every state of a staggered fermion has fermion parity equal to its charge mod 2, so the sector with U(1) charge $q$ must have parity `isodd(q)`. We allow $|E| \le 3$ on both bonds and find the ground state with VUMPS. [`link_expectation`](@ref) then gives the electric-field fluctuations $\langle E_n^2 \rangle$ on the two bonds of the unit cell.
```@example fermions
V = Vect[FermionParity ⊠ U1Irrep]((isodd(q), q) => 6 for q in -3:3)

H = schwinger(; m = 0.0, g = 1.0)
ψ, envs = find_groundstate(InfiniteMPS(physicalspace(H), fill(V, 2)), H,
                           VUMPS(; tol = 1.0e-8, verbosity = 0, maxiter = 300))
[link_expectation(ψ, n, c -> c[2].charge^2) for n in 1:2]
```

## The meson gap at strong coupling

The lightest excitation is a neutral meson. At strong coupling $g \gg 1$ its energy is easy to estimate: creating a particle–antiparticle pair on neighbouring sites costs $2m$ in mass and puts one unit of electric flux on the bond between them, for a total of $g^2/2 + 2m$. We compute the gap with the quasiparticle ansatz in the neutral sector and compare.
```@example fermions
neutral = FermionParity(0) ⊠ U1Irrep(0)

function meson_gap(; m, g)
    H = schwinger(; m, g)
    ψ, = find_groundstate(InfiniteMPS(physicalspace(H), fill(V, 2)), H,
                          VUMPS(; tol = 1.0e-8, verbosity = 0, maxiter = 300))
    Es, = excitations(H, QuasiparticleAnsatz(), 0.0, ψ; sector = neutral, num = 1)
    return real(Es[1])
end

using Plots, LaTeXStrings
gs = [1.0, 2.0, 4.0, 8.0]
plot(; xlabel = L"1/g^2", ylabel = L"\Delta / (g^2/2 + 2m)", legend = :bottomright)
for m in (0.0, 0.5)
    ratios = [meson_gap(; m, g) / (g^2 / 2 + 2m) for g in gs]
    plot!(1 ./ gs .^ 2, ratios; marker = :circle, label = "m = $m")
end
hline!([1.0]; linestyle = :dash, color = :gray, label = "")
```
The ratio approaches $1$ as $g \to \infty$. Corrections come from virtual hopping processes and are of relative order $1/g^4$.
