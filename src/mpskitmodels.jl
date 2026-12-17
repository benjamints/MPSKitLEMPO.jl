"""
    isodd_site(i::LatticePoint) -> Bool

Return `true` if the sum of the lattice coordinates of `i` is odd. On a chain
this is the parity of the site number. Use this with [`staggered_c⁺cN`](@ref)
and [`staggered_c⁺cSUN`](@ref) in `@mpoham` expressions.
"""
isodd_site(i::LatticePoint) = isodd(sum(i.coordinates))

function staggered_cSUN(N, oddsite)
    # SU(1) is trivial. An empty Dynkin label is unsupported by SUNRepresentations 0.5.
    N == 1 && return staggered_cN(1, 1, oddsite)
    if oddsite
        P = Vect[FermionParity⊠U1Irrep⊠SUNIrrep{N, N - 1}]((isodd(k - N), k - N, ntuple(m -> m == k ? 1 : 0, N - 1)) => 1 for k in 0:N)
    else
        P = Vect[FermionParity⊠U1Irrep⊠SUNIrrep{N, N - 1}]((isodd(k), k, ntuple(m -> m == k ? 1 : 0, N - 1)) => 1 for k in 0:N)
    end
    V = Vect[FermionParity⊠U1Irrep⊠SUNIrrep{N, N - 1}]((1, 1, ntuple(m -> m == 1 ? 1 : 0, N - 1)) => 1)

    cR = zeros(ComplexF64, V ⊗ P ← P)
    for (s, b) in blocks(cR)
        b .= sqrt(s[2].charge + (oddsite ? N : 0))
    end
    return cR
end

"""
    staggered_c⁺cSUN(N, oddsite1, oddsite2)
    staggered_c⁺cSUN(N, oddsite)

Operators for staggered fermions with `N` flavors and `FermionParity ⊠ U1Irrep ⊠
SUNIrrep{N}` symmetry. The site space contains one state per fermion number
`n = 0, …, N`, in the `n`-th antisymmetric irrep of SU(N), with U(1) charge `n` on even
sites and `n - N` on odd sites (`oddsite = true`). For `N = 1`, SU(1) is trivial
and the operators use only `FermionParity ⊠ U1Irrep`, as in [`staggered_c⁺cN`](@ref).

- `staggered_c⁺cSUN(N, oddsite1, oddsite2)`: the two-site hopping `∑ₐ c⁺ₐ(i) cₐ(j)` between
  a site of parity `oddsite1` and one of parity `oddsite2`.
- `staggered_c⁺cSUN(N, oddsite)`: the on-site number operator `∑ₐ c⁺ₐ cₐ`.

Fermionic signs are carried by the `FermionParity` grading. See also
[`staggered_c⁺cN`](@ref), which keeps only the U(1) symmetry.
"""
function staggered_c⁺cSUN(N, oddsite1, oddsite2)
    cL = staggered_cSUN(N, oddsite1)
    cR = staggered_cSUN(N, oddsite2)

    return @tensor T[-1 -2; -3 -4] := conj(cL[1 -3; -1]) * cR[1 -2; -4]
end

function staggered_c⁺cSUN(N, oddsite)
    cL = staggered_cSUN(N, oddsite)
    cR = staggered_cSUN(N, oddsite)

    return @tensor T[-1; -2] := conj(cL[1 2; -1]) * cR[1 2; -2]
end

function staggered_cN(k, N, oddsite)
    if oddsite
        P = Vect[FermionParity⊠U1Irrep]((1, -1) => 1, (0, 0) => 1)
    else
        P = Vect[FermionParity⊠U1Irrep]((0, 0) => 1, (1, 1) => 1)
    end
    V = Vect[FermionParity⊠U1Irrep]((1, 1) => 1)
    c = ones(ComplexF64, V ⊗ P ← P)

    T = foldr(⊗, [k == l ? c : id(P) for l = 1:N])
    if k > 1
        T = permute(T, (tuple((i == 1 ? k : (i < k + 1 ? i - 1 : i) for i = 1:N+1)...), tuple((i for i = N+2:2*N+1)...)))
    end
    return (id(V) ⊗ isomorphism(fuse(P^N), P^N)) * T * isomorphism(P^N, fuse(P^N))
end

"""
    staggered_c⁺cN(k, N, oddsite1, oddsite2)
    staggered_c⁺cN(k, N, oddsite)

Operators for flavor `k` of staggered fermions with `N` flavors and
`FermionParity ⊠ U1Irrep` symmetry. The site space is the fusion of `N` modes; each mode
with occupation `n ∈ {0, 1}` has U(1) charge `n` on even sites and `n - 1` on odd sites
(`oddsite = true`), so the vacuum (odd sites filled, even sites empty) has zero charge.

- `staggered_c⁺cN(k, N, oddsite1, oddsite2)`: the two-site hopping `c⁺ₖ(i) cₖ(j)` between
  a site of parity `oddsite1` and one of parity `oddsite2`.
- `staggered_c⁺cN(k, N, oddsite)`: the on-site number operator `c⁺ₖ cₖ`.

Fermionic signs are carried by the `FermionParity` grading. With `@mpoham`, use
[`isodd_site`](@ref) to obtain the parity of each lattice point. See also
[`staggered_c⁺cSUN`](@ref).

# Example
```julia
lat = InfiniteChain(2)
m = 0.3
H = @mpoham sum(-0.5im * (staggered_c⁺cN(1, 1, isodd_site(i), isodd_site(j)){i,j} -
                          staggered_c⁺cN(1, 1, isodd_site(i), isodd_site(j))'{i,j}) +
                m * (isodd_site(i) ? -1 : 1) * staggered_c⁺cN(1, 1, isodd_site(i)){i}
                for (i, j) in nearest_neighbours(lat))
```
"""
function staggered_c⁺cN(k, N, oddsite1, oddsite2)
    cL = staggered_cN(k, N, oddsite1)
    cR = staggered_cN(k, N, oddsite2)

    return @tensor T[-1 -2; -3 -4] := conj(cL[1 -3; -1]) * cR[1 -2; -4]
end

function staggered_c⁺cN(k, N, oddsite)
    cL = staggered_cN(k, N, oddsite)
    cR = staggered_cN(k, N, oddsite)

    return @tensor T[-1; -2] := conj(cL[1 2; -1]) * cR[1 2; -2]
end