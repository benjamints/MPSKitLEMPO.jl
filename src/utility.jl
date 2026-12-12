function buildSparseId(T, Pspaces)
    TW = jordanmpotensortype(spacetype(Pspaces[1]), T)
    Os = map(Pspaces) do S
        O = TW(
            undef, SumSpace(fill(oneunit(S), 2)...) * S ← S * SumSpace(fill(oneunit(S), 2)...)
        )
        O[1, 1, 1, 1] = BraidingTensor{T}(eachspace(O)[1, 1, 1, 1])
        O[end, end, end, end] = BraidingTensor{T}(eachspace(O)[end, end, end, end])
        return O
    end
    return Os
end

"""
    link_expectation(ψ, loc::Int, F)
    link_expectation(ψ, locs, F)

Expectation value of the link operator with function `F` on bond `loc` (the bond to the
right of site `loc`): `∑_c F(c) dim(c) ‖C_c‖²`, where `C = ψ.C[loc]` is the center
matrix. For a collection `locs`, the sum over those bonds. `F(c::Sector)` must be
real-valued, and `ψ` normalized.
"""
function link_expectation(state, loc::Int, F::Function)
    S = zero(real(scalartype(state)))
    for (c, b) in blocks(state.C[loc])
        S += oftype(S, F(c) * dim(c) * tr(b * b'))
    end
    return S
end

link_expectation(state, locs, F::Function) = sum(link_expectation(state, loc, F) for loc in locs)

"""
    link_expectation(ψ, ops)
    link_expectation(ψ, loc₁ => F₁, loc₂ => F₂, ...)

Expectation value of the product of link operators given as pairs `loc => F`, with each
`F(c::Sector)` acting on the bond to the right of site `loc`. The order of the pairs does
not matter, and a bond may appear more than once. With a single pair this equals
`link_expectation(ψ, loc, F)`. `ψ` must be normalized. Tested for bosonic symmetries
only.

# Example
```julia
C(c::SU2Irrep) = c.j * (c.j + 1)
link_expectation(ψ, 2 => C, 4 => C)             # ⟨C₂ C₄⟩
```
"""
function link_expectation(state, ops)
    prs = sort(collect(ops); by = first)
    isempty(prs) && throw(ArgumentError("no link operators provided"))

    # A link operator at bond `loc` is diagonal in the bond charge sector `c`, acting
    # as multiplication by `F(c)`. To evaluate a product of such operators on distinct
    # bonds we transfer a bond environment through the left-canonical tensors between
    # consecutive links, applying each `F` at its bond, and finally close with the
    # center matrix. This reduces exactly to the single-link formula for one operator.
    first_loc = first(prs[1])
    E = MPSKit.l_LL(state, first_loc + 1) # identity on the first bond
    prev = first_loc
    for (loc, F) in prs
        for j in (prev + 1):loc
            E = E * TransferMatrix(state.AL[j])
        end
        for (t1, t2) in fusiontrees(E)
            E[t1, t2] .*= F(t1.uncoupled[1])
        end
        prev = loc
    end

    C = state.C[prev]
    return @tensor E[a; b] * C[b; c] * conj(C[a; c])
end

link_expectation(state, op::Pair, ops::Pair...) = link_expectation(state, (op, ops...))

"""
    attenuateLinks(ψ::InfiniteMPS, reps, eta) -> InfiniteMPS

Multiply by `eta` every block of `ψ.AL[n]` whose right bond (bond `n`) carries a charge
not in `reps[n]`, and return the resulting (renormalized) `InfiniteMPS`. `reps` has one
entry per site of the unit cell, each a sector or a vector of sectors. Warns if bond `n`
carries none of `reps[n]`.

Taking `eta` small biases a state toward the charges `reps` on each bond, e.g. to select
one superselection sector of a non-injective initial state before running VUMPS.
"""
function attenuateLinks(ψ::InfiniteMPS, reps, eta)
    rr = [x isa AbstractVector ? x : [x] for x in reps]
    ALs = deepcopy(ψ.AL)
    for i = eachindex(ALs)
        flag = false
        for (t1, t2) = fusiontrees(ALs[i])
            if t2.uncoupled[1] in rr[i]
                flag = true
            else
                ALs[i][t1, t2] .*= eta
            end
        end
        !flag && @warn "Target rep not found on link $i"
    end

    return InfiniteMPS(ALs)
end