"""
    InfiniteLEMPOHamiltonian(mpo::InfiniteMPOHamiltonian, link_fcts)

Infinite link-enhanced MPO: `mpo` plus a sum of link operators, one per bond of the unit
cell, repeated periodically.

`link_fcts` must have length `length(mpo)` and is stored as a `PeriodicVector`.
`link_fcts[n]` acts on the bond to the right of site `n`. It is either a function
`F(c::Sector) -> Number`, so that the link operator multiplies the charge-`c` block of that
bond by `F(c)`, or `missing` for no link term.

# Example
```julia
F(c::SU2Irrep) = c.j * (c.j + 1)                 # quadratic Casimir
H = InfiniteLEMPOHamiltonian(H_matter, fill(F, length(H_matter)))
```
"""
struct InfiniteLEMPOHamiltonian{O} <: AbstractMPO{O}
    mpo::InfiniteMPOHamiltonian{O}
    link_fcts::PeriodicVector{Union{Missing,Function}}

    function InfiniteLEMPOHamiltonian(mpo::InfiniteMPOHamiltonian{O}, link_fcts) where {O}
        if length(link_fcts) != length(mpo)
            throw(ArgumentError("Lengths do not match"))
        end
        return new{O}(mpo, link_fcts)
    end
end

"""
    InfiniteLEMPOHamiltonian([T::Type = Float64], Pspaces, link_fcts)

Infinite LEMPO with only link terms: the MPO part is zero, acting on the unit cell of
physical spaces `Pspaces` with scalar type `T`. `link_fcts` is as in
[`InfiniteLEMPOHamiltonian(mpo, link_fcts)`](@ref InfiniteLEMPOHamiltonian) and must have
length `length(Pspaces)`.
"""
function InfiniteLEMPOHamiltonian(T, Pspaces, link_fcts)
    if length(link_fcts) != length(Pspaces)
        throw(ArgumentError("Lengths do not match"))
    end
    return InfiniteLEMPOHamiltonian(InfiniteMPOHamiltonian(buildSparseId(T, Pspaces)), link_fcts)
end
InfiniteLEMPOHamiltonian(Pspaces, link_fcts) = InfiniteLEMPOHamiltonian(Float64, Pspaces, link_fcts)

Base.isfinite(x::InfiniteLEMPOHamiltonian) = false
Base.parent(x::InfiniteLEMPOHamiltonian) = x.mpo.W
Base.repeat(H::InfiniteLEMPOHamiltonian{T}, n::Int) where {T} = InfiniteLEMPOHamiltonian(repeat(H.mpo, n), repeat(H.link_fcts, n))

"""
    expectation_value(ψ::InfiniteMPS, H::InfiniteLEMPOHamiltonian, [envs])

Energy per unit cell: the expectation value of all MPO terms and link terms belonging to
the `length(ψ)` sites and bonds of one unit cell.
"""
function MPSKit.expectation_value(
    ψ::InfiniteMPS, H::InfiniteLEMPOHamiltonian,
    envs::AbstractMPSEnvironments=environments(ψ, H, ψ)
)
    return sum(1:length(ψ)) do i
        R = (LinkTransferMatrix(H.link_fcts[i-1]) * (TransferMatrix(ψ.AC[i], H[i], ψ.AC[i]) * envs.GRs[i]))[1]
        L =  envs.GLs[i][1]
        @plansor res = L[1 2; 3] * R[3 2; 1]
        return res
    end
end
# function MPSKit.expectation_value(
#     ψ::InfiniteMPS, H::InfiniteLEMPOHamiltonian,
#     envs::AbstractMPSEnvironments=environments(ψ, H, ψ)
# )
#     return sum(1:length(ψ)) do i
#         return contract_mpo_expval(
#             ψ.AC[i], envs.GLs[i][1], H[i][1, 1, 1, :], LinkTransferMatrix(H.link_fcts[i]) * envs.GRs[i]
#         )
#     end
# end
