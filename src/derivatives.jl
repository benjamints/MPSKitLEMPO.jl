# default matches upstream MPSKit behavior
const PREPARE_DERIVATIVES = Ref(true)

"""
    set_prepare_derivatives!(b::Bool)

Choose whether the AC/AC2 effective Hamiltonians of LEMPOs use MPSKit's prepared (fused)
operators (`true`, the default, as in MPSKit) or contract directly (`false`, MPSKit's
behavior before 0.13.4). The direct path does fewer Clebsch–Gordan/recoupling evaluations,
which can be faster for non-abelian symmetries. Not exported.
"""
set_prepare_derivatives!(b::Bool) = (PREPARE_DERIVATIVES[] = b)
prepare_derivatives() = PREPARE_DERIVATIVES[]

struct LEMPO_AC2 <: DerivativeOperator
    AC2::JordanMPO_AC2_Hamiltonian
    F::Union{Missing, Function}
    LE::TensorMap
    RE::TensorMap
end

function MPSKit.C_hamiltonian(
        site::Int, below::_HAM_MPS_TYPES, operator::Union{FiniteLEMPOHamiltonian, InfiniteLEMPOHamiltonian},
        above::_HAM_MPS_TYPES, envs; prepare = false,
        backend = MPSKit.DefaultBackend(), allocator = MPSKit.DefaultAllocator()
    )
    left = leftenv(envs, site, below; backend, allocator) *
        TransferMatrix(above.AL[site], operator[site], below.AL[site]; backend, allocator)
    right = rightenv(envs, site, below; backend, allocator)
    op = MPSKit.MPO_C_Hamiltonian(left, right, backend, allocator)
    return prepare ? MPSKit.prepare_operator!!(op) : op
end

function MPSKit.AC_hamiltonian(
        site::Int, below::_HAM_MPS_TYPES, operator::Union{FiniteLEMPOHamiltonian, InfiniteLEMPOHamiltonian},
        above::_HAM_MPS_TYPES, envs; prepare = prepare_derivatives(), kwargs...
    )
    return AC_hamiltonian(site, below, operator.mpo, above, envs; prepare, kwargs...)
end

function MPSKit.AC2_hamiltonian(
        site::Int, below::_HAM_MPS_TYPES, operator::Union{FiniteLEMPOHamiltonian, InfiniteLEMPOHamiltonian},
        above::_HAM_MPS_TYPES, envs; prepare = prepare_derivatives(), kwargs...
    )
    ac2 = AC2_hamiltonian(site, below, operator.mpo, above, envs; prepare, kwargs...)
    left = leftenv(envs, site, below; kwargs...)[1]
    right = rightenv(envs, site + 1, below; kwargs...)[end]
    return LEMPO_AC2(ac2, operator.link_fcts[site], left, right)
end

function (P::LEMPO_AC2)(v::MPOTensor)
    if ismissing(P.F)
        return P.AC2(v)
    else
        x = copy(v)
        for (s, b) in blocks(x)
            b .*= P.F(s)
        end
        LE, RE = P.LE, P.RE
        # same planar layout as MPSKit's MPO_AC2_Hamiltonian, with the MPO legs carried
        # by braiding tensors (needed for correct signs with fermionic sectors)
        @plansor toret[-1 -2; -3 -4] := LE[-1 7; 6] * x[6 5; 1 3] * τ[7 -2; 5 4] *
            τ[4 -4; 3 2] * RE[1 2; -3]

        return P.AC2(v) + toret
    end
end
