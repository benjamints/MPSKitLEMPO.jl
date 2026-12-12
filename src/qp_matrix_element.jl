# =============================================================================
# Off-forward matrix elements between quasiparticles:  ⟨ϕ(k')| O |ϕ(k)⟩_c
# -----------------------------------------------------------------------------
# Implements Appendix A of R. Dempsey, arXiv:2611.31750 (eq. numbers below refer to
# it).  Notation:
#
#   paper                               code
#   n', n   (bra, ket position of B)    α, β   (sites; the window is 1:W, W = length(O))
#   k'/2, k/2  (phase per site)         ϕ_bra.momentum, ϕ_ket.momentum
#   ⟨Ω|O|Ω⟩                             v0
#   L_c  (A.11)                         _Lc
#
# The left gauge condition (A.4)-(A.5) reduces the double sum (A.7) to four families,
# each a geometric series (A.9) in the vacuum transfer matrices T_XY (A.8):
#
#   (i)   both B in the window              finite sum
#   (ii)  ket B in window, bra B' right     T_RL, κ = -k'/2
#         bra B' in window, ket B right     T_LR, κ = k/2
#   (iii) n' = n left of the window         T_RR, κ = -(k-k')/2           `_tail_L0`
#   (iv)  n' = n right of the window        T_LL, κ = (k-k')/2
#         W < n' < n  and  W < n < n'       T_LL, then T_LR or T_RL (A.10) `_arm`
#
# Every series is resummed over full unit cells, once per sublattice of its first
# site (`_bloch`), with the unit-eigenvalue fixed point projected out of the cell
# transfer matrix (`_cell_transfer`); the seed or the closing tensor has no component
# along it, so this changes nothing but makes the solve nonsingular at e^{2iκ} = 1.
#
# All dependence on the operator goes through `_window_env`, which contracts a
# `FiniteLEMPOHamiltonian` across the window between arbitrary per-site bra and ket
# tensors (`AL`, `AR`, or an excitation tensor `B`).
# =============================================================================

# ---- context: the shared ground state and its unit cell --------------------
struct QPMEContext
    ψ           # ground state InfiniteMPS (= ϕ.left_gs === ϕ.right_gs)
    Uc::Int
end
QPMEContext(ϕ) = QPMEContext(ϕ.left_gs, length(ϕ))
_AL(c, n) = c.ψ.AL[mod1(n, c.Uc)]
_AR(c, n) = c.ψ.AR[mod1(n, c.Uc)]

# =============================================================================
# Double-layer transfers.
#
# Environments grow to the right and are laid out as
#   E[bra; ket]           — no excitation leg open
#   E[bra; ket, aux]      — one B's excitation leg still open ("pending")
# and the operator-carrying environments additionally thread the MPO bond:
#   E[bra, mpo; ket]      and  E[bra, mpo; ket, aux].
# (Note the excitation leg trails the ket leg, where MPSKit's own `GBL` puts it
# first; the two never meet, as the MPO bond is closed before any tail transfer.)
#
# `pending` tracks whether one B's excitation leg is open; when the second B is
# placed its leg is contracted with the first, tying bra↔ket.
# =============================================================================
function _tsite(E, Kt, Bt, pending)
    isKB = numind(Kt) == 4; isBB = numind(Bt) == 4
    if !isKB && !isBB
        pending ? (@tensor Ep[-1; -2 -3] := E[1; 2 -3]*Kt[2 3; -2]*conj(Bt[1 3; -1])) :
                  (@tensor Ep[-1; -2]    := E[1; 2]*Kt[2 3; -2]*conj(Bt[1 3; -1]))
    elseif isKB && !isBB
        pending ? (@tensor Ep[-1; -2]    := E[1; 2 4]*Kt[2 3; 4 -2]*conj(Bt[1 3; -1])) :
                  (@tensor Ep[-1; -2 -3] := E[1; 2]*Kt[2 3; -3 -2]*conj(Bt[1 3; -1]))
    elseif isBB && !isKB
        pending ? (@tensor Ep[-1; -2]    := E[1; 2 4]*Kt[2 3; -2]*conj(Bt[1 3; 4 -1])) :
                  (@tensor Ep[-1; -2 -3] := E[1; 2]*Kt[2 3; -2]*conj(Bt[1 3; -3 -1]))
    else
        @tensor Ep[-1; -2] := E[1; 2]*Kt[2 3; 4 -2]*conj(Bt[1 3; 4 -1])
    end
    return Ep
end
_tr2(E) = (@tensor r = E[a; a]; r)

# The same eight cases, with the MPO tensor `O` threaded through the operator bond.
# These are the analogues of MPSKit's `transfer_left(v, O, A, Ab)` methods; MPSKit only
# covers a plain or ket-excited top layer, whereas a matrix element between two
# different QPs also needs a `B` in the conjugated (bra) layer.  `@tensor` rather than
# `@plansor`: placing the excitation leg after the ket leg is not a planar diagram.
function _tsite_mpo(E, O, Kt, Bt, pending)
    isKB = numind(Kt) == 4; isBB = numind(Bt) == 4
    if !isKB && !isBB
        pending ? (@tensor Ep[-1 -2; -3 -4] := E[1 2; 4 -4]*Kt[4 3; -3]*O[2 5; 3 -2]*conj(Bt[1 5; -1])) :
                  (@tensor Ep[-1 -2; -3]    := E[1 2; 4]*Kt[4 3; -3]*O[2 5; 3 -2]*conj(Bt[1 5; -1]))
    elseif isKB && !isBB
        pending ? (@tensor Ep[-1 -2; -3]    := E[1 2; 4 6]*Kt[4 3; 6 -3]*O[2 5; 3 -2]*conj(Bt[1 5; -1])) :
                  (@tensor Ep[-1 -2; -3 -4] := E[1 2; 4]*Kt[4 3; -4 -3]*O[2 5; 3 -2]*conj(Bt[1 5; -1]))
    elseif isBB && !isKB
        pending ? (@tensor Ep[-1 -2; -3]    := E[1 2; 4 6]*Kt[4 3; -3]*O[2 5; 3 -2]*conj(Bt[1 5; 6 -1])) :
                  (@tensor Ep[-1 -2; -3 -4] := E[1 2; 4]*Kt[4 3; -3]*O[2 5; 3 -2]*conj(Bt[1 5; -4 -1]))
    else
        @tensor Ep[-1 -2; -3] := E[1 2; 4]*Kt[4 3; 6 -3]*O[2 5; 3 -2]*conj(Bt[1 5; 6 -1])
    end
    return Ep
end

# `pending` flips whenever exactly one of the two layers carries a B at this site.
_flip_pending(pending, Kt, Bt) =
    (numind(Kt) == 4) ⊻ (numind(Bt) == 4) ? !pending : pending

# =============================================================================
# Window contraction of a `FiniteLEMPOHamiltonian` (all operator dependence).
# =============================================================================
# Seed the operator bond: attach the MPO's (one-dimensional) left virtual space to
# a plain bra/ket environment.  `E0 === nothing` means the identity at bond 0.
function _mpo_seed(O::FiniteLEMPOHamiltonian, c, lo, E0)
    Vmid = left_virtualspace(O.mpo, 1)
    Vket = space(_AL(c, lo), 1)
    iso = isomorphism(ComplexF64, Vket ⊗ Vmid' ← Vket)
    E0 === nothing && return iso
    @plansor Es[-1 -2; -3] := E0[-1; 1] * iso[1 -2; -3]
    return Es
end

# Close the operator bond at the right edge of the window: at the last site the MPO
# has been trimmed to the single "done" level, whose virtual space is the unit.
function _mpo_close(E)
    Eb = E isa BlockTensorMap ? E[1] : E
    return removeunit(Eb, 2)
end

# Apply a link function at the current bond.  The LEMPO's link operator is diagonal
# in the charge accumulated on the bond, so it takes the MPO from the "nothing yet"
# level 1 to the "done" level `end`, weighted by `F` of the KET bond irrep — the
# first leg of the environment's domain.
function _apply_link(E, F::Union{Missing,Function})
    ismissing(F) && return E
    Ep = copy(E)
    src = Ep[1]
    add = zerovector(src)
    for (t1, t2) in fusiontrees(src)
        add[t1, t2] .= F(t2.uncoupled[1]) .* src[t1, t2]
    end
    Ep[end] += add
    return Ep
end

"""
    _window_env(O::FiniteLEMPOHamiltonian, c, brafn, ketfn; lo=1, E0=nothing)

Contract `O` across its support (`lo .. lo+length(O)-1`) in a double layer whose
per-site ket/bra tensors are `ketfn(n)` / `brafn(n)` — any of `AL`, `AR`, or a QP
`B`-tensor.  Returns the plain environment at the right edge of the window, with
the operator bond closed.
"""
function _window_env(O::FiniteLEMPOHamiltonian, c, brafn, ketfn; lo=1, E0=nothing)
    E = _mpo_seed(O, c, lo, E0)
    pending = false
    for (j, n) in enumerate(lo:(lo + length(O) - 1))
        Kt = ketfn(n); Bt = brafn(n)
        E = _tsite_mpo(E, O.mpo[j], Kt, Bt, pending)
        pending = _flip_pending(pending, Kt, Bt)
        E = _apply_link(E, O.link_fcts[j])
    end
    return _mpo_close(E)
end

# vacuum expectation ⟨vac|O_0|vac⟩ — the connected subtraction constant.  In mixed
# gauge |vac⟩ = …AL AL·AC[lo]·AR AR…, so the identity seeds bond lo-1 and closes
# bond lo+W-1.
function _vacuum_expectation(O::FiniteLEMPOHamiltonian, c; lo=1)
    f = n -> (n == lo ? c.ψ.AC[mod1(n, c.Uc)] : _AR(c, n))
    return _tr2(_window_env(O, c, f, f; lo=lo))
end

# grow a plain (operator-free) double-layer env over sites [lo,hi]
function _grow(c, brafn, ketfn, lo, hi; E0=nothing)
    E = E0 === nothing ? TensorKit.id(ComplexF64, space(_AL(c, lo), 1)) : E0
    pending = false
    for n in lo:hi
        Kt = ketfn(n); Bt = brafn(n)
        E = _tsite(E, Kt, Bt, pending)
        pending = _flip_pending(pending, Kt, Bt)
    end
    return E
end

# tensor providers at absolute site n (AL left of the B, AR right of it)
_ketbase(c, qk, β) = n -> (n == β ? qk[n] : (n < β ? _AL(c, n) : _AR(c, n)))
_brabase(c, qb, α) = n -> (n == α ? qb[n] : (n < α ? _AL(c, n) : _AR(c, n)))

# single-site gauge transfers (ket-layer / bra-layer), pending as noted
_gALAL(c, E, s) = _tsite(E, _AL(c, s), _AL(c, s), false)
_gARAR(c, E, s) = _tsite(E, _AR(c, s), _AR(c, s), false)
_gARAL(c, E, s) = _tsite(E, _AR(c, s), _AL(c, s), true)   # ket AR, bra AL
_gALAR(c, E, s) = _tsite(E, _AL(c, s), _AR(c, s), true)   # ket AL, bra AR

# A gauge transfer together with the fixed points of its unit eigenvalue: the identity
# and the reduced density matrix for AL/AL and AR/AR, and the center matrix C for the
# mixed ones (Σ_s AL^{s†} C AR^s = C).
# `lfp(ψ, n)`/`rfp(ψ, n)` follow MPSKit's convention — for an environment at bond `b`
# the pair is `rfp(ψ, b)` (the vector to take the overlap with) and `lfp(ψ, b+1)` (the
# direction to subtract along).
struct _GaugeTransfer
    g::Function
    lfp::Function
    rfp::Function
end
const _TALAL = _GaugeTransfer(_gALAL, l_LL, r_LL)
const _TARAR = _GaugeTransfer(_gARAR, l_RR, r_RR)
const _TARAL = _GaugeTransfer(_gARAL, l_RL, r_RL)
const _TALAR = _GaugeTransfer(_gALAR, l_LR, r_LR)

# Subtract an environment's overlap with `ovl` along `dir`.  This is MPSKit's
# `regularize!` for our leg layout: the fixed point acts on the (bra, ket) pair and the
# excitation leg — which trails the ket leg here — rides along untouched.
function _deflate!(v, ovl, dir)
    if numind(v) == 2
        @tensor v[-1; -2] -= ovl[1; 2] * v[2; 1] * dir[-1; -2]
    else
        @tensor v[-1; -2 -3] -= ovl[1; 2] * v[2; 1 -3] * dir[-1; -2]
    end
    return v
end

# One full unit cell of `T` starting at site `s0`, with its unit-eigenvalue fixed point
# projected out.  The fixed-point component is annihilated either by the seed (T_LL: the
# connected subtraction) or by the closing tensor (T_RR: the connected operator; T_LR,
# T_RL: the gauge condition), so the projection does not change the result, but it keeps
# `1 - zT` nonsingular at z = 1, where the solve would otherwise stagnate.
function _cell_transfer(c, T::_GaugeTransfer, s0)
    ovl = T.rfp(c.ψ, s0 - 1)
    dir = T.lfp(c.ψ, s0)
    return function (x)
        y = x
        for k in 0:(c.Uc - 1)
            y = T.g(c, y, s0 + k)
        end
        return _deflate!(y, ovl, dir)
    end
end

# Geometric series (A.9) over cells: Σ_{l≥0} z^l cap(T^l seed) = cap((1 - zT)⁻¹ seed),
# with `T` from `_cell_transfer`.
function _geo_tail(seed, T, cap, z; solver=Defaults.linearsolver)
    S, convhist = linsolve(T, seed, seed, solver, 1, -z)
    convhist.converged == 0 &&
        @warn "quasiparticle tail failed to converge: normres = $(convhist.normres)"
    return cap(S)
end

# =============================================================================
# Operator environments built on the window contraction.
# =============================================================================
# L_c of (A.11): the connected left environment at the right edge of the window, on the
# AL/AL vacuum.  The identity is what the AL/AL window reduces to without the operator.
function _Lc(O, c, v0)
    ALf = n -> _AL(c, n)
    return _window_env(O, c, ALf, ALf) - v0 * TensorKit.id(ComplexF64, space(_AL(c, length(O) + 1), 1))
end
# The connected operator on the AR/AR vacuum, contracted with a left environment `E0` at
# bond 0 and closed (family (iii)).  Without the operator, the AR/AR window reduces to
# closing `E0` directly.
function _op_close_AR(O, c, v0, E0)
    ARf = n -> _AR(c, n)
    return _tr2(_window_env(O, c, ARf, ARf; E0=E0)) - v0 * _tr2(E0)
end

# ⟨B';α|B;α⟩, the coefficient of the connected subtraction in family (i)
_ovl(c, qb, qk, α) = _tr2(_grow(c, _brabase(c, qb, α), _ketbase(c, qk, α), α, α))

# =============================================================================
# Resummation of the infinite families, one series per sublattice of the first site.
# =============================================================================
# Σ_{s ≥ base+1} cis(φ·s) cap(seed propagated from bond `base` to bond s-1, at site s).
# `cap(c, E, s)` returns a scalar (closing the network) or an environment (placing B).
function _bloch(c, seed, base, T::_GaugeTransfer, cap, φ; solver=Defaults.linearsolver)
    Uc = c.Uc; z = cis(Uc * φ); tot = nothing; Ecur = seed
    for r in 1:Uc
        s0 = base + r
        term = cis(φ * s0) *
               _geo_tail(Ecur, _cell_transfer(c, T, s0), x -> cap(c, x, s0), z; solver)
        tot = tot === nothing ? term : tot + term
        Ecur = T.g(c, Ecur, s0)
    end
    return tot
end

# place/close vertices
_place_braB(qb) = (c, x, s) -> _tsite(x, _AL(c, s), qb[s], false)          # open bra-B'
_place_ketB(qk) = (c, x, s) -> _tsite(x, qk[s], _AL(c, s), false)          # open ket-B
_close_braB(qb) = (c, x, s) -> _tr2(_tsite(x, _AR(c, s), qb[s], true))     # place+close bra-B'
_close_ketB(qk) = (c, x, s) -> _tr2(_tsite(x, qk[s], _AR(c, s), true))     # place+close ket-B
_cap_pair(qb, qk) = (c, x, s) -> _tr2(_tsite(x, qk[s], qb[s], false))      # paired B, close

# The part of family (iv) with n' ≠ n, as in (A.10): resum the position of the first
# excitation tensor (outer series, T_LL), then the distance to the second (inner series).
# The inner series depends on the first position only through the environment it
# starts from, so the two solves are sequential rather than nested.
function _arm(c, Lc, W, Tout::_GaugeTransfer, place1, Tin::_GaugeTransfer, close2,
              φout, φin; solver=Defaults.linearsolver)
    Uc = c.Uc; tot = nothing; Ecur = Lc
    for r in 1:Uc
        s0 = W + r
        outerenv = cis(φout * s0) *
                   _geo_tail(Ecur, _cell_transfer(c, Tout, s0), x -> place1(c, x, s0),
                             cis(Uc * φout); solver)
        inner = cis(-φin * s0) * _bloch(c, outerenv, s0, Tin, close2, φin; solver)
        tot = tot === nothing ? inner : tot + inner
        Ecur = Tout.g(c, Ecur, s0)
    end
    return tot
end

# Family (iii): Σ_{α = β ≤ 0} cis((p - p')α) ⟨B';α|O|B;α⟩_c.  The series runs to the
# left (α decreasing), so the ratio per cell is cis(-Uc·φ).
function _tail_L0(O, c, v0, qb, qk; solver=Defaults.linearsolver)
    Uc = c.Uc; φ = qk.momentum - qb.momentum; z = cis(-Uc * φ)
    cap = E -> _op_close_AR(O, c, v0, E)
    Tcell = _cell_transfer(c, _TARAR, 1)
    tot = nothing
    for r in 1:Uc
        srep = Uc - r + 1
        seed = _tsite(TensorKit.id(ComplexF64, space(_AL(c, srep), 1)), qk[srep], qb[srep], false)
        for k in (srep+1):Uc
            seed = _gARAR(c, seed, k)
        end
        term = cis(-φ * (r - 1)) * _geo_tail(seed, Tcell, cap, z; solver)
        tot = tot === nothing ? term : tot + term
    end
    return tot
end

# =============================================================================
# Assembly
# =============================================================================
"""
    qp_matrix_element(ϕ_bra, ϕ_ket, O::FiniteLEMPOHamiltonian;
                      normalize=false, v0=nothing, solver=Defaults.linearsolver)

Connected matrix element `⟨ϕ_bra| O |ϕ_ket⟩_c` of a local operator `O` on sites
`1:length(O)`, between two quasiparticle states over the same ground state, at
arbitrary momenta (Appendix A of arXiv:2611.31750).

- `ϕ_bra`, `ϕ_ket`: non-topological `InfiniteQP`s sharing a ground state.  Their
  `momentum` is MPSKit's phase per site, i.e. `k/2` for a two-site cell of momentum `k`.
- `O`: the MPO part carries the local terms, `link_fcts` the terms diagonal in the
  electric field (e.g. the electric energy).  `link_fcts[end]` must be `missing`,
  since the operator bond is already closed at the right edge of the window.
- `normalize`: divide by `√(⟨ϕ_bra|ϕ_bra⟩⟨ϕ_ket|ϕ_ket⟩)`, the norms per unit cell,
  which corresponds to the normalization `⟨k'|k⟩ = 2πδ(k - k')`.
- `v0`: the subtracted constant; defaults to `⟨Ω|O|Ω⟩`.  Any other value gives a
  finite result that is not the connected matrix element.
- `solver`: the linear solver for the infinite families; its tolerance sets the
  accuracy of the result.

Tested for bosonic symmetries only: the contractions are not planar and may give wrong
signs on fermionic (`FermionParity`-graded) bonds.

For example, for the energy density of one cell of the Schwinger model,

```julia
mpo = FiniteMPOHamiltonian(pspaces, (1,) => mass₁, (2,) => mass₂,
                           (1, 2) => hop₁, (2, 3) => hop₂)
O   = FiniteLEMPOHamiltonian(mpo, [Fel(1), Fel(2), missing])
```
"""
function qp_matrix_element(
        ϕ_bra, ϕ_ket, O::FiniteLEMPOHamiltonian;
        normalize=false, v0=nothing, solver=Defaults.linearsolver
    )
    (istopological(ϕ_bra) || istopological(ϕ_ket)) &&
        throw(ArgumentError("topological (domain-wall) quasiparticles are not supported"))
    ϕ_bra.left_gs === ϕ_ket.left_gs ||
        @warn "bra and ket QP do not share the same ground-state object; results assume they do"
    ismissing(O.link_fcts[end]) ||
        throw(ArgumentError("link_fcts[end] must be `missing`: the operator bond is " *
                            "closed at the right edge of the window"))
    c = QPMEContext(ϕ_ket)
    qb, qk = ϕ_bra, ϕ_ket
    pp, p = qb.momentum, qk.momentum
    W = length(O)
    v0 === nothing && (v0 = _vacuum_expectation(O, c))

    M = 0.0 + 0im
    # (i) both in the window
    for α in 1:W, β in 1:W
        t0 = _tr2(_window_env(O, c, _brabase(c, qb, α), _ketbase(c, qk, β)))
        α == β && (t0 -= v0 * _ovl(c, qb, qk, α))
        M += cis(-pp*α + p*β) * t0
    end
    # (ii) ket B in the window, bra B' to the right
    for β in 1:W
        seed = _window_env(O, c, n -> _AL(c, n), _ketbase(c, qk, β))
        M += cis(p*β) * _bloch(c, seed, W, _TARAL, _close_braB(qb), -pp; solver)
    end
    # (ii) bra B' in the window, ket B to the right
    for α in 1:W
        seed = _window_env(O, c, _brabase(c, qb, α), n -> _AL(c, n))
        M += cis(-pp*α) * _bloch(c, seed, W, _TALAR, _close_ketB(qk), p; solver)
    end
    # (iv) both to the right: n' = n, then W < n' < n (A.10), then W < n < n'
    Lc = _Lc(O, c, v0)
    M += _bloch(c, Lc, W, _TALAL, _cap_pair(qb, qk), p - pp; solver)
    M += _arm(c, Lc, W, _TALAL, _place_braB(qb), _TALAR, _close_ketB(qk), p - pp, p; solver)
    M += _arm(c, Lc, W, _TALAL, _place_ketB(qk), _TARAL, _close_braB(qb), p - pp, -pp; solver)
    # (iii) n' = n to the left
    M += _tail_L0(O, c, v0, qb, qk; solver)

    if normalize
        M /= sqrt(real(dot(qb, qb)) * real(dot(qk, qk)))
    end
    return M
end
