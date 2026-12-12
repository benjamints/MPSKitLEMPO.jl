"""
    LinkTransferMatrix(F, [isflipped = false])

Transfer matrix of the link operator with function `F` (a function `F(c::Sector) -> Number`,
or `missing` for none) on one bond. Use it as `T * GR` on right environments and
`GL * T` on left environments (the latter applies `flip(T)`).

- On an MPO environment (`BlockTensorMap`), it adds `F(c)` times the identity level of the
  environment to its completed level, charge block by charge block: this is how the
  link term enters the Hamiltonian environments.
- On a plain environment (`TensorMap`), it multiplies each charge block by `F(c)`, i.e.
  it inserts the link operator.
"""
struct LinkTransferMatrix <: AbstractTransferMatrix
    F::Union{Function,Missing}
    isflipped::Bool
end

function LinkTransferMatrix(F::Union{Function,Missing})
    return LinkTransferMatrix(F, false)
end

function TensorKit.flip(tm::LinkTransferMatrix)
    return LinkTransferMatrix(tm.F, !tm.isflipped)
end

function (d::LinkTransferMatrix)(vec::BlockTensorMap)
    B = copy(vec)

    if !ismissing(d.F)
        if d.isflipped
            for (t1, t2) in fusiontrees(B[end])
                B[end][t1, t2] .+= d.F(t2.uncoupled[end]) .* B[1][t1, t2]
            end
        else
            for (t1, t2) in fusiontrees(B[1])
                B[1][t1, t2] .+= d.F(t1.uncoupled[1]) .* B[end][t1, t2]
            end
        end
    end

    return B
end

function (d::LinkTransferMatrix)(vec::TensorMap)
    B = copy(vec)

    if !ismissing(d.F)
        for (s, b) = blocks(B)
            b .*= d.F(s)
        end
    end

    return B
end