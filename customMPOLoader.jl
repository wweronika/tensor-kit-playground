using DelimitedFiles


"""
    loadCustomMPO(indFile, valFile, coeffs)

Construct an MPO tensor M[a,b,s,s'] from sparse tensor data.

Arguments
---------
indFile :: String
    File containing tensor indices.

valFile :: String
    File containing tensor entries.

coeffs :: Vector
    Coefficients multiplying the final tensor channel.

Returns
-------
M :: Array{ComplexF64,4}
    MPO bulk tensor.

ML :: Array{ComplexF64,3}
    Left boundary tensor.

MR :: Array{ComplexF64,3}
    Right boundary tensor.
"""
function loadCustomMPO(indFile, valFile, coeffs)

    # read files
    inds = Int.(readdlm(indFile, ',', Int))
    vals_raw = readdlm(valFile, ',', Float64)

    # complex entries
    vals = ComplexF64.(vals_raw[:,1], vals_raw[:,2])

    # remove first four dummy indices
    inds = inds[:,5:end]

    # expected remaining structure:
    # (leftBond, physIn, physOut, rightBond, coeffIndex)

    leftBond  = inds[:,1]
    physIn    = inds[:,2]
    physOut   = inds[:,3]
    rightBond = inds[:,4]
    coeffInd  = inds[:,5]

    # tensor dimensions
    Dl = maximum(leftBond)
    d1 = maximum(physIn)
    d2 = maximum(physOut)
    Dr = maximum(rightBond)
    Nc = maximum(coeffInd)

    if length(coeffs) != Nc
        error("Expected $Nc coefficients but got $(length(coeffs))")
    end

    # build MPO tensor
    M = zeros(ComplexF64, Dl, Dr, d1, d2)

    for n = 1:length(vals)

        a = leftBond[n]
        s = physIn[n]
        sp = physOut[n]
        b = rightBond[n]
        c = coeffInd[n]

        M[a,b,s,sp] += vals[n] * coeffs[c]
    end

    # standard open-boundary vectors
    ML = zeros(ComplexF64, Dl, 1, 1)
    MR = zeros(ComplexF64, Dr, 1, 1)

    ML[1,1,1] = 1
    MR[end,1,1] = 1

    return M, ML, MR
end