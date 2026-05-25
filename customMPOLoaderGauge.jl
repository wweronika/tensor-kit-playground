using DelimitedFiles

"""
    loadSectorMPODict(indFile, valFile, coeffs)

Load sparse rank-9 tensor data and return a dictionary

    (A,B,C,D) => M

where each M is a rank-4 MPO tensor

    M[left, right, up, down]

The input index convention is assumed to be:

    A, B, C, D, left, up, down, right, coeff

where:

    A,B,C,D      are sector/gauge labels
    left,right   are MPO bond indices
    up,down      are physical indices, with up = in, down = out
    coeff        is the Hamiltonian coefficient channel

The coefficient channel is contracted as:

    M[left,right,up,down] = Σ_c W[left,up,down,right,c] * coeffs[c]
"""
function loadSectorMPODict(indFile::AbstractString,
                           valFile::AbstractString,
                           coeffs::AbstractVector)

    inds = Int.(readdlm(indFile, ',', Int))
    vals_raw = readdlm(valFile, ',', Float64)

    vals = ComplexF64.(vals_raw[:,1], vals_raw[:,2])

    if size(inds, 2) != 9
        error("Expected 9 index columns: A,B,C,D,left,up,down,right,coeff")
    end

    if size(vals_raw, 1) != size(inds, 1)
        error("Index file and value file have different numbers of rows")
    end

    sectorA = inds[:,1]
    sectorB = inds[:,2]
    sectorC = inds[:,3]
    sectorD = inds[:,4]

    leftBond  = inds[:,5]
    physUp    = inds[:,6]
    physDown  = inds[:,7]
    rightBond = inds[:,8]
    coeffInd  = inds[:,9]

    Nc = maximum(coeffInd)

    if length(coeffs) != Nc
        error("Expected $Nc coefficients but got $(length(coeffs))")
    end

    # Per-sector tensor dimensions.
    #
    # This assumes all sector blocks share the same internal MPO dimensions.
    # If they do not, see the compact variant below.
    Dl = maximum(leftBond)
    Dr = maximum(rightBond)
    du = maximum(physUp)
    dd = maximum(physDown)

    mpodict = Dict{NTuple{4,Int}, Array{ComplexF64,4}}()

    for n in eachindex(vals)
        key = (sectorA[n], sectorB[n], sectorC[n], sectorD[n])

        M = get!(mpodict, key) do
            zeros(ComplexF64, Dl, Dr, du, dd)
        end

        l  = leftBond[n]
        r  = rightBond[n]
        up = physUp[n]
        dn = physDown[n]
        c  = coeffInd[n]

        M[l, r, up, dn] += vals[n] * coeffs[c]
    end

    return mpodict
end