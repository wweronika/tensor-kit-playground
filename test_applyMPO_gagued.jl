using Printf
using LinearAlgebra
using Plots


include("ncon.jl");
include("doGaugedDMRG_MPO_timed.jl");
include("customMPOLoaderGauge.jl");
include("allowedTuplesParser.jl");

### Loading the MPO
coeffs = [1.0, 1.0, 1.0, 1.0]
N = 10
χ = 2
module_name = "RepPsiA4"

HDict = loadSectorMPODict(
    "mpoHam_A4/$(module_name)_ind.txt",
    "mpoHam_A4/$(module_name)_var.txt",
    coeffs,
)

println(size(HDict[1,1,1,1]))

allowed = buildAllowedSectorTuples(HDict)

const idx_to_AB      = allowed.AB.idx_to_tuple
const AB_to_idx      = allowed.AB.tuple_to_idx

const idx_to_AC      = allowed.AC.idx_to_tuple
const AC_to_idx      = allowed.AC.tuple_to_idx

const idx_to_ABC     = allowed.ABC.idx_to_tuple
const ABC_to_idx     = allowed.ABC.tuple_to_idx

const idx_to_ABCD    = allowed.ABCD.idx_to_tuple
const ABCD_to_idx    = allowed.ABCD.tuple_to_idx

const idx_to_ABCDEF  = allowed.ABCDEF.idx_to_tuple
const ABCDEF_to_idx  = allowed.ABCDEF.tuple_to_idx

compiled = compile6TupleIdxToOtherIndices(
    allowed,
    AC_to_idx,
    AC_to_idx,
    ABC_to_idx,
)

const ABCDEF_to_ABC  = compiled.ABC_in_idx
const ABCDEF_to_DEF  = compiled.DEF_out_idx

const ABCDEF_to_AD   = compiled.AD_L_idx
const ABCDEF_to_CF   = compiled.CF_R_idx

const ABCDEF_to_ABDE = compiled.ABDE_M1_idx
const ABCDEF_to_BCEF = compiled.BCEF_M2_idx

const ABC_to_AB = Int[]
const ABC_to_BC = Int[]

for (A,B,C) in idx_to_ABC
    push!(ABC_to_AB, AB_to_idx[(A,B)])
    push!(ABC_to_BC, AB_to_idx[(B,C)])
end


"""
    build_ABC_block_ranges(idx_to_ABC, idx_to_AC, HDict, χ)

Construct flattened vector ranges for each ABC sector block.

Returns:

    ABC_to_start_idx
    ABC_to_end_idx
    chi
"""
function build_ABC_block_ranges(idx_to_ABC,
                                idx_to_AC,
                                HDict,
                                χ)

    d = physical_dims_from_mpo(HDict)

    # uniform virtual dims
    chi = Dict(
        i => χ
        for i in unique(vcat(map(x -> collect(x), idx_to_AC)...))
    )

    ABC_to_start_idx = Int[]
    ABC_to_end_idx   = Int[]

    offset = 1

    for (A,B,C) in idx_to_ABC

        block_size =
            chi[A] *
            d[(A,B)] *
            d[(B,C)] *
            chi[C]

        push!(ABC_to_start_idx, offset)
        push!(ABC_to_end_idx, offset + block_size - 1)

        offset += block_size
    end

    return ABC_to_start_idx, ABC_to_end_idx, chi
end

ABC_to_start_idx, ABC_to_end_idx, chi =
    build_ABC_block_ranges(idx_to_ABC, idx_to_AC, HDict, χ)


"""
    contractTwoSiteMpsToVector(mps1, mps2)

Contract two neighbouring sector-MPS sites into one flat vector.

Assumes globals:

    ABC_to_AB
    ABC_to_BC
    ABC_to_start_idx
    ABC_to_end_idx

and storage:

    mps1[iAB] = tensor with shape (χA, dAB, χB)
    mps2[iBC] = tensor with shape (χB, dBC, χC)

Output sector block:

    ABC block has shape (χA, dAB, dBC, χC)

flattened and placed into the global ABC range.
"""
function contractTwoSiteMpsToVector(mps1, mps2)

    total_len = ABC_to_end_idx[end]
    out = zeros(eltype(mps1[1]), total_len)

    @inbounds for iABC in eachindex(ABC_to_AB)

        iAB = ABC_to_AB[iABC]
        iBC = ABC_to_BC[iABC]

        A1 = mps1[iAB]
        A2 = mps2[iBC]

        start_idx = ABC_to_start_idx[iABC]
        end_idx   = ABC_to_end_idx[iABC]

        tmp = ncon(
            Any[A1, A2],
            Any[
                [-1, -2, 1],
                [1, -3, -4],
            ],
        )

        @views out[start_idx:end_idx] .= vec(tmp)
    end

    return out
end

"""
    random_env_tensors(chi, chi_mpo)

Generate random environment tensors.

Returns:

    L[iAC] = tensor of shape
        (chi[A], chi_mpo[iAC], chi[C])

where:

    (A,C) = idx_to_AC[iAC]

Assumes globals:

    idx_to_AC
"""
function random_env_tensors(chi, chi_mpo)

    T = ComplexF64
    L = Vector{Array{T,3}}(undef, length(idx_to_AC))

    @inbounds for iAC in eachindex(idx_to_AC)

        A, C = idx_to_AC[iAC]

        χA = chi[A]
        χC = chi[C]
        χMPO = chi_mpo[iAC]

        L[iAC] = rand(T, χMPO, χA, χC)
    end

    return L
end


function mps_site_dict_to_array(site_dict)

    out = Vector{Array{ComplexF64,3}}(undef, length(idx_to_AB))

    for (iAB, AB) in enumerate(idx_to_AB)
        out[iAB] = site_dict[AB]
    end

    return out
end

function svdTwoSiteVectorToMps!(
    mps1,
    mps2,
    ψ,
    chi,
    d;
    χmax = typemax(Int),
    cutoff = 0.0,
    absorb = :right,
)

    # group ABC sectors by middle label B
    Bs = sort!(unique(B for (A,B,C) in idx_to_ABC))

    for B in Bs

        ABCs = findall(t -> t[2] == B, idx_to_ABC)

        ABs = sort!(unique((A,B) for (A,_,C) in idx_to_ABC[ABCs]))
        BCs = sort!(unique((B,C) for (A,_,C) in idx_to_ABC[ABCs]))

        row_start = Dict{NTuple{2,Int},Int}()
        col_start = Dict{NTuple{2,Int},Int}()

        nrow = 0
        for AB in ABs
            A, B = AB
            row_start[AB] = nrow + 1
            nrow += chi[A] * d[AB]
        end

        ncol = 0
        for BC in BCs
            B, C = BC
            col_start[BC] = ncol + 1
            ncol += d[BC] * chi[C]
        end

        MB = zeros(eltype(ψ), nrow, ncol)

        # fill big block matrix for fixed B
        for iABC in ABCs
            A, B, C = idx_to_ABC[iABC]

            AB = (A,B)
            BC = (B,C)

            r0 = row_start[AB]
            c0 = col_start[BC]

            nr = chi[A] * d[AB]
            nc = d[BC] * chi[C]

            block = reshape(
                @view(ψ[ABC_to_start_idx[iABC]:ABC_to_end_idx[iABC]]),
                nr,
                nc,
            )

            @views MB[r0:r0+nr-1, c0:c0+nc-1] .= block
        end

        F = svd(MB)

        keep = min(χmax, length(F.S))
        if cutoff > 0
            keep = min(keep, count(>(cutoff), F.S))
        end
        keep = max(keep, 1)

        U  = F.U[:, 1:keep]
        S  = F.S[1:keep]
        Vt = F.Vt[1:keep, :]

        S ./= max(norm(S), 1e-16)

        if absorb == :right
            Vt = Diagonal(S) * Vt
        elseif absorb == :left
            U = U * Diagonal(S)
        elseif absorb == :none
            # leave S separate; currently not returned
        else
            error("absorb must be :left, :right, or :none")
        end

        chi[B] = keep

        # write left-site tensors mps1[AB]
        for AB in ABs
            A, B = AB

            r0 = row_start[AB]
            nr = chi[A] * d[AB]

            iAB = AB_to_idx[AB]

            @views mps1[iAB] = reshape(
                U[r0:r0+nr-1, :],
                chi[A],
                d[AB],
                keep,
            )
        end

        # write right-site tensors mps2[BC]
        for BC in BCs
            B, C = BC

            c0 = col_start[BC]
            nc = d[BC] * chi[C]

            iBC = AB_to_idx[BC]

            @views mps2[iBC] = reshape(
                Vt[:, c0:c0+nc-1],
                keep,
                d[BC],
                chi[C],
            )
        end
    end

    return mps1, mps2, chi
end


HArray = Vector{Array{ComplexF64,4}}(undef, length(idx_to_ABCD))
for (i,key) in enumerate(idx_to_ABCD)
    HArray[i] = HDict[key]
end

mps = random_sector_mps(N, HDict, χ)

mps5 = mps_site_dict_to_array(mps[5])
mps6 = mps_site_dict_to_array(mps[6])

chi_mpo = [
    size(HDict[idx_to_ABCD[ABCDEF_to_ABDE[i]]], 1)
    for i in eachindex(idx_to_AC)
]
d = physical_dims_from_mpo(HDict)

psiIn = contractTwoSiteMpsToVector(mps5, mps6)

L = random_env_tensors(chi, chi_mpo)
R = random_env_tensors(chi, chi_mpo)

print(size(L[1,1]))
print(size(R[1,1]))
print(size(mps5[1,1]))
print(size(mps6[1,1]))

# warmup compile
doApplyMPO_gauged(psiIn, L, HArray, HArray, R, ABC_to_start_idx, ABC_to_end_idx);

println("starting apply")

using BenchmarkTools

@btime doApplyMPO_gauged(
    $psiIn,
    $L,
    $HArray,
    $HArray,
    $R,
    $ABC_to_start_idx, 
    $ABC_to_end_idx
);

@btime eigLanczos(
    $psiIn,
    $doApplyMPO_gauged,
    $(L, HArray, HArray, R, ABC_to_start_idx, ABC_to_end_idx); 
    maxit = 50, 
    krydim = 5);

psiOut, Entemp = eigLanczos(
    psiIn,
    doApplyMPO_gauged,
    (L, HArray, HArray, R, ABC_to_start_idx, ABC_to_end_idx);
    maxit = 50,
    krydim = 5,
)

@btime svdTwoSiteVectorToMps!(
    $mps5,
    $mps6,
    $psiOut,
    $chi,
    $d;
    χmax = χ,
    cutoff = 1e-12,
    absorb = :right,
)

mps5, mps6, chi = svdTwoSiteVectorToMps!(
    mps5,
    mps6,
    psiOut,
    chi,
    d;
    χmax = χ,
    cutoff = 1e-12,
    absorb = :right,
)
