function doGaugedDMRG_MPO!(
    mps,
    HArray,
    chi,
    d,
    chi_mpo,
    ABC_to_start_idx,
    ABC_to_end_idx;
    numsweeps = 10,
    dispon = 2,
    updateon = true,
    maxit = 2,
    krydim = 4,
    χmax = 32,
    cutoff = 1e-12,
)

    Nsites = length(mps)

    timing = Dict{String,Any}(
        "sweep_times" => Float64[],
        "right_to_left_update_times" => Float64[],
        "left_to_right_update_times" => Float64[],
        "update_times" => Float64[],
        "update_metadata" => NamedTuple[],
    )

    Ekeep = Float64[]

    # environments
    L = Vector{Any}(undef, Nsites)
    R = Vector{Any}(undef, Nsites)

    L[1] = init_left_gauged_env_boundary(chi_mpo)
    R[Nsites] = init_right_gauged_env_boundary(chi_mpo)

    # build initial right environments
    for p = Nsites-1:-1:1
        R[p] = update_right_gauged_env(R[p+1], HArray, mps[p+1], chi, chi_mpo)
    end

    for sweep = 1:numsweeps

        t0_sweep = time_ns()

        # ============================================================
        # left-to-right sweep
        # ============================================================
        for p = 1:Nsites-1

            t0_update = time_ns()

            psi, ABC_to_start_idx, ABC_to_end_idx = contractTwoSiteMpsToVector(
                mps[p],
                mps[p+1],
            )

            if updateon
                psi, E = eigLanczos(
                    psi,
                    doApplyMPO_gauged,
                    (L[p], HArray, HArray, R[p+1], ABC_to_start_idx, ABC_to_end_idx);
                    maxit = maxit,
                    krydim = krydim,
                )

                push!(Ekeep, E)
            end

            svdTwoSiteVectorToMps!(
                mps[p],
                mps[p+1],
                psi,
                chi,
                d,
                ABC_to_start_idx,
                ABC_to_end_idx;
                χmax = χmax,
                cutoff = cutoff,
                absorb = :right,
            )

            L[p+1] = update_left_gauged_env(
                L[p],
                HArray,
                mps[p],
                chi,
                chi_mpo
            )

            update_time = (time_ns() - t0_update) / 1e9

            push!(timing["left_to_right_update_times"], update_time)
            push!(timing["update_times"], update_time)
            push!(
                timing["update_metadata"],
                (
                    sweep = sweep,
                    direction = "left_to_right",
                    loc = p,
                    updates_enabled = updateon,
                ),
            )

            if dispon == 2 && updateon
                @printf(
                    "Sweep: %d, L->R Loc: %d, Energy: %.12f, Update time: %.6f s\n",
                    sweep,
                    p,
                    Ekeep[end],
                    update_time,
                )
            end
        end

        sweep_time = (time_ns() - t0_sweep) / 1e9
        push!(timing["sweep_times"], sweep_time)

        if dispon >= 1 && !isempty(Ekeep)
            @printf(
                "Sweep: %d of %d, Energy: %.12f, Sweep time: %.6f s\n",
                sweep,
                numsweeps,
                Ekeep[end],
                sweep_time,
            )
        end

        # ============================================================
        # right-to-left sweep
        # ============================================================
        for p = Nsites-1:-1:1

            t0_update = time_ns()

            psi, ABC_to_start_idx, ABC_to_end_idx = contractTwoSiteMpsToVector(
                mps[p],
                mps[p+1],
            )

            if updateon
                psi, E = eigLanczos(
                    psi,
                    doApplyMPO_gauged,
                    (L[p], HArray, HArray, R[p+1], ABC_to_start_idx, ABC_to_end_idx);
                    maxit = maxit,
                    krydim = krydim,
                )

                push!(Ekeep, E)
            end

            svdTwoSiteVectorToMps!(
                mps[p],
                mps[p+1],
                psi,
                chi,
                d,
                ABC_to_start_idx,
                ABC_to_end_idx;
                χmax = χmax,
                cutoff = cutoff,
                absorb = :left,
            )

            R[p] = update_right_gauged_env(
                R[p+1],
                HArray,
                mps[p+1],
                chi,
                chi_mpo
            )

            update_time = (time_ns() - t0_update) / 1e9

            push!(timing["right_to_left_update_times"], update_time)
            push!(timing["update_times"], update_time)
            push!(
                timing["update_metadata"],
                (
                    sweep = sweep,
                    direction = "right_to_left",
                    loc = p,
                    updates_enabled = updateon,
                ),
            )

            if dispon == 2 && updateon
                @printf(
                    "Sweep: %d, R->L Loc: %d, Energy: %.12f, Update time: %.6f s\n",
                    sweep,
                    p,
                    Ekeep[end],
                    update_time,
                )
            end
        end

    end

    return Ekeep, mps, chi, L, R, timing
end

"""
doApplyMPO: function for applying MPO to state
"""
function doApplyMPO(psi,L,M1,M2,R)

    return reshape(ncon(Any[reshape(psi,size(L,3),size(M1,4),size(M2,4),size(R,3)),L,M1,M2,R],
        Any[[1,3,5,7],[2,-1,1],[2,4,-2,3],[4,6,-3,5],[6,-4,7]]),size(L,3)*size(M1,4)*size(M2,4)*size(R,3));
end

function doApplyMPO_gauged(psi, L, M1, M2, R, ABC_to_start_idx, ABC_to_end_idx)

    out = zeros(eltype(psi), size(psi))

    for i in eachindex(ABCDEF_to_ABC)

        out_start_idx = ABC_to_start_idx[ABCDEF_to_DEF[i]]
        out_end_idx   =ABC_to_end_idx[ABCDEF_to_DEF[i]]

        in_start_idx = ABC_to_start_idx[ABCDEF_to_ABC[i]]
        in_end_idx   = ABC_to_end_idx[ABCDEF_to_ABC[i]]

        psi_ABC = @view psi[in_start_idx:in_end_idx]

        L_AD = L[ABCDEF_to_AD[i]]
        R_CF = R[ABCDEF_to_CF[i]]

        H_ABDE = M1[ABCDEF_to_ABDE[i]]
        H_BCEF = M2[ABCDEF_to_BCEF[i]]

        tmp = reshape(
            ncon(
                Any[
                    reshape(
                        psi_ABC,
                        size(L_AD,3),
                        size(H_ABDE,4),
                        size(H_BCEF,4),
                        size(R_CF,3),
                    ),
                    L_AD,
                    H_ABDE,
                    H_BCEF,
                    R_CF,
                ],
                Any[
                    [1,3,5,7],
                    [2,-1,1],
                    [2,4,-2,3],
                    [4,6,-3,5],
                    [6,-4,7],
                ],
            ),
            size(L_AD,3) *
            size(H_ABDE,4) *
            size(H_BCEF,4) *
            size(R_CF,3),
        )

        @views out[out_start_idx:out_end_idx] .+= tmp
    end

    return out
end

function doApplyFunctionMPO_gauged(psi, L, F1, F2, R, ABC_to_start_idx, ABC_to_end_idx)

    out = zeros(eltype(psi), size(psi))

    for i in eachindex(ABCDEF_to_ABC)

        out_start_idx = ABC_to_start_idx[ABCDEF_to_DEF[i]]
        out_end_idx   =ABC_to_end_idx[ABCDEF_to_DEF[i]]

        in_start_idx = ABC_to_start_idx[ABCDEF_to_ABC[i]]
        in_end_idx   = ABC_to_end_idx[ABCDEF_to_ABC[i]]

        psi_ABC = @view psi[in_start_idx:in_end_idx]

        L_AD = L[ABCDEF_to_AD[i]]
        R_CF = R[ABCDEF_to_CF[i]]

        H_ABDE = F1(ABCDEF_to_ABDE[i])
        H_BCEF = F2(ABCDEF_to_BCEF[i])

        tmp = reshape(
            ncon(
                Any[
                    reshape(
                        psi_ABC,
                        size(L_AD,3),
                        size(H_ABDE,4),
                        size(H_BCEF,4),
                        size(R_CF,3),
                    ),
                    L_AD,
                    H_ABDE,
                    H_BCEF,
                    R_CF,
                ],
                Any[
                    [1,3,5,7],
                    [2,-1,1],
                    [2,4,-2,3],
                    [4,6,-3,5],
                    [6,-4,7],
                ],
            ),
            size(L_AD,3) *
            size(H_ABDE,4) *
            size(H_BCEF,4) *
            size(R_CF,3),
        )

        @views out[out_start_idx:out_end_idx] .+= tmp
    end

    return out
end


"""
eigLanczos: function for computing the smallest algebraic eigenvalue and
eigenvector of the linear function 'linFunct' using a Lanczos method. Maximum
iterations are specified by 'maxit' and the dimension of Krylov space is
specified by 'krydim'. Input 'functArgs' is an array of optional arguments
passed to 'linFunct'.
"""
function eigLanczos(psivec, linFunct, functArgs; maxit = 2, krydim = 4)

    T = ComplexF64
    psivec = T.(psivec)

    if norm(psivec) == 0
        psivec = rand(T, length(psivec))
    end

    psi = zeros(T, length(psivec), krydim+1)
    Hkry = zeros(T, krydim, krydim)

    dval = 0.0

    for k = 1:maxit

        Hkry .= zero(T)
        psi[:,1] = psivec / max(norm(psivec), 1e-16)

        for p = 2:krydim+1
            psi[:,p] = T.(linFunct(psi[:,p-1], functArgs...))

            for g = 1:p-1
                Hkry[p-1,g] = dot(psi[:,p], psi[:,g])
                Hkry[g,p-1] = conj(Hkry[p-1,g])
            end

            for g = 1:p-1
                psi[:,p] -= dot(psi[:,g], psi[:,p]) * psi[:,g]
            end

            psi[:,p] /= max(norm(psi[:,p]), 1e-16)
        end

        G = eigen(Hermitian(0.5 * (Hkry + Hkry')))

        dval, xloc = findmin(G.values)
        psivec = psi[:,1:krydim] * G.vectors[:,xloc]
    end

    psivec /= norm(psivec)

    return psivec, dval
end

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
# function contractTwoSiteMpsToVector(mps1, mps2)

#     total_len = ABC_to_end_idx[end]
#     out = zeros(eltype(mps1[1]), total_len)

#     @inbounds for iABC in eachindex(ABC_to_AB)

#         iAB = ABC_to_AB[iABC]
#         iBC = ABC_to_BC[iABC]

#         A1 = mps1[iAB]
#         A2 = mps2[iBC]

#         start_idx = ABC_to_start_idx[iABC]
#         end_idx   = ABC_to_end_idx[iABC]

#         tmp = ncon(
#             Any[A1, A2],
#             Any[
#                 [-1, -2, 1],
#                 [1, -3, -4],
#             ],
#         )

#         @views out[start_idx:end_idx] .= vec(tmp)
#     end

#     return out
# end

function contractTwoSiteMpsToVector(mps1, mps2)

    starts = Int[]
    ends   = Int[]

    total_len = 0

    # first pass: compute actual block lengths
    for iABC in eachindex(ABC_to_AB)
        A1 = mps1[ABC_to_AB[iABC]]
        A2 = mps2[ABC_to_BC[iABC]]

        block_len = size(A1,1) * size(A1,2) * size(A2,2) * size(A2,3)

        push!(starts, total_len + 1)
        push!(ends, total_len + block_len)

        total_len += block_len
    end

    out = zeros(eltype(mps1[1]), total_len)

    # second pass: fill
    for iABC in eachindex(ABC_to_AB)

        A1 = mps1[ABC_to_AB[iABC]]
        A2 = mps2[ABC_to_BC[iABC]]

        tmp = ncon(
            Any[A1, A2],
            Any[
                [-1, -2, 1],
                [1, -3, -4],
            ],
        )

        @views out[starts[iABC]:ends[iABC]] .= vec(tmp)
    end

    return out, starts, ends
end

"""
    random_env_tensors(chi, chi_mpo_AC)

Generate random environment tensors.

Returns:

    L[iAC] = tensor of shape
        (chi[A], chi_mpo_AC[iAC], chi[C])

where:

    (A,C) = idx_to_AC[iAC]

Assumes globals:

    idx_to_AC
"""
function random_env_tensors(chi, chi_mpo_AC, idx_to_AC)

    T = ComplexF64

    L = Vector{Array{T,3}}(undef, length(idx_to_AC))

    @inbounds for iAC in eachindex(idx_to_AC)

        A, C = idx_to_AC[iAC]

        χA = chi[A]
        χC = chi[C]

        χMPO = chi_mpo_AC[iAC]

        L[iAC] = rand(T, χA, χMPO, χC)
    end

    return L
end

function init_right_gauged_env_boundary(chi_mpo)
    R = Vector{Array{ComplexF64,3}}(undef, length(idx_to_AC))

    for iAC in eachindex(idx_to_AC)
        R[iAC] = zeros(ComplexF64, chi_mpo[iAC], 1, 1)
        R[iAC][end, 1, 1] = 1
    end

    return R
end

function init_left_gauged_env_boundary(chi_mpo)
    L = Vector{Array{ComplexF64,3}}(undef, length(idx_to_AC))

    for iAC in eachindex(idx_to_AC)
        L[iAC] = zeros(ComplexF64, chi_mpo[iAC], 1, 1)
        L[iAC][1, 1, 1] = 1
    end

    return L
end

function update_left_gauged_env(Lprev, HArray, mps_site, chi, chi_mpo)

    Lnext = init_empty_left_env(chi, chi_mpo)

    @inbounds for iABCD in eachindex(idx_to_ABCD)

        A, B, C, D = idx_to_ABCD[iABCD]

        iAC = AC_to_idx[(A,C)]
        iBD = AC_to_idx[(B,D)]
        iAB = AB_to_idx[(A,B)]
        iCD = AB_to_idx[(C,D)]

        tmp = ncon(
            Any[
                Lprev[iAC],
                HArray[iABCD],
                mps_site[iAB],
                conj(mps_site[iCD]),
            ],
            Any[
                [2, 1, 4],
                [2, -1, 3, 5],
                [4, 5, -3],
                [1, 3, -2],
            ],
        )

        Lnext[iBD] .+= tmp
    end

    return Lnext
end

function init_empty_left_env(chi, chi_mpo)

    L = Vector{Array{ComplexF64,3}}(undef, length(idx_to_AC))

    @inbounds for iAC in eachindex(idx_to_AC)
        A, C = idx_to_AC[iAC]

        L[iAC] = zeros(
            ComplexF64,
            chi_mpo[iAC],
            chi[A],
            chi[C],
        )
    end

    return L
end

function init_empty_right_env(chi, chi_mpo)

    R = Vector{Array{ComplexF64,3}}(undef, length(idx_to_AC))

    @inbounds for iAC in eachindex(idx_to_AC)
        A, C = idx_to_AC[iAC]

        R[iAC] = zeros(
            ComplexF64,
            chi_mpo[iAC],
            chi[A],
            chi[C],
        )
    end

    return R
end

function update_right_gauged_env(Rnext, HArray, mps_site, chi, chi_mpo)

    Rprev = init_empty_right_env(chi, chi_mpo)

    @inbounds for iABCD in eachindex(idx_to_ABCD)

        A, B, C, D = idx_to_ABCD[iABCD]

        iAC = AC_to_idx[(A,C)]
        iBD = AC_to_idx[(B,D)]
        iAB = AB_to_idx[(A,B)]
        iCD = AB_to_idx[(C,D)]

        tmp = ncon(
            Any[
                HArray[iABCD],
                Rnext[iBD],
                mps_site[iAB],
                conj(mps_site[iCD]),
            ],
            Any[
                [-1, 2, 3, 5],
                [2, 1, 4],
                [-3, 5, 4],
                [-2, 3, 1],
            ],
        )

        Rprev[iAC] .+= tmp
    end

    return Rprev
end

function svdTwoSiteVectorToMps!(
    mps1,
    mps2,
    ψ,
    chi,
    d,
    ABC_to_start_idx,
    ABC_to_end_idx;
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


# HArray = Vector{Array{ComplexF64,4}}(undef, length(idx_to_ABCD))
# for (i,key) in enumerate(idx_to_ABCD)
#     HArray[i] = HDict[key]
# end

# mps = random_sector_mps(N, HDict, χ)

# mps5 = mps_site_dict_to_array(mps[5])
# mps6 = mps_site_dict_to_array(mps[6])

# chi_mpo = [
#     size(HDict[idx_to_ABCD[ABCDEF_to_ABDE[i]]], 1)
#     for i in eachindex(idx_to_AC)
# ]
# d = physical_dims_from_mpo(HDict)

# psiIn = contractTwoSiteMpsToVector(mps5, mps6)

# L = random_env_tensors(chi, chi_mpo)
# R = random_env_tensors(chi, chi_mpo)

# print(size(L[1,1]))
# print(size(R[1,1]))
# print(size(mps5[1,1]))
# print(size(mps6[1,1]))

# # warmup compile
# doApplyMPO_gauged(psiIn, L, HArray, HArray, R);

# println("starting apply")

# using BenchmarkTools

# @btime doApplyMPO_gauged(
#     $psiIn,
#     $L,
#     $HArray,
#     $HArray,
#     $R,
# );

# @btime eigLanczos(
#     $psiIn,
#     $doApplyMPO_gauged,
#     $(L, HArray, HArray, R); 
#     maxit = 50, 
#     krydim = 5);

# psiOut, Entemp = eigLanczos(
#     psiIn,
#     doApplyMPO_gauged,
#     (L, HArray, HArray, R);
#     maxit = 50,
#     krydim = 5,
# )

# @btime svdTwoSiteVectorToMps!(
#     $mps5,
#     $mps6,
#     $psiOut,
#     $chi,
#     $d;
#     χmax = χ,
#     cutoff = 1e-12,
#     absorb = :right,
# )

# mps5, mps6, chi = svdTwoSiteVectorToMps!(
#     mps5,
#     mps6,
#     psiOut,
#     chi,
#     d;
#     χmax = χ,
#     cutoff = 1e-12,
#     absorb = :right,
# )

function update_right_gauged_env(Rnext, HArray, mps_site, chi, chi_mpo)

    Rprev = init_empty_right_env(chi, chi_mpo)

    @inbounds for iABCD in eachindex(idx_to_ABCD)

        A, B, C, D = idx_to_ABCD[iABCD]

        iAC = AC_to_idx[(A,C)]
        iBD = AC_to_idx[(B,D)]
        iAB = AB_to_idx[(A,B)]
        iCD = AB_to_idx[(C,D)]

        println(size(HArray[iABCD]))
        println(size(Rnext[iBD]))
        println(size(mps_site[iAB]))
        println(size(conj(mps_site[iCD])))

        tmp = ncon(
            Any[
                HArray[iABCD],
                Rnext[iBD],
                mps_site[iAB],
                conj(mps_site[iCD]),
            ],
            Any[
                [-1, 2, 3, 5],
                [2, 1, 4],
                [-3, 5, 4],
                [-2, 3, 1],
            ],
        )

        Rprev[iAC] .+= tmp
    end

    return Rprev
end

function svdTwoSiteVectorToMps!(
    mps1,
    mps2,
    ψ,
    chi,
    d,
    ABC_to_start_idx,
    ABC_to_end_idx;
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
            iAB = AB_to_idx[AB]
            row_start[AB] = nrow + 1
            nrow += size(mps1[iAB], 1) * size(mps1[iAB], 2)
        end
        
        ncol = 0
        for BC in BCs
            iBC = AB_to_idx[BC]
            col_start[BC] = ncol + 1
            ncol += size(mps2[iBC], 2) * size(mps2[iBC], 3)
        end

        MB = zeros(eltype(ψ), nrow, ncol)

        # fill big block matrix for fixed B
        for iABC in ABCs
            A, B, C = idx_to_ABC[iABC]

            AB = (A,B)
            BC = (B,C)
            iAB = ABC_to_AB[iABC]
            iBC = ABC_to_BC[iABC]

            r0 = row_start[AB]
            c0 = col_start[BC]
            
            nr = size(mps1[iAB], 1) * size(mps1[iAB], 2)
            nc = size(mps2[iBC], 2) * size(mps2[iBC], 3)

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

        # write left-site tensors
        for iAB in (AB_to_idx[AB] for AB in ABs)

            χA = size(mps1[iAB], 1)
            dAB = size(mps1[iAB], 2)

            AB = idx_to_AB[iAB]

            r0 = row_start[AB]
            nr = χA * dAB

            mps1[iAB] = reshape(
                @view(U[r0:r0+nr-1, :]),
                χA,
                dAB,
                keep,
            )
        end

        # write right-site tensors
        for iBC in (AB_to_idx[BC] for BC in BCs)

            dBC = size(mps2[iBC], 2)
            χC = size(mps2[iBC], 3)

            BC = idx_to_AB[iBC]

            c0 = col_start[BC]
            nc = dBC * χC

            mps2[iBC] = reshape(
                @view(Vt[:, c0:c0+nc-1]),
                keep,
                dBC,
                χC,
            )
        end
    end

    return mps1, mps2, chi
end