"""
SectorTupleIndex stores one family of allowed tuples.

Example:
    idx_to_tuple[k] gives the kth tuple.
    tuple_to_idx[t] gives the integer index of tuple t.
    allowed contains the same tuples for O(1) membership checks.
"""
struct SectorTupleIndex{N}
    idx_to_tuple::Vector{NTuple{N,Int}}
    tuple_to_idx::Dict{NTuple{N,Int},Int}
    allowed::Set{NTuple{N,Int}}
end

function make_tuple_index(tuples::AbstractVector{NTuple{N,Int}}) where {N}
    uniq = sort!(collect(Set(tuples)))
    tuple_to_idx = Dict(t => i for (i,t) in enumerate(uniq))
    allowed = Set(uniq)
    return SectorTupleIndex{N}(uniq, tuple_to_idx, allowed)
end


"""
Stores all sector-combinatorics induced by an MPO dictionary.

Conventions:
    MPO key = (A,B,C,D)

where:
    A = top-left
    B = top-right
    C = bottom-left
    D = bottom-right

Horizontal pair:
    AB = top horizontal edge
    CD = bottom horizontal edge

Vertical pair:
    AC = left vertical edge
    BD = right vertical edge

Horizontal triple:
    ABC = three labels in one row of two neighbouring MPOs

Six-tuple:
    ABCDEF = top row A,B,C and bottom row D,E,F

For two neighbouring MPOs:
    first  MPO key = (A,B,D,E)
    second MPO key = (B,C,E,F)

so the allowed six-tuple is:
    (A,B,C,D,E,F)
"""
struct SectorMPOAllowed
    AB::SectorTupleIndex{2}
    AC::SectorTupleIndex{2}
    ABC::SectorTupleIndex{3}
    ABCD::SectorTupleIndex{4}
    ABCDEF::SectorTupleIndex{6}
end

struct SectorApplyPlan
    ABCDEF::Vector{NTuple{6,Int}}

    ABC_in_idx::Vector{Int}
    DEF_out_idx::Vector{Int}

    AD_L_idx::Vector{Int}
    CF_R_idx::Vector{Int}

    ABDE_M1_idx::Vector{Int}
    BCEF_M2_idx::Vector{Int}
end


function buildAllowedSectorTuples(Mdict::Dict{NTuple{4,Int},<:Any})

    keys4 = collect(keys(Mdict))

    # 1) horizontal pairs: top AB and bottom CD
    horizontal_pairs = NTuple{2,Int}[]
    for (A,B,C,D) in keys4
        push!(horizontal_pairs, (A,B))
        push!(horizontal_pairs, (C,D))
    end

    # 2) vertical pairs: left AC and right BD
    vertical_pairs = NTuple{2,Int}[]
    for (A,B,C,D) in keys4
        push!(vertical_pairs, (A,C))
        push!(vertical_pairs, (B,D))
    end

    # 3) allowed horizontal triples.
    #
    # A,B,C is allowed if there exists a bottom row D,E,F such that
    #     (A,B,D,E) and (B,C,E,F)
    # are both present MPO keys.
    horizontal_triples = NTuple{3,Int}[]

    # 5) allowed six-tuples.
    six_tuples = NTuple{6,Int}[]

    allowed4 = Set(keys4)

    # Group MPO keys by their shared right vertical edge (B,D)
    # and by their shared left vertical edge (A,C).
    #
    # For adjacent MPOs:
    #     left key  = (A,B,D,E)
    #     right key = (B,C,E,F)
    #
    # shared vertical pair is (B,E), not (B,D), because:
    #
    #     top:    A B C
    #     bottom: D E F
    #
    # left MPO  has corners A,B,D,E
    # right MPO has corners B,C,E,F
    left_by_shared  = Dict{NTuple{2,Int}, Vector{NTuple{4,Int}}}()
    right_by_shared = Dict{NTuple{2,Int}, Vector{NTuple{4,Int}}}()

    for key in keys4
        A,B,C,D = key

        # key = (top-left, top-right, bottom-left, bottom-right)
        shared_as_right_edge = (B,D)
        shared_as_left_edge  = (A,C)

        push!(get!(left_by_shared, shared_as_right_edge, NTuple{4,Int}[]), key)
        push!(get!(right_by_shared, shared_as_left_edge, NTuple{4,Int}[]), key)
    end

    for shared in intersect(keys(left_by_shared), keys(right_by_shared))
        for leftkey in left_by_shared[shared]
            for rightkey in right_by_shared[shared]

                A,B,D,E = leftkey
                B2,C,E2,F = rightkey

                @assert B == B2
                @assert E == E2

                push!(horizontal_triples, (A,B,C))
                push!(horizontal_triples, (D,E,F))

                push!(six_tuples, (A,B,C,D,E,F))
            end
        end
    end

    return SectorMPOAllowed(
        make_tuple_index(horizontal_pairs),
        make_tuple_index(vertical_pairs),
        make_tuple_index(horizontal_triples),
        make_tuple_index(keys4),
        make_tuple_index(six_tuples),
    )
end

function buildAllowedSectorTuplesFromABCD(allowedABCD)

    keys4 = allowedABCD

    # 1) horizontal pairs: top AB and bottom CD
    horizontal_pairs = NTuple{2,Int}[]
    for (A,B,C,D) in keys4
        push!(horizontal_pairs, (A,B))
        push!(horizontal_pairs, (C,D))
    end

    # 2) vertical pairs: left AC and right BD
    vertical_pairs = NTuple{2,Int}[]
    for (A,B,C,D) in keys4
        push!(vertical_pairs, (A,C))
        push!(vertical_pairs, (B,D))
    end

    # 3) allowed horizontal triples.
    #
    # A,B,C is allowed if there exists a bottom row D,E,F such that
    #     (A,B,D,E) and (B,C,E,F)
    # are both present MPO keys.
    horizontal_triples = NTuple{3,Int}[]

    # 5) allowed six-tuples.
    six_tuples = NTuple{6,Int}[]

    allowed4 = Set(keys4)

    # Group MPO keys by their shared right vertical edge (B,D)
    # and by their shared left vertical edge (A,C).
    #
    # For adjacent MPOs:
    #     left key  = (A,B,D,E)
    #     right key = (B,C,E,F)
    #
    # shared vertical pair is (B,E), not (B,D), because:
    #
    #     top:    A B C
    #     bottom: D E F
    #
    # left MPO  has corners A,B,D,E
    # right MPO has corners B,C,E,F
    left_by_shared  = Dict{NTuple{2,Int}, Vector{NTuple{4,Int}}}()
    right_by_shared = Dict{NTuple{2,Int}, Vector{NTuple{4,Int}}}()

    for key in keys4
        A,B,C,D = key

        # key = (top-left, top-right, bottom-left, bottom-right)
        shared_as_right_edge = (B,D)
        shared_as_left_edge  = (A,C)

        push!(get!(left_by_shared, shared_as_right_edge, NTuple{4,Int}[]), key)
        push!(get!(right_by_shared, shared_as_left_edge, NTuple{4,Int}[]), key)
    end

    for shared in intersect(keys(left_by_shared), keys(right_by_shared))
        for leftkey in left_by_shared[shared]
            for rightkey in right_by_shared[shared]

                A,B,D,E = leftkey
                B2,C,E2,F = rightkey

                @assert B == B2
                @assert E == E2

                push!(horizontal_triples, (A,B,C))
                push!(horizontal_triples, (D,E,F))

                push!(six_tuples, (A,B,C,D,E,F))
            end
        end
    end

    return SectorMPOAllowed(
        make_tuple_index(horizontal_pairs),
        make_tuple_index(vertical_pairs),
        make_tuple_index(horizontal_triples),
        make_tuple_index(keys4),
        make_tuple_index(six_tuples),
    )
end

function compile6TupleIdxToOtherIndices(allowed, Lpair_to_idx, Rpair_to_idx, triple_to_idx)
    ABC_in_idx = Int[]
    DEF_out_idx = Int[]
    AD_L_idx = Int[]
    CF_R_idx = Int[]
    ABDE_M1_idx = Int[]
    BCEF_M2_idx = Int[]
    # H2val = ComplexF64[]

    for (A,B,C,D,E,F) in allowed.ABCDEF.idx_to_tuple
        push!(ABC_in_idx, triple_to_idx[(A,B,C)])
        push!(DEF_out_idx, triple_to_idx[(D,E,F)])

        push!(AD_L_idx, Lpair_to_idx[(A,D)])
        push!(CF_R_idx, Rpair_to_idx[(C,F)])

        push!(ABDE_M1_idx, allowed.ABCD.tuple_to_idx[(A,B,D,E)])
        push!(BCEF_M2_idx, allowed.ABCD.tuple_to_idx[(B,C,E,F)])

        # optional if the MPO block has already been contracted to a scalar/block
        # push!(H2val, ...)
    end

    return SectorApplyPlan(
        allowed.ABCDEF.idx_to_tuple,
        ABC_in_idx,
        DEF_out_idx,
        AD_L_idx,
        CF_R_idx,
        ABDE_M1_idx,
        BCEF_M2_idx,
        # H2val,
    )
end

"""
    physical_dims_from_mpo(Mdict)

Given an MPO dictionary

    (A,B,C,D) => M[left,right,up,down]

return a dictionary

    d[(A,B)] = physical dimension

for every horizontal pair appearing in the MPO.
"""
function physical_dims_from_mpo(Mdict::Dict{NTuple{4,Int},<:Array})

    d = Dict{NTuple{2,Int},Int}()

    for ((A,B,C,D), M) in Mdict
        dtop = size(M, 3)    # up / input physical dimension
        dbot = size(M, 4)    # down / output physical dimension

        d[(A,B)] = max(get(d, (A,B), 0), dtop)
        d[(C,D)] = max(get(d, (C,D), 0), dbot)
    end

    return d
end

function physical_dims_from_mpo_function(HFunction, allowedABCD)

    d = Dict{NTuple{2,Int},Int}()

    for (A,B,C,D) in allowedABCD
        M = HFunction(A, B, C, D)
        dtop = size(M, 3)    # up / input physical dimension
        dbot = size(M, 4)    # down / output physical dimension

        d[(A,B)] = max(get(d, (A,B), 0), dtop)
        d[(C,D)] = max(get(d, (C,D), 0), dbot)
    end

    return d
end

"""
    generate_bond_dim_pairs(Nmiddle, d, χ)

Generate approximately uniform internal MPS bond dimensions for the middle
Nmiddle sites, constrained by max bond dimension χ.

Returns pairs

    (χL, χR)

for sites 2,...,N-1.
"""
function generate_bond_dim_pairs(Nmiddle::Int, d::Int, χ::Int)

    pairs = Vector{Tuple{Int,Int}}(undef, Nmiddle)

    for i in 1:Nmiddle
        left_depth  = i
        right_depth = Nmiddle - i + 1

        χL = min(χ, max(d, 2)^left_depth)
        χR = min(χ, max(d, 2)^right_depth)

        pairs[i] = (χL, χR)
    end

    return pairs
end

"""
    random_sector_mps(N, Mdict, χ)

Create a random sector-block MPS.

Returns:

    mps::Vector{Dict{NTuple{2,Int},Array{ComplexF64,3}}}

Each site is a dictionary

    mps[i][(A,B)] = tensor

with shape:

    left boundary:  (1, d, χR)
    bulk:           (χL, d, χR)
    right boundary: (χL, d, 1)

So all tensors are rank 3.
"""
function random_sector_mps(N::Int,
                           Mdict::Dict{NTuple{4,Int},<:Array},
                           χ::Int)

    d = physical_dims_from_mpo(Mdict)

    mps = [Dict{NTuple{2,Int},Array{ComplexF64,3}}() for _ in 1:N]

    for (pair, dpair) in d
        χedge = max(dpair, 2)

        mps[1][pair] = rand(ComplexF64, 1, dpair, min(χ, χedge))

        mps[N][pair] = rand(ComplexF64, min(χ, χedge), dpair, 1)

        bond_pairs = generate_bond_dim_pairs(N - 2, dpair, χ)

        for (i, (χL, χR)) in enumerate(bond_pairs)
            site = i + 1
            mps[site][pair] = rand(ComplexF64, χL, dpair, χR)
        end
    end

    return mps
end

function random_sector_mps_array(N, χ, d)

    mps = [
        Vector{Array{ComplexF64,3}}(undef, length(idx_to_AB))
        for _ in 1:N
    ]

    for (iAB, (A,B)) in enumerate(idx_to_AB)

        dAB = d[(A,B)]

        mps[1][iAB] = rand(ComplexF64, 1, dAB, χ[B])

        for site in 2:N-1
            mps[site][iAB] =
                rand(ComplexF64, χ[A], dAB, χ[B])
        end

        mps[N][iAB] = rand(ComplexF64, χ[A], dAB, 1)
    end

    return mps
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

function build_ABC_block_ranges(idx_to_ABC,
                                idx_to_AC,
                                d,
                                χ)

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

function generate_Heisenberg_tuples(n::Integer)
    tuples = NTuple{4,Int}[]

    for A in 1:n, B in 1:n, C in 1:n, D in 1:n
        ab = abs(A - B) == 1
        cd = abs(C - D) == 1

        cond1 = abs(A - C) == 0 && abs(B - D) == 0
        cond2 = abs(A - C) == 2 && abs(B - D) == 0
        cond3 = abs(A - C) == 0 && abs(B - D) == 2

        if ab && cd && count(identity, (cond1, cond2, cond3)) == 1
            push!(tuples, (A, B, C, D))
        end
    end

    return tuples
end

