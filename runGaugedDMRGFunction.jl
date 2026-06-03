using Printf
using LinearAlgebra

include("ncon.jl")
include("customMPOLoaderGauge.jl")
include("allowedTuplesParser.jl")
include("Heisenberg_MPO.jl")

coeffs = [1.0, 1.0, 1.0, 1.0]
N = 30
χmax = 100
allowedABCD = generate_Heisenberg_tuples(3)
println(allowedABCD)
HFunction = compute_H_Rep

allowed = buildAllowedSectorTuplesFromABCD(allowedABCD)

const idx_to_AB     = allowed.AB.idx_to_tuple
const AB_to_idx     = allowed.AB.tuple_to_idx
const idx_to_AC     = allowed.AC.idx_to_tuple
const AC_to_idx     = allowed.AC.tuple_to_idx
const idx_to_ABC    = allowed.ABC.idx_to_tuple
const ABC_to_idx    = allowed.ABC.tuple_to_idx
const idx_to_ABCD   = allowed.ABCD.idx_to_tuple
const ABCD_to_idx   = allowed.ABCD.tuple_to_idx
const idx_to_ABCDEF = allowed.ABCDEF.idx_to_tuple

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

const ABC_to_AB = [AB_to_idx[(A,B)] for (A,B,C) in idx_to_ABC]
const ABC_to_BC = [AB_to_idx[(B,C)] for (A,B,C) in idx_to_ABC]

d = physical_dims_from_mpo_function(HFunction, allowedABCD)

ABC_to_start_idx, ABC_to_end_idx, chi =
    build_ABC_block_ranges(idx_to_ABC, idx_to_AC, d, χmax)

# HArray = [HDict[key] for key in idx_to_ABCD]

# for i in eachindex(HArray)
#     println(size(HArray[i]))
# end

chi_mpo = zeros(Int, length(idx_to_AC))

for (iABCD, (A,B,C,D)) in enumerate(idx_to_ABCD)
    iAC = AC_to_idx[(A,C)]
    chi_mpo[iAC] = size(HFunction(A, B, C, D), 1)
end

include("doGaugedDMRG_FunctionMPO_timed.jl")

mps = random_sector_mps_array(N, chi, d)

Ekeep, mps, chi, L, R, timing = doGaugedDMRG_MPO!(
    mps,
    # HArray,
    HFunction,
    chi,
    d,
    chi_mpo,
    ABC_to_start_idx,
    ABC_to_end_idx;
    numsweeps = 2,
    dispon = 2,
    updateon = true,
    maxit = 2,
    krydim = 4,
    χmax = χmax,
    cutoff = 1e-6,
)