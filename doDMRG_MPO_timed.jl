"""
    doDMRG_MPO(A,ML,M,MR,chi; numsweeps = 10, dispon = 2, updateon = true, maxit = 2, krydim = 4)
------------------------
    by Glen Evenbly (c) for www.tensors.net, (v1.1) - last modified 19/1/2019
------------------------
Implementation of DMRG for a 1D chain with open boundaries, using the two-site
update strategy. Each update is accomplished using a custom implementation of
the Lanczos iteration to find (an approximation to) the ground state of the
superblock Hamiltonian. Input 'A' is containing the MPS tensors whose length is
equal to that of the 1D lattice. The Hamiltonian is specified by an MPO with
'ML' and 'MR' the tensors at the left and right boundaries, and 'M' the bulk MPO
tensor. Automatically grow the MPS bond dimension to maximum dimension 'chi'.
Outputs 'A' and 'B' are arrays of the MPS tensors in left and right orthogonal
form respectively, while 'sWeight' is an array of the Schmidt coefficients
across different lattice positions. 'Ekeep' is a vector describing the energy at
each update step.

# Optional arguments:
- `numsweeps::Integer=10`: number of DMRG sweeps
- `dispon::Integer=2`: print data never [0], after each sweep [1], after step of the sweep [2]
- `updateon::Bool=true`: enable or disable tensor updates
- `maxit::Integer=2`: number of iterations of Lanczos method for each superblock diagonalization
- `krydim::Integer=4`: maximum dimension of Krylov space in superblock diagonalization
"""
function doDMRG_MPO(A,ML,M,MR,chi; numsweeps = 10, dispon = 2, updateon = true, maxit = 2, krydim = 4)

    # Timing data.  The algorithm is two-site DMRG, so one local update is a
    # two-site bond update. Times are in seconds.
    timing = Dict{String,Any}(
        "warmup_time" => 0.0,
        "sweep_times" => Float64[],
        "right_to_left_sweep_times" => Float64[],
        "left_to_right_sweep_times" => Float64[],
        "right_to_left_update_times" => Float64[],
        "left_to_right_update_times" => Float64[],
        "update_times" => Float64[],
        "update_metadata" => NamedTuple[],
        "final_orthogonalization_time" => 0.0,
    )

    # left-to-right 'warmup', put MPS in right orthogonal form
    t0_warmup = time_ns()
    chid = size(M,3); #local dimension
    Nsites = length(A);
    L = Array{Any,1}(undef,Nsites); L[1] = ML;
    R = Array{Any,1}(undef,Nsites); R[Nsites] = MR;
    for p = 1:Nsites-1
        chil = size(A[p],1); chir = size(A[p],3);
        F = svd(reshape(A[p],chil*chid,chir));
        A[p] = reshape(F.U,chil,chid,chir);
        A[p+1] = ncon(Any[diagm(0 => F.S)*F.Vt,A[p+1]],Any[[-1,1],[1,-2,-3]])/norm(F.S);
        L[p+1] = ncon(Any[L[p],M,A[p],conj(A[p])],Any[[2,1,4],[2,-1,3,5],[4,5,-3],[1,3,-2]]);
    end
    chil = size(A[Nsites],1); chir = size(A[Nsites],3);
    F = svd(reshape(A[Nsites],chil*chid,chir));
    A[Nsites] = reshape(F.U,chil,chid,chir);
    sWeight = Array{Any,1}(undef,Nsites+1);
    sWeight[Nsites+1] = (diagm(0 => F.S)*F.Vt) ./norm(F.S);
    timing["warmup_time"] = (time_ns() - t0_warmup) / 1e9

    Ekeep = zeros(0);
    B = Array{Any,1}(undef,Nsites);
    for k = 1:numsweeps+1

        sweep_updates_enabled = updateon
        t0_sweep = time_ns()

        if k == numsweeps+1
            # final sweep is only for orthogonalization (disable updates)
            updateon = false;
            dispon = 0;
        end

        # Optimization sweep: right-to-left
        t0_rl = time_ns()
        for p = Nsites-1:-1:1

            # two-site update
            t0_update = time_ns()
            chil = size(A[p],1); chir = size(A[p+1],3);
            psiGround = reshape(ncon(Any[A[p],A[p+1],sWeight[p+2]],Any[[-1,-2,1],[1,-3,2],[2,-4]]),chil*chid^2*chir)
            if updateon
                psiGround, Entemp = eigLanczos(psiGround,doApplyMPO,(L[p],M,M,R[p+1]); maxit = maxit, krydim = krydim);
                push!(Ekeep,Entemp)
            end
            F = svd(reshape(psiGround,chil*chid,chid*chir));
            chitemp = min(length(F.S),chi)
            A[p] = reshape(F.U[:,1:chitemp],chil,chid,chitemp);
            sWeight[p+1] = diagm(0 => (F.S[1:chitemp]./sqrt(sum(F.S[1:chitemp].^2))));
            B[p+1] = reshape(F.Vt[1:chitemp,:],chitemp,chid,chir);

            # new block Hamiltonian
            R[p] = ncon(Any[M,R[p+1],B[p+1],conj(B[p+1])],Any[[-1,2,3,5],[2,1,4],[-3,5,4],[-2,3,1]]);

            update_time = (time_ns() - t0_update) / 1e9
            push!(timing["right_to_left_update_times"], update_time)
            push!(timing["update_times"], update_time)
            push!(timing["update_metadata"], (sweep = k, direction = "right_to_left", loc = p, updates_enabled = updateon))

            # display energy
            if dispon == 2
                @printf "Sweep: %d of %d, Loc: %d, Energy: %f, Update time: %.6f s\n" k numsweeps p Ekeep[end] update_time
            end
        end
        rl_time = (time_ns() - t0_rl) / 1e9
        push!(timing["right_to_left_sweep_times"], rl_time)

        # left boundary tensor
        chil = size(A[1],1); chir = size(A[1],3);
        F = svd(reshape(ncon(Any[A[1],sWeight[2]],Any[[-1,-2,1],[1,-3]]),chil,chid*chir));
        B[1] = reshape(F.Vt,chil,chid,chir);
        sWeight[1] = F.U*diagm(0 => F.S)./sqrt(sum(F.S .^2));

        # Optimization sweep: left-to-right
        t0_lr = time_ns()
        for p = 1:Nsites-1

            # two-site update
            t0_update = time_ns()
            chil = size(B[p],1); chir = size(B[p+1],3);
            psiGround = reshape(ncon(Any[sWeight[p],B[p],B[p+1]],Any[[-1,1],[1,-2,2],[2,-3,-4]]),chil*chid^2*chir);
            if updateon
                psiGround, Entemp = eigLanczos(psiGround,doApplyMPO,(L[p],M,M,R[p+1]); maxit = maxit, krydim = krydim);
                push!(Ekeep,Entemp)
            end
            F = svd(reshape(psiGround,chil*chid,chid*chir));
            chitemp = min(length(F.S),chi)
            A[p] = reshape(F.U[:,1:chitemp],chil,chid,chitemp);
            sWeight[p+1] = diagm(0 => (F.S[1:chitemp]./sqrt(sum(F.S[1:chitemp].^2))));
            B[p+1] = reshape(F.Vt[1:chitemp,:],chitemp,chid,chir);

            # new block Hamiltonian
            L[p+1] = ncon(Any[L[p],M,A[p],conj(A[p])],Any[[2,1,4],[2,-1,3,5],[4,5,-3],[1,3,-2]]);

            update_time = (time_ns() - t0_update) / 1e9
            push!(timing["left_to_right_update_times"], update_time)
            push!(timing["update_times"], update_time)
            push!(timing["update_metadata"], (sweep = k, direction = "left_to_right", loc = p, updates_enabled = updateon))

            # display energy
            if dispon == 2
                @printf "Sweep: %d of %d, Loc: %d, Energy: %f, Update time: %.6f s\n" k numsweeps p Ekeep[end] update_time
            end
        end
        lr_time = (time_ns() - t0_lr) / 1e9
        push!(timing["left_to_right_sweep_times"], lr_time)

        # right boundary tensor
        chil = size(B[Nsites],1); chir = size(B[Nsites],3);
        F = svd(reshape(ncon(Any[B[Nsites],sWeight[Nsites]],Any[[1,-2,-3],[-1,1]]),chil*chid,chir));
        A[Nsites] = reshape(F.U,chil,chid,chir);
        sWeight[Nsites+1] = (diagm(0 => F.S)./sqrt(sum(F.S .^2)))*F.Vt;

        sweep_time = (time_ns() - t0_sweep) / 1e9
        if sweep_updates_enabled
            push!(timing["sweep_times"], sweep_time)
        else
            timing["final_orthogonalization_time"] = sweep_time
        end

        if dispon == 1
            @printf "Sweep: %d of %d, Energy: %f, Bond dim: %d, Sweep time: %.6f s\n" k numsweeps Ekeep[end] chi sweep_time
        end
    end

    return Ekeep, A, sWeight, B, timing
end


"""
doApplyMPO: function for applying MPO to state
"""
function doApplyMPO(psi,L,M1,M2,R)

    return reshape(ncon(Any[reshape(psi,size(L,3),size(M1,4),size(M2,4),size(R,3)),L,M1,M2,R],
        Any[[1,3,5,7],[2,-1,1],[2,4,-2,3],[4,6,-3,5],[6,-4,7]]),size(L,3)*size(M1,4)*size(M2,4)*size(R,3));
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