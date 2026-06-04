outfile = "timings.csv"

isfile(outfile) && rm(outfile)

for module_name in ["Vec", "Rep"]
    for χ in 1:50
        println("Running module=$module_name χ=$χ")
        run(`$(Base.julia_cmd()) bench_MPO_application_Heisenberg_Rep_and_Vec.jl $module_name $χ $outfile`)
    end
end