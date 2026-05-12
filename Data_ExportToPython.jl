using FileIO, JLD2, CSV, DataFrames, DataStructures, StatsBase, Plots, HypothesisTests, Arrow
using NeuroAnalysis, FileIO, JLD2, Images, StatsBase, StatsPlots, ProgressMeter, DataFrames, XLSX, Serialization
using PyCall
include("LayerAnalysis.jl")


# Get Layer Dataframe with Single Unit IDs, Ori, SF data.
siteresultdir   = "/Volumes/Results/"
specimen_list   = ["AG1", "AG2"]
layer_list      = ["4Cβ", "4Cα"]
order           = Char.(['A', 'L', 'M', 'S'])
ex_sites        = [
                "AG1_V1_ODR7",          # Too close to V2
                "AG1_V1_ODR8",          # Incorrect eye dominance
                "AG1_V1_ODR6",          # RF outside STA window
                "AG1_V1_ODL12",         # RF outside STA window
                "AG1_V1_ODL17",         # Unknown location mark, poor physiology

                "AG2_V1_ODL10",         # RF partially outside STA window
                "AG2_V1_ODR15",         # RF not fully inside STA window (7 bad, 6 good)
                "AG2_V1_ODL18"          # Poor physiology
                ]
extra_depth     = 0.05
datafolder      = "Dataframes"

df = get_layer_dataframe(siteresultdir, specimen_list, layer_list, order, ex_sites, extra_depth=extra_depth)
# Download data for AG2_V1_ODR13 and on
write_pkls(siteresultdir, specimen_list, layer_list, ex_sites, df)

function write_pkls(siteresultdir, specimen_list, layer_list, ex_sites, df)

    pickle = pyimport("pickle")
    filestring = "Feature_OriSF.pkl"
    simple_keys = ["cresponsive", "cmodulative", "cenoughresponse", "cmaxi"]
    nested_keys = ["cfpsth", "cfpsth_mean", "cfpsth_trials-harm", "cfpsth_mean-of-harm", 
        "cfpsth_harm-of-mean", "cfpsth_sig-resp", "cfpsth_f1-mtx", "cfpsth_f1f0-mtx"]

    for specimen in specimen_list
        spec_path = joinpath(siteresultdir, specimen, specimen)
        penetrations = sort(filter(name -> isdir(joinpath(spec_path, name)) && !contains(lowercase(name), "full"), readdir(spec_path)))
        filter!(x -> x ∉ ex_sites, penetrations)

        for pen in penetrations
            pen_path = joinpath(spec_path, pen)
            file_path = joinpath(pen_path, filestring)

            # pkl already written
            @info string("Checking penetration ", pen)
            if isfile(file_path)
                @info string("PKL already written in ", pen)
                continue
            end

            # Collect data and save as Julia File
            rs = collectcondtest(pen_path)
            dataset = joincondtest(rs)
            save_catch(joinpath(pen_path, "Feature_OriSF.jld2"), @varname(dataset), dataset)
            @info string("Wrote jld file to ", joinpath(pen_path, "Feature_OriSF.jld2"))

            # Filter dataframe to only pen & layer
            pen_df = filter(row -> in(row.layer, layer_list) && row.siteid == pen, df)
            pen_ids = parse.(Int, last.(pen_df[:, "id"], 3))

            # Construct pen/layer-specific dataset
            layer_dataset = Dict{String, Any}()
            all_keys = vcat(simple_keys, nested_keys)
            for key in all_keys
                layer_dataset[key] = filter(p -> p.first ∈ pen_ids, dataset[key])
            end
            layer_dataset["Ori_Final"] = dataset["fa"].Ori_Final
            layer_dataset["SpatialFreq"] = dataset["fa"].SpatialFreq
            layer_dataset["layer"] = Dict(
                parse(Int, last(row.id, 3)) => row.layer 
                for row in eachrow(pen_df)
            )

            # Save layer-specific data as Pkl
            py_dataset = PyDict(layer_dataset)
            open(file_path, "w") do f
                pickle.dump(py_dataset, f)
            end
            @info string("Wrote pkl file to ", file_path)
        end
    end

end


function c_dft(x::Vector, k::Int,  N::Int= 64)
    j = [exp(-(2π/N)*im*n*k) for n in range(0, N-1)]
    X = sum(x ⋅ j)
    return X
end

# performs fft for each row of a matrix, outputs a vector of (f0, f1) tuple values
function fftmatrix(matrix, tf, fs, ci, bi)
    results = []
    if typeof(matrix) == Vector{Float64}
        matrix = matrix'
    end 
    for row in 1:size(matrix, 1)
        trial_vec = matrix[row, :] 
        stim = trial_vec[ci] .- mean(trial_vec[bi])
        N = length(stim)

        F0 = abs(c_dft(stim, 0, N)) / N
        k = round(Int, (tf * N) / fs)
        F1 = abs(c_dft(stim, k, N)) / N
        push!(results, (F0, F1, F1 / F0))
    end
    return results
end

function c_isresponsive(base, resp; alpha = 0.05, sdfactor = 2.5)
    #return pvalue(MannWhitneyUTest(base, resp)) < alpha
    bpm = median(base)  
    bpsd = mad(base, center=bpm, normalize=true)  # baseline standard dev
    pmax = maximum(resp)
    return pmax > bpm + sdfactor * bpsd
end

getccode(k,ccode) = haskey(ccode,k) ? ccode[k] : k

ccode = Dict("DKL_X"=>'A',"DKL_Y"=>'Y',"DKL_Z"=>'S',"LMS_Xmcc"=>'L',"LMS_Ymcc"=>'M',"LMS_Zmcc"=>'S',
             "LMS_X"=>'L',"LMS_Y"=>'M',"LMS_Z"=>'S',"DKL_Hue_L0"=>"DKL_L0","HSL_Hue_Ym"=>"HSL_Ym",
             "DKL_HueL0"=>"DKL_L0","HSL_HueYm"=>"HSL_Ym","DKL_L0"=>"DKL","HSL_Ym"=>"HSL")


# Get list of factorresponse files
function collectcondtest(indir;exid="OriSF",datafile="factorresponse.jld2")
    rs=[]
    for (root,dirs,files) in walkdir(indir)
        if datafile in files
            @info string("Loading ", joinpath(root,datafile))
            exenv = load(joinpath(root,datafile),"exenv")
            exenv["ID"] == exid || continue
            push!(rs,load(joinpath(root,datafile)))
        end
    end
    return rs
end

function joincondtest(rs;ccode=ccode)
    exid = rs[1]["exenv"]["ID"]
    siteid = rs[1]["siteid"]
    fa = rs[1]["fa"]


    dataset = Dict("siteid"=>siteid,"fa"=>fa)
    colors = [i["exenv"]["color"] for i in rs]
    colorcodes = map(i->getccode(i,ccode),colors)
    # exclude any colorcodes that aren't a/l/m/S
    colorcodes = [x isa Char && isascii(x) ? x : 'Z' for x in colorcodes]
    corder = sortperm(colorcodes)
    dataset["color"] = colors[corder]
    dataset["ccode"] = colorcodes[corder]
    rs = rs[corder]
    dataset["eye"] = map(i->i["exenv"]["eye"],rs)
    dataset["minmaxcolor"] = map(i->i["exenv"]["minmaxcolor"],rs)

    uns = map(i->length(i["unitid"]),rs)
    @info "Number of units for each condtest: $uns"
    uids = mapreduce(i->i["unitid"],intersect,rs) # include units that spike in all tests
    uis = map(r -> indexin(uids, r["unitid"]), rs)

    rs_ord = rs[corder]

    tf = rs[1]["exenv"]["TemporalFreq"] # temporal frequency for dft
    conddur = rs[1]["exenv"]["conddur"]
    x = rs[1]["fpsth"].x
    btw = (minimum(x), 0)
    bw = x[2]-x[1]
    fs = 1/(bw/1000)
    bi = findall(i->btw[begin]<=i<btw[end],x)
    ci = findall(i->0<=i<conddur,x)

    dataset["ugood"] = Dict(uids.=>rs[1]["unitgood"][uis[1]])
    getru = (n; rs=rs[corder], uis=uis[corder], k=nothing) -> isnothing(k) ? map((r,i) -> [isnothing(x) ? missing : r[n][x] for x in i], rs, uis) : map((r,i) -> [isnothing(x) ? missing : r[n][k][x] for x in i], rs, uis)

    dataset["frs"]             = Dict(uids .=> zip(getru("frs")...))
    dataset["pfrs"]            = Dict(uids .=> zip(getru("pfrs")...))
    dataset["sfrs"]            = Dict(uids .=> zip(getru("sfrs")...))
    dataset["cresponsive"]     = Dict(uids .=> zip(getru("responsive")...))
    dataset["cmodulative"]     = Dict(uids .=> zip(getru("modulative")...))
    dataset["cenoughresponse"] = Dict(uids .=> zip(getru("enoughresponse")...))
    dataset["cmaxi"]           = Dict(uids .=> zip(getru("maxi")...))

    dataset["cfpsth"] = Dict()
    dataset["cfpsth_mean"] = Dict()
    dataset["cfpsth_trials-harm"] = Dict()
    dataset["cfpsth_mean-of-harm"] = Dict()
    dataset["cfpsth_harm-of-mean"] = Dict()
    dataset["cfpsth_sig-resp"] = Dict()
    dataset["cfpsth_f1-mtx"] = Dict()
    dataset["cfpsth_f1f0-mtx"] = Dict()

    spatial_freqs = round.(rs[1]["fa"].SpatialFreq, digits=2)
    ori_idxs = round.(rs[1]["fa"].Ori_Final, digits=3)
    n_units = length(uids)
    n_colors = 4
    n_sfs = length(spatial_freqs)
    n_oris = length(ori_idxs)

    for uid in uids # reduced dataset - extract index for each 
        
        # Initialize nested dicts more efficiently
        dataset["cfpsth"][uid] = Dict(i => Dict(sf => Dict() for sf in spatial_freqs) for i in 1:n_colors)
        dataset["cfpsth_mean"][uid] = Dict(i => Dict(sf => Dict() for sf in spatial_freqs) for i in 1:n_colors)
        dataset["cfpsth_trials-harm"][uid] = Dict(i => Dict(sf => Dict() for sf in spatial_freqs) for i in 1:n_colors)
        dataset["cfpsth_harm-of-mean"][uid] = Dict(i => Dict(sf => Dict() for sf in spatial_freqs) for i in 1:n_colors)

        sig_mtx = zeros(n_colors, n_sfs, n_oris)
        f1_mtx = zeros(n_colors, n_sfs, n_oris)
        f1f0_mtx = zeros(n_colors, n_sfs, n_oris)

        for i in 1:n_colors

            idx = findfirst(==(uid), rs_ord[i]["unitid"]) 

            psth_set = rs_ord[i]["fpsth"].psth[idx]  # Move outside inner loops

            
            for (j, sf) in enumerate(spatial_freqs)
                for (k, ori) in enumerate(ori_idxs)

                    # Access psth_set once
                    r_data = psth_set.r[k, j]
                    m_data = psth_set.m[k, j]
                    m_harms = fftmatrix(m_data, tf, fs, ci, bi)

                    f1_mtx[i, j, k] = m_harms[1][2]
                    f1f0_mtx[i, j, k] = m_harms[1][3]
                    sig_mtx[i, j, k] = c_isresponsive(m_data[bi], m_data[ci])

                    
                    dataset["cfpsth"][uid][i][sf][ori] = r_data
                    dataset["cfpsth_mean"][uid][i][sf][ori] = m_data
                    dataset["cfpsth_trials-harm"][uid][i][sf][ori] = fftmatrix(r_data, tf, fs, ci, bi)
                    dataset["cfpsth_harm-of-mean"][uid][i][sf][ori] = m_harms
                end
            end
        end
        dataset["cfpsth_f1-mtx"][uid] = f1_mtx
        dataset["cfpsth_sig-resp"][uid] = sig_mtx
        dataset["cfpsth_f1f0-mtx"][uid] = f1f0_mtx
    end

    # dataset["cfrf"] = map((i,is)->Dict(k=>v[is] for (k,v) in rs[i]["frf"]),corder,uis)
    # dataset["frf"] = NamedTuple(k=>Dict(uids.=>zip(getru("frf";k)...)) for k in keys(rs[1]["frf"]))
    
    # dataset["uresponsive"] = map(dataset["cresponsive"])

    return dataset
end


