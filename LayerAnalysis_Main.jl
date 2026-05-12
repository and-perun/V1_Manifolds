using FileIO, JLD2, CSV, DataFrames, DataStructures, StatsBase, HypothesisTests, Arrow # Plots, StatsPlots
using NeuroAnalysis, FileIO, JLD2, Images, StatsBase, ProgressMeter, DataFrames, XLSX, Serialization
using LsqFit, LinearAlgebra, Measures, CategoricalArrays, BlackBoxOptim, Statistics
using Dierckx #Plots.PlotMeasures

macro varname(var)
    return string(var)
end

function save_catch(filepath, variable_name::String, variable_value)
    try
        jldopen(filepath, "w"; iotype=IOStream) do file
            file[variable_name] = variable_value
        end
        println("Wrote ", variable_name, " to ", filepath)
    catch e 
        @error "Failed to write file with JLD2 save." exception=(e, catch_backtrace())
    end
end

function save_catch_serialize(filepath, variable_name::String, variable_value)

    try
        open(filepath, "w") do io
            serialize(io, variable_value)
        end
        println("Wrote ", variable_name, " to ", filepath)
    catch e
        @error "Failed to write file with serialize save." exception=(e, catch_backtrace())
    end

end

function load_catch_serialize(filepath)

    try
        variable = open(filepath, "r") do io
            deserialize(io)
        end
        println("Returning loaded variable")
        return variable
    catch e 
        @error "Failed to load file with deserialize(io)." exception=(e, catch_backtrace())
    end

end



# -----------------
# Dataframe Loading
# -----------------

function get_layer_dataframe(siteresultdir, specimen_list, layer_list, order, ex_sites; savefile=true, 
    extra_depth=0.15, datafolder="Dataframes")

    filename = "df_" * join([s[end] for s in specimen_list], "-") * "_" * join([l for l in layer_list], "-") * "_w$extra_depth" * ".jld2"
    filepath = joinpath(siteresultdir, datafolder, filename)
    if isfile(filepath)
        println("Getting File.")
        df = load(filepath, "df")
        println("Successfully got data from $filepath")
        return df
    end

    # Grating response information - Has AG1, AG2
    allorisf = load(joinpath(siteresultdir, "allorisfunit_125.jld2"), "allorisfunit_125")

    # Unit waveform information - Has AG1, AG2, AG5
    allcu = load(joinpath(siteresultdir, "allcu.jld2"), "allcu")
    cus = filter(row -> any(contains(row.siteid, s) for s in specimen_list), allcu)

    # Unit position and spike position - Has AG1, AG2, AG5
    allunit = load(joinpath(siteresultdir, "allunit.jld2"), "allunit")
    unit_ids = allunit["id"]; unit_positions = allunit["unitposition"]; unit_template_positions = allunit["unittemplateposition"]
    unit_depths = allunit["unitaligndepth"]
    
    orisf = leftjoin(allorisf, cus[:, [:id, :layer, :aligndepth]], on = :id)

    # only single IDs
    filter!(row -> contains(row.id, "S"), orisf)
    # only include wanted specmients
    filter!(row -> any(site -> occursin(site * "_", row.siteid), specimen_list), orisf)
    # exclude sites in ex_sites
    filter!(row -> all(site -> !occursin(site * "_", row.id), ex_sites), orisf)

    # Add depth info to orisf
    unit_lookup = Dict(unit_ids[i] => i for i in eachindex(unit_ids))
    orisf_indices = [unit_lookup[id] for id in orisf.id]
    orisf.unitaligndepth = unit_depths[orisf_indices]
    orisf.unittemplateposition = [unit_template_positions[i, :] for i in orisf_indices]
    orisf.unitposition = [unit_positions[i, :] for i in orisf_indices]

    # Find and add units above and below for each site
    orisf_l = orisf[.!ismissing.(orisf.layer), :]
    pen2depths = Dict(pen => [minimum(orisf_l[orisf_l.siteid .== pen .&& in.(orisf_l.layer, Ref(layer_list)), :].unitaligndepth)-extra_depth,
        maximum(orisf_l[orisf_l.siteid .== pen .&& in.(orisf_l.layer, Ref(layer_list)), :].unitaligndepth)+extra_depth] for pen in unique(orisf.siteid))
    filter!(row -> pen2depths[row.siteid][1] <= row.unitaligndepth <= pen2depths[row.siteid][2], orisf)

    orisf_layered_sorted = sort(orisf, [:id, :c], by = [identity, x -> findfirst(==(x), order)])
    orisf_layered_cat = DataFrame()

    # Create columns: :id, :c, and a Vector column for every other column
    orisf_layered_cat.id = String[]
    orisf_layered_cat.c = Vector{Vector{String}}()
    orisf_layered_cat.siteid = String[]
    orisf_layered_cat.er = Vector{Union{Missing, Bool}}()
    orisf_layered_cat.unitposition = Vector{Vector{Float64}}()
    orisf_layered_cat.unittemplateposition = Vector{Vector{Float64}}()

    for col in names(orisf_layered_sorted)
        if !(col in [:id, :c, :siteid])
            orisf_layered_cat[!, col] = Vector{Vector{eltype(orisf_layered_sorted[!, col])}}() end end

    for uid in unique(orisf_layered_sorted.id) # fill in columns row by row
        sub = orisf_layered_sorted[orisf_layered_sorted.id .== uid, :]
        row = Dict{Symbol, Any}()
        row[:id] = sub.id[1]; row[:siteid] = sub.siteid[1]; row[:c] = collect(sub.c);
        row[:oselective] = collect(sub.oselective); row[:sfselective] = collect(sub.sfselective);
        row[:dselective] = collect(sub.dselective)
        for col in names(orisf_layered_sorted)
            if !(col in [:id, :c, :siteid, :id])
                row[Symbol(col)] = collect(sub[!, col]) end end
        push!(orisf_layered_cat, (; row...))
    end

    # Responsive to drifting gratings: Check if there are 4 instances in original dataset, and if there is at least one 'true'
    # Responsive requires spike in all tests, and magnitude of >3 sp/sec in a single one, and documentation to all color tests (a few have 3)
    orisf_layered_cat.flag = [length(v) == 4 && !all(==(0), v) for v in orisf_layered_cat.er]

    cols = [:id, :siteid, :layer, :unittemplateposition, :unitaligndepth, :unitposition]
    transform!(orisf_layered_cat, cols .=> (x -> [v[1] for v in x]) .=> cols)

    all_sorted = extract_params_sorted.(eachrow(orisf_layered_cat))
    df = DataFrame(all_sorted)
    
   
    if !isdir(joinpath(siteresultdir, datafolder))
        mkdir(joinpath(siteresultdir, datafolder))
    end
    if savefile == true
        save_catch(filepath, @varname(df), df)
    end
    return df

end

function extract_params_sorted(row)
    return (
        siteid = row.siteid,
        id = row.id,
        er = row.er,
        flag = row.flag,
        # group = row.group_sorted,
        # conetype = row.conetype,
        # sf_peak = row.psf,
        # sf_width = row.sfbw,
        sf_x = row.sf,
        # sf_y = row.sfr,
        # sf_fit = row.sffit,
        ori_x = row.ori,
        # ori_y = row.orir,
        # ori_fit = row.ofit,
        # ori_osi = row.osi,
        # f1f0 = row.f1f0,
        layer = row.layer,
        # ori_sel = row.oselective,
        # sf_sel = row.sfselective,
        # dir_sel = row.dselective,
        unitaligndepth = row.unitaligndepth,
        unittemplateposition = row.unittemplateposition,
        unitposition = row.unitposition
    )
end

# --------------------------------
# Extracting Drifting Grating Data
# --------------------------------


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

# function joincondtest2(rs; ccode=ccode)
#     exid = rs[1]["exenv"]["ID"]
#     siteid = rs[1]["siteid"]
#     fa = rs[1]["fa"]


#     dataset = Dict("siteid"=>siteid,"fa"=>fa)
#     colors = [i["exenv"]["color"] for i in rs]
#     colorcodes = map(i->getccode(i,ccode),colors)
#     # exclude any colorcodes that aren't a/l/m/S
#     colorcodes = [x isa Char && isascii(x) ? x : 'Z' for x in colorcodes]
#     corder = sortperm(colorcodes)
#     dataset["color"] = colors[corder]
#     dataset["ccode"] = colorcodes[corder]
#     rs = rs[corder]
#     dataset["eye"] = map(i->i["exenv"]["eye"],rs)
#     dataset["minmaxcolor"] = map(i->i["exenv"]["minmaxcolor"],rs)

#     uns = map(i->length(i["unitid"]),rs)
#     @info "Number of units for each condtest: $uns"
#     uids = mapreduce(i->i["unitid"],intersect,rs) # include units that spike in all tests
#     uis = map(r -> indexin(uids, r["unitid"]), rs)

#     rs_ord = rs[corder]

#     tf = rs[1]["exenv"]["TemporalFreq"] # temporal frequency for dft
#     conddur = rs[1]["exenv"]["conddur"]
#     x = rs[1]["fpsth"].x
#     btw = (minimum(x), 0)
#     bw = x[2]-x[1]
#     fs = 1/(bw/1000)
#     bi = findall(i->btw[begin]<=i<btw[end],x)
#     ci = findall(i->0<=i<conddur,x)

#     dataset["ugood"] = Dict(uids.=>rs[1]["unitgood"][uis[1]])

# end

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

    # dataset["frs"]             = Dict(uids .=> zip(getru("frs")...))
    # dataset["pfrs"]            = Dict(uids .=> zip(getru("pfrs")...))
    # dataset["sfrs"]            = Dict(uids .=> zip(getru("sfrs")...))
    # dataset["cresponsive"]     = Dict(uids .=> zip(getru("responsive")...))
    # dataset["cmodulative"]     = Dict(uids .=> zip(getru("modulative")...))
    # dataset["cenoughresponse"] = Dict(uids .=> zip(getru("enoughresponse")...))
    # dataset["cmaxi"]           = Dict(uids .=> zip(getru("maxi")...))

    dataset["cfpsth"] = Dict()
    dataset["cfpsth_mean"] = Dict()
    # dataset["cfpsth_trials-harm"] = Dict()
    # dataset["cfpsth_mean-of-harm"] = Dict()
    # dataset["cfpsth_harm-of-mean"] = Dict()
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
        
        dataset["cfpsth"][uid] = Dict()
        dataset["cfpsth_mean"][uid] = Dict()
        # dataset["cfpsth_trials-harm"][uid] = Dict()
        #dataset["cfpsth_harm-of-mean"][uid] = Dict()

        sig_mtx = zeros(n_colors, n_sfs, n_oris)
        f1_mtx = zeros(n_colors, n_sfs, n_oris)
        f1f0_mtx = zeros(n_colors, n_sfs, n_oris)

        for i in 1:n_colors

            idx = findfirst(==(uid), rs_ord[i]["unitid"]) 

            psth_set = rs_ord[i]["fpsth"].psth[idx]  # for single color

            r_data = psth_set.r; m_data = psth_set.m

            dataset["cfpsth"][uid][i] = r_data 
            dataset["cfpsth_mean"][uid][i] = m_data 

            
            for (j, sf) in enumerate(spatial_freqs)
                for (k, ori) in enumerate(ori_idxs)
                    # Access psth_set once
                    r_data = psth_set.r[k, j]
                    m_data = psth_set.m[k, j]
                    m_harms = fftmatrix(m_data, tf, fs, ci, bi)

                    f1_mtx[i, j, k] = m_harms[1][2]
                    f1f0_mtx[i, j, k] = m_harms[1][3]
                    sig_mtx[i, j, k] = c_isresponsive(m_data[bi], m_data[ci])

                    
                    # dataset["cfpsth"][uid][i][sf][ori] = r_data
                    # dataset["cfpsth_mean"][uid][i][sf][ori] = m_data
                    # dataset["cfpsth_trials-harm"][uid][i][sf][ori] = fftmatrix(r_data, tf, fs, ci, bi)
                    # dataset["cfpsth_harm-of-mean"][uid][i][sf][ori] = m_harms
                end
            end
        end

        dataset["cfpsth_f1-mtx"][uid] = f1_mtx
        dataset["cfpsth_sig-resp"][uid] = sig_mtx
        dataset["cfpsth_f1f0-mtx"][uid] = f1f0_mtx
    end

    return dataset 
end

# --------------------------------
# Extracting STA Data
# --------------------------------

function extract_sta(penetration_path, units)

    result = Dict()

    stadataset_path = joinpath(penetration_path,"stadataset.jld2")
    if !isfile(stadataset_path) # if no STAset and no stadataset, skip penetration
        @info string("No stadataset at ", stadataset_path)
        return result
    end
    dataset = load(stadataset_path, "dataset")

    su = filter(u -> dataset["ugood"][u], keys(dataset["usta"]))
    ppd, delays, usta, colors = getindex.(Ref(dataset), ["ppd", "delays", "usta", "ccode"])
    ppd = round(Int, ppd)

    pos_delay = findall(delays .>= 0)   
    x = size(usta[collect(keys(usta))[1]])[1]
    mask = [hypot(i - (x+1)/2, j - (x+1)/2) < (x/2) - 1 ? 1 : 0 for i in 1:x, j in 1:x]

    base_idx = findall(x -> -40 <= x <= 0, delays) # get baseline when delays between 100ms and 125ms

    result["usta_r"] = Dict()
    result["usta_b"] = Dict()
    result["usta_t"] = Dict()
    result["usta_τ"] = Dict()
    result["usta_tr"] = Dict()
    result["usta_amx"] = Dict()

    #num_units = length(units); unit_index = 1


    @showprogress "Checking units ... " for u in sort(units)
        if !(u in collect(su)) || !isa(usta[u], Array)
            continue
        end

        result["usta_b"][u] = Dict()
        result["usta_t"][u] = Dict()
        result["usta_τ"][u] = Dict()
        result["usta_tr"][u] = Dict()
        result["usta_amx"][u] = Dict()

        # achromatic
        r1, r2 = 7, 18 # from 30ms to 85ms after stimulus 
        usta_u = usta[u] .* reshape(mask, x, x, 1, 1)
        stim_range = r1+minimum(pos_delay)-1:r2+minimum(pos_delay)-1
        pos_u = usta_u[:,:,stim_range,:]

        pos_u_a = pos_u[:,:,:,1]

        max_dim3 = size(pos_u_a, 3)

        result["usta_r"][u] = pos_u_a

        max_ach = argmax(abs.(pos_u_a))

        result["usta_τ"][u][1] = max_ach[3] # 1 corresponds to 30 ms
        result["usta_t"][u][1] = pos_u_a[:,:,max_ach[3]]
        tr_start = max(1, max_ach[3] - 2)
        tr_end   = min(max_dim3, max_ach[3] + 2)
        result["usta_tr"][u][1] = pos_u_a[:,:,tr_start:tr_end]
        result["usta_amx"][u][1] = argmax(abs.(result["usta_t"][u][1]))

        l_idxa = round(Int, max(1, max_ach[1]-(ppd/2)))
        r_idxa = round(Int, min(max_ach[1]+(ppd/2), x-1))
        t_idxa = round(Int, max(1, max_ach[2]-(ppd/2)))
        b_idxa = round(Int, min(max_ach[2]+(ppd/2), x-1))

        result["usta_b"][u][1] = usta_u[:,:, base_idx, 1]



        
        # color loop
        for c=2:4

            first = minimum(stim_range)

            search_c = usta_u[l_idxa:r_idxa,t_idxa:b_idxa, first+max_ach[3]-1:first+max_ach[3]+4, c] # look from [0, 25ms] after max in achromatic in 1dva square
            max_c = argmax(abs.(search_c)) # 1 should correspond to 30 ms

            result["usta_τ"][u][c] = max_c[3] + max_ach[3] - 1 # 1 corresponds to 30ms

            #l_idx = round(Int, max(1, max_c[1]-(ppd/2)))
            #r_idx = round(Int, min(max_c[1]+(ppd/2), x-1))
            #t_idx = round(Int, max(1, max_c[2]-(ppd/2)))
            #b_idx = round(Int, min(max_c[2]+(ppd/2), x-1))

            result["usta_b"][u][c] = usta_u[:,:, base_idx, c]
            result["usta_t"][u][c] = usta_u[:, :, first + result["usta_τ"][u][1] - 1, c]
            result["usta_amx"][u][1] = argmax(abs.(result["usta_t"][u][c]))

            max_dim_usta = size(usta_u[:,:,:,c], 3)
            trc_start = max(1, first + result["usta_τ"][u][1] - 1 - 2)
            trc_end   = min(max_dim_usta, first + result["usta_τ"][u][1] - 1 + 2)
            result["usta_tr"][u][c] = usta_u[:,:, trc_start:trc_end, c]
        end

    end
    return result

end


using Printf
function to_sci_notation(val::AbstractFloat)
    # Handle the zero case explicitly
    if val == 0
        return "0"
    end

    # Calculate the exponent (base 10)
    exponent = floor(Int, log10(abs(val)))
    mantissa = val / 10.0^exponent
    
    sign_char = exponent >= 0 ? "+" : "-"
    abs_exponent = abs(exponent)

    return @sprintf("%.1fe%s%d", mantissa, sign_char, abs_exponent)
end

function replace_with(mat, center, tosize, toval)
    rows, cols = size(mat)
    r, c = center
    half = div(tosize, 2)

    # Limit window strictly to the desired size
    r1 = max(1, r - half)
    r2 = min(rows, r + half)
    c1 = max(1, c - half)
    c2 = min(cols, c + half)

    # Adjust window size if it exceeds boundary
    r2 = min(r2, r1 + tosize - 1)
    c2 = min(c2, c1 + tosize - 1)

    result = similar(mat)
    fill!(result, toval) 
    result[r1:r2, c1:c2] = mat[r1:r2, c1:c2] 
    return result
end


# --------------------------------
# Process STA Data from Dataframe
# --------------------------------

function crop_to_size(img, rows, cols)
    r, c = size(img)
    r_start = div(r - rows, 2) + 1
    c_start = div(c - cols, 2) + 1
    return img[r_start:r_start+rows-1, c_start:c_start+cols-1]
end

function to_logpolar(mag, rad_res, ang_res, max_r)
    rows, cols = size(mag)
    center = (rows/2 + 0.5, cols/2 + 0.5)
    itp = interpolate(mag, BSpline(Linear()))
    etp = extrapolate(itp, 0.0)
    
    lp = zeros(rad_res, ang_res)
    for ri in 1:rad_res
        r = (ri / rad_res) * max_r
        for ai in 1:ang_res
            θ = (ai - ang_res/2) * (2π / ang_res)
            x = center[1] + r * cos(θ)
            y = center[2] + r * sin(θ)
            lp[ri, ai] = etp(x, y)
        end
    end
    return lp
end


# Attempt to standardize column datatypes (2-18-26)
function standardize_dataframe_types!(df::DataFrame)
    # 1. Find a "template row" that has no missing values to use as a type reference
    # If no such row exists, we will fallback to the first non-missing value per column
    template_row_idx = findfirst(row -> all(!ismissing, row), eachrow(df))
    
    for col_name in names(df)
        column_data = df[!, col_name]
        
        # Get all unique types in this column (excluding Missing)
        actual_types = unique(typeof.(filter(!ismissing, column_data)))
        
        # 2. Identify columns with more than one type
        if length(actual_types) > 1
            @info "Fixing column :$col_name. Found multiple types: $actual_types"
            
            # Determine target type from the template row or the first valid element
            target_type = if !isnothing(template_row_idx)
                typeof(df[template_row_idx, col_name])
            else
                actual_types[1] # Fallback to the first type found
            end
            
            @info "Converting :$col_name to Vector{$target_type}"
            
            # 3. Perform the conversion
            # We use 'allowmissing' to ensure we don't break if there are actual missing values
            try
                df[!, col_name] = Vector{Union{target_type, Missing}}(column_data)
            catch e
                @warn "Could not automatically convert :$col_name to $target_type. Manual intervention required."
            end
        end
    end
    return df
end

function crop_with_padding(img, center_r, center_c, half_size)
    row_axes, col_axes = axes(img, 1), axes(img, 2)
    r1 = center_r - half_size
    c1 = center_c - half_size
    side = 2 * half_size + 1
    cropped = zeros(eltype(img), side, side)

    for i in 1:side
        for j in 1:side
            ri = r1 + i - 1
            cj = c1 + j - 1
            if ri in row_axes && cj in col_axes
                cropped[i, j] = img[ri, cj]
            end
        end
    end
    return cropped
end