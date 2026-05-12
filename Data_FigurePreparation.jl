using FileIO, JLD2, CSV, DataFrames, DataStructures, StatsBase, HypothesisTests, Arrow
using NeuroAnalysis, FileIO, JLD2, Images, ProgressMeter, DataFrames, XLSX, Serialization
using CairoMakie
using CircStats
# using WGLMakie
# using Bonito
using ImageFiltering
using Format
include("LayerAnalysis_Main.jl")

siteresultdir   = "/Volumes/Results/"
specimen_list   = ["AG1", "AG2"]
layer_list      = ["5", "4Cβ", "4Cα", "4B"]
order           = Char.(['A', 'L', 'M', 'S'])
ex_sites        = [
                "AG1_V1_ODL3",          # RF out of view
                "AG1_V1_ODR4",
                "AG1_V1_ODR7",          # Too close to V2
                "AG1_V1_ODR8",          # Incorrect eye dominance
                "AG1_V1_ODR6",          # RF outside STA window
                "AG1_V1_ODL12",         # RF outside STA window
                "AG1_V1_ODL17",         # Unknown location mark, poor physiology

                "AG2_V1_ODR5",
                "AG2_V1_ODL10",         # RF partially outside STA window
                "AG2_V1_ODR15",         # RF not fully inside STA window (7 bad, 6 good)
                "AG2_V1_ODL18"          # Poor physiology
                ]
extra_depth     = 0
datafolder      = "Dataframes"

hpath = "/Users/andrewperun/Salk/new_df_psths_stas_l5-4b.jld2"
data = load(hpath)
df = data["df"]
filter!(row -> row.siteid != "AG2_V1_ODR5", df)
filter!(row -> row.siteid != "AG1_V1_ODR15", df)
filter!(row -> row.id != "AG1_V1_ODL1_SU409", df)
sort(unique(df.siteid))
### 23 Penetrations

ppd = 44.8

df[!, "usta_t_zsc"] = Vector{Any}(missing, nrow(df))
df[!, "usta_t_zsc_mask"] = Vector{Any}(missing, nrow(df))
df[!, "usta_t_onmask"] = Vector{Any}(missing, nrow(df))
df[!, "usta_t_offmask"] = Vector{Any}(missing, nrow(df))


kernel = Kernel.box((5, 5))
@showprogress for (i, row) in enumerate(eachrow(df))
    try
        row.usta_t_zsc = Dict(k => begin
            b = row.usta_b[k]    # Baseline (e.g., 91x91xN)
            tr = row.usta_tr[k]  # 5 STAs
            
            # mean across times
            m_base_spatial = mean(b, dims=3)[:,:]
            m_stim_spatial = mean(tr, dims=3)[:,:]
            
            local_m_base = imfilter(m_base_spatial, kernel)
            local_m_stim = imfilter(m_stim_spatial, kernel)
            
            local_m_base_sq = imfilter(m_base_spatial.^2, kernel)
            local_s_base = sqrt.(max.(0, local_m_base_sq .- local_m_base.^2))
            
            # final score
            z = (local_m_stim .- local_m_base) ./ (local_s_base .+ 1e-9)
            z
        end for k in 1:4)

        # significance p < 0.001
        row.usta_t_zsc_mask = Dict(k => abs.(row.usta_t_zsc[k]) .>= 3.2906 for k in 1:4)

        # ID on and off masks
        row.usta_t_onmask = Dict(k => begin
            mask = row.usta_t_zsc_mask[k]
            data = row.usta_t[k]
            q_high = quantile(vec(data), 0.98)
            
            m = [(mask[idx] > 0 && (data[idx] >= q_high)) ? true : false
                for idx in CartesianIndices(data)]
            
            m 

        end for k in 1:4)

        row.usta_t_offmask = Dict(k => begin
            mask = row.usta_t_zsc_mask[k]
            data = row.usta_t[k]
            q_low = quantile(vec(data), 0.02)
            
            m = [(mask[idx] > 0 && (data[idx] <= q_low)) ? true : false
                for idx in CartesianIndices(data)]
            
            m 

        end for k in 1:4)
    catch e
        @warn "Row $i failed" ID=row.id Error=e
        continue
    end
end

standardize_dataframe_types!(df)

labels = ["A", "L", "M", "S"]

# ach_center = [(location), value] of max val in achromatic usta
df[!, "ach_center"] = Vector{Any}(missing, nrow(df))

# Sigmask = Dict(k => [onmask, offmask]) masked for 1.25 deg of achromatic center
df[!, "sigmask"] = Vector{Any}(missing, nrow(df))

# Coneovlp = Dict(k => [ovlps]) for all cone on, off, ona-offcone, offa-oncone combination
df[!, "cone_ovlp"] = Vector{Any}(missing, nrow(df))

# Num_ovlp is same as coneovlp, but counted
df[!, "num_ovlp"] = Vector{Any}(missing, nrow(df))

# Sigsta is TRUE if any overlapping ON in A/(L/M) or overlapping OFF in A/(L/M)
df[!, "sigsta"] = Vector{Any}(missing, nrow(df))

# maximal response in masked achromatic usta
df[!, :sta_size] = Vector{Union{Vector, Missing}}(missing, nrow(df))

# Not used in analysis ----
df[!, :cone_cont] = Vector{Union{Dict, Missing}}(missing, nrow(df)) # a proportion of [L, M, S]
# single-cone spatial opponency index: in 1.25° around sig achromatic, 
# 1 - abs(P - N / P + N) for each cone
df[!, :SOI] = Vector{Union{Dict, Missing}}(missing, nrow(df))
# lm_opp is same sign [1] and anti-sign [2] overlap as a proportion of l OR m sigmasks
df[!, :lm_opp] = Vector{Union{Vector, Missing}}(missing, nrow(df))
# --------------------------

@showprogress for (i, row) in enumerate(eachrow(df))
    try

        row.ach_center = begin
            maxloc = Tuple(argmax(abs.(row.usta_t[1])))
            [maxloc, row.usta_t[1][maxloc...]]
        end

        sta_sz = size(row.usta_t[1])
        ppdi = round(Int64, ppd*1.25)
        window = replace_with(trues(sta_sz), row.ach_center[1], ppdi, false) 
        
        row.sigmask = Dict(k => begin 
            [row.usta_t_onmask[k] .&& window, row.usta_t_offmask[k] .&& window]
        end for k in 1:4)

        row.cone_ovlp = Dict(k => begin
            on = row.sigmask[k][1] .&& row.sigmask[1][1]
            off = row.sigmask[k][2] .&& row.sigmask[1][2]
            ona_offcone = row.sigmask[k][2] .&& row.sigmask[1][1]
            offa_oncone = row.sigmask[k][1] .&& row.sigmask[1][2]
            [on, off, ona_offcone, offa_oncone]
        end for k in 1:4)

        row.num_ovlp = Dict(k => begin
            count.(row.cone_ovlp[k])
        end for k in 1:4)

        # if overlap of any significant region of same-sign L/M with A in 1 deg window
        row.sigsta = 
            any([any(row.cone_ovlp[k][1] .|| row.cone_ovlp[k][2]) for k in 2:3])

    catch e
        @warn "Row $i failed" ID=row.id Error=e
        continue
    end
end
for row in eachrow(df)
    row.sta_size = [count(Bool.(row.sigmask[k][1] .|| row.sigmask[k][2])) for k in 1:4]
end

for row in eachrow(df)
    ovlp = row.num_ovlp
    
    if ismissing(ovlp)
        @info "missing num_ovlp" row.id
        continue
    end

    if all(haskey.(Ref(ovlp), 1:4))
        sigs = [sum(sum.(row.sigmask[i])) for i in 2:4] # sum of total significant regions
        row.cone_cont = Dict(i => sig == 0 ? NaN : sum(ovlp[i])/sig for (i, sig) in zip(2:4, sigs)) # percent overlaps with A region
    end
    
    row.SOI = Dict(i => 1 - abs(diff(sum.(row.sigmask[i]))[1] / sum(sum.(row.sigmask[i]))) for i in 1:4)


    # should this be opposed to each other that is also in the achromatic region? or 
    total_lm_sig = sum(row.sigmask[2][1] .|| row.sigmask[2][2] .|| row.sigmask[3][1] .|| row.sigmask[3][2])
    same_sign = sum(row.sigmask[2][1] .&& row.sigmask[3][1]) + sum(row.sigmask[2][2] .&& row.sigmask[3][2])
    anti_sign = sum(row.sigmask[2][2] .&& row.sigmask[3][1]) + sum(row.sigmask[2][1] .&& row.sigmask[3][2])

    row.lm_opp = [same_sign/total_lm_sig, anti_sign/total_lm_sig]
    
end

df_4C = filter(row -> row.layer ∈ ["4Cα", "4Cβ"], df)
# Regions used in individual unit plots

# [total_lm_sig, same_sign, anti_sign, only_L_or_M]
# ****** ****** ***** TODO This logic includes achroamtic overlap  ****** ****** *****
df_4C[!, :l_m_overlap] = Vector{Union{Vector, Missing}}(missing, nrow(df_4C)) 

# L and M overlap proportion: (L AND M) / (L OR M)
df_4C[!, :l_m_selfoverlap] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C)) 

# Cone Opp Index 1: Anti-overlap / Total overlap
df_4C[!, :co_idx_1] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))

# Cone Opp Index 2: L-M/sqrt2 * sgn(LM) * maybe 1/sqrt(2) in region OUTSIDE L/M overlap WITHIN Achromatic Sig. Region
# l_ and m_sign are the signs in the non-overlapping regions
df_4C[!, :l_sign] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))
df_4C[!, :m_sign] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))
df_4C[!, :size_nonLMovlp] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))
df_4C[!, :size_LMovlp] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))
df_4C[!, :co_idx_2] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))

# Final CO idx: weighted outside and inside 
df_4C[!, :co_idx_3] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))


for row in eachrow(df_4C)

    achmask = row.sigmask[1][1] .|| row.sigmask[2][2]
    total_lm_sig = sum(achmask .&& (row.sigmask[2][1] .|| row.sigmask[2][2] .|| row.sigmask[3][1] .|| row.sigmask[3][2]))
    # same sign of L, M in achromatic mask
    same_sign = sum(achmask .&& row.sigmask[2][1] .&& row.sigmask[3][1]) + sum(achmask .&& row.sigmask[2][2] .&& row.sigmask[3][2])
    # antisign overlap of L, M in achromatic mask
    anti_sign = sum(achmask .&& row.sigmask[2][2] .&& row.sigmask[3][1]) + sum(achmask .&& row.sigmask[2][1] .&& row.sigmask[3][2])

    only_L_or_M = total_lm_sig - same_sign - anti_sign

    row.l_m_overlap = [total_lm_sig, same_sign, anti_sign, only_L_or_M]
    row.l_m_selfoverlap = (same_sign + anti_sign)/(total_lm_sig)
    
end

for row in eachrow(df_4C)

    achmask = row.sigmask[1][1] .|| row.sigmask[1][2]

    same_ovlp = (achmask .&& row.sigmask[2][1] .&& row.sigmask[3][1]) .|| (achmask .&& row.sigmask[2][2] .&& row.sigmask[3][2])
    anti_ovlp = (achmask .&& row.sigmask[2][2] .&& row.sigmask[3][1]) .|| (achmask .&& row.sigmask[2][1] .&& row.sigmask[3][2])

    abs_L = abs.(row.usta_t[2])
    abs_M = abs.(row.usta_t[3])

    #absmax = max.(abs_L, abs_M)
    absmax = (abs_L .+ abs_M) ./ 2
    same_sum = sum(absmax .* same_ovlp)
    anti_sum = sum(absmax .* anti_ovlp)
    total_sum = anti_sum + same_sum
    row.co_idx_1 = total_sum == 0 ? 1.0 : (anti_sum / total_sum)
end

for row in eachrow(df_4C)

    achmask = row.sigmask[1][1] .|| row.sigmask[1][2]

    same_ovlp = (achmask .&& row.sigmask[2][1] .&& row.sigmask[3][1]) .|| (achmask .&& row.sigmask[2][2] .&& row.sigmask[3][2])
    anti_ovlp = (achmask .&& row.sigmask[2][2] .&& row.sigmask[3][1]) .|| (achmask .&& row.sigmask[2][1] .&& row.sigmask[3][2])
    L_M_ovlp_mask = same_ovlp .|| anti_ovlp

    L_M_nonovlp_mask = achmask .&& (.!(L_M_ovlp_mask))

    L_ON_mask = row.sigmask[2][1] .&& L_M_nonovlp_mask
    L_OFF_mask = row.sigmask[2][2] .&& L_M_nonovlp_mask

    L_sign = (sum(L_ON_mask) - sum(L_OFF_mask)) / (sum(L_ON_mask) + sum(L_OFF_mask))

    M_ON_mask = row.sigmask[3][1] .&& L_M_nonovlp_mask
    M_OFF_mask = row.sigmask[3][2] .&& L_M_nonovlp_mask

    M_sign = (sum(M_ON_mask) - sum(M_OFF_mask)) / (sum(M_ON_mask) + sum(M_OFF_mask))

    row.size_LMovlp = sum(L_M_ovlp_mask)
    row.size_nonLMovlp = sum(L_M_nonovlp_mask)

    row.l_sign = L_sign
    row.m_sign = M_sign

    if (L_sign * M_sign > 0)
        row.co_idx_2 = abs(L_sign - M_sign)/2
    else
        row.co_idx_2 = abs(L_sign - M_sign)/2
    end

    row.co_idx_3 = (1/(row.size_nonLMovlp + row.size_LMovlp)) * (row.co_idx_2*row.size_nonLMovlp + row.co_idx_1*row.size_LMovlp)
end


# Processing Drifting Grating Information in 4C dataframe
# Welch's t test on mean spike rates between ITI and STIM, adjusting for p value < 0.05/(adjval)
# wtpval holds p values in Dict{color} => {pval matrix}
df_4C[!, :dg_wtpval] = Vector{Union{Any, Missing}}(missing, nrow(df_4C))
# Vector if responsive to each color condition
df_4C[!, :dg_responsive] = Vector{Union{Any, Missing}}(missing, nrow(df_4C))


# for each trial, average into single-trial 1-cycle histogram, and fit f1 values
# then for ori-sf pair, we extract 6 f1 values to get mean and standard div
df_4C[!, :psth_f1s] = Vector{Union{Any, Missing}}(missing, nrow(df_4C))
df_4C[!, :psth_f0s] = Vector{Union{Any, Missing}}(missing, nrow(df_4C))
# mean psth over the 6 trials only in stimulus period
df_4C[!, :psth_m] = Vector{Union{Any, Missing}}(missing, nrow(df_4C))
# mean psth, but also meaned for a single cycle (much fewer values)
df_4C[!, :psth_mcat] = Vector{Union{Any, Missing}}(missing, nrow(df_4C))
# Preferred phase
df_4C[!, :psth_pphase] = Vector{Union{Dict, Missing}}(missing, nrow(df_4C))
# for each color (ori idx, sf idx) based on highest mean f1 val between trials
df_4C[!, :psth_prefstim] = Vector{Union{Dict, Missing}}(missing, nrow(df_4C))

# calculated at each [c][:, Y] for Y 
df_4C[!, :osi] = Vector{Union{Dict, Missing}}(missing, nrow(df_4C))
df_4C[!, :dsi] = Vector{Union{Dict, Missing}}(missing, nrow(df_4C))


nbins = 15
oris = [(360/12)*n for n = 0:11]
sfs = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]

# Determine num_stims for responsiveness testing
# num_stims = length(oris) * length(sfs)
num_stims = 6

x = -245.0:10.0:1745.0
mask = (x .> 0) .& (x .< 1400)
mask_iti = (x .≤ 0) .| (x .≥ 1400)
x_sub = x[mask]
x_iti = x[mask_iti]
cycle_time = 200
phases = mod.(x_sub, cycle_time)

# Pre-calculate binning and smooth range for phase extraction
bin_edges = range(0, stop=cycle_time, length=nbins+1)
bin_idx = [clamp(searchsortedlast(bin_edges, p), 1, nbins) for p in phases]
bin_centers = (bin_edges[1:end-1] .+ bin_edges[2:end]) ./ 2
x_norm = bin_centers ./ cycle_time

# Smooth x-axis for finding the peak phase
x_smooth = range(0, stop=cycle_time, length=200)
x_smooth_norm = x_smooth ./ cycle_time

# Design matrix for regression
X = [cos.(2π .* x_norm) sin.(2π .* x_norm) ones(nbins)]
denom = (X' * X)

@showprogress for row in eachrow(df_4C)
    if ismissing(row.cfpsth)
        continue
    end

    row.psth_f1s = Dict(); row.psth_f0s = Dict(); 
    row.psth_m = Dict(); row.psth_mcat = Dict();
    row.psth_pphase = Dict()
    row.psth_prefstim = Dict()
    row.osi = Dict()
    row.dsi = Dict()
    row.dg_wtpval = Dict()
    row.dg_responsive = []
    
    for c = 1:4
        matsize = size(row.cfpsth[c])
        row.dg_wtpval[c]   = Matrix{Float64}(undef, matsize)
        row.psth_f1s[c]   = Matrix{Vector{Float64}}(undef, matsize)
        row.psth_f0s[c]   = Matrix{Vector{Float64}}(undef, matsize)
        row.psth_pphase[c] = Matrix{Float64}(undef, matsize)
        row.psth_m[c]     = Matrix{Vector{Float64}}(undef, matsize)
        row.psth_mcat[c]  = Matrix{Vector{Float64}}(undef, matsize)
    
        c_psth = row.cfpsth[c]

        for (i, ori) in enumerate(oris)
            for (j, sf) in enumerate(sfs)
                rmtx = c_psth[i, j]
                
                trial_f0s = zeros(6)
                trial_f1s = zeros(6)
                trial_phases = zeros(6)
                sum_phase_means = zeros(nbins)

                # for welch's t test
                iti_means = Float64[]
                stim_means = Float64[]

                for t in 1:6
                    # for welch's t test
                    trial_data = rmtx[t, :]
                    stim_data = rmtx[t, mask]
                    
                    mean_trial_iti = mean(trial_data[mask_iti])
                    mean_trial_stim = mean(stim_data)
                    push!(iti_means, mean_trial_iti)
                    push!(stim_means, mean_trial_stim)
                    
                    
                    phase_means = zeros(nbins)
                    for b in 1:nbins
                        idx = findall(x -> x == b, bin_idx)
                        phase_means[b] = isempty(idx) ? 0.0 : mean(stim_data[idx])
                    end
                    
                    sum_phase_means .+= phase_means

                    if all(phase_means .== 0)
                        trial_f0s[t] = 0.0
                        trial_f1s[t] = 0.0
                        trial_phases[t] = -1.0 # Standard for "no response"
                    else
                        # 1. Fit Coefficients
                        coeffs = denom \ (X' * phase_means)
                        a, b, c_val = coeffs

                        # 2. Extract F0 and F1
                        trial_f0s[t] = c_val
                        trial_f1s[t] = sqrt(a^2 + b^2)

                        # 3. Calculate Preferred Phase (Peak of the fit)
                        # We reconstruct the sine wave over a smooth range (0-200ms)
                        # y_smooth = a .* cos.(2π .* x_smooth_norm) .+ b .* sin.(2π .* x_smooth_norm) .+ c_val
                        # trial_phases[t] = x_smooth[argmax(y_smooth)]
                    end
                end

                # Perform welch's t test
                # println(round.(iti_means, digits=1), "    ", round.(stim_means, digits = 1))
                if std(iti_means) == 0 && std(stim_means) == 0
                    pval = 1.0
                elseif iti_means == stim_means
                    pval = 1.0 
                else
                    wttest = UnequalVarianceTTest(iti_means, stim_means)
                    pval = pvalue(wttest)
                end
                row.dg_wtpval[c][i, j] = pval

                mean_phase_means = sum_phase_means ./ 6
                row.psth_mcat[c][i, j]  = mean_phase_means

                # Extracting preferred phase from fully-meaned single cycle
                if all(mean_phase_means .== 0)
                    row.psth_pphase[c][i, j] = -1.0 # Or NaN
                else
                    avg_coeffs = denom \ (X' * mean_phase_means)
                    a_avg, b_avg, c_avg = avg_coeffs
                    y_smooth_avg = a_avg .* cos.(2π .* x_smooth_norm) .+ b_avg .* sin.(2π .* x_smooth_norm) .+ c_avg
                    peak_idx = argmax(y_smooth_avg)
                    row.psth_pphase[c][i, j] = x_smooth[peak_idx]
                end

                row.psth_m[c][i, j]     = mean(rmtx[:, mask], dims=1)[:]
                row.psth_f0s[c][i, j]   = trial_f0s
                row.psth_f1s[c][i, j]   = trial_f1s
            end
        end

        f1_matrix_means = [mean(row.psth_f1s[c][i, j]) for i in 1:length(oris), j in 1:length(sfs)]
        best_idx = argmax(f1_matrix_means)
        row.psth_prefstim[c] = best_idx

        push!(row.dg_responsive, any(x -> x < (0.05/num_stims), row.dg_wtpval[c]))

    end

    pref_idx = row.psth_prefstim[1] 
    p_ori, p_sf = pref_idx[1], pref_idx[2]
    

    # calculate orientation and direction selectivity for all spatial frequencies
    for c = 1:4
        row.osi[c] = zeros(length(sfs))  # orientation (per SF)
        row.dsi[c] = zeros(length(sfs))  # direction (per SF)

        for (j, sf) in enumerate(sfs)

            # 1. Mean F0 (firing rates) across trials for each direction (12 values)
            fr_means = [mean(row.psth_f0s[c][i, j]) for i in 1:length(oris)]

            if all(fr_means .== 0)
                row.osi[c][j] = 0.0
                row.dsi[c][j] = 0.0
                continue
            end
            θ = deg2rad.(oris)
            θ_ori = circ_axial(θ, 2)
            cv_ori = circ_var(θ_ori; w = fr_means)

            row.osi[c][j] = 1 - cv_ori.S   # resultant length (common OSI)
            cv_dir = circ_var(θ; w = fr_means)
            row.dsi[c][j] = 1 - cv_dir.S   # resultant length (common DSI)

        end
    end
end

df_4C = filter(row -> !ismissing(row.dg_responsive), df_4C)

# get L/M Phase Difference: Choose SF yielding maximum of minimum F0 values in L/M at prefferred acrhomatic orientation
df_4C[!, :lm_phase_diff] = Vector{Union{Float64, Missing}}(missing, nrow(df_4C))
@showprogress for row in eachrow(df_4C)
    if ismissing(row.cfpsth)
        continue
    end

    # 1. Get preferred orientation (o) from achromatic (c=1)
    o, _ = Tuple(row.psth_prefstim[1])
    
    # Extract mean F0 values across trials for L (c=2) and M (c=3) at pref orientation
    # psth_f0s[c][o, sf] contains a vector of 6 trials; we take the mean
    l_f0_tuning = [mean(row.psth_f1s[2][o, s_idx]) for s_idx in 1:length(sfs)]
    m_f0_tuning = [mean(row.psth_f1s[3][o, s_idx]) for s_idx in 1:length(sfs)]

    # 2. Find SF that maximizes the minimum F1 between L and M
    min_f0s = min.(l_f0_tuning, m_f0_tuning)
    best_sf_idx = argmax(min_f0s)

    # 3. Get preferred phases at (o, best_sf_idx)
    # pphase is in ms (0 to 200)
    l_phase_ms = row.psth_pphase[2][o, best_sf_idx]
    m_phase_ms = row.psth_pphase[3][o, best_sf_idx]

    # Convert ms to degrees: (ms / cycle_time) * 360
    l_phase_deg = (l_phase_ms / cycle_time) * 360
    m_phase_deg = (m_phase_ms / cycle_time) * 360

    # 4. Find the circular phase difference
    diff = abs(l_phase_deg - m_phase_deg)
    pdiff = min(diff, 360 - diff)

    row.lm_phase_diff = pdiff
end

df_alpha = filter(row -> 
    row.layer == "4Cα" &&
    !ismissing(row.lm_phase_diff) && 
    row.dg_responsive == [true, true, true, true],
    df_4C)


## Figures in Final Report

# Figure 4.5: F1, F0 by responsive unit.
begin
    # 1. Setup Colors and Palette
    try
        global size_colors = [
            RGB(0.3, 0.3, 0.3),                       
            ColorMaps["lms_mccliso"].colors[end],     
            ColorMaps["lms_mccmiso"].colors[end],     
            ColorMaps["lms_mccsiso"].colors[end]      
        ]
    catch
        global size_colors = [:black, :red, :green, :blue]
    end

    # 2. Extract data, pre-allocating an Array of Vectors for F0, F1, and Category Colors
    all_f0 = [Float64[] for _ in 1:4]
    all_f1 = [Float64[] for _ in 1:4]
    all_pt_colors = [RGBAf[] for _ in 1:4]
    counts = Dict(c => Dict("4Cα" => [0, 0], "4Cβ" => [0, 0]) for c in 1:4)

    for row in eachrow(df_4C)
        if ismissing(row.cfpsth) || ismissing(row.dg_responsive)
            continue
        end
        layer_key = row.layer

        for c in 1:4
            if !ismissing(row.psth_f1s) && !ismissing(row.psth_f0s) && 
               haskey(row.psth_f1s, c) && haskey(row.psth_f0s, c)
                
                f1_matrix_all = row.psth_f1s[c]
                f0_matrix_all = row.psth_f0s[c]
                
                if isempty(f1_matrix_all) || isempty(f0_matrix_all)
                    continue
                end

                # Check if all indices are assigned
                if !all([isassigned(f1_matrix_all, i, j) for i in 1:size(f1_matrix_all, 1), j in 1:size(f1_matrix_all, 2)])
                    continue
                end

                # Calculate means across trials
                f1_means_mat = [mean(f1_matrix_all[i, j]) for i in 1:size(f1_matrix_all, 1), j in 1:size(f1_matrix_all, 2)]
                f0_means_mat = [mean(f0_matrix_all[i, j]) for i in 1:size(f0_matrix_all, 1), j in 1:size(f0_matrix_all, 2)]
                
                if all(f1_means_mat .== 0.0)
                    continue
                end

                # Find peak F1 index for this specific channel
                best_idx = argmax(f1_means_mat)
                
                push!(all_f1[c], f1_means_mat[best_idx])
                push!(all_f0[c], f0_means_mat[best_idx])

                # COLOR LOGIC: 
                # Grey if responsive to this color, light blue otherwise
                if row.dg_responsive[c] == true
                    push!(all_pt_colors[c], RGBAf(0.8, 0.8, 0.8, 0.8)) # Grey
                counts[c][layer_key][1] += 1
                else
                    push!(all_pt_colors[c], RGBAf(1.0, 0.0, 0.0, 0.6)) # Light Blue
                    counts[c][layer_key][2] += 1
                end
            end
        end
    end

    # 3. Plotting Grid (2x2 Panel)
    subplot_titles = [
        "Achromatic", "L-Cone Isolating",
        "M-Cone Isolating", "S-Cone Isolating"
    ]

    f = CairoMakie.Figure(size = (800, 800))

    for c in 1:4
        gr_row = (c <= 2) ? 1 : 2 
        gr_col = (c % 2 == 1) ? 1 : 2 

        ax = CairoMakie.Axis(f[gr_row, gr_col], 
            title = subplot_titles[c],
            xlabel = (gr_row == 2) ? "Mean Firing Rate (F₀) [sp/s]" : "",
            ylabel = (gr_col == 1) ? "Modulation Amplitude (F₁) [sp/s]" : "",
            aspect = DataAspect() 
        )

        if !isempty(all_f0[c])
            local_max = max(maximum(all_f0[c]), maximum(all_f1[c]))
            local_lim = local_max * 1.1
            
            # 1. Unity Line (x = y)
            lines!(ax, [0, local_lim], [0, local_lim], color = :black, linestyle = :dash)

            # 2. Scatter Plot using the categorical colors
            CairoMakie.scatter!(ax, all_f0[c], all_f1[c], 
                color = all_pt_colors[c], 
                markersize = 8,
                strokewidth = 0.5,
                strokecolor = :black,
                alpha = 0.8)

            c_alpha = counts[c]["4Cα"]
            c_beta  = counts[c]["4Cβ"]
            #label_text = "Passing/Not:\n4Cα: $(c_alpha[1]), $(c_alpha[2])\n4Cβ: $(c_beta[1]), $(c_beta[2])"

            # CairoMakie.text!(ax, 0.95, 0.05, 
            # text = label_text, 
            # space = :relative, 
            # align = (:right, :bottom), # Anchors the right-bottom of the text block to the point
            # fontsize = 14,
            # color = :black)
            # CairoMakie.xlims!(ax, 0, local_lim)
            # CairoMakie.ylims!(ax, 0, local_lim)
        end
    end
    CairoMakie.display(f)
end

# Figure 4.6: OSI, DSI, and ΔOSI/ΔDSI plotted by aligned electrode depth
begin
    color = 4
    osi_c1 = Float64[]
    dsi_c1 = Float64[]
    depths = Float64[]
    point_colors = RGBAf[]

    for row in eachrow(df_4C)
        if !ismissing(row.osi) && !ismissing(row.dsi) && !ismissing(row.unitaligndepth)
            pref_sf = row.psth_prefstim[color][2]

            push!(osi_c1, row.osi[color][pref_sf])
            push!(dsi_c1, row.dsi[color][pref_sf])
            push!(depths, row.unitaligndepth)

            resp = row.dg_responsive
            if color != 1
                if resp == [false, false, false, false]
                    push!(point_colors, RGBAf(1, 1, 1))
                elseif resp == [true, true, true, true]
                    push!(point_colors, parse(RGBAf, :black))
                elseif resp[1] == true
                    push!(point_colors, parse(RGBAf, :skyblue))
                else
                    push!(point_colors, RGBAf(1, 1, 1))
                end
            else
                if resp == [false, false, false, false]
                    push!(point_colors, RGBAf(1, 1, 1))
                elseif resp == [true, true, true, true]
                    push!(point_colors, parse(RGBAf, :black))
                elseif resp[color] == true
                    push!(point_colors, parse(RGBAf, :skyblue))
                else
                    push!(point_colors, RGBAf(1, 1, 1))
                end
            end
        end
    end

    function get_depth_trend(d, v; window=0.04)
        p = sortperm(d)
        d_s, v_s = d[p], v[p]
        m = similar(v_s)
        sd = similar(v_s)

        for i in eachindex(d_s)
            idx = findall(x -> abs(x - d_s[i]) <= window/2, d_s)
            if length(idx) > 2
                m[i] = mean(v_s[idx])
                sd[i] = std(v_s[idx])
            else
                m[i] = NaN
                sd[i] = NaN
            end
        end
        return d_s, m, sd
    end

    d_osi, m_osi, sd_osi = get_depth_trend(depths, osi_c1)
    d_dsi, m_dsi, sd_dsi = get_depth_trend(depths, dsi_c1)

    fig = CairoMakie.Figure(resolution = (500, 600))
    ax1 = CairoMakie.Axis(fig[1, 1], title = "Orientation Selectivity", xlabel = "OSI", ylabel = "Aligned Depth")
    ax2 = CairoMakie.Axis(fig[1, 2], title = "Direction Selectivity", xlabel = "DSI")
    CairoMakie.hideydecorations!(ax2, grid = false, ticks = false)

    # Scatter points
    CairoMakie.scatter!(ax1, osi_c1, depths, color = point_colors, markersize = 10, strokecolor = :black, strokewidth = 0.5, alpha = 0.8)
    CairoMakie.scatter!(ax2, dsi_c1, depths, color = point_colors, markersize = 10, strokecolor = :black, strokewidth = 0.5, alpha = 0.8)

    # Clean data for trendlines
    v_osi = .!isnan.(m_osi) .& .!isnan.(sd_osi)
    v_dsi = .!isnan.(m_dsi) .& .!isnan.(sd_dsi)

    # --- Plotting the SD "Envelope" ---
    
    # 1. Subtle Fill (Band)
    # We use a very low alpha (0.1) for that "slight" look
    low_pts_osi = Point2f.(m_osi[v_osi] .- sd_osi[v_osi], d_osi[v_osi])
    high_pts_osi = Point2f.(m_osi[v_osi] .+ sd_osi[v_osi], d_osi[v_osi])

    # Clean the data into Points for ax2 (DSI)
    low_pts_dsi = Point2f.(m_dsi[v_dsi] .- sd_dsi[v_dsi], d_dsi[v_dsi])
    high_pts_dsi = Point2f.(m_dsi[v_dsi] .+ sd_dsi[v_dsi], d_dsi[v_dsi])

    # Plot the bands using the point pairs
    CairoMakie.band!(ax1, low_pts_osi, high_pts_osi, color = (:black, 0.1))
    CairoMakie.band!(ax2, low_pts_dsi, high_pts_dsi, color = (:black, 0.1))

    # 2. Outer SD Lines (The edges of the envelope)
    # Thinner lines to define the boundary of the SD
    line_style = (color = (:black, 0.3), linewidth = 0.8)
    
    CairoMakie.lines!(ax1, m_osi[v_osi] .- sd_osi[v_osi], d_osi[v_osi]; line_style...)
    CairoMakie.lines!(ax1, m_osi[v_osi] .+ sd_osi[v_osi], d_osi[v_osi]; line_style...)
    
    CairoMakie.lines!(ax2, m_dsi[v_dsi] .- sd_dsi[v_dsi], d_dsi[v_dsi]; line_style...)
    CairoMakie.lines!(ax2, m_dsi[v_dsi] .+ sd_dsi[v_dsi], d_dsi[v_dsi]; line_style...)

    # 3. Main Trend lines (The center)
    CairoMakie.lines!(ax1, m_osi[v_osi], d_osi[v_osi],
        color = :black,
        linewidth = 3
    )

    CairoMakie.lines!(ax2, m_dsi[v_dsi], d_dsi[v_dsi],
        color = :black,
        linewidth = 3
    )

    # Alpha/Beta border
    CairoMakie.hlines!(ax1, [0.619], color = :black, linestyle = :dash)
    CairoMakie.hlines!(ax2, [0.619], color = :black, linestyle = :dash)

    CairoMakie.xlims!(ax1, 0, 1); CairoMakie.xlims!(ax2, 0, 1)
    CairoMakie.ylims!(ax1, 0.71, 0.523); CairoMakie.ylims!(ax2, 0.71, 0.523)
    CairoMakie.colgap!(fig.layout, 15)
    
    CairoMakie.display(fig)
end
begin
    osi_diffs = Float64[]
    dsi_diffs = Float64[]
    depths = Float64[]
    point_colors = RGBAf[]

    for row in eachrow(df_4C)
        # Check for required data
        if !ismissing(row.osi) && !ismissing(row.dsi) && !ismissing(row.unitaligndepth) && !ismissing(row.psth_f0s)
            
            # --- 1. Color 1 Metrics (Preferred SF) ---
            pref_sf_c1 = row.psth_prefstim[1][2]
            osi_c1 = row.osi[1][pref_sf_c1]
            dsi_c1 = row.dsi[1][pref_sf_c1]

            # --- 2. Colors 2 & 3 Metrics (Best shared SF) ---
            # Get preferred orientation from Color 1
            o, _ = Tuple(row.psth_prefstim[1])
            sfs = 1:size(row.psth_f0s[2], 2) # Assuming index range for SFs

            # Extract mean F0 values across trials for L (c=2) and M (c=3) 
            l_f1_tuning = [mean(row.psth_f0s[2][o, s_idx]) for s_idx in sfs]
            m_f1_tuning = [mean(row.psth_f0s[3][o, s_idx]) for s_idx in sfs]

            # Find SF that maximizes the minimum F1 between L and M
            min_f1s = min.(l_f1_tuning, m_f1_tuning)
            best_sf_idx = argmax(min_f1s)

            # Average OSI/DSI for colors 2 and 3 at this specific SF
            osi_c23 = (row.osi[2][best_sf_idx] + row.osi[3][best_sf_idx]) / 2
            dsi_c23 = (row.dsi[2][best_sf_idx] + row.dsi[3][best_sf_idx]) / 2

            # --- 3. Store Differences ---
            push!(osi_diffs, osi_c1 - osi_c23)
            push!(dsi_diffs, dsi_c1 - dsi_c23)
            push!(depths, row.unitaligndepth)

            # Keep existing color logic based on responsiveness
            resp = row.dg_responsive
            if resp == [true, true, true, true]
                push!(point_colors, parse(RGBAf, :black))
            elseif resp[1] == true
                push!(point_colors, parse(RGBAf, :skyblue))
            else
                push!(point_colors, RGBAf(0.8, 0.8, 0.8, 0.5)) # Light gray for others
            end
        end
    end

    # Trendline helper function
    function get_depth_trend(d, v; window=0.04)
        p = sortperm(d)
        d_s, v_s = d[p], v[p]
        m, sd = similar(v_s), similar(v_s)

        for i in eachindex(d_s)
            idx = findall(x -> abs(x - d_s[i]) <= window/2, d_s)
            if length(idx) > 2
                m[i] = mean(v_s[idx])
                sd[i] = std(v_s[idx])
            else
                m[i], sd[i] = NaN, NaN
            end
        end
        return d_s, m, sd
    end

    d_osi, m_osi, sd_osi = get_depth_trend(depths, osi_diffs)
    d_dsi, m_dsi, sd_dsi = get_depth_trend(depths, dsi_diffs)

    # Figure Setup
    fig = CairoMakie.Figure(resolution = (600, 600))
    ax1 = CairoMakie.Axis(fig[1, 1], title = "Δ OSI", xlabel = "Δ OSI", ylabel = "Aligned Depth")
    ax2 = CairoMakie.Axis(fig[1, 2], title = "Δ DSI", xlabel = "Δ DSI")
    CairoMakie.hideydecorations!(ax2, grid = false, ticks = false)

    # Plot zero reference lines
    CairoMakie.vlines!(ax1, [0], color = :gray, linestyle = :dot)
    CairoMakie.vlines!(ax2, [0], color = :gray, linestyle = :dot)

    # Scatter points
    CairoMakie.scatter!(ax1, osi_diffs, depths, color = point_colors, markersize = 8, strokecolor = :black, strokewidth = 0.5)
    CairoMakie.scatter!(ax2, dsi_diffs, depths, color = point_colors, markersize = 8, strokecolor = :black, strokewidth = 0.5)

    # Plot Trendlines and SD Bands
    for (ax, d, m, sd) in [(ax1, d_osi, m_osi, sd_osi), (ax2, d_dsi, m_dsi, sd_dsi)]
        v = .!isnan.(m)
        
        # Band
        low_pts = Point2f.(m[v] .- sd[v], d[v])
        high_pts = Point2f.(m[v] .+ sd[v], d[v])
        CairoMakie.band!(ax, low_pts, high_pts, color = (:black, 0.15))

        # SD Edges
        CairoMakie.lines!(ax, m[v] .- sd[v], d[v], color = (:black, 0.3), linewidth = 0.8)
        CairoMakie.lines!(ax, m[v] .+ sd[v], d[v], color = (:black, 0.3), linewidth = 0.8)

        # Mean Line
        CairoMakie.lines!(ax, m[v], d[v], color = :black, linewidth = 3)
    end

    # Layer markers/formatting
    CairoMakie.hlines!(ax1, [0.619], color = :black, linestyle = :dash, alpha=0.8)
    CairoMakie.hlines!(ax2, [0.619], color = :black, linestyle = :dash, alpha=0.8)

    # Automatic X-lims as requested; Fixed Y-lims for depth
    CairoMakie.ylims!(ax1, 0.71, 0.523)
    CairoMakie.ylims!(ax2, 0.71, 0.523)
    
    CairoMakie.colgap!(fig.layout, 15)
    CairoMakie.display(fig)
end

# Sort and print top 10
top_alpha = first(sort(df_alpha, :lm_phase_diff, rev=true), 15)

println("--- Top 4Cα Phase Difference Units ---")
display(top_alpha[:, [:id, :unitaligndepth, :lm_phase_diff]])


#### CONE OPPONENCY PLOTS 4-29 ####

threshold_co = 0.2 # threshold for L, M overlap with Achromatic
# L vs M cone overlap by layer (scatter + 2 histograms)
begin
    # 1. Configuration & Data Extraction
    color_4ca = :skyblue3
    color_4cb = ColorMaps["lms_mccliso"].colors[end]
    
    # Filter and extract data by layer
    rows_alpha = filter(row -> row.layer == "4Cα", df_4C)
    rows_beta  = filter(row -> row.layer == "4Cβ", df_4C)

    xa_raw = [row.cone_cont[2] for row in eachrow(rows_alpha)]
    ya_raw = [row.cone_cont[3] for row in eachrow(rows_alpha)]
    xb_raw = [row.cone_cont[2] for row in eachrow(rows_beta)]
    yb_raw = [row.cone_cont[3] for row in eachrow(rows_beta)]

    # Clean NaNs for histograms
    xa_clean = replace(xa_raw, NaN => 0.0)
    ya_clean = replace(ya_raw, NaN => 0.0)
    xb_clean = replace(xb_raw, NaN => 0.0)
    yb_clean = replace(yb_raw, NaN => 0.0)

    # 2. Figure Setup
    fig = CairoMakie.Figure(size = (900, 950))

    ax_main = CairoMakie.Axis(fig[1, 2],
        title = "L, M Cone Overlap with Ach. STA, by Layer",
        titlesize = 25, aspect = 1,
        xticklabelsvisible = false, yticklabelsvisible = false
    )

    ax_hist_y = CairoMakie.Axis(fig[1, 1], ylabel = "M-cone overlap",
        ylabelsize = 20, yticklabelsize = 20, width = 140)

    ax_hist_x = CairoMakie.Axis(fig[2, 2], xlabel = "L-cone overlap",
        xlabelsize = 20, xticklabelsize = 20, height = 140)

    CairoMakie.linkxaxes!(ax_main, ax_hist_x)
    CairoMakie.linkyaxes!(ax_main, ax_hist_y)

    # 3. Plot Scatter Data (Separated by Layer)
    CairoMakie.scatter!(ax_main, xa_raw, ya_raw, 
        color = (color_4ca, 0.9), label = "4Cα",
        markersize = 16, strokewidth = 0.5, strokecolor = :black)
        
    CairoMakie.scatter!(ax_main, xb_raw, yb_raw, 
        color = (color_4cb, 0.9), label = "4Cβ",
        markersize = 16, strokewidth = 0.5, strokecolor = :black)

    # 4. Plot Marginal Histograms (Layered)
    bins_cfg = 0.0:0.05:1.0
    
    # X-axis (Bottom)
    CairoMakie.hist!(ax_hist_x, xa_clean, bins = bins_cfg, color = (color_4ca, 0.6))
    CairoMakie.hist!(ax_hist_x, xb_clean, bins = bins_cfg, color = (color_4cb, 0.6))

    # Y-axis (Left, flipped)
    CairoMakie.hist!(ax_hist_y, ya_clean, bins = bins_cfg, direction = :x, color = (color_4ca, 0.6))
    CairoMakie.hist!(ax_hist_y, yb_clean, bins = bins_cfg, direction = :x, color = (color_4cb, 0.6))

    # 5. Thresholds & Decor
    CairoMakie.lines!(ax_main, [percent_cutoff, 1.1], [percent_cutoff, percent_cutoff], 
        color = :black, linestyle = :dot, linewidth = 3)
    CairoMakie.lines!(ax_main, [percent_cutoff, percent_cutoff], [percent_cutoff, 1.1], 
        color = :black, linestyle = :dot, linewidth = 3)

    # 6. Annotations & Legend
    # Calculate NaN counts for both layers
    nan_alpha = sum(isnan(x) || isnan(y) for (x, y) in zip(xa_raw, ya_raw))
    nan_beta  = sum(isnan(x) || isnan(y) for (x, y) in zip(xb_raw, yb_raw))

    CairoMakie.Legend(fig[2, 1], ax_main, "Layer", framevisible = false, titlesize = 20, labelsize = 18)

    CairoMakie.text!(ax_main, "𝘕𝘰 𝘖𝘷𝘦𝘳𝘭𝘢𝘱 (α, β): $nan_alpha, $nan_beta", 
        position = (0.98, 0.98), space = :relative, 
        align = (:right, :top), color = :red, fontsize = 18)

    # Clean up layout
    CairoMakie.ylims!(ax_hist_y, low = 0, high = 1.05)
    CairoMakie.xlims!(ax_hist_x, low = 0, high = 1.05)
    CairoMakie.limits!(ax_main, 0, 1.05, 0, 1.05)
    
    CairoMakie.colgap!(fig.layout, 15)
    CairoMakie.rowgap!(fig.layout, 15)

    CairoMakie.display(fig)
end

# L and M Spatial overlap with each other: side-by-side histogram
begin

    df_no_nan = filter(row -> 
        (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
        (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co), 
        df_4C)
        
    edges = 0.0:0.1:1.0 # Adjusted step slightly for better visibility at 0.05
    centers = edges[1:end-1] .+ step(edges)/2

    # 1. Filter by layer
    df_4ca = filter(row -> row.layer == "4Cα", df_no_nan)
    df_4cb = filter(row -> row.layer == "4Cβ", df_no_nan)

    # 2. Bin data
    # We keep the edges wide enough to catch data, but we will limit the Axis view
    h_4ca_val = fit(Histogram, df_4ca.l_m_selfoverlap, edges, closed=:right).weights
    h_4cb_val = fit(Histogram, df_4cb.l_m_selfoverlap, edges, closed=:right).weights
    
    # Include absolute zeros
    h_4ca_val[1] += count(==(0.0), df_4ca.l_m_selfoverlap)
    h_4cb_val[1] += count(==(0.0), df_4cb.l_m_selfoverlap)

    # 3. Create Figure
    fig1 = CairoMakie.Figure(size = (850, 600))
    ax1 = CairoMakie.Axis(fig1[1, 1],
        title = "L & M Spatial Overlap Proportion",
        xlabel = "Self-Overlap: (L ∩ M) / (L ∪ M)",
        ylabel = "Unit Count",
        titlesize = 20,
        xticks = 0:0.1:0.8
    )

    # Set limits requested: 0 to 0.8
    CairoMakie.xlims!(ax1, -0.02, 0.8)
    CairoMakie.ylims!(ax1, -0.05, 30)

   #CairoMakie.lines!(ax1, [0.4, 0.4], [0, 23], color = :black, linestyle = :dash, linewidth = 2)

    all_heights = vcat(h_4ca_val, h_4cb_val)
    all_centers = vcat(centers, centers)
    groups = vcat(fill(1, length(centers)), fill(2, length(centers)))

    # 4. Plot with grouping space
    CairoMakie.barplot!(ax1, all_centers, all_heights,
        dodge = groups,
        color = groups,
        colormap = palette,
        strokewidth = 0.5, 
        strokecolor = :black,
        gap = 0.4,          # Increase gap to put more space between bin groups
        dodge_gap = 0.1    # Minimal gap between the alpha and beta bars themselves
    )

    CairoMakie.Legend(fig1[1, 2], [PolyElement(color = c) for c in palette], ["4Cα", "4Cβ"], "Layer")
    display(fig1)
end

# co_idx_1 is anti-overlap / total overlap WITHIN achromatic Sig. Region.
# --- Plot 2: co_idx_1 for units above threshold ---
overlap_threshold = 0.0
begin

    edges = 0.0:0.1:1.05 # Adjusted step slightly for better visibility at 0.05
    centers = edges[1:end-1] .+ step(edges)/2

    # 1. Filter df_no_nan by the overlap threshold
    df_sig_ovlp = filter(row -> row.l_m_selfoverlap > overlap_threshold, df_no_nan)

    # 2. Split by layer
    df_4ca_co = filter(row -> row.layer == "4Cα", df_sig_ovlp)
    df_4cb_co = filter(row -> row.layer == "4Cβ", df_sig_ovlp)

    # 3. Bin co_idx_1
    h_4ca_co = fit(Histogram, df_4ca_co.co_idx_1, edges, closed=:right).weights
    h_4cb_co = fit(Histogram, df_4cb_co.co_idx_1, edges, closed=:right).weights
    
    # Manual zero fix
    h_4ca_co[1] += count(==(0.0), df_4ca_co.co_idx_1)
    h_4cb_co[1] += count(==(0.0), df_4cb_co.co_idx_1)

    # 4. Create Figure
    fig2 = CairoMakie.Figure(size = (850, 600))
    ax2 = CairoMakie.Axis(fig2[1, 1],
        title = "Cone Opponency Index in Overlapping Regions",
        xlabel = "Anti-L/M Proportion of Total Overlap",
        ylabel = "Unit Count",
        titlesize = 20)

    CairoMakie.ylims!(ax2, -3, 70)

    # 5. Plot Side-by-Side
    CairoMakie.barplot!(ax2, vcat(centers, centers), vcat(h_4ca_co, h_4cb_co),
        dodge = vcat(fill(1, length(centers)), fill(2, length(centers))),
        color = vcat(fill(1, length(centers)), fill(2, length(centers))),
        colormap = palette,
        strokewidth = 0.5, strokecolor = :black,
        gap = 0.4, dodge_gap = 0.2)

    CairoMakie.Legend(fig2[1, 2], [PolyElement(color = c) for c in palette], ["4Cα", "4Cβ"], "Layer")
    
    # Add annotation for N counts
    n_alpha = nrow(df_4ca_co)
    n_beta = nrow(df_4cb_co)
    # CairoMakie.text!(ax2, 0.7, 0.9, text = "N: 4Cα=$n_alpha, 4Cβ=$n_beta", space=:relative, align=(:left, :top), fontsize=20)
    
    display(fig2)

end

# co_idx_2 is cone opp outside of ovlp region
# co_idx_3 is cone opp, final & weighted

# Scatter Plot of L & M on-off ness with significant overlap, Colored by Layer
begin

    df_no_nan   = filter(row -> 
    (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
    (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co), 
    df_4C)

    # 1. Setup colors
    # Replace ColorMaps["lms_mccliso"] with your specific colormap object if needed
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]

    # 2. Create the Figure and Axis
    fig = CairoMakie.Figure(resolution = (600, 600))
    ax = CairoMakie.Axis(fig[1, 1],
        title = "STA L-Sign vs M-Sign (Significant L & M Overlap w/Achromatic)",
        titlesize = 16,
        xlabel = "L Sign",
        ylabel = "M Sign",
        limits = (-1.05, 1.05, -1.05, 1.05), # Slight buffer so markers aren't cut off
        aspect = DataAspect()
    )

    # 3. Draw the identity line (x = y)
    CairoMakie.hlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.vlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.ablines!(ax, 0, 1, linestyle = :dot, color = :black, linewidth = 1.5)

    # 4. Map colors based on layer column
    # Note: Using "4C\\alpha" to escape the backslash in the string comparison
    plot_colors = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_no_nan)]

    # 5. Scatter plot
    CairoMakie.scatter!(ax, df_no_nan.l_sign, df_no_nan.m_sign,
        color = plot_colors,
        markersize = 10,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.85
    )
    
    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12)

    CairoMakie.Legend(fig[1, 2], 
        [elem_alpha, elem_beta], 
        ["4Cα", "4Cβ"],
        framevisible = false,
        title = "Layer"
    )

    fig # Return the figure to display in a notebook or IDE
end

# Scatter Plot of L & M on-off ness with significant overlap, Colored by co_idx_2
begin
    # 1. Filter data
    df_no_nan = filter(row -> 
        (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
        (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co) &&
        !ismissing(row.co_idx_2), 
        df_4C)

    # 2. Figure and Axis Setup
    fig = CairoMakie.Figure(size = (750, 600))
    ax = CairoMakie.Axis(fig[1, 1],
        title = "STA L-Sign vs M-Sign",
        subtitle = "Colored by: |L-M| / 2",
        titlesize = 18,
        xlabel = "L Sign",
        ylabel = "M Sign",
        limits = (-1.1, 1.1, -1.1, 1.1),
        aspect = DataAspect()
    )

    # 3. Reference Lines
    CairoMakie.hlines!(ax, [0], color = :black, linewidth = 0.8)
    CairoMakie.vlines!(ax, [0], color = :black, linewidth = 0.8)
    # Identity line (Same sign)
    CairoMakie.ablines!(ax, 0, 1, linestyle = :dot, color = :gray40, linewidth = 1.5)
    # Anti-identity line (Opposite sign)
    CairoMakie.ablines!(ax, 0, -1, linestyle = :dot, color = :gray40, linewidth = 1.5)

    # 4. Scatter Plot with Continuous Color Mapping
    # Using a diverging colormap (Red-Blue) is standard for -1 to 1 scales
    color_vec = Float64.(df_no_nan.co_idx_2)

    sc = CairoMakie.scatter!(ax, df_no_nan.l_sign, df_no_nan.m_sign,
        color = color_vec,           # Pass the concrete Float64 vector here
        colorrange = (0, 1.0), 
        colormap = :RdBu,
        markersize = 12,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.9
    )
    # 5. Add Colorbar
    CairoMakie.Colorbar(fig[1, 2], sc, 
        label = "Cone Opponency Index",
        labelsize = 16,
        width = 15,
        ticks = -1:0.5:1
    )

    # # 6. Annotation for quadrant meaning
    # CairoMakie.text!(ax, -0.95, 0.95, text="Opponent", space=:data, align=(:left, :top), fontsize=12)
    # CairoMakie.text!(ax, 0.95, 0.95, text="Non-Opponent", space=:data, align=(:right, :top), fontsize=12)

    fig
end

begin
    # 1. Setup Colors and Parameters
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    
    # Applying your specific filter
    df_plot = filter(row -> 
        (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
        (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co) &&
        !ismissing(row.co_idx_2) &&
        row.layer in ["4Cα", "4Cβ"], 
        df_4C)

    # Define Y-axis columns and their labels
    y_indices = [:co_idx_1, :co_idx_2, :co_idx_3]
    y_labels = [
        "CO. in Overlapping Regions", 
        "CO. in Non-Overlapping Regions", 
        "Combined CO. Index"
    ]

    # 2. Create Figure
    fig = CairoMakie.Figure(size = (1400, 500))

    # Loop to create subplots side-by-side
    for (i, y_col) in enumerate(y_indices)
        if i == 1
        ax = CairoMakie.Axis(fig[1, i],
            title = y_labels[i],
            xlabel = "Proportion of L/M Overlapping",
            ylabel = "Cone Opponency Index",
            titlesize = 20,
            xlabelsize = 18,
            ylabelsize = 20,
            limits = (0, 1.05, nothing, nothing) # Scale X from 0 to 1
        )
        else
            ax = CairoMakie.Axis(fig[1, i],
            title = y_labels[i],
            xlabel = "Proportion of L/M Overlapping",
            titlesize = 20,
            xlabelsize = 18,
            ylabelsize = 20,
            limits = (0, 1.05, nothing, nothing) # Scale X from 0 to 1
        )
        end

        # Plot each layer separately for the legend
        for (layer, col) in [("4Cα", color_alpha), ("4Cβ", color_beta)]
            layer_df = filter(r -> r.layer == layer, df_plot)
            
            # CALCULATE X PROPORTION: (Overlap) / (Overlap + Non-Overlap)
            x_data = [row.size_LMovlp / (row.size_LMovlp + row.size_nonLMovlp) for row in eachrow(layer_df)]
            y_data = [getproperty(r, y_col) for r in eachrow(layer_df)]
            
            # Mask out NaNs (e.g., if denominator was 0) and missings
            mask = .!ismissing.(y_data) .&& .!isnan.(y_data) .&& .!isnan.(x_data)
            
            CairoMakie.scatter!(ax, x_data[mask], Float64.(y_data[mask]),
                color = (col, 0.7),
                markersize = 12,
                strokewidth = 0.6,
                strokecolor = :black,
                label = layer
            )
            CairoMakie.xlims!(ax, -0.05, 0.7)
        end

        if i == 1
            CairoMakie.Legend(fig[1, i], ax, "Layer", 
                halign = :right, valign = :top, 
                tellwidth = false, tellheight = false,
                margin = (10, 10, 10, 10),
                framevisible = false)
        end
    end

    CairoMakie.colgap!(fig.layout, 40)
    CairoMakie.display(fig)
end


df_plot = filter(row -> 
        (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
        (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co) &&
        !ismissing(row.co_idx_2) &&
        row.layer in ["4Cα", "4Cβ"], 
        df_4C)

get_prop(r) = r.size_LMovlp / (r.size_LMovlp + r.size_nonLMovlp)
props = [get_prop(r) for r in eachrow(df_plot)]
top_20_idx = partialsortperm(props, 1:20, rev=true)
df_top_20 = df_plot[top_20_idx, :]

# 3. Print summary table
println("--- Top 20 Units by Overlap Proportion ---")
for (i, r) in enumerate(eachrow(df_top_20))
    p = round(get_prop(r), digits=3)
    println("$i. $(r.id) | $(r.layer) | Ovlp: $p | idxs: $(round(r.co_idx_1, digits=2)), $(round(r.co_idx_2, digits=2)), $(round(r.co_idx_3, digits=2))")
end



# Scatter Plot of L & M on-off ness
begin

    # 1. Setup colors
    # Replace ColorMaps["lms_mccliso"] with your specific colormap object if needed
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]

    # 2. Create the Figure and Axis
    fig = CairoMakie.Figure(resolution = (600, 600))
    ax = CairoMakie.Axis(fig[1, 1],
        title = "STA L-Sign vs M-Sign (All Units)",
        titlesize = 16,
        xlabel = "L Sign",
        ylabel = "M Sign",
        limits = (-1.05, 1.05, -1.05, 1.05), # Slight buffer so markers aren't cut off
        aspect = DataAspect()
    )

    # 3. Draw the identity line (x = y)
    CairoMakie.hlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.vlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.ablines!(ax, 0, 1, linestyle = :dot, color = :black, linewidth = 1.5)

    # 4. Map colors based on layer column
    # Note: Using "4C\\alpha" to escape the backslash in the string comparison
    plot_colors = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_4C)]

    # 5. Scatter plot
    CairoMakie.scatter!(ax, df_4C.l_sign, df_4C.m_sign,
        color = plot_colors,
        markersize = 10,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.85
    )
    
    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12)

    CairoMakie.Legend(fig[1, 2], 
        [elem_alpha, elem_beta], 
        ["4Cα", "4Cβ"],
        framevisible = false,
        title = "Layer"
    )

    fig # Return the figure to display in a notebook or IDE
end

# Scatter Plot of L & M on-off ness with significant overlap
begin

    df_no_nan   = filter(row -> 
    (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
    (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co), 
    df_4C)

    # 1. Setup colors
    # Replace ColorMaps["lms_mccliso"] with your specific colormap object if needed
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]

    # 2. Create the Figure and Axis
    fig = CairoMakie.Figure(resolution = (600, 600))
    ax = CairoMakie.Axis(fig[1, 1],
        title = "STA L-Sign vs M-Sign (Significant L & M Overlap w/Achromatic)",
        titlesize = 16,
        xlabel = "L Sign",
        ylabel = "M Sign",
        limits = (-1.05, 1.05, -1.05, 1.05), # Slight buffer so markers aren't cut off
        aspect = DataAspect()
    )

    # 3. Draw the identity line (x = y)
    CairoMakie.hlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.vlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.ablines!(ax, 0, 1, linestyle = :dot, color = :black, linewidth = 1.5)

    # 4. Map colors based on layer column
    # Note: Using "4C\\alpha" to escape the backslash in the string comparison
    plot_colors = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_no_nan)]

    # 5. Scatter plot
    CairoMakie.scatter!(ax, df_no_nan.l_sign, df_no_nan.m_sign,
        color = plot_colors,
        markersize = 10,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.85
    )
    
    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12)

    CairoMakie.Legend(fig[1, 2], 
        [elem_alpha, elem_beta], 
        ["4Cα", "4Cβ"],
        framevisible = false,
        title = "Layer"
    )

    fig # Return the figure to display in a notebook or IDE
end

# Scatter Plot of L & M offness those without significant overlap
begin

    df_no_nan   = filter(row -> 
    (!isnan(row.cone_cont[2]) && row.cone_cont[2] < threshold_co) && 
    (!isnan(row.cone_cont[3]) && row.cone_cont[3] < threshold_co), 
    df_4C)

    # 1. Setup colors
    # Replace ColorMaps["lms_mccliso"] with your specific colormap object if needed
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]

    # 2. Create the Figure and Axis
    fig = CairoMakie.Figure(resolution = (600, 600))
    ax = CairoMakie.Axis(fig[1, 1],
        title = "STA L-Sign vs M-Sign (Significant L & M Overlap w/Achromatic)",
        titlesize = 16,
        xlabel = "L Sign",
        ylabel = "M Sign",
        limits = (-1.05, 1.05, -1.05, 1.05), # Slight buffer so markers aren't cut off
        aspect = DataAspect()
    )

    # 3. Draw the identity line (x = y)
    CairoMakie.hlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.vlines!(ax, [0], color = :black, linewidth = 1)
    CairoMakie.ablines!(ax, 0, 1, linestyle = :dot, color = :black, linewidth = 1.5)

    # 4. Map colors based on layer column
    # Note: Using "4C\\alpha" to escape the backslash in the string comparison
    plot_colors = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_no_nan)]

    # 5. Scatter plot
    CairoMakie.scatter!(ax, df_no_nan.l_sign, df_no_nan.m_sign,
        color = plot_colors,
        markersize = 10,
        strokewidth = 0.5,
        strokecolor = :white,
        alpha = 0.85
    )
    
    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12)

    CairoMakie.Legend(fig[1, 2], 
        [elem_alpha, elem_beta], 
        ["4Cα", "4Cβ"],
        framevisible = false,
        title = "Layer"
    )

    fig # Return the figure to display in a notebook or IDE
end

# Histograms of L & M on-off ness
begin
    # Parameters
    edges = 0.0:0.1:1.05
    centers = edges[1:end-1] .+ step(edges)/2
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    palette = [color_alpha, color_beta]

    # Split and Bin
    df_4ca_all = filter(row -> row.layer == "4Cα", df_4C)
    df_4cb_all = filter(row -> row.layer == "4Cβ", df_4C)

    h_4ca = fit(Histogram, df_4ca_all.co_idx_2, edges, closed=:right).weights
    h_4cb = fit(Histogram, df_4cb_all.co_idx_2, edges, closed=:right).weights
    h_4ca[1] += count(==(0.0), df_4ca_all.co_idx_2)
    h_4cb[1] += count(==(0.0), df_4cb_all.co_idx_2)

    # Plot
    fig_all = CairoMakie.Figure(size = (850, 600))
    ax_all = CairoMakie.Axis(fig_all[1, 1],
        title = "Cone Opponency Index 2 (All Units)",
        titlesize = 20,
        xlabel = "Index: |L_sign - M_sign| / 2",
        ylabel = "Unit Count",
        xticks = 0:0.2:1.0)

    CairoMakie.barplot!(ax_all, vcat(centers, centers), vcat(h_4ca, h_4cb),
        dodge = vcat(fill(1, length(centers)), fill(2, length(centers))),
        color = vcat(fill(1, length(centers)), fill(2, length(centers))),
        colormap = palette,
        strokewidth = 0.5, strokecolor = :black,
        gap = 0.4, dodge_gap = 0.2)

    CairoMakie.Legend(fig_all[1, 2], 
        [PolyElement(color = color_alpha), PolyElement(color = color_beta)], 
        ["4Cα", "4Cβ"], "Layer")
    
    n_a, n_b = nrow(df_4ca_all), nrow(df_4cb_all)
    CairoMakie.text!(ax_all, 0.6, 0.9, text = "N: 4Cα=$n_a, 4Cβ=$n_b", 
        space=:relative, align=(:left, :top), fontsize=20)
    
    display(fig_all)
end

# 2. Histogram of co_idx_2 for Significant Overlap (df_no_nan)
begin
    # Parameters (re-using edges and centers from above)
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    palette = [color_alpha, color_beta]

    # Split and Bin
    df_4ca_sig = filter(row -> row.layer == "4Cα", df_no_nan)
    df_4cb_sig = filter(row -> row.layer == "4Cβ", df_no_nan)

    h_4ca_sig = fit(Histogram, df_4ca_sig.co_idx_2, edges, closed=:right).weights
    h_4cb_sig = fit(Histogram, df_4cb_sig.co_idx_2, edges, closed=:right).weights
    h_4ca_sig[1] += count(==(0.0), df_4ca_sig.co_idx_2)
    h_4cb_sig[1] += count(==(0.0), df_4cb_sig.co_idx_2)

    # Plot
    fig_sig = CairoMakie.Figure(size = (850, 600))
    ax_sig = CairoMakie.Axis(fig_sig[1, 1],
        title = "Cone Opponency Index 2 (Significant Overlap)",
        titlesize = 20,
        xlabel = "Index: |L_sign - M_sign| / 2",
        ylabel = "Unit Count",
        xticks = 0:0.2:1.0)

    CairoMakie.barplot!(ax_sig, vcat(centers, centers), vcat(h_4ca_sig, h_4cb_sig),
        dodge = vcat(fill(1, length(centers)), fill(2, length(centers))),
        color = vcat(fill(1, length(centers)), fill(2, length(centers))),
        colormap = palette,
        strokewidth = 0.5, strokecolor = :black,
        gap = 0.4, dodge_gap = 0.2)

    CairoMakie.Legend(fig_sig[1, 2], 
        [PolyElement(color = color_alpha), PolyElement(color = color_beta)], 
        ["4Cα", "4Cβ"], "Layer")
    
    n_as, n_bs = nrow(df_4ca_sig), nrow(df_4cb_sig)
    CairoMakie.text!(ax_sig, 0.6, 0.9, text = "N: 4Cα=$n_as, 4Cβ=$n_bs", 
        space=:relative, align=(:left, :top), fontsize=20)
    
    display(fig_sig)
end

# Scatter Plot of co_idx_2 by depth for all df_4C and achromatic df_no_nan
begin
    # Figure size configuration
    fig_size = (400, 700) # Re-using template size
    
    # 1. Configure Figure
    fig_depth_all = CairoMakie.Figure(resolution = fig_size)
    ax_depth_all = CairoMakie.Axis(fig_depth_all[1, 1],
        title = "Cone Opponency vs Depth (All Units)",
        xlabel = "Cone Opponency Index 2",
        ylabel = "Aligned Depth",
        titlesize = 16,
        xticks = 0:0.2:1.0,
        yreversed = true
    )

    # 2. Map colors based on layer column
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    # Using previous scatter logic
    plot_colors = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_4C)]

    # 3. Scatter Plot
    CairoMakie.scatter!(ax_depth_all, df_4C.co_idx_2, df_4C.unitaligndepth,
        color = plot_colors, # Coloring by layer, not colorbar
        markersize = 10,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.8
    )

    # 4. Hline from template
    CairoMakie.hlines!(ax_depth_all, [0.619], color = :black, linestyle = :dash, linewidth = 1.5)
    
    # 5. Legend (manual elements since color is complex)
    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)

    CairoMakie.Legend(fig_depth_all[1, 2], 
        [elem_alpha, elem_beta], 
        ["4Cα", "4Cβ"],
        framevisible = false,
        title = "Layer"
    )

    display(fig_depth_all)
end

# 2. Scatter Plot of co_idx_2 vs Aligned Depth (Significant Overlap)
begin
    # Figure size configuration
    fig_size = (400, 700)
    
    # 1. Configure Figure
    fig_depth_sig = CairoMakie.Figure(resolution = fig_size)
    ax_depth_sig = CairoMakie.Axis(fig_depth_sig[1, 1],
        title = "Cone Opponency vs Depth (Significant Overlap)",
        xlabel = "Cone Opponency Index 2",
        ylabel = "Aligned Depth",
        titlesize = 16,
        xticks = 0:0.2:1.0,
        yreversed = true
    )

    # 2. Map colors based on layer column
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    # Using previous scatter logic
    plot_colors_sig = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_no_nan)]

    # 3. Scatter Plot
    CairoMakie.scatter!(ax_depth_sig, df_no_nan.co_idx_2, df_no_nan.unitaligndepth,
        color = plot_colors_sig,
        markersize = 10,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.8
    )

    # 4. Hline from template
    CairoMakie.hlines!(ax_depth_sig, [0.619], color = :black, linestyle = :dash, linewidth = 1.5)
    
    # 5. Legend
    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)

    CairoMakie.Legend(fig_depth_sig[1, 2], 
        [elem_alpha, elem_beta], 
        ["4Cα", "4Cβ"],
        framevisible = false,
        title = "Layer"
    )

    display(fig_depth_sig)
end

threshold_co = 0.25
df_both_nan = filter(row -> 
    (isnan(row.cone_cont[2]) || row.cone_cont[2] < threshold_co) && 
    (isnan(row.cone_cont[3]) || row.cone_cont[3] < threshold_co), 
    df_4C)
df_nan_2    = filter(row -> 
    (isnan(row.cone_cont[2]) || row.cone_cont[2] < threshold_co) && 
    (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co), 
    df_4C)
df_nan_3    = filter(row -> 
    (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
    (isnan(row.cone_cont[3]) || row.cone_cont[3] < threshold_co), 
    df_4C)
df_no_nan   = filter(row -> 
    (!isnan(row.cone_cont[2]) && row.cone_cont[2] > threshold_co) && 
    (!isnan(row.cone_cont[3]) && row.cone_cont[3] > threshold_co), 
    df_4C)

# Quick summary
total_count = nrow(df_both_nan) + nrow(df_nan_2) + nrow(df_nan_3) + nrow(df_no_nan)
println("Summary Table:")
println("Both non-sig:                  ", nrow(df_both_nan))
println("M-cone only (L NaN or < 0.25):  ", nrow(df_nan_2))
println("L-cone only (M NaN or < 0.25):  ", nrow(df_nan_3))
println("Both cones contribute :        ", nrow(df_no_nan))
println("Total Units:                   ", total_count)


# when 0.4, go from 184 units to 55 units (20 4Ca, 35 4Cb)
# Overlap CO Index Distribution - Side by Side Bar Chart
overlap_threshold = 0.4
color_4ca = :skyblue3
color_4cb = ColorMaps["lms_mccliso"].colors[end]
palette = [color_4ca, color_4cb]

# --- Plot 1: Distribution of (L and M)/(L or M) ---
begin

    edges = 0.0:0.1:1.0 # Adjusted step slightly for better visibility at 0.05
    centers = edges[1:end-1] .+ step(edges)/2

    # 1. Filter by layer
    df_4ca = filter(row -> row.layer == "4Cα", df_no_nan)
    df_4cb = filter(row -> row.layer == "4Cβ", df_no_nan)

    # 2. Bin data
    # We keep the edges wide enough to catch data, but we will limit the Axis view
    h_4ca_val = fit(Histogram, df_4ca.l_m_selfoverlap, edges, closed=:right).weights
    h_4cb_val = fit(Histogram, df_4cb.l_m_selfoverlap, edges, closed=:right).weights
    
    # Include absolute zeros
    h_4ca_val[1] += count(==(0.0), df_4ca.l_m_selfoverlap)
    h_4cb_val[1] += count(==(0.0), df_4cb.l_m_selfoverlap)

    # 3. Create Figure
    fig1 = CairoMakie.Figure(size = (850, 600))
    ax1 = CairoMakie.Axis(fig1[1, 1],
        title = "L/M Spatial Overlap",
        xlabel = "Self-Overlap: (L ∩ M) / (L ∪ M)",
        ylabel = "Unit Count",
        titlesize = 20,
        xticks = 0:0.1:0.8
    )

    # Set limits requested: 0 to 0.8
    CairoMakie.xlims!(ax1, -0.02, 0.8)
    CairoMakie.ylims!(ax1, -0.05, 30)

    #CairoMakie.lines!(ax1, [0.4, 0.4], [0, 23], color = :black, linestyle = :dash, linewidth = 2)

    all_heights = vcat(h_4ca_val, h_4cb_val)
    all_centers = vcat(centers, centers)
    groups = vcat(fill(1, length(centers)), fill(2, length(centers)))

    # 4. Plot with grouping space
    CairoMakie.barplot!(ax1, all_centers, all_heights,
        dodge = groups,
        color = groups,
        colormap = palette,
        strokewidth = 0.5, 
        strokecolor = :black,
        gap = 0.4,          # Increase gap to put more space between bin groups
        dodge_gap = 0.1    # Minimal gap between the alpha and beta bars themselves
    )

    CairoMakie.Legend(fig1[1, 2], [PolyElement(color = c) for c in palette], ["4Cα", "4Cβ"], "Layer")
    display(fig1)
end

# --- Plot 2: co_idx_1 for units above threshold ---
begin

    edges = 0.0:0.1:1.05 # Adjusted step slightly for better visibility at 0.05
    centers = edges[1:end-1] .+ step(edges)/2

    # 1. Filter df_no_nan by the overlap threshold
    df_sig_ovlp = filter(row -> row.l_m_selfoverlap > overlap_threshold, df_no_nan)

    # 2. Split by layer
    df_4ca_co = filter(row -> row.layer == "4Cα", df_sig_ovlp)
    df_4cb_co = filter(row -> row.layer == "4Cβ", df_sig_ovlp)

    # 3. Bin co_idx_1
    h_4ca_co = fit(Histogram, df_4ca_co.co_idx_1, edges, closed=:right).weights
    h_4cb_co = fit(Histogram, df_4cb_co.co_idx_1, edges, closed=:right).weights
    
    # Manual zero fix
    h_4ca_co[1] += count(==(0.0), df_4ca_co.co_idx_1)
    h_4cb_co[1] += count(==(0.0), df_4cb_co.co_idx_1)

    # 4. Create Figure
    fig2 = CairoMakie.Figure(size = (850, 600))
    ax2 = CairoMakie.Axis(fig2[1, 1],
        title = "Cone Opponency Index",
        xlabel = "Anti-L/M Overlap / Total Overlap",
        ylabel = "Unit Count",
        titlesize = 20)

    # 5. Plot Side-by-Side
    CairoMakie.barplot!(ax2, vcat(centers, centers), vcat(h_4ca_co, h_4cb_co),
        dodge = vcat(fill(1, length(centers)), fill(2, length(centers))),
        color = vcat(fill(1, length(centers)), fill(2, length(centers))),
        colormap = palette,
        strokewidth = 0.5, strokecolor = :black,
        gap = 0.4, dodge_gap = 0.2)

    CairoMakie.Legend(fig2[1, 2], [PolyElement(color = c) for c in palette], ["4Cα", "4Cβ"], "Layer")
    
    # Add annotation for N counts
    n_alpha = nrow(df_4ca_co)
    n_beta = nrow(df_4cb_co)
    CairoMakie.text!(ax2, 0.7, 0.9, text = "N: 4Cα=$n_alpha, 4Cβ=$n_beta", space=:relative, align=(:left, :top), fontsize=20)
    
    display(fig2)

end

# scatter plot by depth of overlap co ids (co_idx_1)
begin
    # 1. Configuration
    overlap_threshold = 0.4
    fig_size = (400, 700)
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]

    # 2. Filter data
    # We filter df_no_nan for units above the overlap threshold
    df_plot = filter(row -> row.l_m_selfoverlap > overlap_threshold, df_no_nan)

    # 3. Create Figure and Axis
    fig_depth_co1 = CairoMakie.Figure(resolution = fig_size)
    ax = CairoMakie.Axis(fig_depth_co1[1, 1],
        title = "Anti-Overlap Opponency vs Depth\n(Overlap > $overlap_threshold)",
        xlabel = "Anti Sign Overlap / Total LM Overlap",
        ylabel = "Aligned Depth",
        titlesize = 16,
        xticks = 0:0.2:1.0,
        yreversed = true # Flipped axis: 0 at top, depth increases downward
    )

    # 4. Map colors based on layer column
    plot_colors = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_plot)]

    # 5. Scatter Plot
    CairoMakie.scatter!(ax, df_plot.co_idx_1, df_plot.unitaligndepth,
        color = plot_colors,
        markersize = 10,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.8
    )

    # 6. Add Reference Line and Legend
    CairoMakie.hlines!(ax, [0.619], color = :black, linestyle = :dash, linewidth = 1.5)
    
    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)

    CairoMakie.Legend(fig_depth_co1[1, 2], 
        [elem_alpha, elem_beta], 
        ["4Cα", "4Cβ"],
        framevisible = false,
        title = "Layer"
    )

    display(fig_depth_co1)
end



color_alpha = :skyblue3
color_beta = ColorMaps["lms_mccliso"].colors[end]
# LM Phase diff wrt. Depth
begin
    # 1. Pre-calculate the F1/F0 ratio for the achromatic pref stim
    # We use the achromatic indices [o, s] from row.psth_prefstim[1]
    plot_df = filter(row -> !ismissing(row.lm_phase_diff) && !ismissing(row.unitaligndepth), df_4C)
    
    f1f0_values = map(eachrow(plot_df)) do row
        idx = row.psth_prefstim[1]
        # Calculate mean across the 6 trials
        m_f1 = mean(row.psth_f1s[1][idx])
        m_f0 = mean(row.psth_f0s[1][idx])
        return m_f0 > 0 ? m_f1 / m_f0 : 0.0
    end
    
    # 2. Create Figure
    f1 = CairoMakie.Figure(resolution = (400, 700))
    ax1 = CairoMakie.Axis(f1[1, 1],
        title = "L/M Phase Difference, by Depth",
        xlabel = "Phase Difference (degrees)",
        ylabel = "Aligned Depth",
        xticks = 0:45:180,
        yreversed = true
    )

    # 3. Scatter with Color Map
    sc1 = CairoMakie.scatter!(ax1, plot_df.lm_phase_diff, plot_df.unitaligndepth,
        markersize = 10,
        color = f1f0_values,
        colormap = :coolwarm,
        strokewidth = 0.5,
        strokecolor = :black,
        alpha = 0.8
    )

    CairoMakie.hlines!(ax1, [0.619], color = :black, linestyle = :dash)

    # 4. Add Colorbar
    CairoMakie.Colorbar(f1[1, 2], sc1, label = "Achromatic F1/F0 Ratio")
    
    f1 # Display
end

# L/M Phase Difference at Preferred Achromatic, colored by Passing dg_responsive
begin
    # 1. Filter rows (exclude all-false dg_responsive)
    plot_df = filter(row ->
        !ismissing(row.lm_phase_diff) &&
        !ismissing(row.unitaligndepth) &&
        !(row.dg_responsive == [false, false, false, false]),
        df_4C
    )

    # 2. Assign colors based on dg_responsive
    colors = map(eachrow(plot_df)) do row
        resp = row.dg_responsive
        ach = resp[1]
        trues = count(resp[2:4])

        if ach && (trues == 3)
            :black

        elseif ach && (trues == 2)
            :darkblue
        elseif ach && (trues == 1)
            :skyblue
        else
            # fallback (should not occur due to filtering, but safe)
            :white
        end
    end

    # 3. Create Figure
    f1 = CairoMakie.Figure(resolution = (400, 700))
    ax1 = CairoMakie.Axis(f1[1, 1],
        title = "L/M Phase Difference, by Depth",
        xlabel = "Phase Difference (degrees)",
        ylabel = "Aligned Depth",
        xticks = 0:45:180,
        yreversed = true
    )

    # 4. Scatter (categorical colors)
    CairoMakie.scatter!(ax1,
        plot_df.lm_phase_diff,
        plot_df.unitaligndepth,
        markersize = 11,
        color = colors,
        strokewidth = 0.9,
        strokecolor = :black,
        alpha = 0.8
    )

    # 5. Reference line
    CairoMakie.hlines!(ax1, [0.619], color = :black, linestyle = :dash)

    f1
end

# Heatmap of L/M Phase Difference at Preferred Achromatic, excluding FFFF in dg_responsive
begin
    using StatsPlots

    # 1. Filter rows (exclude FFFF + missings)
    plot_df = filter(row ->
        !ismissing(row.lm_phase_diff) &&
        !ismissing(row.unitaligndepth) &&
        !(row.dg_responsive == [false, false, false, false]) &&
        !(row.dg_responsive[1] == false),
        df_4C
    )

    x = plot_df.lm_phase_diff
    y = plot_df.unitaligndepth

    # 2. Explicit bins (controls full grid + zero filling)
    xbins = 0:20:180
    ybins = range(minimum(y), maximum(y), length=22)

    # 3. 2D histogram with full bin grid (zeros included)
    p = StatsPlots.histogram2d(
        x, y,
        show_empty_bins=true,
        bins = (xbins, ybins),
        yflip = true,
        xlabel = "Phase Difference (degrees)",
        ylabel = "Aligned Depth",
        title = "L-M Phase Diff vs Depth (2D Histogram)",
        color = :blues,
        titlecase=10,
        colorbar = true,
        size = (300, 550)
    )

    # 4. Flip y-axis (depth orientation)
    #StatsPlots.ylims!(p, maximum(y), minimum(y))

    # 5. Reference line
    StatsPlots.hline!([0.619], color = :black, linestyle = :dash, legend=false)

    p
end

# Side-by-side bar chart of L/M phase difference at Pref Achromatic, exclude non-achromatic responsive
begin
    using StatsBase

    # 1. Apply Exclusion Criteria from HISTOGRAM
    df_filtered = filter(row ->
        !ismissing(row.lm_phase_diff) &&
        !ismissing(row.unitaligndepth) &&
        !ismissing(row.layer) &&
        !(row.dg_responsive == [false, false, false, false]) &&
        !(row.dg_responsive[1] == false),
        df_4C
    )

    # 2. Setup Binning
    edges = 0:14:180
    centers = edges[1:end-1] .+ step(edges)/2
    
    # 3. Parameters and Palette
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    palette = [color_alpha, color_beta]

    # 4. Split by Layer and Fit Histograms
    df_4ca = filter(row -> row.layer == "4Cα", df_filtered)
    df_4cb = filter(row -> row.layer == "4Cβ", df_filtered)


    al_clean = collect(skipmissing(df_4ca.lm_phase_diff))  
    bt_clean = collect(skipmissing(df_4cb.lm_phase_diff))    
  
    ks_res = ApproximateTwoSampleKSTest(al_clean, bt_clean)
    print(ks_res)

    h_4ca = fit(Histogram, df_4ca.lm_phase_diff, edges).weights
    h_4cb = fit(Histogram, df_4cb.lm_phase_diff, edges).weights

    # 5. Plot
    fig_bar = CairoMakie.Figure(size = (850, 600))
    ax_bar = CairoMakie.Axis(fig_bar[1, 1],
        title = "L/M Phase Difference, by Layer",
        titlesize = 20,
        xlabel = "Phase Difference (degrees)",
        ylabel = "Unit Count",
        xticks = 0:30:180)

    # Side-by-side bar logic using dodge
    CairoMakie.barplot!(ax_bar, 
        vcat(centers, centers), 
        vcat(h_4ca, h_4cb),
        dodge = vcat(fill(1, length(centers)), fill(2, length(centers))),
        color = vcat(fill(1, length(centers)), fill(2, length(centers))),
        colormap = palette,
        strokewidth = 0.5, 
        strokecolor = :black,
        gap = 0.25, 
        dodge_gap = 0.08)

    # Legend
    CairoMakie.Legend(fig_bar[1, 2], 
        [PolyElement(color = color_alpha), PolyElement(color = color_beta)], 
        ["4Cα", "4Cβ"], 
        "Layer")
    
    # N-count Annotation
    n_as, n_bs = nrow(df_4ca), nrow(df_4cb)
    # CairoMakie.text!(ax_bar, 0.95, 0.95, 
    #     text = "N: 4Cα=$n_as, 4Cβ=$n_bs", 
    #     space=:relative, 
    #     align=(:right, :top), 
    #     fontsize=18)
    
    display(fig_bar)
end

begin
    # 1. Setup Data
    x_raw = df_4C.co_idx_2
    y_raw = df_4C.lm_phase_diff ./ 180
    
    # 2. Clean NaNs
    mask = coalesce.(.!(isnan.(x_raw) .| isnan.(y_raw)), false)
    x = x_raw[mask]
    y = y_raw[mask]
    n = length(x)

    # 3. Manual OLS Calculation
    slope = cov(x, y) / var(x)
    intercept = mean(y) - slope * mean(x)
    
    # R-squared
    y_pred = intercept .+ slope .* x
    r2_val = 1 - (sum((y .- y_pred).^2) / sum((y .- mean(y)).^2))
    
    # p-value calculation for slope
    # SE(slope) = sqrt( [SS_res / (n-2)] / SS_x )
    ms_res = sum((y .- y_pred).^2) / (n - 2)
    ss_x = sum((x .- mean(x)).^2)
    se_slope = sqrt(ms_res / ss_x)
    t_stat = slope / se_slope
    # Use pvalue from HypothesisTests for a t-distribution with n-2 degrees of freedom
    # Since we lack a direct TDist object without Distributions.jl, 
    # we can use the T-test property:
    p_val = pvalue(OneSampleTTest(y_pred .- y)) 

    # 4. Create Figure
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    
    fig1 = CairoMakie.Figure(resolution = (600, 600))
    ax1 = CairoMakie.Axis(fig1[1, 1],
        title = "Phase Diff vs CO Index (All Units)",
        xlabel = "Cone Opponency Index",
        ylabel = "LM Phase Difference (degrees)",
        xticks = 0:0.2:1.0,
        yticks = 0:0.2:1.0,
        limits = ((-0.05, 1.05), (-0.05, 1.05))
    )

    # 5. Scatter and Line
    plot_colors = [row.layer == "4Cα" ? color_alpha : color_beta for row in eachrow(df_4C)]
    CairoMakie.scatter!(ax1, x_raw, y_raw, color = plot_colors, markersize = 10, strokewidth = 0.5, strokecolor = :black, alpha = 0.6)
    #CairoMakie.ablines!(ax1, intercept, slope, color = :black, linewidth = 2)

    # 6. Annotation and Legend
    p_str = p_val < 0.001 ? "p < 0.001" : "p = $(round(p_val, digits=3))"
    stats_text = "Slope: $(round(slope, digits=2))\nR²: $(round(r2_val, digits=3))\n$p_str"
    #CairoMakie.text!(ax1, 0.05, 0.95, text = stats_text, space = :relative, align = (:left, :top), fontsize = 15)

    elem_alpha = MarkerElement(color = color_alpha, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)
    elem_beta = MarkerElement(color = color_beta, marker = :circle, markersize = 12, strokecolor=:black, strokewidth=0.5)
    CairoMakie.Legend(fig1[1, 2], [elem_alpha, elem_beta], ["4Cα", "4Cβ"], framevisible = false, title = "Layer")

    display(fig1)
end

#########

# Other Plots
# f1 vs f0 scatter plot (easy)
begin
    all_f0 = Float64[]
    all_f1 = Float64[]

    for row in eachrow(df_4C)
        # Skip rows with missing data
        if ismissing(row.cfpsth)
            continue
        end
        c = 1
            # Calculate the mean matrices across the 6 trials
            f1_means_mat = mean.(row.psth_f1s[c])
            f0_means_mat = mean.(row.psth_f0s[c])
            
            # Find the index of the maximum F1 response
            best_idx = argmax(f1_means_mat)
            
            # Extract the F1 and the F0 at that specific Ori/SF location
            push!(all_f1, f1_means_mat[best_idx])
            push!(all_f0, f0_means_mat[best_idx])
    end

    # 2. Plotting with CairoMakie
    f = CairoMakie.Figure(resolution = (600, 600))
    ax = CairoMakie.Axis(f[1, 1], 
        title = "F1 vs. F0 at peak F1",
        xlabel = "Mean Firing Rate (F₀)",
        ylabel = "Modulation Amplitude (F₁)",
        aspect = DataAspect()
    )

    # Scatter plot of the peak values
    CairoMakie.scatter!(ax, all_f0, all_f1, color = (:blue, 0.5), markersize = 8, label = "Units")

    # Add the Unity Line (x = y)
    # We find the maximum value to ensure the line covers the whole plot range
    limit_val = max(maximum(all_f0), maximum(all_f1))
    lines!(ax, [0, limit_val], [0, limit_val], color = :black, linestyle = :dash, label = "F₁ = F₀")

    # Adjust limits and add legend
    CairoMakie.xlims!(ax, 0, limit_val * 1.05)
    CairoMakie.ylims!(ax, 0, limit_val * 1.05)
    CairoMakie.axislegend(ax, position = :rb)   

    CairoMakie.display(f)
end


# direction and orientation selectivity vs. dept scatter plots for chosen color
begin
    color = 4
    osi_c1 = Float64[]
    dsi_c1 = Float64[]
    depths = Float64[]
    point_colors = RGBAf[]

    for row in eachrow(df_4C)
        if !ismissing(row.osi) && !ismissing(row.dsi) && !ismissing(row.unitaligndepth)
            pref_sf = row.psth_prefstim[color][2]

            push!(osi_c1, row.osi[color][pref_sf])
            push!(dsi_c1, row.dsi[color][pref_sf])
            push!(depths, row.unitaligndepth)

            resp = row.dg_responsive
            if color != 1
                if resp == [false, false, false, false]
                    push!(point_colors, RGBAf(1, 1, 1))
                elseif resp == [true, true, true, true]
                    push!(point_colors, parse(RGBAf, :black))
                elseif resp[1] == true
                    push!(point_colors, parse(RGBAf, :skyblue))
                else
                    push!(point_colors, RGBAf(1, 1, 1))
                end
            else
                if resp == [false, false, false, false]
                    push!(point_colors, RGBAf(1, 1, 1))
                elseif resp == [true, true, true, true]
                    push!(point_colors, parse(RGBAf, :black))
                elseif resp[color] == true
                    push!(point_colors, parse(RGBAf, :skyblue))
                else
                    push!(point_colors, RGBAf(1, 1, 1))
                end
            end
        end
    end

    function get_depth_trend(d, v; window=0.04)
        p = sortperm(d)
        d_s, v_s = d[p], v[p]
        m = similar(v_s)
        sd = similar(v_s)

        for i in eachindex(d_s)
            idx = findall(x -> abs(x - d_s[i]) <= window/2, d_s)
            if length(idx) > 2
                m[i] = mean(v_s[idx])
                sd[i] = std(v_s[idx])
            else
                m[i] = NaN
                sd[i] = NaN
            end
        end
        return d_s, m, sd
    end

    d_osi, m_osi, sd_osi = get_depth_trend(depths, osi_c1)
    d_dsi, m_dsi, sd_dsi = get_depth_trend(depths, dsi_c1)

    fig = CairoMakie.Figure(resolution = (500, 600))
    ax1 = CairoMakie.Axis(fig[1, 1], title = "Orientation Selectivity", xlabel = "OSI", ylabel = "Aligned Depth")
    ax2 = CairoMakie.Axis(fig[1, 2], title = "Direction Selectivity", xlabel = "DSI")
    CairoMakie.hideydecorations!(ax2, grid = false, ticks = false)

    # Scatter points
    CairoMakie.scatter!(ax1, osi_c1, depths, color = point_colors, markersize = 10, strokecolor = :black, strokewidth = 0.5, alpha = 0.8)
    CairoMakie.scatter!(ax2, dsi_c1, depths, color = point_colors, markersize = 10, strokecolor = :black, strokewidth = 0.5, alpha = 0.8)

    # Clean data for trendlines
    v_osi = .!isnan.(m_osi) .& .!isnan.(sd_osi)
    v_dsi = .!isnan.(m_dsi) .& .!isnan.(sd_dsi)

    # --- Plotting the SD "Envelope" ---
    
    # 1. Subtle Fill (Band)
    # We use a very low alpha (0.1) for that "slight" look
    low_pts_osi = Point2f.(m_osi[v_osi] .- sd_osi[v_osi], d_osi[v_osi])
    high_pts_osi = Point2f.(m_osi[v_osi] .+ sd_osi[v_osi], d_osi[v_osi])

    # Clean the data into Points for ax2 (DSI)
    low_pts_dsi = Point2f.(m_dsi[v_dsi] .- sd_dsi[v_dsi], d_dsi[v_dsi])
    high_pts_dsi = Point2f.(m_dsi[v_dsi] .+ sd_dsi[v_dsi], d_dsi[v_dsi])

    # Plot the bands using the point pairs
    CairoMakie.band!(ax1, low_pts_osi, high_pts_osi, color = (:black, 0.1))
    CairoMakie.band!(ax2, low_pts_dsi, high_pts_dsi, color = (:black, 0.1))

    # 2. Outer SD Lines (The edges of the envelope)
    # Thinner lines to define the boundary of the SD
    line_style = (color = (:black, 0.3), linewidth = 0.8)
    
    CairoMakie.lines!(ax1, m_osi[v_osi] .- sd_osi[v_osi], d_osi[v_osi]; line_style...)
    CairoMakie.lines!(ax1, m_osi[v_osi] .+ sd_osi[v_osi], d_osi[v_osi]; line_style...)
    
    CairoMakie.lines!(ax2, m_dsi[v_dsi] .- sd_dsi[v_dsi], d_dsi[v_dsi]; line_style...)
    CairoMakie.lines!(ax2, m_dsi[v_dsi] .+ sd_dsi[v_dsi], d_dsi[v_dsi]; line_style...)

    # 3. Main Trend lines (The center)
    CairoMakie.lines!(ax1, m_osi[v_osi], d_osi[v_osi],
        color = :black,
        linewidth = 3
    )

    CairoMakie.lines!(ax2, m_dsi[v_dsi], d_dsi[v_dsi],
        color = :black,
        linewidth = 3
    )

    # Alpha/Beta border
    CairoMakie.hlines!(ax1, [0.619], color = :black, linestyle = :dash)
    CairoMakie.hlines!(ax2, [0.619], color = :black, linestyle = :dash)

    CairoMakie.xlims!(ax1, 0, 1); CairoMakie.xlims!(ax2, 0, 1)
    CairoMakie.ylims!(ax1, 0.71, 0.523); CairoMakie.ylims!(ax2, 0.71, 0.523)
    CairoMakie.colgap!(fig.layout, 15)
    
    CairoMakie.display(fig)
end

# OSI and DSI difference of achromatic and Mean(L, M) vs. depth
# Plotting OSI/DSI Differences (C1 - [C2,C3]) vs Depth
begin
    osi_diffs = Float64[]
    dsi_diffs = Float64[]
    depths = Float64[]
    point_colors = RGBAf[]

    for row in eachrow(df_4C)
        # Check for required data
        if !ismissing(row.osi) && !ismissing(row.dsi) && !ismissing(row.unitaligndepth) && !ismissing(row.psth_f0s)
            
            # --- 1. Color 1 Metrics (Preferred SF) ---
            pref_sf_c1 = row.psth_prefstim[1][2]
            osi_c1 = row.osi[1][pref_sf_c1]
            dsi_c1 = row.dsi[1][pref_sf_c1]

            # --- 2. Colors 2 & 3 Metrics (Best shared SF) ---
            # Get preferred orientation from Color 1
            o, _ = Tuple(row.psth_prefstim[1])
            sfs = 1:size(row.psth_f0s[2], 2) # Assuming index range for SFs

            # Extract mean F0 values across trials for L (c=2) and M (c=3) 
            l_f1_tuning = [mean(row.psth_f0s[2][o, s_idx]) for s_idx in sfs]
            m_f1_tuning = [mean(row.psth_f0s[3][o, s_idx]) for s_idx in sfs]

            # Find SF that maximizes the minimum F1 between L and M
            min_f1s = min.(l_f1_tuning, m_f1_tuning)
            best_sf_idx = argmax(min_f1s)

            # Average OSI/DSI for colors 2 and 3 at this specific SF
            osi_c23 = (row.osi[2][best_sf_idx] + row.osi[3][best_sf_idx]) / 2
            dsi_c23 = (row.dsi[2][best_sf_idx] + row.dsi[3][best_sf_idx]) / 2

            # --- 3. Store Differences ---
            push!(osi_diffs, osi_c1 - osi_c23)
            push!(dsi_diffs, dsi_c1 - dsi_c23)
            push!(depths, row.unitaligndepth)

            # Keep existing color logic based on responsiveness
            resp = row.dg_responsive
            if resp == [true, true, true, true]
                push!(point_colors, parse(RGBAf, :black))
            elseif resp[1] == true
                push!(point_colors, parse(RGBAf, :skyblue))
            else
                push!(point_colors, RGBAf(0.8, 0.8, 0.8, 0.5)) # Light gray for others
            end
        end
    end

    # Trendline helper function
    function get_depth_trend(d, v; window=0.04)
        p = sortperm(d)
        d_s, v_s = d[p], v[p]
        m, sd = similar(v_s), similar(v_s)

        for i in eachindex(d_s)
            idx = findall(x -> abs(x - d_s[i]) <= window/2, d_s)
            if length(idx) > 2
                m[i] = mean(v_s[idx])
                sd[i] = std(v_s[idx])
            else
                m[i], sd[i] = NaN, NaN
            end
        end
        return d_s, m, sd
    end

    d_osi, m_osi, sd_osi = get_depth_trend(depths, osi_diffs)
    d_dsi, m_dsi, sd_dsi = get_depth_trend(depths, dsi_diffs)

    # Figure Setup
    fig = CairoMakie.Figure(resolution = (600, 600))
    ax1 = CairoMakie.Axis(fig[1, 1], title = "Δ OSI", xlabel = "Δ OSI", ylabel = "Aligned Depth")
    ax2 = CairoMakie.Axis(fig[1, 2], title = "Δ DSI", xlabel = "Δ DSI")
    CairoMakie.hideydecorations!(ax2, grid = false, ticks = false)

    # Plot zero reference lines
    CairoMakie.vlines!(ax1, [0], color = :gray, linestyle = :dot)
    CairoMakie.vlines!(ax2, [0], color = :gray, linestyle = :dot)

    # Scatter points
    CairoMakie.scatter!(ax1, osi_diffs, depths, color = point_colors, markersize = 8, strokecolor = :black, strokewidth = 0.5)
    CairoMakie.scatter!(ax2, dsi_diffs, depths, color = point_colors, markersize = 8, strokecolor = :black, strokewidth = 0.5)

    # Plot Trendlines and SD Bands
    for (ax, d, m, sd) in [(ax1, d_osi, m_osi, sd_osi), (ax2, d_dsi, m_dsi, sd_dsi)]
        v = .!isnan.(m)
        
        # Band
        low_pts = Point2f.(m[v] .- sd[v], d[v])
        high_pts = Point2f.(m[v] .+ sd[v], d[v])
        CairoMakie.band!(ax, low_pts, high_pts, color = (:black, 0.15))

        # SD Edges
        CairoMakie.lines!(ax, m[v] .- sd[v], d[v], color = (:black, 0.3), linewidth = 0.8)
        CairoMakie.lines!(ax, m[v] .+ sd[v], d[v], color = (:black, 0.3), linewidth = 0.8)

        # Mean Line
        CairoMakie.lines!(ax, m[v], d[v], color = :black, linewidth = 3)
    end

    # Layer markers/formatting
    CairoMakie.hlines!(ax1, [0.619], color = :black, linestyle = :dash, alpha=0.8)
    CairoMakie.hlines!(ax2, [0.619], color = :black, linestyle = :dash, alpha=0.8)

    # Automatic X-lims as requested; Fixed Y-lims for depth
    CairoMakie.ylims!(ax1, 0.71, 0.523)
    CairoMakie.ylims!(ax2, 0.71, 0.523)
    
    CairoMakie.colgap!(fig.layout, 15)
    CairoMakie.display(fig)
end

# OSI Side-by-Side Bar Chart by layer
begin
    color = 1 # achromatic
    # IF YOU USE L/M IMPLEMENT LOGIC TO FIND PREFERRED BETWEEN L/m
    # (no min/maxing going on here)
    using StatsBase

    # 1. Apply Exclusion Criteria from HISTOGRAM
    df_filtered = filter(row ->
        !ismissing(row.psth_prefstim) &&
        !ismissing(row.unitaligndepth) &&
        !ismissing(row.layer) &&
        !(row.dg_responsive == [false, false, false, false]) &&
        !(row.dg_responsive[1] == false),
        df_4C
    )

    # 2. Setup Binning
    edges = 0:0.08:1
    centers = edges[1:end-1] .+ step(edges)/2
    
    # 3. Parameters and Palette
    color_alpha = :skyblue3
    color_beta = ColorMaps["lms_mccliso"].colors[end]
    palette = [color_alpha, color_beta]

    # 4. Split by Layer and Fit Histograms
    df_4ca = filter(row -> row.layer == "4Cα", df_filtered)
    df_4cb = filter(row -> row.layer == "4Cβ", df_filtered)

    osis_4ca = [row.osi[color][row.psth_prefstim[color][2]] for row in eachrow(df_4ca)]
    osis_4cb = [row.osi[color][row.psth_prefstim[color][2]] for row in eachrow(df_4cb)]

    # comparing using non-parametric KS Test
    data_alpha = osis_4ca
    data_beta  = osis_4cb

    # 2. Perform the Two-Sample K-S Test
    ks_result = ApproximateTwoSampleKSTest(data_alpha, data_beta)

    # 3. View the results
    println(ks_result)
    p_val = pvalue(ks_result)   

    h_4ca = fit(Histogram, osis_4ca, edges).weights
    h_4cb = fit(Histogram, osis_4cb, edges).weights

    # 5. Plot
    fig_bar = CairoMakie.Figure(size = (850, 600))
    ax_bar = CairoMakie.Axis(fig_bar[1, 1],
        title = "Orientation Selectivity (CircVar) Distribution",
        titlesize = 20,
        xlabel = "Orientation Selectivity Index",
        ylabel = "Unit Count",
        xticks = 0:0.08:1)

    # Side-by-side bar logic using dodge
    CairoMakie.barplot!(ax_bar, 
        vcat(centers, centers), 
        vcat(h_4ca, h_4cb),
        dodge = vcat(fill(1, length(centers)), fill(2, length(centers))),
        color = vcat(fill(1, length(centers)), fill(2, length(centers))),
        colormap = palette,
        strokewidth = 0.5, 
        strokecolor = :black,
        gap = 0.25, 
        dodge_gap = 0.08)

    # Legend
    CairoMakie.Legend(fig_bar[1, 2], 
        [PolyElement(color = color_alpha), PolyElement(color = color_beta)], 
        ["4Cα", "4Cβ"], 
        "Layer")
    
    # N-count Annotation
    n_as, n_bs = nrow(df_4ca), nrow(df_4cb)
    CairoMakie.text!(ax_bar, 0.95, 0.95, 
        text = "N: 4Cα=$n_as, 4Cβ=$n_bs", 
        space=:relative, 
        align=(:right, :top), 
        fontsize=18)
    
    display(fig_bar)
end

# OSI Rainclouds

function add_sig_line!(ax, x1, x2, y, label; height = 0.025, label_size = 21)
    # Bracket coordinates: up, across, down
    bracket_x = [x1, x1, x2, x2]
    bracket_y = [y - height, y, y, y - height]
    
    CairoMakie.lines!(ax, bracket_x, bracket_y, color = :black, linewidth = 1.5)
    CairoMakie.text!(ax, (x1 + x2) / 2, y; 
        text = label, 
        align = (:center, :bottom), 
        fontsize = label_size, 
        offset = (0, 2))
end

begin
    # 1. Configuration
    layers = ["4Cα", "4Cβ"]
    layer_offsets = [0.0, 0.4] 
    target_colors = [1, 2, 3] # Achromatic, L, M
    color_names = ["Achromatic", "L-Cone", "M-Cone"]
    
    plot_palette = [
        RGB(0.3, 0.3, 0.3),                    # Achromatic
        ColorMaps["lms_mccliso"].colors[end], # L
        ColorMaps["lms_mccmiso"].colors[end]  # M
    ]

    plot_data = Float64[]
    category_indices = Float64[] 
    category_colors = RGBAf[]
    ks_storage = [Vector{Float64}[] for _ in 1:2] 

    # 2. Data Collection
    for (c_idx, color_val) in enumerate(target_colors)
        for (l_idx, layer_name) in enumerate(layers)
            vals = Float64[]
            for row in eachrow(df_4C)
                if row.layer == layer_name && 
                   !ismissing(row.osi) && 
                   !ismissing(row.psth_prefstim) &&
                   !(row.dg_responsive == [false, false, false, false]) &&
                   !(row.dg_responsive[1] == false)
                    
                    pref_sf = row.psth_prefstim[color_val][2]
                    push!(vals, row.osi[color_val][pref_sf])
                end
            end
            
            pos = c_idx + layer_offsets[l_idx]
            append!(plot_data, vals)
            append!(category_indices, fill(pos, length(vals)))
            append!(category_colors, fill(plot_palette[c_idx], length(vals)))
            push!(ks_storage[l_idx], vals)
        end
    end

    # 3. Plotting with Larger Labels
    fig = CairoMakie.Figure(size = (1000, 700))
    ax = CairoMakie.Axis(fig[1, 1], 
        xticks = (1.2:1:3.2, ["4Cα      4Cβ\nAchromatic", "4Cα      4Cβ\nL-Cone", "4Cα      4Cβ\nM-Cone"]),
        title = "Orientation Selectivity Index by Hue, Layer",
        ylabel = "OSI (CircVar)",
        titlesize = 28,
        xlabelsize = 24,
        ylabelsize = 24,
        xticklabelsize = 22,
        yticklabelsize = 22
    )

    CairoMakie.rainclouds!(ax, category_indices, plot_data;
        color = category_colors,
        plot_boxplots = true,
        side = :right,
        gap = 0.1,
        cloud_width = 0.3,
        markersize = 4,
        strokewidth = 0.5
    )

    # 4. Statistical Testing & Offset Significance Lines
    println("--- Kolmogorov-Smirnov Test Results ---")
    
    # Pairs to test: (layer_idx, color_a, color_b, x1, x2, y_offset_level)
    # y_offset_level determines how much to push the line up to avoid collisions
    test_pairs = [
        (1, 1, 2, 1.0, 2.0, 0), # Alpha: Achro vs L
        (1, 1, 3, 1.0, 3.0, 0.9), # Alpha: Achro vs M (Higher)
        (2, 1, 2, 1.4, 2.4, 1.8), # Beta: Achro vs L
        (2, 1, 3, 1.4, 3.4, 2.7)  # Beta: Achro vs M (Higher)
    ]

    base_y = 1.05
    step_y = 0.08 # The vertical distance between offset lines

    for (l_idx, c1, c2, x1, x2, offset_lvl) in test_pairs
        data_a = ks_storage[l_idx][c1]
        data_b = ks_storage[l_idx][c2]
        
        if !isempty(data_a) && !isempty(data_b)
            ks_res = ApproximateTwoSampleKSTest(data_a, data_b)
            p = pvalue(ks_res)
            
            @printf("Layer %s: %s vs %s | p = %.4f\n", layers[l_idx], color_names[c1], color_names[c2], p)
            
            label = p < 0.001 ? "✱✱✱" : p < 0.01 ? "✱✱" : p < 0.05 ? "✱" : "n.s."
            
            # Calculate final Y position based on offset level
            y_pos = base_y + (offset_lvl * step_y)
            add_sig_line!(ax, x1, x2, y_pos, label)
        end
    end

    # Set Y-limit high enough to accommodate the stacked brackets
    CairoMakie.ylims!(ax, -0.1, base_y + (2 * step_y) + 0.2)
    
    CairoMakie.display(fig)
end
###########

# FIGURE 1: Rainclouds of STA Size, T-tests
begin
    layers = ["4Cα", "4Cβ"]
    layer_offsets = [0.0, 0.4] # α at X.0, β at X.3
    size_colors = [
        RGB(0.3, 0.3, 0.3),
        ColorMaps["lms_mccliso"].colors[end],
        ColorMaps["lms_mccmiso"].colors[end],
        ColorMaps["lms_mccsiso"].colors[end]
    ]

    # 2. Data Containers (Force Float64 to avoid InexactError)
    plot_data = Float64[]
    category_indices = Float64[] 
    category_colors = RGBAf[]

    # 3. Data Collection
    for i in 1:4
        for (j, layer_name) in enumerate(layers)
            # Extract values
            sub_df = filter(row -> row.layer == layer_name, df_4C)
            vals = [row.sta_size[i] for row in eachrow(sub_df) if !ismissing(row.sta_size)]
            
            # Calculate Metadata
            pos = i + layer_offsets[j]
            
            # Append to vectors
            append!(plot_data, vals)
            append!(category_indices, fill(pos, length(vals)))
            append!(category_colors, fill(size_colors[i], length(vals)))
        end
    end

    # 4. Plotting
    # each pixel is (1/44.8)^2 px^2
    fig = CairoMakie.Figure(size = (1000, 600))
    ax = CairoMakie.Axis(fig[1, 1], 
        xticks = (1.15:1:4.15, ["4Cα      4Cβ\n Achromatic STA", "4Cα      4Cβ\n L-Cone STA", "4Cα      4Cβ\n M-Cone STA", "4Cα      4Cβ\n S-Cone STA"]),
        xticklabelsize = 20,
        yticklabelsize = 20,
        ylabelsize = 20,
        title = "Significant Receptive Field Area, in Pixels",
        titlesize= 25,
        ylabel = "Pixels \n 44.5 px/°",
        ylabelpadding = 20
    )
    CairoMakie.ylims!(ax, -60, 660)

    CairoMakie.rainclouds!(ax, category_indices, plot_data;
        color = category_colors,
        plot_boxplots = true,
        side = :right,
        gap = 0.05,
        cloud_width = 0.25,
        markersize = 3
    )

    bracket_y = 575 
    bracket_height = 2
    x1, x2 = 0.95, 1.4

    # 2. Draw the bracket (three segments: up, across, down)
    bracket_x = [x1, x1, x2, x2]
    bracket_y_vec = [bracket_y - bracket_height, bracket_y, bracket_y, bracket_y - bracket_height]

    CairoMakie.lines!(ax, bracket_x, bracket_y_vec, color = :black, linewidth = 1.5)

    # 3. Add the significance star
    CairoMakie.text!(ax, (x1 + x2) / 2, bracket_y; 
        text = "✱✱", 
        align = (:center, :bottom), 
        fontsize = 17,
        offset = (0, 2) # Slight nudge upward
    )


    ### L SIGNIFICANT
    bracket_y = 575 
    bracket_height = 2
    x1, x2 = 1.95, 2.4

    # 2. Draw the bracket (three segments: up, across, down)
    bracket_x = [x1, x1, x2, x2]
    bracket_y_vec = [bracket_y - bracket_height, bracket_y, bracket_y, bracket_y - bracket_height]

    CairoMakie.lines!(ax, bracket_x, bracket_y_vec, color = :black, linewidth = 1.5)

    # 3. Add the significance star
    CairoMakie.text!(ax, (x1 + x2) / 2, bracket_y; 
        text = "✱✱", 
        align = (:center, :bottom), 
        fontsize = 17,
        offset = (0, 2) # Slight nudge upward
    )


    ### M, S NOT SIGNIFICANT
    bracket_y = 575 
    bracket_height = 2
    x1, x2 = 2.95, 3.4

    # 2. Draw the bracket (three segments: up, across, down)
    bracket_x = [x1, x1, x2, x2]
    bracket_y_vec = [bracket_y - bracket_height, bracket_y, bracket_y, bracket_y - bracket_height]

    CairoMakie.lines!(ax, bracket_x, bracket_y_vec, color = :black, linewidth = 1.5)

    # 3. Add the significance star
    CairoMakie.text!(ax, (x1 + x2) / 2, bracket_y; 
        text = "𝘯.𝘴.", 
        align = (:center, :bottom), 
        fontsize = 21,
        offset = (0, 2) # Slight nudge upward
    )

    bracket_y = 575 
    bracket_height = 2
    x1, x2 = 3.95, 4.4

    # 2. Draw the bracket (three segments: up, across, down)
    bracket_x = [x1, x1, x2, x2]
    bracket_y_vec = [bracket_y - bracket_height, bracket_y, bracket_y, bracket_y - bracket_height]

    CairoMakie.lines!(ax, bracket_x, bracket_y_vec, color = :black, linewidth = 1.5)

    # 3. Add the significance star
    CairoMakie.text!(ax, (x1 + x2) / 2, bracket_y; 
        text = "𝘯.𝘴.", 
        align = (:center, :bottom), 
        fontsize = 21,
        offset = (0, 2) # Slight nudge upward
    )

    CairoMakie.display(fig)

    ## testing
    sta_types = ["Achromatic", "L-Cone", "M-Cone", "S-Cone"]

    println("--- Distributional Differences: 4Cα vs 4Cβ ---")

    for i in 1:4
        # Extract data for Alpha and Beta layers for the current STA type
        alpha_data = [row.sta_size[i] for row in eachrow(df_4C) if row.layer == "4Cα"]
        beta_data  = [row.sta_size[i] for row in eachrow(df_4C) if row.layer == "4Cβ"]
        
        # Remove any missing values just in case
        alpha_data = filter(!ismissing, alpha_data)
        beta_data  = filter(!ismissing, beta_data)

        # Perform the T-Test (Comparing 2 groups)
        t_test = EqualVarianceTTest(alpha_data, beta_data)
        
        # Perform One-Way ANOVA (Equivalent to T-test squared when only 2 groups)
        anova_test = OneWayANOVATest(alpha_data, beta_data)

        @printf("%s STA Type:\n", sta_types[i])
        #@printf("  T-Test p-value:     %.4f (t = %.2f)\n", pvalue(t_test), ttest_statistic(t_test))
        @printf("  ANOVA p-value:      %.4f \n", pvalue(anova_test))
        
        if pvalue(t_test) < 0.05
            println("  SIGNIFICANT DIFFERENCE DETECTED")
        else
            println("  No significant difference.")
        end
        #println("-" * 50)
    end
end
save_path = "/Users/andrewperun/Desktop/NeuralCircuits_2026CSHL/Figure1.png"
CairoMakie.save(save_path, fig)

#### FIGURE 2: Cone Contributions
# First Test: To consider a cone as inputting to A, the proportion of overlapping/antioverlapping with A 
# has to be > X proportion of total sig regions in 1° around achromatic center

percent_cutoff = 0.2

#### Scatter Plot: Cone contribution by L/M
begin
    # 1. Extract the data
    # We extract the x and y values directly from the dataframe
    x_data = [row.cone_cont[2] for row in eachrow(df_4C)]
    y_data = [row.cone_cont[3] for row in eachrow(df_4C)]

    # 2. Create the Figure and Axis
    fig = CairoMakie.Figure(size = (800, 700)) # Slightly taller to accommodate square aspect if desired
    ax = CairoMakie.Axis(fig[1, 1],
        title = "L vs M Cone Overlap with Achromatic STA",
        xlabel = "L-cone overlap",
        ylabel = "M-cone overlap",
        titlesize = 25,
        xlabelsize = 20,
        ylabelsize = 20,
        xticklabelsize = 20,
        yticklabelsize = 20,
        aspect = 1 # Keeps the overlap proportions visually comparable
    )

    # 3. Plot the scatter data
    # Note: CairoMakie automatically handles NaNs by not plotting them
    CairoMakie.scatter!(ax, x_data, y_data, 
        color = (:royalblue3, 0.9), # Semi-transparent black for density visibility
        markersize = 14,
        strokewidth = 0.5,
        strokecolor = :white
    )

    # 4. Add the dotted lines
    # Horizontal line: y = 0.25, from x = 0.25 to 1.0
    CairoMakie.lines!(ax, [percent_cutoff, 2], [percent_cutoff, percent_cutoff], 
        color = :black, linestyle = :dot, linewidth = 3)

    # Vertical line: x = 0.25, from y = 0.25 to 1.0
    CairoMakie.lines!(ax, [percent_cutoff, percent_cutoff], [percent_cutoff, 2], 
        color = :black, linestyle = :dot, linewidth = 3)

    # 5. Annotations
    # Calculate NaN count matching your original logic
    nan_count = sum(isnan(row.cone_cont[2]) || isnan(row.cone_cont[3]) for row in eachrow(df_4C))

    CairoMakie.text!(ax, "𝘕𝘰 𝘖𝘷𝘦𝘳𝘭𝘢𝘱: $nan_count", 
        position = (0.95, 0.99), space = :relative, 
        align = (:right, :top), color = :red,
        fontsize = 20
    )

    CairoMakie.text!(ax, "𝘚𝘪𝘨. 𝘊𝘰𝘯𝘵𝘳𝘪𝘣𝘶𝘵𝘪𝘰𝘯: 0.2", 
        position = (0.95, 0.94), space = :relative, 
        align = (:right, :top), color = :black,
        fontsize = 20
    )

    # Set axis limits to focus on the 0-1 range
    CairoMakie.limits!(ax, 0, 1.05, 0, 1.05)

    # Save the figure
    # save_path_scatter = "/Users/andrewperun/Salk/PNGs/Cone_Opp/LM_ovlp_scatter.png"
    # CairoMakie.save(save_path_scatter, fig)

    CairoMakie.display(fig)
end

#### Scatter Plot + Density histograms: Cone Contribution by L/M
begin

    x_raw = [row.cone_cont[2] for row in eachrow(df_4C)]
    y_raw = [row.cone_cont[3] for row in eachrow(df_4C)]
    x_clean = replace(x_raw, NaN => 0.0)
    y_clean = replace(y_raw, NaN => 0.0)

    # 2. Create Figure with a Grid Layout
    fig = CairoMakie.Figure(size = (900, 900))

    # Main Scatter Plot (Top Right)
    ax_main = CairoMakie.Axis(fig[1, 2],
        title = "L vs M Cone Overlap with Achromatic STA",
        titlesize = 25,
        aspect = 1,
        xticklabelsvisible = false, # Hide labels shared with histograms
        yticklabelsvisible = false
    )

    # Y-axis Histogram (Top Left)
    ax_hist_y = CairoMakie.Axis(fig[1, 1], 
        ylabel = "M-cone overlap",
        ylabelsize = 20,
        yticklabelsize = 20,
        width = 140)

    # X-axis Histogram (Bottom Right)
    ax_hist_x = CairoMakie.Axis(fig[2, 2], 
        xlabel = "L-cone overlap",
        xlabelsize = 20,
        xticklabelsize = 20,
        height = 140)

    # Link the axes so zooming/panning stays synced
    CairoMakie.linkxaxes!(ax_main, ax_hist_x)
    CairoMakie.linkyaxes!(ax_main, ax_hist_y)

    # 3. Plot the Scatter Data
    CairoMakie.scatter!(ax_main, x_raw, y_raw, 
        color = (:royalblue3, 0.7), 
        markersize = 14,
        strokewidth = 0.5,
        strokecolor = :white
    )

    # 4. Plot Marginal Histograms
    # Horizontal histogram for X
    CairoMakie.hist!(ax_hist_x, x_clean, 
        bins = 0.0:0.05:1.0, 
        color = :royalblue3,
        strokewidth = 0.5, 
        strokecolor = :white)

    # Vertical histogram for Y (using direction = :x to flip it)
    CairoMakie.hist!(ax_hist_y, y_clean, 
        bins = 0.0:0.05:1.0, 
        direction = :x, 
        color = :royalblue3,
        strokewidth = 0.5, 
        strokecolor = :white)

    # Also ensure the histograms don't have extra padding on their 'frequency' axes
    CairoMakie.ylims!(ax_hist_y, low = 0, high = 1)
    CairoMakie.xlims!(ax_hist_x, low = 0, high = 1)

    CairoMakie.xlims!(ax_main, low = 0, high = 1)
    CairoMakie.ylims!(ax_main, low = 0, high = 1)

    # 5. Add Threshold Lines to Main Plot
    CairoMakie.lines!(ax_main, [percent_cutoff, 2.0], [percent_cutoff, percent_cutoff], 
        color = :black, linestyle = :dot, linewidth = 3)
    CairoMakie.lines!(ax_main, [percent_cutoff, percent_cutoff], [percent_cutoff, 2.0], 
        color = :black, linestyle = :dot, linewidth = 3)

    # 6. Annotations
    nan_count = sum(isnan(row.cone_cont[2]) || isnan(row.cone_cont[3]) for row in eachrow(df_4C))

    CairoMakie.text!(ax_main, "𝘕𝘰 𝘖𝘷𝘦𝘳𝘭𝘢𝘱: $nan_count", 
        position = (0.95, 0.99), space = :relative, 
        align = (:right, :top), color = :red, fontsize = 22)

    CairoMakie.text!(ax_main, "𝘚𝘪𝘨. 𝘊𝘰𝘯𝘵𝘳𝘪𝘣𝘶𝘵𝘪𝘰𝘯: $(percent_cutoff)", 
        position = (0.95, 0.93), space = :relative, 
        align = (:right, :top), color = :black, fontsize = 22)

    # Set limits and clean up layout
    CairoMakie.limits!(ax_main, 0, 1.05, 0, 1.05)
    CairoMakie.colgap!(fig.layout, 10)
    CairoMakie.rowgap!(fig.layout, 10)

    # 7. Save and Display
    # save_path_scatter = "/Users/andrewperun/Salk/PNGs/Cone_Opp/LM_ovlp_scatter_hist.png"
    # CairoMakie.save(save_path_scatter, fig)
    CairoMakie.display(fig)

end


#### FIGURE 3: L, M overlaps as proportion of total L or M significant region
# Histogram, using only units with both cone contributions ## df_no_nan
# in achromatic significant region, do L and M cone regions often overlap? 

# Separate by layer
# somehow have exactly 92 4C alpha and 92 4C beta
begin 
        
    alpha_ratios = [calc_overlap(row) for row in eachrow(df_no_nan) if row.layer == "4Cα"]
    beta_ratios  = [calc_overlap(row) for row in eachrow(df_no_nan) if row.layer == "4Cβ"]

    # Binning specifications
    edges = 0.0:0.044:0.8
    centers = edges[1:end-1] .+ step(edges)/2

    h_alpha = fit(Histogram, filter(!isnan, alpha_ratios), edges).weights
    h_beta  = fit(Histogram, filter(!isnan, beta_ratios), edges).weights

    # Combine for barplot
    all_centers = vcat(centers, centers)
    all_heights = vcat(h_alpha, h_beta)
    layer_groups = vcat(fill(1, length(centers)), fill(2, length(centers)))

    alpha_color = RGBf(0.5, 0.5, 0.5)
    beta_color  = ColorMaps["lms_mccliso"].colors[end]  # LightPink

    fig = CairoMakie.Figure(size = (1000, 900))

    # 2. Add a Super Title (Figure-level)
    # Placing it at fig[0, :] puts it above the first row of plots
    CairoMakie.Label(fig[0, 1:2], "L and M Spatial Overlap, by Sublayer", 
        fontsize = 30, 
        font = :bold, 
        padding = (0, 0, 20, 0)) # Space below the title

    # 3. Define the Grid Layout
    ax_alpha = CairoMakie.Axis(fig[1, 1], 
        title = "4Cα Units", 
        ylabel = "Unit Count",
        titlesize = 20)

    ax_beta  = CairoMakie.Axis(fig[1, 2], 
        title = "4Cβ Units", 
        #ylabel = "Unit Count",
        titlesize = 20)

    ax_comb  = CairoMakie.Axis(fig[2, 1:2], 
        title = "Combined Layer Distribution", 
        xlabel = "Proportion of Significant L 𝘢𝘯𝘥 M Sig. Region \nof L 𝘰𝘳 M Sig. Region", 
        ylabel = "Unit Count",
        titlesize = 25,
        xlabelsize = 20,
        ylabelsize = 20)

    # 4. Set X-Axis Limits to 0.8
    # Format: (xmin, xmax, ymin, ymax). Nothing (nothing) leaves Y auto-scaled.
    CairoMakie.limits!(ax_alpha, -0.02, 0.83, nothing, nothing)
    CairoMakie.limits!(ax_beta,  -0.02, 0.83, nothing, nothing)
    CairoMakie.limits!(ax_comb,  -0.02, 0.83, nothing, nothing)

    # 5. Plotting
    CairoMakie.barplot!(ax_alpha, centers, h_alpha, 
        color = alpha_color, strokewidth = 0.5, strokecolor = :black)

    CairoMakie.barplot!(ax_beta, centers, h_beta, 
        color = beta_color, strokewidth = 0.5, strokecolor = :black)

    CairoMakie.barplot!(ax_comb, all_centers, all_heights,
        stack = layer_groups,
        color = layer_groups,
        colormap = [alpha_color, beta_color],
        strokewidth = 0.5,
        strokecolor = :black
    )

    # 6. Inset Legend
    elements = [PolyElement(color = alpha_color), PolyElement(color = beta_color)]
    labels = ["4Cα", "4Cβ"]

    CairoMakie.Legend(fig[2, 1:2], elements, labels,
        labelsize = 20,
        tellwidth = false,
        tellheight = false,
        halign = :right,
        valign = :top,
        margin = (20, 20, 20, 20),
        bgcolor = (:white, 0.8)
    )


    CairoMakie.vlines!(ax_comb, [0.308],
        ymin = 0.05, 
        ymax = 0.98,
        color = :black, linestyle = :dot, linewidth = 4)


    # 7. Layout Adjustments
    CairoMakie.linkyaxes!(ax_alpha, ax_beta)
    CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.6))
    CairoMakie.display(fig)

    save_path_3 = "/Users/andrewperun/Desktop/NeuralCircuits_2026CSHL/Figure3.png"
    CairoMakie.save(save_path_3, fig)
end


#### FIGURE 4: CONE OPPONENCY Index

df_no_nan[!, :co_idx_1] = Vector{Union{Float64, Missing}}(missing, nrow(df_no_nan))

for row in eachrow(df_no_nan)

    achmask = row.sigmask[1][1] .|| row.sigmask[2][2]

    same_ovlp = (achmask .&& row.sigmask[2][1] .&& row.sigmask[3][1]) .|| (achmask .&& row.sigmask[2][2] .&& row.sigmask[3][2])
    anti_ovlp = (achmask .&& row.sigmask[2][2] .&& row.sigmask[3][1]) .|| (achmask .&& row.sigmask[2][1] .&& row.sigmask[3][2])

    abs_L = abs.(row.usta_t[2])
    abs_M = abs.(row.usta_t[3])

    #absmax = max.(abs_L, abs_M)
    absmax = (abs_L .+ abs_M) ./ 2
    same_sum = sum(absmax .* same_ovlp)
    anti_sum = sum(absmax .* anti_ovlp)
    total_sum = anti_sum + same_sum
    row.co_idx = total_sum == 0 ? 1.0 : (anti_sum / total_sum)
end

overlap_threshold = 0.4
# when 0.4, go from 184 units to 55 units (20 4Ca, 35 4Cb)
df_sig_ovlp = filter(row -> calc_overlap(row) > overlap_threshold, df_no_nan)

df_4ca_ovlp = filter(row -> row.layer == "4Cα", df_sig_ovlp)
df_4cb_ovlp = filter(row -> row.layer == "4Cβ", df_sig_ovlp)

# Overlap CO Index Distribution - Regular
begin 
        
    fig = CairoMakie.Figure(size = (600, 400))
    ax = CairoMakie.Axis(fig[1, 1], 
        title = "Distribution of Cone Opponency Index",
        xlabel = "Cone Opponency Index: Anti-L/M Overlap/ Total Overlap",
        ylabel = "Unit Count")

    CairoMakie.hist!(ax, df_sig_ovlp.co_idx_1, 
        bins = 25, 
        color = :gray80, 
        strokewidth = 1, 
        strokecolor = :black)

    CairoMakie.xlims!(ax, 0.01, 1.01)


    save_path_scatter_coidx = "/Users/andrewperun/Salk/PNGs/Cone_Opp/LM_cone_opponency_hist.png"
    CairoMakie.save(save_path_scatter_coidx, fig)

    CairoMakie.display(fig)
end


# Overlap CO Index Distribution - Stacked Bar Chart
begin
    # 1. Define Binning Parameters
    edges = 0.0:0.04:1.0
    centers = edges[1:end-1] .+ step(edges)/2

    # 2. Bin the data using :right (this captures the 1.0 values)
    # Values exactly 0.0 will technically fall outside (0.0, 0.04]
    h_4ca_struct = fit(Histogram, df_4ca_ovlp.co_idx_1, edges, closed=:right)
    h_4cb_struct = fit(Histogram, df_4cb_ovlp.co_idx_1, edges, closed=:right)

    # 3. Extract weights
    h_4ca = h_4ca_struct.weights
    h_4cb = h_4cb_struct.weights

    # 4. MANUAL FIX: Count any values that are exactly 0.0 
    # and add them to the first bin (since :right excludes the absolute 0.0)
    h_4ca[1] += count(==(0.0), df_4ca_ovlp.co_idx_1)
    h_4cb[1] += count(==(0.0), df_4cb_ovlp.co_idx_1)

    # 5. Prepare data for barplot
    all_centers = vcat(centers, centers)
    all_heights = vcat(h_4ca, h_4cb)
    groups = vcat(fill(1, length(centers)), fill(2, length(centers)))

    # 4. Create the Figure
    fig = CairoMakie.Figure(size = (800, 600))
    ax = CairoMakie.Axis(fig[1, 1],
        title = "Distribution of Cone Opponency Index",
        xlabel = "Cone Opponency Index: Anti-L/M Overlap / Total Overlap",
        ylabel = "Unit Count",
        titlesize = 22,
        xlabelsize = 18,
        ylabelsize = 18
    )

    # Define the colors requested
    color_4ca = :steelblue2
    color_4cb = ColorMaps["lms_mccliso"].colors[end]
    palette = [color_4ca, color_4cb]

    # 5. Plot Stacked Bars
    CairoMakie.barplot!(ax, all_centers, all_heights,
        stack = groups,
        color = groups,
        colormap = palette,
        strokewidth = 0.5,
        strokecolor = :black,
        gap = 0.1 # Small gap between bins for clarity
    )

    CairoMakie.xlims!(ax, -0.025, 1.025)

    # 6. Legend and Annotation
    labels = ["4Cα", "4Cβ"]
    elements = [PolyElement(color = color_4ca), PolyElement(color = color_4cb)]
    CairoMakie.Legend(fig[1, 2], elements, labels, "Layer", labelsize = 18)

    # Save and Display
    spathstacked = "/Users/andrewperun/Salk/PNGs/Cone_Opp/LM_cone_opponency_hist_stacked.png"
    CairoMakie.save(spathstacked, fig)
    CairoMakie.display(fig)
end


#Binomial distribution of CO_IDX
# 1.0 -> 11
# 0.0 -> 25
# in between: 19
# basically the same if we use the average of abs_L and abs_M, not just maximum

#### FIGURE 3.5: Examples of siginificant overlaps: use 4

### REPROCESS AG1_V1_ODR5 --- "AG1_V1_ODR5_SU591" usta_τ not correct in many others
# excluding "ms" glitch

basedir = "/Users/andrewperun/Salk/PNGs/LM_ConeOpps"
#testdf = df_4C[1:5, :]
@showprogress for row in eachrow(df_4C)

    idx = row.id
        try
            penpath = joinpath(basedir, row.siteid)
        if !isdir(penpath)
            mkdir(penpath)
        end

        #print(idx)

        parts = split(idx, "_")
        ag_part = filter(s -> startswith(s, "AG"), parts)[1]
        ag_num = ag_part[3:end]
        od_part = filter(s -> startswith(s, "OD"), parts)[1]
        od_num = od_part[4:end]
        id_part = filter(s -> startswith(s, "SU"), parts)[1]
        id_num = id_part[3:end]

        layer = row.layer
        ach_center = row.ach_center[1]

        # get square indices for plotting
        r, lo, hi = 20, 1, 91
        rs = clamp(ach_center[1] - r, lo, hi - 2r)
        cs = clamp(ach_center[2] - r, lo, hi - 2r)
        indices = (Int(rs):Int(rs + 2r), Int(cs):Int(cs + 2r))


        l_data = row.usta_t[2][indices...]; d_min, d_max = extrema(l_data)
        range_val = d_max - d_min
        zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
        custom_cmap_l = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

        offmask_l = row.usta_t_offmask[2][indices...]
        onmask_l = row.usta_t_onmask[2][indices...]
        sig_mask_l = [(offmask_l[idx] || onmask_l[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(l_data)] 
        
        fig = CairoMakie.Figure(size = (1000, 800))    


        CairoMakie.Label(fig[0, 1:6], "Unit $(id_num), Layer: $(layer)", 
            fontsize = 28, font = :bold, padding = (0, 0, 10, 0))

        fig[1, 1] = CairoMakie.GridLayout()
        fig[1, 6] = CairoMakie.GridLayout()

        ### 
        # l_time = 30 + (row.usta_τ[2] - 1) * 5
        # m_time = 30 + (row.usta_τ[3] - 1) * 5


        ax_l = CairoMakie.Axis(fig[1, 2], title = "L-Cone STA",# , $(l_time) ms", 
        titlesize = 20, aspect = 1,
        leftspinevisible = false, bottomspinevisible = false,
        rightspinevisible = false, topspinevisible = false,
        xticksvisible = false, yticksvisible = false,
        xticklabelsvisible = false, yticklabelsvisible = false)
        
        hm_l = CairoMakie.heatmap!(ax_l, l_data, colormap = custom_cmap_l)
        CairoMakie.contour!(ax_l, sig_mask_l, levels = [0.5], color = :white, linewidth = 3)

        tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
        tick_labels_l = to_sci_notation.(tick_positions_l)

        cb_l = CairoMakie.Colorbar(fig[1, 3], hm_l, 
            label = "",
            labelsize = 18, 
            width = 10,
            height = CairoMakie.Relative(0.35),
            #colormap = custom_cmap_l, # Explicitly use your custom gradient
            ticks  = (tick_positions_l, tick_labels_l)
        )

        
        ax_m = CairoMakie.Axis(fig[1, 4], title = "M-Cone STA",# , $(m_time) ms", 
        titlesize = 20, aspect = 1,
        leftspinevisible = false, bottomspinevisible = false,
        rightspinevisible = false, topspinevisible = false,
        xticksvisible = false, yticksvisible = false,
        xticklabelsvisible = false, yticklabelsvisible = false)

        m_data = row.usta_t[3][indices...]; d_min, d_max = extrema(m_data)
        range_val = d_max - d_min
        zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
        custom_cmap_m = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

        offmask_m = row.usta_t_offmask[3][indices...]
        onmask_m = row.usta_t_onmask[3][indices...]
        sig_mask_m = [(offmask_m[idx] || onmask_m[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(m_data)] 

        hm_m = CairoMakie.heatmap!(ax_m, m_data, colormap = custom_cmap_m)
        CairoMakie.contour!(ax_m, sig_mask_m, levels = [0.5], color = :white, linewidth = 3)

        tick_positions_m = [d_min * 0.9, 0.0, d_max * 0.9]
        tick_labels_m = to_sci_notation.(tick_positions_m)

        cb_m = CairoMakie.Colorbar(fig[1, 5], hm_m, 
            label = "",
            labelsize = 18, 
            width = 10,
            height = CairoMakie.Relative(0.35),
            ticks  = (tick_positions_m, tick_labels_m)
        )


        
        s_data = rand(10, 10)


        a_data = row.usta_t[1][indices...]; d_min, d_max = extrema(a_data)
        range_val = d_max - d_min
        zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
        custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

        # offmask_a = row.usta_t_offmask[1][indices...]
        # onmask_a = row.usta_t_onmask[1][indices...]

        # same region overlap

        same_ovlp = [((onmask_m[idx] && onmask_l[idx]) || (offmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

        anti_ovlp = [((offmask_m[idx] && onmask_l[idx]) || (onmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

        L_only = [((onmask_l[idx] || offmask_l[idx]) && !(onmask_m[idx] || offmask_m[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

        M_only = [((onmask_m[idx] || offmask_m[idx]) && !(onmask_l[idx] || offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

        # co = row.co_idx
        # if co < 0.05
        #     disp = "Cone Opponency Index: 0"
        # elseif co > 0.95
        #     disp = "Cone Opponency Index: 1"
        # else
        #     # Interpolation ($) is cleaner than manually calling string() and *
        #     disp = "Cone Opponency Index: $(round(co, digits=2))"
        # end

        ## [total_lm_sig, same_sign, anti_sign, only_L_or_M]
        # df_4C[!, :l_m_overlap
        # l_on_num = count([onmask_l[idx] for idx in CartesianIndices(a_data)])
        # l_off_num = count([offmask_l[idx] for idx in CartesianIndices(a_data)])
        # m_on_num = count([onmask_l[idx] for idx in CartesianIndices(a_data)])
        # m_off_num = count([offmask_l[idx] for idx in CartesianIndices(a_data)])
        
        disp = "Same Overlap: $(sum(same_ovlp))\n Anti Overlap: $(sum(anti_ovlp)) \nOnly L: $(sum(L_only))\nOnly M: $(sum(M_only))"

        ax_a_small = CairoMakie.Axis(fig[2, 1:6], 
            title = "Overlapping Regions", 
            titlesize = 25,
            # --- Additions ---
            xlabel = disp,
            xlabelsize = 23,
            #xlabelpadding = 10,
            # -----------------
            aspect = 1,
            titlegap = 10,
            leftspinevisible = false, bottomspinevisible = false,
            rightspinevisible = false, topspinevisible = false,
            xticksvisible = false, yticksvisible = false,
            xticklabelsvisible = false, yticklabelsvisible = false)

        hm_a = CairoMakie.heatmap!(ax_a_small, a_data, colormap = custom_cmap_a, alpha=0.7)


        CairoMakie.contour!(ax_a_small, L_only, levels = [0.5], color = ColorMaps["lms_mccliso"].colors[end] , linewidth = 4)
        CairoMakie.contour!(ax_a_small, M_only, levels = [0.5], color = ColorMaps["lms_mccmiso"].colors[end] , linewidth = 4)
        

        al = 0.9
        CairoMakie.contourf!(ax_a_small, L_only, 
            levels = [0.05, 1], 
            colormap = [(ColorMaps["lms_mccliso"].colors[end], al), (ColorMaps["lms_mccliso"].colors[end], al)]
        )

        CairoMakie.contourf!(ax_a_small, M_only, 
            levels = [0.05, 1], 
            colormap = [(ColorMaps["lms_mccmiso"].colors[end], al), (ColorMaps["lms_mccmiso"].colors[end], al)]
        )

        CairoMakie.contour!(ax_a_small, anti_ovlp, levels = [0.5], color = :black, linewidth = 4)
        CairoMakie.contour!(ax_a_small, same_ovlp, levels = [0.5], color = :white, linewidth = 4)

        

        CairoMakie.colgap!(fig.layout, 2, 5) 
        CairoMakie.colgap!(fig.layout, 4, 5)
        CairoMakie.colgap!(fig.layout, 3, 40)

        CairoMakie.rowgap!(fig.layout, 1, -160)
        CairoMakie.rowgap!(fig.layout, 2, -120)

        CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.4)) 
        CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(20))
        CairoMakie.colsize!(fig.layout, 5, CairoMakie.Fixed(20))

        #CairoMakie.display(fig)

        plot_name = string(layer) * "_" * idx * ".png"
        save_path_ovlp = joinpath(penpath, plot_name)
        CairoMakie.save(save_path_ovlp, fig)
    catch e
        # Get the top-most entry of the stack trace
        st = stacktrace(catch_backtrace())
        line_info = !isempty(st) ? "$(st[1].file):$(st[1].line)" : "unknown"

        @warn "Row $idx failed" ID=row.id Location=line_info
        continue
    end

end

for row in eachrow(df_4cb_ovlp)

        try

        idx = row.id
        #print(idx)

        parts = split(idx, "_")
        ag_part = filter(s -> startswith(s, "AG"), parts)[1]
        ag_num = ag_part[3:end]
        od_part = filter(s -> startswith(s, "OD"), parts)[1]
        od_num = od_part[4:end]
        id_part = filter(s -> startswith(s, "SU"), parts)[1]
        id_num = id_part[3:end]

        layer = row.layer
        ach_center = row.ach_center[1]

        # get square indices for plotting
        r, lo, hi = 20, 1, 91
        rs = clamp(ach_center[1] - r, lo, hi - 2r)
        cs = clamp(ach_center[2] - r, lo, hi - 2r)
        indices = (Int(rs):Int(rs + 2r), Int(cs):Int(cs + 2r))


        l_data = row.usta_t[2][indices...]; d_min, d_max = extrema(l_data)
        range_val = d_max - d_min
        zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
        custom_cmap_l = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

        offmask_l = row.usta_t_offmask[2][indices...]
        onmask_l = row.usta_t_onmask[2][indices...]
        sig_mask_l = [(offmask_l[idx] || onmask_l[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(l_data)] 
        
        fig = CairoMakie.Figure(size = (1000, 800))    


        CairoMakie.Label(fig[0, 1:6], "Unit $(id_num), Layer: $(layer)", 
            fontsize = 28, font = :bold, padding = (0, 0, 10, 0))

        fig[1, 1] = CairoMakie.GridLayout()
        fig[1, 6] = CairoMakie.GridLayout()

        ### 
        l_time = 30 + (row.usta_τ[2] - 1) * 5
        m_time = 30 + (row.usta_τ[3] - 1) * 5


        ax_l = CairoMakie.Axis(fig[1, 2], title = "L-Cone STA, $(l_time) ms", titlesize = 20, aspect = 1,
        leftspinevisible = false, bottomspinevisible = false,
        rightspinevisible = false, topspinevisible = false,
        xticksvisible = false, yticksvisible = false,
        xticklabelsvisible = false, yticklabelsvisible = false)
        
        hm_l = CairoMakie.heatmap!(ax_l, l_data, colormap = custom_cmap_l)
        CairoMakie.contour!(ax_l, sig_mask_l, levels = [0.5], color = :white, linewidth = 3)

        tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
        tick_labels_l = to_sci_notation.(tick_positions_l)

        cb_l = CairoMakie.Colorbar(fig[1, 3], hm_l, 
            label = "",
            labelsize = 18, 
            width = 10,
            height = CairoMakie.Relative(0.35),
            #colormap = custom_cmap_l, # Explicitly use your custom gradient
            ticks  = (tick_positions_l, tick_labels_l)
        )

        
        ax_m = CairoMakie.Axis(fig[1, 4], title = "M-Cone STA, $(m_time) ms", titlesize = 20, aspect = 1,
        leftspinevisible = false, bottomspinevisible = false,
        rightspinevisible = false, topspinevisible = false,
        xticksvisible = false, yticksvisible = false,
        xticklabelsvisible = false, yticklabelsvisible = false)

        m_data = row.usta_t[3][indices...]; d_min, d_max = extrema(m_data)
        range_val = d_max - d_min
        zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
        custom_cmap_m = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

        offmask_m = row.usta_t_offmask[3][indices...]
        onmask_m = row.usta_t_onmask[3][indices...]
        sig_mask_m = [(offmask_m[idx] || onmask_m[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(m_data)] 

        hm_m = CairoMakie.heatmap!(ax_m, m_data, colormap = custom_cmap_m)
        CairoMakie.contour!(ax_m, sig_mask_m, levels = [0.5], color = :white, linewidth = 3)

        tick_positions_m = [d_min * 0.9, 0.0, d_max * 0.9]
        tick_labels_m = to_sci_notation.(tick_positions_m)

        cb_m = CairoMakie.Colorbar(fig[1, 5], hm_m, 
            label = "",
            labelsize = 18, 
            width = 10,
            height = CairoMakie.Relative(0.35),
            ticks  = (tick_positions_m, tick_labels_m)
        )


        
        s_data = rand(10, 10)


        a_data = row.usta_t[1][indices...]; d_min, d_max = extrema(a_data)
        range_val = d_max - d_min
        zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
        custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

        # offmask_a = row.usta_t_offmask[1][indices...]
        # onmask_a = row.usta_t_onmask[1][indices...]

        # same region overlap

        same_ovlp = [((onmask_m[idx] && onmask_l[idx]) || (offmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

        anti_ovlp = [((offmask_m[idx] && onmask_l[idx]) || (onmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

        L_only = [((onmask_l[idx] || offmask_l[idx]) && !(onmask_m[idx] || offmask_m[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

        M_only = [((onmask_m[idx] || offmask_m[idx]) && !(onmask_l[idx] || offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

        co = row.co_idx
        if co < 0.05
            disp = "Cone Opponency Index: 0"
        elseif co > 0.95
            disp = "Cone Opponency Index: 1"
        else
            # Interpolation ($) is cleaner than manually calling string() and *
            disp = "Cone Opponency Index: $(round(co, digits=2))"
        end
        
        disp = "Cone Opponency Index: $(round(co, digits=2))"

        ax_a_small = CairoMakie.Axis(fig[2, 1:6], 
            title = "Overlapping Regions", 
            titlesize = 25,
            # --- Additions ---
            xlabel = disp,
            xlabelsize = 23,
            xlabelpadding = 10,
            # -----------------
            aspect = 1,
            titlegap = 10,
            leftspinevisible = false, bottomspinevisible = false,
            rightspinevisible = false, topspinevisible = false,
            xticksvisible = false, yticksvisible = false,
            xticklabelsvisible = false, yticklabelsvisible = false)

        hm_a = CairoMakie.heatmap!(ax_a_small, a_data, colormap = custom_cmap_a, alpha=0.7)


        CairoMakie.contour!(ax_a_small, L_only, levels = [0.5], color = ColorMaps["lms_mccliso"].colors[end] , linewidth = 4)
        CairoMakie.contour!(ax_a_small, M_only, levels = [0.5], color = ColorMaps["lms_mccmiso"].colors[end] , linewidth = 4)
        

        al = 0.9
        CairoMakie.contourf!(ax_a_small, L_only, 
            levels = [0.05, 1], 
            colormap = [(ColorMaps["lms_mccliso"].colors[end], al), (ColorMaps["lms_mccliso"].colors[end], al)]
        )

        CairoMakie.contourf!(ax_a_small, M_only, 
            levels = [0.05, 1], 
            colormap = [(ColorMaps["lms_mccmiso"].colors[end], al), (ColorMaps["lms_mccmiso"].colors[end], al)]
        )

        CairoMakie.contour!(ax_a_small, anti_ovlp, levels = [0.5], color = :black, linewidth = 4)
        CairoMakie.contour!(ax_a_small, same_ovlp, levels = [0.5], color = :white, linewidth = 4)

        

        CairoMakie.colgap!(fig.layout, 2, 5) 
        CairoMakie.colgap!(fig.layout, 4, 5)
        CairoMakie.colgap!(fig.layout, 3, 40)

        CairoMakie.rowgap!(fig.layout, 1, -160)
        CairoMakie.rowgap!(fig.layout, 2, -120)

        CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.4)) 
        CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(20))
        CairoMakie.colsize!(fig.layout, 5, CairoMakie.Fixed(20))

        CairoMakie.display(fig)

        save_path_ovlp = "/Users/andrewperun/Salk/PNGs/Cone_Opp/OvlpFigures_3-27/" * string(layer) * "_" * idx * ".png"
        CairoMakie.save(save_path_ovlp, fig)
    catch e
        # Get the top-most entry of the stack trace
        st = stacktrace(catch_backtrace())
        line_info = !isempty(st) ? "$(st[1].file):$(st[1].line)" : "unknown"

        @warn "Row $idx failed" ID=row.id Location=line_info
        continue
    end

end

# 4cβ HIGH OVERLAP
idx = "AG1_V1_ODL11_SU701"
row = filter(row -> row.id == idx, df_no_nan)
id = 701

begin
    indices = [30:65, 5:40]
    l_data = row.usta_t[1][2][indices...]; d_min, d_max = extrema(l_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_l = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_l = row.usta_t_offmask[1][2][indices...]
    onmask_l = row.usta_t_onmask[1][2][indices...]
    sig_mask_l = [(offmask_l[idx] || onmask_l[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(l_data)] 
    
    fig = CairoMakie.Figure(size = (1000, 800))    


    CairoMakie.Label(fig[0, 1:6], "Unit $(id), Layer: $(row.layer[1])", 
        fontsize = 28, font = :bold, padding = (0, 0, 10, 0))

    fig[1, 1] = CairoMakie.GridLayout()
    fig[1, 6] = CairoMakie.GridLayout()

    l_time = 30 + (row.usta_τ[1][2] - 1) * 5
    m_time = 30 + (row.usta_τ[1][3] - 1) * 5


    ax_l = CairoMakie.Axis(fig[1, 2], title = "L-Cone STA, $(l_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)
    
    hm_l = CairoMakie.heatmap!(ax_l, l_data, colormap = custom_cmap_l)
    CairoMakie.contour!(ax_l, sig_mask_l, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_l = to_sci_notation.(tick_positions_l)

    cb_l = CairoMakie.Colorbar(fig[1, 3], hm_l, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        #colormap = custom_cmap_l, # Explicitly use your custom gradient
        ticks  = (tick_positions_l, tick_labels_l)
    )

    
    ax_m = CairoMakie.Axis(fig[1, 4], title = "M-Cone STA, $(m_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    m_data = row.usta_t[1][3][indices...]; d_min, d_max = extrema(m_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_m = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_m = row.usta_t_offmask[1][3][indices...]
    onmask_m = row.usta_t_onmask[1][3][indices...]
    sig_mask_m = [(offmask_m[idx] || onmask_m[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(m_data)] 

    hm_m = CairoMakie.heatmap!(ax_m, m_data, colormap = custom_cmap_m)
    CairoMakie.contour!(ax_m, sig_mask_m, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_m = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_m = to_sci_notation.(tick_positions_m)

    cb_m = CairoMakie.Colorbar(fig[1, 5], hm_m, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        ticks  = (tick_positions_m, tick_labels_m)
    )


    
    s_data = rand(10, 10)


    a_data = row.usta_t[1][1][indices...]; d_min, d_max = extrema(a_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_a = row.usta_t_offmask[1][1][indices...]
    onmask_a = row.usta_t_onmask[1][1][indices...]

    # same region overlap

    same_ovlp = [((onmask_m[idx] && onmask_l[idx]) || (offmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    anti_ovlp = [((offmask_m[idx] && onmask_l[idx]) || (onmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    L_only = [((onmask_l[idx] || offmask_l[idx]) && !(onmask_m[idx] || offmask_m[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    M_only = [((onmask_m[idx] || offmask_m[idx]) && !(onmask_l[idx] || offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    

    ax_a_small = CairoMakie.Axis(fig[2, 1:6], 
    title = "Overlapping Regions", 
    titlesize = 25,
    aspect = 1,
    titlegap = 10,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    hm_a = CairoMakie.heatmap!(ax_a_small, a_data, colormap = custom_cmap_a, alpha=0.7)


    CairoMakie.contour!(ax_a_small, L_only, levels = [0.5], color = ColorMaps["lms_mccliso"].colors[end] , linewidth = 4)
    CairoMakie.contour!(ax_a_small, M_only, levels = [0.5], color = ColorMaps["lms_mccmiso"].colors[end] , linewidth = 4)
    

    al = 0.9
    CairoMakie.contourf!(ax_a_small, L_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccliso"].colors[end], al), (ColorMaps["lms_mccliso"].colors[end], al)]
    )

    CairoMakie.contourf!(ax_a_small, M_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccmiso"].colors[end], al), (ColorMaps["lms_mccmiso"].colors[end], al)]
    )

    CairoMakie.contour!(ax_a_small, anti_ovlp, levels = [0.5], color = :black, linewidth = 4)
    CairoMakie.contour!(ax_a_small, same_ovlp, levels = [0.5], color = :white, linewidth = 4)


    

    CairoMakie.text!(ax_a_small, 19, 10, 
        text = "Cone Opponency Index: 0.99", 
        fontsize = 25, 
        align = (:center, :top), 
        offset = (0, -70), # Shifts it 20 points further down
        overdraw = true )


    CairoMakie.colgap!(fig.layout, 2, 5) 
    CairoMakie.colgap!(fig.layout, 4, 5)
    CairoMakie.colgap!(fig.layout, 3, 40)

    CairoMakie.rowgap!(fig.layout, 1, -160)
    CairoMakie.rowgap!(fig.layout, 2, -120)

    CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.4)) 
    CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(20))
    CairoMakie.colsize!(fig.layout, 5, CairoMakie.Fixed(20))

    CairoMakie.display(fig)

    save_path_35_1 = "/Users/andrewperun/Desktop/NeuralCircuits_2026CSHL/Figure35_1.png"
    CairoMakie.save(save_path_35_1, fig)
    

end


idx = "AG1_V1_ODR13_SU705"
row = filter(row -> row.id == idx, df_no_nan)
id = 705


begin
    indices = [33:68, 10:45]
    l_data = row.usta_t[1][2][indices...]; d_min, d_max = extrema(l_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_l = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_l = row.usta_t_offmask[1][2][indices...]
    onmask_l = row.usta_t_onmask[1][2][indices...]
    sig_mask_l = [(offmask_l[idx] || onmask_l[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(l_data)] 
    
    fig = CairoMakie.Figure(size = (1000, 800))    


    CairoMakie.Label(fig[0, 1:6], "Unit $(id), Layer: $(row.layer[1])", 
        fontsize = 28, font = :bold, padding = (0, 0, 10, 0))

    fig[1, 1] = CairoMakie.GridLayout()
    fig[1, 6] = CairoMakie.GridLayout()

    l_time = 30 + (row.usta_τ[1][2] - 1) * 5
    m_time = 30 + (row.usta_τ[1][3] - 1) * 5


    ax_l = CairoMakie.Axis(fig[1, 2], title = "L-Cone STA, $(l_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)
    
    hm_l = CairoMakie.heatmap!(ax_l, l_data, colormap = custom_cmap_l)
    CairoMakie.contour!(ax_l, sig_mask_l, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_l = to_sci_notation.(tick_positions_l)

    cb_l = CairoMakie.Colorbar(fig[1, 3], hm_l, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        #colormap = custom_cmap_l, # Explicitly use your custom gradient
        ticks  = (tick_positions_l, tick_labels_l)
    )

    
    ax_m = CairoMakie.Axis(fig[1, 4], title = "M-Cone STA, $(m_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    m_data = row.usta_t[1][3][indices...]; d_min, d_max = extrema(m_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_m = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_m = row.usta_t_offmask[1][3][indices...]
    onmask_m = row.usta_t_onmask[1][3][indices...]
    sig_mask_m = [(offmask_m[idx] || onmask_m[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(m_data)] 

    hm_m = CairoMakie.heatmap!(ax_m, m_data, colormap = custom_cmap_m)
    CairoMakie.contour!(ax_m, sig_mask_m, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_m = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_m = to_sci_notation.(tick_positions_m)

    cb_m = CairoMakie.Colorbar(fig[1, 5], hm_m, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        ticks  = (tick_positions_m, tick_labels_m)
    )


    
    s_data = rand(10, 10)


    a_data = row.usta_t[1][1][indices...]; d_min, d_max = extrema(a_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_a = row.usta_t_offmask[1][1][indices...]
    onmask_a = row.usta_t_onmask[1][1][indices...]

    # same region overlap

    same_ovlp = [((onmask_m[idx] && onmask_l[idx]) || (offmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    anti_ovlp = [((offmask_m[idx] && onmask_l[idx]) || (onmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    L_only = [((onmask_l[idx] || offmask_l[idx]) && !(onmask_m[idx] || offmask_m[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    M_only = [((onmask_m[idx] || offmask_m[idx]) && !(onmask_l[idx] || offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    

    ax_a_small = CairoMakie.Axis(fig[2, 1:6], 
    title = "Overlapping Regions", 
    titlesize = 25,
    aspect = 1,
    titlegap = 10,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    hm_a = CairoMakie.heatmap!(ax_a_small, a_data, colormap = custom_cmap_a, alpha=0.7)


    CairoMakie.contour!(ax_a_small, L_only, levels = [0.5], color = ColorMaps["lms_mccliso"].colors[end] , linewidth = 4)
    CairoMakie.contour!(ax_a_small, M_only, levels = [0.5], color = ColorMaps["lms_mccmiso"].colors[end] , linewidth = 4)
    

    al = 0.9
    CairoMakie.contourf!(ax_a_small, L_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccliso"].colors[end], al), (ColorMaps["lms_mccliso"].colors[end], al)]
    )

    CairoMakie.contourf!(ax_a_small, M_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccmiso"].colors[end], al), (ColorMaps["lms_mccmiso"].colors[end], al)]
    )

    CairoMakie.contour!(ax_a_small, anti_ovlp, levels = [0.5], color = :black, linewidth = 4)
    CairoMakie.contour!(ax_a_small, same_ovlp, levels = [0.5], color = :white, linewidth = 4)


    

    CairoMakie.text!(ax_a_small, 19, 10, 
        text = "Cone Opponency Index: $(to_sci_notation(row.co_idx[1]))", 
        fontsize = 25, 
        align = (:center, :top), 
        offset = (0, -70), # Shifts it 20 points further down
        overdraw = true )


    CairoMakie.colgap!(fig.layout, 2, 5) 
    CairoMakie.colgap!(fig.layout, 4, 5)
    CairoMakie.colgap!(fig.layout, 3, 40)

    CairoMakie.rowgap!(fig.layout, 1, -160)
    CairoMakie.rowgap!(fig.layout, 2, -120)

    CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.4)) 
    CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(20))
    CairoMakie.colsize!(fig.layout, 5, CairoMakie.Fixed(20))

    CairoMakie.display(fig)

    save_path_35_2 = "/Users/andrewperun/Desktop/NeuralCircuits_2026CSHL/Figure35_2.png"
    CairoMakie.save(save_path_35_2, fig)
    

end

idx = "AG1_V1_ODR13_SU705"
row = filter(row -> row.id == idx, df_no_nan)
id = 705


begin
    indices = [33:68, 10:45]
    l_data = row.usta_t[1][2][indices...]; d_min, d_max = extrema(l_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_l = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_l = row.usta_t_offmask[1][2][indices...]
    onmask_l = row.usta_t_onmask[1][2][indices...]
    sig_mask_l = [(offmask_l[idx] || onmask_l[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(l_data)] 
    
    fig = CairoMakie.Figure(size = (1000, 800))    


    CairoMakie.Label(fig[0, 1:6], "Unit $(id), Layer: $(row.layer[1])", 
        fontsize = 28, font = :bold, padding = (0, 0, 10, 0))

    fig[1, 1] = CairoMakie.GridLayout()
    fig[1, 6] = CairoMakie.GridLayout()

    l_time = 30 + (row.usta_τ[1][2] - 1) * 5
    m_time = 30 + (row.usta_τ[1][3] - 1) * 5


    ax_l = CairoMakie.Axis(fig[1, 2], title = "L-Cone STA, $(l_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)
    
    hm_l = CairoMakie.heatmap!(ax_l, l_data, colormap = custom_cmap_l)
    CairoMakie.contour!(ax_l, sig_mask_l, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_l = to_sci_notation.(tick_positions_l)

    cb_l = CairoMakie.Colorbar(fig[1, 3], hm_l, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        #colormap = custom_cmap_l, # Explicitly use your custom gradient
        ticks  = (tick_positions_l, tick_labels_l)
    )

    
    ax_m = CairoMakie.Axis(fig[1, 4], title = "M-Cone STA, $(m_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    m_data = row.usta_t[1][3][indices...]; d_min, d_max = extrema(m_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_m = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_m = row.usta_t_offmask[1][3][indices...]
    onmask_m = row.usta_t_onmask[1][3][indices...]
    sig_mask_m = [(offmask_m[idx] || onmask_m[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(m_data)] 

    hm_m = CairoMakie.heatmap!(ax_m, m_data, colormap = custom_cmap_m)
    CairoMakie.contour!(ax_m, sig_mask_m, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_m = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_m = to_sci_notation.(tick_positions_m)

    cb_m = CairoMakie.Colorbar(fig[1, 5], hm_m, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        ticks  = (tick_positions_m, tick_labels_m)
    )


    
    s_data = rand(10, 10)


    a_data = row.usta_t[1][1][indices...]; d_min, d_max = extrema(a_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_a = row.usta_t_offmask[1][1][indices...]
    onmask_a = row.usta_t_onmask[1][1][indices...]

    # same region overlap

    same_ovlp = [((onmask_m[idx] && onmask_l[idx]) || (offmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    anti_ovlp = [((offmask_m[idx] && onmask_l[idx]) || (onmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    L_only = [((onmask_l[idx] || offmask_l[idx]) && !(onmask_m[idx] || offmask_m[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    M_only = [((onmask_m[idx] || offmask_m[idx]) && !(onmask_l[idx] || offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    

    ax_a_small = CairoMakie.Axis(fig[2, 1:6], 
    title = "Overlapping Regions", 
    titlesize = 25,
    aspect = 1,
    titlegap = 10,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    hm_a = CairoMakie.heatmap!(ax_a_small, a_data, colormap = custom_cmap_a, alpha=0.7)


    CairoMakie.contour!(ax_a_small, L_only, levels = [0.5], color = ColorMaps["lms_mccliso"].colors[end] , linewidth = 4)
    CairoMakie.contour!(ax_a_small, M_only, levels = [0.5], color = ColorMaps["lms_mccmiso"].colors[end] , linewidth = 4)
    

    al = 0.9
    CairoMakie.contourf!(ax_a_small, L_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccliso"].colors[end], al), (ColorMaps["lms_mccliso"].colors[end], al)]
    )

    CairoMakie.contourf!(ax_a_small, M_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccmiso"].colors[end], al), (ColorMaps["lms_mccmiso"].colors[end], al)]
    )

    CairoMakie.contour!(ax_a_small, anti_ovlp, levels = [0.5], color = :black, linewidth = 4)
    CairoMakie.contour!(ax_a_small, same_ovlp, levels = [0.5], color = :white, linewidth = 4)


    

    CairoMakie.text!(ax_a_small, 19, 10, 
        text = "Cone Opponency Index: 1", 
        fontsize = 25, 
        align = (:center, :top), 
        offset = (0, -70), # Shifts it 20 points further down
        overdraw = true )


    CairoMakie.colgap!(fig.layout, 2, 5) 
    CairoMakie.colgap!(fig.layout, 4, 5)
    CairoMakie.colgap!(fig.layout, 3, 40)

    CairoMakie.rowgap!(fig.layout, 1, -160)
    CairoMakie.rowgap!(fig.layout, 2, -120)

    CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.4)) 
    CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(20))
    CairoMakie.colsize!(fig.layout, 5, CairoMakie.Fixed(20))

    CairoMakie.display(fig)

    save_path_35_2 = "/Users/andrewperun/Desktop/NeuralCircuits_2026CSHL/Figure35_2.png"
    CairoMakie.save(save_path_35_2, fig)
    

end

idx = "AG1_V1_ODR13_SU711"
row = filter(row -> row.id == idx, df_no_nan)
id = 711


begin
    indices = [25:70, 5:50]
    l_data = row.usta_t[1][2][indices...]; d_min, d_max = extrema(l_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_l = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_l = row.usta_t_offmask[1][2][indices...]
    onmask_l = row.usta_t_onmask[1][2][indices...]
    sig_mask_l = [(offmask_l[idx] || onmask_l[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(l_data)] 
    
    fig = CairoMakie.Figure(size = (1000, 800))    


    CairoMakie.Label(fig[0, 1:6], "Unit $(id), Layer: $(row.layer[1])", 
        fontsize = 28, font = :bold, padding = (0, 0, 10, 0))

    fig[1, 1] = CairoMakie.GridLayout()
    fig[1, 6] = CairoMakie.GridLayout()

    l_time = 30 + (row.usta_τ[1][2] - 1) * 5
    m_time = 30 + (row.usta_τ[1][3] - 1) * 5


    ax_l = CairoMakie.Axis(fig[1, 2], title = "L-Cone STA, $(l_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)
    
    hm_l = CairoMakie.heatmap!(ax_l, l_data, colormap = custom_cmap_l)
    CairoMakie.contour!(ax_l, sig_mask_l, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_l = to_sci_notation.(tick_positions_l)

    cb_l = CairoMakie.Colorbar(fig[1, 3], hm_l, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        #colormap = custom_cmap_l, # Explicitly use your custom gradient
        ticks  = (tick_positions_l, tick_labels_l)
    )

    
    ax_m = CairoMakie.Axis(fig[1, 4], title = "M-Cone STA, $(m_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    m_data = row.usta_t[1][3][indices...]; d_min, d_max = extrema(m_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_m = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_m = row.usta_t_offmask[1][3][indices...]
    onmask_m = row.usta_t_onmask[1][3][indices...]
    sig_mask_m = [(offmask_m[idx] || onmask_m[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(m_data)] 

    hm_m = CairoMakie.heatmap!(ax_m, m_data, colormap = custom_cmap_m)
    CairoMakie.contour!(ax_m, sig_mask_m, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_m = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_m = to_sci_notation.(tick_positions_m)

    cb_m = CairoMakie.Colorbar(fig[1, 5], hm_m, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        ticks  = (tick_positions_m, tick_labels_m)
    )


    
    s_data = rand(10, 10)


    a_data = row.usta_t[1][1][indices...]; d_min, d_max = extrema(a_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_a = row.usta_t_offmask[1][1][indices...]
    onmask_a = row.usta_t_onmask[1][1][indices...]

    # same region overlap

    same_ovlp = [((onmask_m[idx] && onmask_l[idx]) || (offmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    anti_ovlp = [((offmask_m[idx] && onmask_l[idx]) || (onmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    L_only = [((onmask_l[idx] || offmask_l[idx]) && !(onmask_m[idx] || offmask_m[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    M_only = [((onmask_m[idx] || offmask_m[idx]) && !(onmask_l[idx] || offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    

    ax_a_small = CairoMakie.Axis(fig[2, 1:6], 
    title = "Overlapping Regions", 
    titlesize = 25,
    aspect = 1,
    titlegap = 10,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    hm_a = CairoMakie.heatmap!(ax_a_small, a_data, colormap = custom_cmap_a, alpha=0.7)


    CairoMakie.contour!(ax_a_small, L_only, levels = [0.5], color = ColorMaps["lms_mccliso"].colors[end] , linewidth = 4)
    CairoMakie.contour!(ax_a_small, M_only, levels = [0.5], color = ColorMaps["lms_mccmiso"].colors[end] , linewidth = 4)
    

    al = 0.9
    CairoMakie.contourf!(ax_a_small, L_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccliso"].colors[end], al), (ColorMaps["lms_mccliso"].colors[end], al)]
    )

    CairoMakie.contourf!(ax_a_small, M_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccmiso"].colors[end], al), (ColorMaps["lms_mccmiso"].colors[end], al)]
    )

    CairoMakie.contour!(ax_a_small, anti_ovlp, levels = [0.5], color = :black, linewidth = 4)
    CairoMakie.contour!(ax_a_small, same_ovlp, levels = [0.5], color = :white, linewidth = 4)


    

    CairoMakie.text!(ax_a_small, 25, 10, 
        text = "Cone Opponency Index: $(to_sci_notation(row.co_idx[1]))", 
        fontsize = 25, 
        align = (:center, :top), 
        offset = (0, -50), # Shifts it 20 points further down
        overdraw = true )


    CairoMakie.colgap!(fig.layout, 2, 5) 
    CairoMakie.colgap!(fig.layout, 4, 5)
    CairoMakie.colgap!(fig.layout, 3, 40)

    CairoMakie.rowgap!(fig.layout, 1, -160)
    CairoMakie.rowgap!(fig.layout, 2, -120)

    CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.4)) 
    CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(20))
    CairoMakie.colsize!(fig.layout, 5, CairoMakie.Fixed(20))

    CairoMakie.display(fig)

    save_path_35_3 = "/Users/andrewperun/Desktop/NeuralCircuits_2026CSHL/Figure35_3.png"
    CairoMakie.save(save_path_35_3, fig)
    

end

idx = "AG1_V1_ODL1_SU411"
row = filter(row -> row.id == idx, df_no_nan)
id = 411
indices = [30:68, 28:66]

begin
    
    l_data = row.usta_t[1][2][indices...]; d_min, d_max = extrema(l_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_l = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_l = row.usta_t_offmask[1][2][indices...]
    onmask_l = row.usta_t_onmask[1][2][indices...]
    sig_mask_l = [(offmask_l[idx] || onmask_l[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(l_data)] 
    
    fig = CairoMakie.Figure(size = (1000, 800))    


    CairoMakie.Label(fig[0, 1:6], "Unit $(id), Layer: $(row.layer[1])", 
        fontsize = 28, font = :bold, padding = (0, 0, 10, 0))

    fig[1, 1] = CairoMakie.GridLayout()
    fig[1, 6] = CairoMakie.GridLayout()

    l_time = 30 + (row.usta_τ[1][2] - 1) * 5
    m_time = 30 + (row.usta_τ[1][3] - 1) * 5


    ax_l = CairoMakie.Axis(fig[1, 2], title = "L-Cone STA, $(l_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)
    
    hm_l = CairoMakie.heatmap!(ax_l, l_data, colormap = custom_cmap_l)
    CairoMakie.contour!(ax_l, sig_mask_l, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_l = to_sci_notation.(tick_positions_l)

    cb_l = CairoMakie.Colorbar(fig[1, 3], hm_l, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        #colormap = custom_cmap_l, # Explicitly use your custom gradient
        ticks  = (tick_positions_l, tick_labels_l)
    )

    
    ax_m = CairoMakie.Axis(fig[1, 4], title = "M-Cone STA, $(m_time) ms", titlesize = 20, aspect = 1,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    m_data = row.usta_t[1][3][indices...]; d_min, d_max = extrema(m_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_m = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_m = row.usta_t_offmask[1][3][indices...]
    onmask_m = row.usta_t_onmask[1][3][indices...]
    sig_mask_m = [(offmask_m[idx] || onmask_m[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(m_data)] 

    hm_m = CairoMakie.heatmap!(ax_m, m_data, colormap = custom_cmap_m)
    CairoMakie.contour!(ax_m, sig_mask_m, levels = [0.5], color = :white, linewidth = 3)

    tick_positions_m = [d_min * 0.9, 0.0, d_max * 0.9]
    tick_labels_m = to_sci_notation.(tick_positions_m)

    cb_m = CairoMakie.Colorbar(fig[1, 5], hm_m, 
        label = "",
        labelsize = 18, 
        width = 10,
        height = CairoMakie.Relative(0.35),
        ticks  = (tick_positions_m, tick_labels_m)
    )


    
    s_data = rand(10, 10)


    a_data = row.usta_t[1][1][indices...]; d_min, d_max = extrema(a_data)
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
    custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

    offmask_a = row.usta_t_offmask[1][1][indices...]
    onmask_a = row.usta_t_onmask[1][1][indices...]

    # same region overlap

    same_ovlp = [((onmask_m[idx] && onmask_l[idx]) || (offmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    anti_ovlp = [((offmask_m[idx] && onmask_l[idx]) || (onmask_m[idx] && offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)] 

    L_only = [((onmask_l[idx] || offmask_l[idx]) && !(onmask_m[idx] || offmask_m[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    M_only = [((onmask_m[idx] || offmask_m[idx]) && !(onmask_l[idx] || offmask_l[idx])) ? 1.0 : 0.0 for idx in CartesianIndices(a_data)]

    

    ax_a_small = CairoMakie.Axis(fig[2, 1:6], 
    title = "Overlapping Regions", 
    titlesize = 25,
    aspect = 1,
    titlegap = 10,
    leftspinevisible = false, bottomspinevisible = false,
    rightspinevisible = false, topspinevisible = false,
    xticksvisible = false, yticksvisible = false,
    xticklabelsvisible = false, yticklabelsvisible = false)

    hm_a = CairoMakie.heatmap!(ax_a_small, a_data, colormap = custom_cmap_a, alpha=0.7)


    CairoMakie.contour!(ax_a_small, L_only, levels = [0.5], color = ColorMaps["lms_mccliso"].colors[end] , linewidth = 4)
    CairoMakie.contour!(ax_a_small, M_only, levels = [0.5], color = ColorMaps["lms_mccmiso"].colors[end] , linewidth = 4)
    

    al = 0.9
    CairoMakie.contourf!(ax_a_small, L_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccliso"].colors[end], al), (ColorMaps["lms_mccliso"].colors[end], al)]
    )

    CairoMakie.contourf!(ax_a_small, M_only, 
        levels = [0.05, 1], 
        colormap = [(ColorMaps["lms_mccmiso"].colors[end], al), (ColorMaps["lms_mccmiso"].colors[end], al)]
    )

    CairoMakie.contour!(ax_a_small, anti_ovlp, levels = [0.5], color = :black, linewidth = 4)
    CairoMakie.contour!(ax_a_small, same_ovlp, levels = [0.5], color = :white, linewidth = 4)


    

    CairoMakie.text!(ax_a_small, 19, 10, 
        text = "Cone Opponency Index: 0.88", 
        fontsize = 25, 
        align = (:center, :top), 
        offset = (0, -50), # Shifts it 20 points further down
        overdraw = true )


    CairoMakie.colgap!(fig.layout, 2, 5) 
    CairoMakie.colgap!(fig.layout, 4, 5)
    CairoMakie.colgap!(fig.layout, 3, 40)

    CairoMakie.rowgap!(fig.layout, 1, -160)
    CairoMakie.rowgap!(fig.layout, 2, -120)

    CairoMakie.rowsize!(fig.layout, 2, CairoMakie.Relative(0.4)) 
    CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(20))
    CairoMakie.colsize!(fig.layout, 5, CairoMakie.Fixed(20))

    CairoMakie.display(fig)

    save_path_35_4 = "/Users/andrewperun/Desktop/NeuralCircuits_2026CSHL/Figure35_4.png"
    CairoMakie.save(save_path_35_4, fig)
    

end

##### FIGURE 4: Cone Opponency Index for units with (L AND M)/(L OR M) > 0.3
# weighted by L/M cone values



#### Plotting STAs
["AG1_V1_ODR13_SU705", "AG1_V1_ODR13_SU711", "AG1_V1_ODR13_SU717"]
explot = filter(row -> row.id ∈ ["AG1_V1_ODL1_SU411"], df_no_nan)
base = expanduser("~/Desktop/NeuralCircuits_2026CSHL")
labels = ["A", "L", "M", "S"]
@showprogress for row in eachrow(explot)

    id_num = match(r"SU(\d+)", row.id).captures[1]
    zscores = row.usta_t_zsc

    depth = round(row.unitaligndepth, digits = 3)
    fig_title = "$(id_num), Layer: $(row.layer), Depth: $(depth)"
    fig = CairoMakie.Figure(size = (1200, 1000), figure_padding=40)

    pngname = "$(row.layer)_$(id_num)_stas.png"
    saveloc = "$(base)_$(pngname)"

    offmask_a = row.usta_t_offmask[1]
    onmask_a = row.usta_t_onmask[1]

    d_min, d_max = extrema(row.usta_t[1])
    range_val = d_max - d_min
    zero_pos = range_val == 0 ? 0.5 : -d_min / (d_max - d_min)
    custom_cmap_a = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])
    alphaval = 0.6

    for i in 1:4
        
        # first row: STAs with both on/off significant regions
        stat = 30 + (row.usta_τ[i] - 1) * 5

        ax1 = CairoMakie.Axis(fig[1, i], 
            title = "$(labels[i]) STA", #, $(stat) ms", excluding ms in title
            aspect = CairoMakie.DataAspect(),
            titlesize = 18,
            leftspinevisible = false, bottomspinevisible = false,
            rightspinevisible = false, topspinevisible = false,
            xticksvisible = false, yticksvisible = false,
            xticklabelsvisible = false, yticklabelsvisible = false
        )
        
        data = row.usta_t[i]; d_min, d_max = extrema(data)
        range_val = d_max - d_min
        zero_pos = range_val == 0 ? 0.5 : -d_min / range_val
        custom_cmap = CairoMakie.cgrad([:blue, :lightgreen, :red], [0.0, clamp(zero_pos, 0.0, 1.0), 1.0])

        offmask = row.usta_t_offmask[i]
        onmask = row.usta_t_onmask[i]
        sig_mask = [(offmask[idx] || onmask[idx]) ? 1.0 : 0.0 for idx in CartesianIndices(data)] 
        hm = CairoMakie.heatmap!(ax1, data, colormap = custom_cmap)
        CairoMakie.contour!(ax1, sig_mask, levels = [0.5], color = :white, linewidth = 2)

        tick_positions_l = [d_min * 0.9, 0.0, d_max * 0.9]
        tick_labels_l = to_sci_notation.(tick_positions_l)

        cb = CairoMakie.Colorbar(
            fig[1, i, Right()],      # Places it in a dedicated slot to the right of the axis
            hm,
            height = Relative(0.5),
            width = 8, ticksize = 3, ticklabelsize = 11,
            ticklabelpad = 5,
            ticks  = (tick_positions_l, tick_labels_l),
            ticklabelalign = (:left, :center), tellwidth = true
        )
        cb.alignmode = CairoMakie.Mixed(right = -5)

        # Using 0.5 as the start point to align with heatmap pixel edges
        CairoMakie.lines!(ax1, [0.5, 0.5 + ppd], [0.5, 0.5], color = :black, linewidth = 3) 
        CairoMakie.lines!(ax1, [0.5, 0.5], [0.5, 0.5 + ppd], color = :black, linewidth = 3) 
        CairoMakie.text!(ax1, 10, 2, text = "1°", align = (:center, :bottom), fontsize = 14)

        # Label Z-score
        #cone_zsc = zscores[i][argmax(abs.(data))]
        #zsc_at_max = string(round(cone_zsc, sigdigits=3))
        #CairoMakie.Label(fig[1, i, Bottom()], "Z-Score: $zsc_at_max",
        #    padding = (0, 0, 0, 5), # Adds space: (left, right, bottom, top)
        #    fontsize = 16,
        #    halign = :center)

        # second row: Contour plot around masks, everything else zeroed

        ax2 = CairoMakie.Axis(fig[2, i], 
            title = "On/Off regions",
            aspect = CairoMakie.DataAspect(),
            leftspinevisible = false, bottomspinevisible = false,
            rightspinevisible = false, topspinevisible = false,
            xticksvisible = false, yticksvisible = false,
            xticklabelsvisible = false, yticklabelsvisible = false
        )

        disp2 = sig_mask .* data 
        hm2 = CairoMakie.heatmap!(ax2, disp2, colormap = custom_cmap, alpha = alphaval)

        CairoMakie.contour!(ax2, offmask, levels = [0.5], color = :blue, linewidth = 1)
        CairoMakie.contour!(ax2, onmask, levels = [0.5], color = :red, linewidth = 1)

        CairoMakie.lines!(ax2, [0.5, 0.5 + ppd], [0.5, 0.5], color = :black, linewidth = 3) 
        CairoMakie.lines!(ax2, [0.5, 0.5], [0.5, 0.5 + ppd], color = :black, linewidth = 3) 
        
        # third row: For each cone, show regions that have corresponding regions in A mask

        ax3 = CairoMakie.Axis(fig[3, i], 
            title = "$(labels[i]) Cone Overlap",
            aspect = CairoMakie.DataAspect(),
            leftspinevisible = false, bottomspinevisible = false,
            rightspinevisible = false, topspinevisible = false,
            xticksvisible = false, yticksvisible = false,
            xticklabelsvisible = false, yticklabelsvisible = false
        )

        onovlp = onmask .&& onmask_a
        offovlp = offmask .&& offmask_a
        antiovlp = (onmask .&& offmask_a) .|| (offmask .&& onmask_a)

        onnum = sum(onovlp)
        offnum = sum(offovlp)
        antinum = sum(antiovlp)

        disp_hm3 = row.usta_t[1]

        hm3 = CairoMakie.heatmap!(ax3, disp_hm3, colormap = custom_cmap_a, alpha = alphaval)
        CairoMakie.contour!(ax3, onovlp, color = :red, linewidth = 1)
        CairoMakie.contour!(ax3, offovlp, color = :blue, linewidth = 1)
        CairoMakie.contour!(ax3, antiovlp, color = :white, linewidth = 1)

        CairoMakie.lines!(ax3, [0.5, 0.5 + ppd], [0.5, 0.5], color = :black, linewidth = 3) 
        CairoMakie.lines!(ax3, [0.5, 0.5], [0.5, 0.5 + ppd], color = :black, linewidth = 3) 

        # label with overlap and anti-overlap with A

        # CairoMakie.Label(fig[3, i, Bottom()], "On, Off A-Overlap: $onnum, $offnum",
        #     padding = (0, 0, 0, -20), # Adds space: (left, right, bottom, top)
        #     fontsize = 16,
        #     halign = :center)

        # CairoMakie.Label(fig[3, i, Bottom()], "Anti A-Overlap: $antinum",
        #     padding = (0, 0, 0, 30), # Adds space: (left, right, bottom, top)
        #     fontsize = 16,
        #     halign = :center)

    end

    CairoMakie.Label(fig[0, :], fig_title, font = :bold, fontsize = 25, padding = (5, 5, 15, 5))
    
    # Display and Save
    #CairoMakie.display(fig)
    CairoMakie.save(saveloc, fig)
end

