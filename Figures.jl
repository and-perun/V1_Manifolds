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

hpath = "" # path to dataframe from Data_Preparation.jl
data = load(hpath)
df = data["df"]

## Figures in Final Report

# ------ Figure 4.5: F1, F0 by responsive unit. ------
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
# ------ ------ ------ ------ ------ ------ ------ ---


# ------ Figure 4.6: OSI, DSI, and ΔOSI/ΔDSI by aligned electrode depth ------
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
# ------ ------ ------ ------ ------ ------ ------ ------ ------ ------ ------ ------ 

# ------ Figure 4.7A: L/M Phase Difference by aligned electrode depth ------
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
# ------ ------ ------ ------ ------ ------ ------ ------ ------ ------ ----

# ------ Figure 4.7C: L/M Phase Difference Histogram, by Sublayer ------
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
# ------ ------ ------ ------ ------ ------ ------ ------ ------ -------


# ------ Figure 4.8: STA Overlap with Achromatic, L/M Figures ------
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
# ------ ------ ------ ------ ------ ------ ------ ------ ------ ---

# ------ Figure 4.9: Cone Opponency Index in Overlap, Non-Overlap, and Combined STA ------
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
# ------ ------ ------ ------ ------ ------ ------ ------ ------ ------ ------ ------ ----