import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from scipy.stats import gaussian_kde
from scipy.optimize import lsq_linear
from sklearn.decomposition import PCA
from utils import khatri_rao
import hdbscan
from scipy.spatial.distance import cdist

# IAN/Embed modules as referenced in your notebook
from ian.ian import IAN, estimateLocalDims
from ian.embed_utils import diffusionMapFromK
from ian.utils import pwdists

# Use the subps from your provided utils.py
from utils import subps

import matplotlib.colors as mcolors

# Global View Settings
VIEW_AZIM = 75
VIEW_ELEV = 60


def getPermutedTensor(factors, lambdas, tensorX, NDIRS):
    """Find the optimal circular-shifts used by the permuted decomposition."""
    fittensor = np.reshape((lambdas * factors[0]) @ khatri_rao(factors[1:]).T, tensorX.shape)
    if NDIRS == 1: return tensorX, fittensor

    N, NSTIMS, RLEN = tensorX.shape
    shape4d = (N, NSTIMS, NDIRS, RLEN // NDIRS)
    shapeDot = (N, RLEN)
    tensor4d = np.reshape(tensorX, shape4d, order='F')

    objs = np.empty((NSTIMS, N, NDIRS))
    obj_shifts = np.empty((NSTIMS, N))
    for si in range(NSTIMS):
        for shifti in range(NDIRS):
            objs[si,:,shifti] = -np.sum(fittensor[:,si,:] * np.reshape(np.roll(tensor4d[:,si],shifti,1), shapeDot, order='F'), 1)
        obj_shifts[si] = np.argmin(objs[si], axis=1)

    shifted_tensor = np.zeros_like(tensorX)
    for shifti in range(NDIRS):
        rolledX = np.reshape(np.roll(tensor4d, shifti, 2), tensorX.shape, order='F')
        for si in range(NSTIMS):
            shifted_tensor[(obj_shifts[si] == shifti), si, :] = rolledX[(obj_shifts[si] == shifti), si, :]
    return shifted_tensor, fittensor

def getNeuralMatrix(scld_permT, factors, lambdas, NDIRS, all_zeroed_stims=None, order='F', verbose=False):
    """Computes the final neural matrix X by fitting the permuted tensor."""
    R = lambdas.size
    stim_factors = factors[1].copy()
    stim_scls = stim_factors.max(0, keepdims=1)
    stim_factors /= stim_scls
    
    # Rescaled stim x response coords
    new_coords = np.stack([khatri_rao([stim_factors[:,r][:,None], factors[2][:,r][:,None]]).ravel() for r in range(R)], axis=1)
    
    Ncells = scld_permT.shape[0]
    X = np.zeros((Ncells, R))
    new_scld_permT = scld_permT.copy()

    for c in range(Ncells):
        if all_zeroed_stims is not None and c in all_zeroed_stims:
            lowest_cost = np.inf
            for shifti in range(NDIRS):
                shifted_cell_data = scld_permT[c].copy()
                for si in all_zeroed_stims[c]:
                    si_2d = shifted_cell_data[si].reshape((NDIRS,-1), order=order)
                    shifted_cell_data[si] = np.roll(si_2d, shifti, axis=0).ravel(order=order)
                res = lsq_linear(new_coords, shifted_cell_data.ravel(), bounds=(0, np.inf))
                if res['cost'] < lowest_cost:
                    lowest_cost = res['cost']
                    best_coeffs = res['x']
                    new_scld_permT[c] = shifted_cell_data
            new_coeffs = best_coeffs
        else:
            new_coeffs = lsq_linear(new_coords, scld_permT[c].ravel(), bounds=(0, np.inf))['x']
        X[c] = np.sqrt(new_coeffs)
    return X, new_scld_permT

def generate_manifold_coords(allT_path, maxFR_path, zeroed_stims_path, factors_path, lambdas_path, 
                             NDIRS=12, R=20, min_expl_var=0.8, n_components=6, solver=None):
    """
    Complete pipeline to generate Diffusion Map coordinates from raw tensor files.
    """
    # 1. Load Data
    if not os.path.exists(factors_path):
        raise FileNotFoundError(f"Factors file not found at: {factors_path}")
    
    if not os.path.exists(lambdas_path):
        raise FileNotFoundError(f"Lambdas file not found at: {lambdas_path}")
        
    allT = np.load(allT_path, allow_pickle=True)
    cell_maxFRs = np.load(maxFR_path, allow_pickle=True)
    with open(zeroed_stims_path, 'rb') as f:
        all_zeroed_stims = pickle.load(f)
    
    best_factors = np.load(factors_path, allow_pickle=True)
    best_lambdas = np.load(lambdas_path, allow_pickle=True)

    # 2. Pre-process Factors
    posnorms = ~np.isclose(best_lambdas, 0)
    lambdas = best_lambdas[posnorms]
    factors = [f[:, posnorms] / np.linalg.norm(f[:, posnorms], axis=0, keepdims=1) for f in best_factors]

    # 3. Permute Tensor and Scale by Relative FRs
    relFRs = np.array([m / m.max() for m in cell_maxFRs])
    permT, _ = getPermutedTensor(factors, lambdas, allT, NDIRS)
    
    for c, zeroed_stims in all_zeroed_stims.items():
        for si in zeroed_stims:
            permT[c, si] = allT[c, si]
    
    scld_permT = permT * relFRs[..., None]

    # 4. Compute Neural Matrix X
    X_raw, _ = getNeuralMatrix(scld_permT, factors, lambdas, NDIRS, all_zeroed_stims)

    # 5. PCA Reduction
    pca = PCA(len(lambdas))
    pcaX = pca.fit_transform(X_raw)
    nPCs = np.flatnonzero(np.cumsum(pca.explained_variance_ratio_) > min_expl_var)[0] + 1
    X = pcaX[:, :nPCs]
    print(f"PCA reduced to {nPCs} components (Explaining >{min_expl_var*100}%)")

    # 6. IAN and Diffusion Embedding
    D2 = pwdists(X, sqdists=True)
    G, wG, _, _ = IAN('exact-precomputed-sq', D2, solver=solver)
    diffmap_y, _ = diffusionMapFromK(wG, n_components, alpha=1)

    return diffmap_y, X, pca.explained_variance_ratio_, G, D2



def transform_key_manual(julia_key):
    """
    Transforms 'AG2_V1_ODL4_SU732' -> '732-2-4' without using re.
    """
    try:
        parts = julia_key.split('_')
        # parts[0] is 'AG2' -> strip 'AG' to get '2'
        ag_num = parts[0].replace('AG', '')
        
        # parts[2] is 'ODL4' or 'ODR14' -> strip 'ODL' and 'ODR'
        od_part = parts[2]
        od_num = od_part.replace('ODL', '').replace('ODR', '')
        
        # parts[3] is 'SU732' -> strip 'SU' to get '732'
        su_id = parts[3].replace('SU', '')
        
        # Return in the format: SU-AG-OD
        return f"{su_id}-{ag_num}-{od_num}"
    except (IndexError, AttributeError):
        return None

def load_combined_data(metadata_path, mapping_path):
    """
    Loads Julia metrics and re-keys them to match the manifold mapping.
    """
    with open(metadata_path, 'rb') as f:
        raw_metrics = pickle.load(f)
        
    with open(mapping_path, 'rb') as f:
        mapping = pickle.load(f)
        
    metrics = {}
    for old_key, data in raw_metrics.items():
        new_key = transform_key_manual(old_key)
        if new_key:
            metrics[new_key] = data
            
    # Overlap check
    mapping_keys = set(mapping.keys())
    metric_keys = set(metrics.keys())
    overlap = mapping_keys.intersection(metric_keys)
    
    print(f"Mapping units: {len(mapping_keys)}")
    print(f"Matched metrics: {len(overlap)}")
    
    if len(overlap) == 0:
        print("DEBUG: No match found.")
        print(f"Example Mapping Key: '{list(mapping_keys)[0]}'")
        print(f"Example Metric Key:  '{list(metric_keys)[0]}'")

    return metrics, mapping


# --- 1. CORE EMBEDDING FUNCTION ---

def compute_manifold_embedding(X, solver=None, n_components=6, alpha=1):
    """
    Performs IAN-based diffusion embedding as shown in the template.
    Returns the diffusion coordinates (diffmap_y) and eigenvalues.
    """
    # compute matrix of squared distances
    D2 = pwdists(X, sqdists=True)
    
    # Run IAN to get the optimized weighted graph
    G, wG, optScales, disc_pts = IAN('exact-precomputed-sq', D2, solver=solver)
    
    # Compute diffusion map
    diffmap_y, diffmap_evals = diffusionMapFromK(wG, n_components, alpha)
    
    return diffmap_y, diffmap_evals, G, D2
    
# --- 3. PLOTTING ENGINE ---
def plot_manifold_attr(coords, values, title, cmap='turbo', discrete=False, alph=0.8):
    """Base plotting function: 2D projection (Z hidden) and 3D manifold."""
    f, axes = subps(1, 2, colsz=6, rowsz=5, d3=True)
    
    # Setup normalization for discrete data
    norm = None
    if discrete:
        unique_vals = np.unique(values)
        boundaries = np.arange(unique_vals.min(), unique_vals.max() + 2) - 0.5
        norm = mcolors.BoundaryNorm(boundaries, plt.cm.get_cmap(cmap).N)

    for i, ax in enumerate(axes):
        # Global style: No grid, small ticks
        ax.grid(False)
        ax.tick_params(axis='both', which='major', labelsize=8, length=2, pad=1)
        
        if i == 0:  # 2D View
            ax.scatter(coords[:, 0], coords[:, 1], c=values, cmap=cmap, s=25, norm=norm)
            ax.view_init(90, -90)
            ax.set_title("DC1 vs DC2")
            
            # Remove Z-axis visibility
            ax.set_zticks([])
            ax.zaxis.line.set_lw(0) 
            
            # Make panes transparent for a clean 2D background
            ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            
        else:  # 3D View
            sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], 
                            c=values, cmap=cmap, s=20, norm=norm, alpha=alph)
            ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
            ax.set_title(title)

    if not discrete:
        plt.colorbar(sc, ax=axes[0], shrink=0.6)
    
    return f, axes[1], sc

def plot_local_dimensionality(coords, G, D2, nbrhoodOrder=2):
    """
    Estimates and plots local dimensionality using the NCD algorithm.
    """
    # 1. Estimate dimensions
    #from ian.ian_utils import estimateLocalDims
    NofNDims, degDims = estimateLocalDims(G, D2, nbrhoodOrder) 
    dims = np.maximum(degDims, NofNDims)
    
    print(f"Local Dimensionality: Mean={np.mean(dims):.2f}, Max={np.max(dims):.2f}")
    
    # 2. Plot using standard 3D/2D template
    plot_manifold_attr(coords, dims, "Local Dimensionality (NCD)", cmap='rainbow')

def plot_by_layer(coords, metrics, mapping):
    """
    Colors neurons by layer: 4Cbeta (Crimson) or 4Calpha (Dodgerblue).
    Features cleaned aesthetics: no grids, small ticks, and hidden Z-axis on 2D view.
    """
    colors = []
    missing = 0
    
    for uid in mapping:
        layer_name = _get_metric_safe(metrics, uid, 'layer')
        if layer_name is not None:
            layer_str = str(layer_name).strip()
            if '4Cβ' in layer_str or '4Cb' in layer_str:
                colors.append('crimson')
            elif '4Cα' in layer_str or '4Ca' in layer_str:
                colors.append('dodgerblue')
            else:
                colors.append('gray')
        else:
            missing += 1
            colors.append('gray')

    print(f"Layer Plot: {len(mapping) - missing} units found, {missing} missing.")
    
    f, axes = subps(1, 2, colsz=6, rowsz=5, d3=True)
    
    for i, ax in enumerate(axes):
        # Global Clean-up: No grid and tiny ticks
        ax.grid(False)
        ax.tick_params(axis='both', which='major', labelsize=8, length=2, pad=1)
        
        if i == 0:  # 2D View
            ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=25, alpha=0.6)
            ax.view_init(90, -90)
            ax.set_title("DC1 vs DC2")
            
            # Remove Z-axis and clear background panes
            ax.set_zticks([])
            ax.zaxis.line.set_lw(0)
            ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            
        else:  # 3D View
            ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=colors, s=20, alpha=0.8)
            ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
            ax.set_title("Layer Classification")
    
    # Legend setup
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='4Cβ', markerfacecolor='crimson', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='4Cα', markerfacecolor='dodgerblue', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Unknown', markerfacecolor='gray', markersize=10)
    ]
    axes[1].legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.1, 0.5))
    
    plt.show()
    return f, axes
def plot_2d_custom(coords, values, title, dims=(0, 1), cmap='turbo', alpha=0.7):
    """
    Standalone 2D scatter plot with selectable DC components and transparency.
    """
    plt.figure(figsize=(6, 5))
    d1, d2 = dims
    sc = plt.scatter(coords[:, d1], coords[:, d2], c=values, cmap=cmap, s=30, alpha=alpha)
    plt.xlabel(f"DC{d1+1}")
    plt.ylabel(f"DC{d2+1}")
    plt.title(title)
    plt.colorbar(sc, shrink=0.8)
    plt.show()

def plot_3d_custom(coords, values, title, dims=(0, 1, 2), cmap='turbo', alpha=0.7):
    """
    Standalone 3D scatter plot with selectable DC components, transparency, and global view.
    """
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    d1, d2, d3 = dims
    sc = ax.scatter(coords[:, d1], coords[:, d2], coords[:, d3], 
                    c=values, cmap=cmap, s=25, alpha=alpha)
    
    ax.set_xlabel(f"DC{d1+1}")
    ax.set_ylabel(f"DC{d2+1}")
    ax.set_zlabel(f"DC{d3+1}")
    ax.set_title(title)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    
    plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.1)
    plt.show()

# --- 4. ATTRIBUTE SPECIFIC PLOTTERS ---

def _get_metric_safe(metrics, uid, category, channel=None, subkey=None):
    """Internal helper to navigate the nested Julia-exported dictionary safely."""
    unit = metrics.get(uid)
    if unit is None:
        return None
    
    data = unit.get(category)
    if data is None:
        return None
    
    if channel is not None:
        data = data.get(str(channel)) # Julia keys are strings
        
    if data is not None and subkey is not None:
        if isinstance(data, dict):
            data = data.get(subkey)
            
    return data

def plot_by_orientation_selectivity(coords, metrics, mapping, color_idx='1'):
    """Plots OSI (auc_osi) with safe key handling."""
    vals = []
    missing = 0
    
    for uid in mapping:
        val = _get_metric_safe(metrics, uid, 'auc_osi', channel=color_idx)
        if val is not None:
            vals.append(val)
        else:
            missing += 1
            vals.append(0)

    print(f"OSI Plot (Ch {color_idx}): {len(mapping)-missing} units found, {missing} missing.")
    plot_manifold_attr(coords, vals, f"Orientation Selectivity (Ch {color_idx})", cmap='viridis')

def plot_by_orientation(coords, metrics, mapping, color_idx='1'):
    """Plots Preferred Orientation with safe key handling."""
    vals = []
    missing = 0
    
    for uid in mapping:
        val = _get_metric_safe(metrics, uid, 'pref_angles', channel=color_idx, subkey='ori')
        if val is not None:
            vals.append(val)
        else:
            missing += 1
            vals.append(0)

    print(f"Orientation Plot: {len(mapping)-missing} units found, {missing} missing.")
    plot_manifold_attr(coords, vals, "Orientation Tuning", cmap='hsv')

def plot_sf_tuning(coords, metrics, mapping, color_idx='1'):
    """Plots Spatial Frequency Tuning with safe key handling."""
    vals = []
    missing = 0
    
    for uid in mapping:
        val = _get_metric_safe(metrics, uid, 'pref_angles', channel=color_idx, subkey='sf')
        if val is not None:
            vals.append(val)
        else:
            missing += 1
            vals.append(0)

    print(f"SF Plot (Ch {color_idx}): {len(mapping)-missing} units found, {missing} missing.")
    plot_manifold_attr(coords, vals, f"SF Tuning (Ch {color_idx})", cmap='Blues')

def plot_discrete_sf(coords, metrics, mapping, threshold=1.6, color_idx='1'):
    """Categorizes High vs Low SF with safe key handling."""
    vals = []
    missing = 0
    
    for uid in mapping:
        val = _get_metric_safe(metrics, uid, 'pref_angles', channel=color_idx, subkey='sf')
        if val is not None:
            vals.append(1 if val >= threshold else 0)
        else:
            missing += 1
            vals.append(0.5) # Gray/Middle area for missing data

    print(f"Discrete SF: {len(mapping)-missing} units found, {missing} missing.")
    plot_manifold_attr(coords, vals, "Discrete SF (0=Low, 1=High)", cmap='coolwarm', discrete=True)

def plot_f1_f0(coords, metrics, mapping, color_idx='1'):
    """Plots F1 and F1/F0 Ratio with safe key handling."""
    f1_vals = []
    ratios = []
    f0_vals = []
    missing = 0
    
    for uid in mapping:
        f1_data = _get_metric_safe(metrics, uid, 'f1', channel=color_idx)
        f0_data = _get_metric_safe(metrics, uid, 'f0', channel=color_idx)
        
        if f1_data is not None and f0_data is not None:
            f1 = np.mean(f1_data)
            f0 = np.mean(f0_data)
            f0_vals.append(f0)
            f1_vals.append(f1)
            ratios.append(np.clip(f1 / (f0 + 1e-6), 0, 5))
        else:
            missing += 1
            f0_vals.append(0)
            f1_vals.append(0)
            ratios.append(0)

    print(f"F1/F0 Plot: {len(mapping)-missing} units found, {missing} missing.")
    plot_manifold_attr(coords, f1_vals, "F1 Magnitude", cmap='plasma')
    plot_manifold_attr(coords, f0_vals, "F0 Magnitude", cmap='plasma')
    plot_manifold_attr(coords, ratios, "F1/F0 Ratio (Simple/Complex)", cmap='viridis')

def plot_by_waveform(coords, metrics, mapping):
    """Plots manifold colored by waveform type with synchronized legend colors."""
    kinds = []
    missing_count = 0
    type_map = {'triphasic': 0, 'compound': 1, 'other': 2, 'positive': 3}
    labels = ['Triphasic', 'Compound', 'Other', 'Positive']
    
    for uid in mapping:
        kind = _get_metric_safe(metrics, uid, 'waveform')
        if kind is not None:
            kind_str = str(kind).lower().strip()
            kinds.append(type_map.get(kind_str, 2))
        else:
            missing_count += 1
            kinds.append(2)

    print(f"Waveform Plot: {len(mapping) - missing_count} units found, {missing_count} missing.")
    
    # Plot using our updated base function
    f, ax_3d, sc = plot_manifold_attr(coords, kinds, "Waveform Type", cmap='cividis', discrete=True)
    
    # Create legend by pulling colors directly from the scatter object
    from matplotlib.lines import Line2D
    legend_elements = []
    for val, label in enumerate(labels):
        # This grabs the actual color used for integer 'val'
        color = sc.to_rgba(val)
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w', label=label,
                   markerfacecolor=color, markersize=10)
        )
    
    ax_3d.legend(handles=legend_elements, loc='center left', 
                 bbox_to_anchor=(1.2, 0.5), title="Waveform Types")
    plt.show()


def sample_cluster_extremes_2d(coords, labels, mapping, dims=(0, 1)):
    """
    Samples points from clusters (0, 1, 2) based on 2D geometry.
    Includes additional points between the centroid and extrema for larger clusters.
    """
    selected_indices = {}
    mapping_list = list(mapping.keys())
    d1, d2 = dims
    coords_2d = coords[:, [d1, d2]]
    
    # Store types for the legend/printout
    point_types = {} 

    for cluster_id in [0, 1, 2]:
        idx = np.where(labels == cluster_id)[0]
        if len(idx) < 3:
            print(f"Cluster {cluster_id} too small to sample.")
            continue
            
        cluster_coords = coords_2d[idx]
        
        # 1. Find Centroid
        centroid_vec = cluster_coords.mean(axis=0)
        dist_to_centroid = np.linalg.norm(cluster_coords - centroid_vec, axis=1)
        closest_idx = idx[np.argmin(dist_to_centroid)]
        
        # 2. Find Extrema (Diameter)
        dists = cdist(cluster_coords, cluster_coords, 'euclidean')
        i, j = np.unravel_index(np.argmax(dists), dists.shape)
        ext_idx_a = idx[i]
        ext_idx_b = idx[j]
        
        # Initialize list for this cluster
        cluster_samples = [closest_idx, ext_idx_a, ext_idx_b]
        types = ["Centroid", "Extreme A", "Extreme B"]
        
        # 3. Sample Intermediate Points for larger clusters
        # Logic: If > 20 points, add 1 per side. If > 50, add 2 per side.
        n_interp = 0
        if len(idx) > 50: n_interp = 2
        elif len(idx) > 20: n_interp = 1
        
        if n_interp > 0:
            # Theoretical targets between Centroid and Extremes
            # np.linspace(0, 1) where 0 is centroid and 1 is extreme
            # we exclude 0 and 1 using [1:-1]
            for ext_vec, suffix in zip([coords_2d[ext_idx_a], coords_2d[ext_idx_b]], ["A", "B"]):
                targets = np.linspace(centroid_vec, ext_vec, n_interp + 2)[1:-1]
                
                for step, target in enumerate(targets):
                    # Find real point closest to the interpolation target
                    d_target = np.linalg.norm(cluster_coords - target, axis=1)
                    interp_idx = idx[np.argmin(d_target)]
                    
                    if interp_idx not in cluster_samples:
                        cluster_samples.append(interp_idx)
                        types.append(f"Mid {suffix}-{step+1}")

        selected_indices[cluster_id] = cluster_samples
        point_types[cluster_id] = types

    # --- Output Results ---
    print(f"{'Cluster':<8} | {'Type':<12} | {'Key':<15} | {'2D Coords'}")
    print("-" * 75)
    
    for cid, s_indices in selected_indices.items():
        for i, pt_idx in enumerate(s_indices):
            key = mapping_list[pt_idx]
            c = coords_2d[pt_idx]
            print(f"{cid:<8} | {point_types[cid][i]:<12} | {key:<15} | ({c[0]:.3f}, {c[1]:.3f})")
            
    # --- Visualization ---
    plt.figure(figsize=(11, 8))
    plt.scatter(coords_2d[:, 0], coords_2d[:, 1], c='gray', alpha=0.5, s=35, label="All Neurons")
    
    # Color groups for clusters
    cluster_colors = {0: 'YlGn', 1: 'PuBu', 2: 'OrRd'}
    
    for cid, s_indices in selected_indices.items():
        # Map indices to a color gradient so intermediate points are visible
        cmap = plt.cm.get_cmap(cluster_colors[cid])
        colors = cmap(np.linspace(0.4, 0.9, len(s_indices)))
        
        for i, pt_idx in enumerate(s_indices):
            label_str = f"C{cid} {point_types[cid][i]}"
            # Use different markers: Star for centroid, Diamond for Mid, Triangle for Extreme
            marker = '*' if "Centroid" in label_str else ('^' if "Extreme" in label_str else 'D')
            
            plt.scatter(coords_2d[pt_idx, 0], coords_2d[pt_idx, 1], 
                        color=colors[i], marker=marker, s=150, 
                        edgecolors='black', zorder=10, label=label_str)

    plt.xlabel(f"DC{d1+1}"); plt.ylabel(f"DC{d2+1}")
    plt.title("Path Sampling: Centroid, Intermediates, and Extremes")
    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize='small', ncol=1)
    plt.tight_layout()
    plt.show()
    
    return selected_indices


def sample_cluster_extremes_2d(coords, labels, mapping, dims=(0, 1)):
    """
    Samples points from clusters (0, 1, 2) in 2D.
    Guarantees at least 5 points per cluster (Centroid, 2 Extremes, 2 Midpoints).
    Returns dictionary of indices and a flat list of cell keys.
    """
    selected_indices = {}
    sampled_keys = []
    mapping_list = list(mapping.keys())
    d1, d2 = dims
    coords_2d = coords[:, [d1, d2]]
    
    point_types = {} 

    for cluster_id in [0, 1, 2]:
        idx = np.where(labels == cluster_id)[0]
        if len(idx) < 3:
            print(f"Cluster {cluster_id} too small to sample.")
            continue
            
        cluster_coords = coords_2d[idx]
        
        # 1. Find Centroid
        centroid_vec = cluster_coords.mean(axis=0)
        dist_to_centroid = np.linalg.norm(cluster_coords - centroid_vec, axis=1)
        closest_idx = idx[np.argmin(dist_to_centroid)]
        
        # 2. Find Extrema (Diameter)
        dists = cdist(cluster_coords, cluster_coords, 'euclidean')
        i, j = np.unravel_index(np.argmax(dists), dists.shape)
        ext_idx_a = idx[i]
        ext_idx_b = idx[j]
        
        # Initialize with mandatory Centroid and Extremes
        cluster_samples = [closest_idx, ext_idx_a, ext_idx_b]
        types = ["Centroid", "Extreme A", "Extreme B"]
        
        # 3. Interpolate Midpoints (Minimum 1 per side to reach 5 total)
        # Scale interpolation if cluster is very large
        n_per_side = 2 if len(idx) > 50 else 1
        
        for ext_vec, suffix in zip([coords_2d[ext_idx_a], coords_2d[ext_idx_b]], ["A", "B"]):
            # Create targets between centroid and extreme
            targets = np.linspace(centroid_vec, ext_vec, n_per_side + 2)[1:-1]
            
            for step, target in enumerate(targets):
                d_target = np.linalg.norm(cluster_coords - target, axis=1)
                interp_idx = idx[np.argmin(d_target)]
                
                # Ensure we don't pick the same neuron twice
                if interp_idx not in cluster_samples:
                    cluster_samples.append(interp_idx)
                    types.append(f"Mid {suffix}-{step+1}")
                else:
                    # If duplicate, find the next closest available
                    sorted_neigh = np.argsort(d_target)
                    for n_idx in sorted_neigh:
                        candidate = idx[n_idx]
                        if candidate not in cluster_samples:
                            cluster_samples.append(candidate)
                            types.append(f"Mid {suffix}-{step+1}")
                            break

        selected_indices[cluster_id] = cluster_samples
        point_types[cluster_id] = types
        
        # Append keys to the flat list
        for p_idx in cluster_samples:
            sampled_keys.append(mapping_list[p_idx])

    # --- Output Results ---
    print(f"{'Cluster':<8} | {'Type':<12} | {'Key':<15} | {'2D Coords'}")
    print("-" * 75)
    
    for cid, s_indices in selected_indices.items():
        for i, pt_idx in enumerate(s_indices):
            key = mapping_list[pt_idx]
            c = coords_2d[pt_idx]
            print(f"{cid:<8} | {point_types[cid][i]:<12} | {key:<15} | ({c[0]:.3f}, {c[1]:.3f})")
            
    # --- Visualization ---
    plt.figure(figsize=(11, 8))
    # Background using requested alpha and size
    plt.scatter(coords_2d[:, 0], coords_2d[:, 1], c='gray', alpha=0.5, s=30, label="All Neurons")
    
    # Matching your branch plot logic with 'rainbow' scheme for the cluster markers
    # but using specific ramps for contrast
    cluster_cmaps = {0: 'Blues', 1: 'Greens', 2: 'Reds'}
    
    for cid, s_indices in selected_indices.items():
        cmap = plt.cm.get_cmap(cluster_cmaps[cid])
        colors = cmap(np.linspace(0.4, 0.9, len(s_indices)))
        
        for i, pt_idx in enumerate(s_indices):
            label_str = f"C{cid} {point_types[cid][i]}"
            marker = '*' if "Centroid" in label_str else ('^' if "Extreme" in label_str else 'D')
            
            plt.scatter(coords_2d[pt_idx, 0], coords_2d[pt_idx, 1], 
                        color=colors[i], marker=marker, s=200, 
                        edgecolors='black', zorder=10, label=label_str)

    plt.xlabel(f"DC{d1+1}"); plt.ylabel(f"DC{d2+1}")
    plt.title("Sampled Points: Interpolated Path Sampling (5+ pts/cluster)")
    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize='small', ncol=1)
    plt.tight_layout()
    plt.show()
    
    return selected_indices, sampled_keys

def plot_manifold_branches(coords, min_cluster_size=15, min_samples=5, alpha=0.9):
    """
    Uses HDBSCAN to identify and label discrete branches/arms of the manifold.
    
    Parameters:
    - coords: The diffusion map coordinates (diffmap_y).
    - min_cluster_size: The smallest grouping that can be considered an 'arm'.
    - min_samples: Controls how conservative the clustering is (higher = more noise).
    """
    # 1. Initialize and Fit HDBSCAN
    # We cluster in the full manifold space (all DC components provided)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        prediction_data=True
    )
    # get clusters in 2 dimensions
    cluster_labels = clusterer.fit_predict(coords[:, :2])
    
    # 2. Prepare for Plotting
    unique_labels = np.unique(cluster_labels)
    n_clusters = len([l for l in unique_labels if l >= 0])
    print(f"Manifold Analysis: Identified {n_clusters} major branches.")
    
    # Use a broad qualitative colormap
    cmap = plt.cm.get_cmap('tab20') 
    
    # 3. Create the Plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    legend_elements = []
    
    for label in unique_labels:
        mask = (cluster_labels == label)
        
        if label == -1:
            # Noise/unassigned points
            color = (0.5, 0.5, 0.5, 0.1) # Light gray
            lbl = "Noise / Junctions"
        else:
            # Map cluster index to colormap
            color = cmap(label % 20)
            lbl = f"Branch {label}"
            
            # Add to legend only if it's a real branch
            legend_elements.append(
                Line2D([0], [0], marker='o', color='w', label=lbl,
                       markerfacecolor=color, markersize=10)
            )
            
        ax.scatter(
            coords[mask, 0], coords[mask, 1], coords[mask, 2], 
            color=color, s=20, alpha=alpha if label >= 0 else 0.1
        )

    ax.set_xlabel("DC1")
    ax.set_ylabel("DC2")
    ax.set_zlabel("DC3")
    ax.set_title(f"Manifold Branch Decomposition (HDBSCAN)\n{n_clusters} Arms Identified")
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    
    # Place legend
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.05, 0.5), title="Arms")
    
    plt.show()
    return cluster_labels

def sample_cluster_extremes(coords, labels, mapping):
    """
    Samples 3 points from clusters 0, 1, and 2:
    - 1 closest to centroid
    - 2 maximally distant from each other (the diameter)
    """
    selected_indices = {}
    mapping_list = list(mapping.keys())
    
    for cluster_id in [0, 1, 2]:
        # Get indices of points in this cluster
        idx = np.where(labels == cluster_id)[0]
        if len(idx) < 3:
            print(f"Cluster {cluster_id} too small to sample.")
            continue
            
        cluster_coords = coords[idx]
        
        # 1. Find point closest to Centroid
        centroid = cluster_coords.mean(axis=0)
        dist_to_centroid = np.linalg.norm(cluster_coords - centroid, axis=0)
        closest_idx = idx[np.argmin(dist_to_centroid)]
        
        # 2. Find two points maximally distant from each other (Diameter)
        # Compute pairwise distances within the cluster
        dists = cdist(cluster_coords, cluster_coords, 'euclidean')
        # Get the pair with max distance
        i, j = np.unravel_index(np.argmax(dists), dists.shape)
        dist_max_idx_1 = idx[i]
        dist_max_idx_2 = idx[j]
        
        selected_indices[cluster_id] = [closest_idx, dist_max_idx_1, dist_max_idx_2]
        
    # --- Output Results ---
    print(f"{'Cluster':<8} | {'Type':<12} | {'Key':<15} | {'Coordinates (DC1, DC2, DC3)'}")
    print("-" * 70)
    
    all_selected = []
    for cid, s_idx in selected_indices.items():
        types = ["Centroid", "Extreme A", "Extreme B"]
        for i, pt_idx in enumerate(s_idx):
            key = mapping_list[pt_idx]
            c = coords[pt_idx]
            all_selected.append(pt_idx)
            print(f"{cid:<8} | {types[i]:<12} | {key:<15} | ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})")
            
    # --- Visualization ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot all points in light gray background
    ax.scatter(coords[:,0], coords[:,1], coords[:,2], c='gray', alpha=0.1, s=10)
    
    # Plot selected points with high visibility
    colors = ['red', 'green', 'blue'] # One color per cluster
    markers = ['*', 'o', '^'] # Centroid, Ext A, Ext B
    
    for cid, s_idx in selected_indices.items():
        for i, pt_idx in enumerate(s_idx):
            ax.scatter(coords[pt_idx, 0], coords[pt_idx, 1], coords[pt_idx, 2], 
                       color=colors[cid], marker=markers[i], s=150, edgecolors='black',
                       label=f"C{cid} {['Ctr', 'ExA', 'ExB'][i]}")

    ax.set_title("Sampled Points: Cluster Centroids & Extremes")
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax.legend(loc='center left', bbox_to_anchor=(1.1, 0.5))
    plt.show()
    
    return selected_indices

def plot_manifold_branches_2d(coords, min_cluster_size=15, min_samples=5, alpha=0.9, dims=(0, 1)):
    import hdbscan
    from matplotlib.lines import Line2D
    
    d1, d2 = dims
    
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        prediction_data=True
    )
    cluster_labels = clusterer.fit_predict(coords[:, [d1, d2]])
    
    unique_labels = np.unique(cluster_labels)
    valid_labels = [l for l in unique_labels if l >= 0]
    n_clusters = len(valid_labels)
    print(f"2D Manifold Analysis: Identified {n_clusters} major branches.")
    
    # Use turbo colormap
    cmap = plt.cm.get_cmap('rainbow') 
    fig, ax = plt.subplots(figsize=(10, 8))
    
    legend_elements = []
    
    for label in unique_labels:
        mask = (cluster_labels == label)
        
        if label == -1:
            color = (0.5, 0.5, 0.5, 0.1) # Light gray for noise
            lbl = "Noise / Junctions"
        else:
            # FIX: Normalize the label index to [0.0, 1.0] 
            # We divide by the total number of clusters to spread colors across the map
            color_idx = label / max(1, n_clusters - 1)
            color = cmap(color_idx)
            lbl = f"Branch {label}"
            
            legend_elements.append(
                Line2D([0], [0], marker='o', color='w', label=lbl,
                       markerfacecolor=color, markersize=10)
            )
            
        ax.scatter(
            coords[mask, d1], coords[mask, d2], 
            color=color, s=30, alpha=alpha if label >= 0 else 0.1
        )

    ax.set_xlabel(f"DC{d1+1}")
    ax.set_ylabel(f"DC{d2+1}")
    ax.set_title(f"2D Branch Decomposition (HDBSCAN)\n{n_clusters} Arms Identified")
    
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.02, 0.5), title="Arms")
    plt.tight_layout()
    plt.show()
    
    return cluster_labels

def plot_manifold_density(coords):
    """Colors manifold by point density using KDE"""
    xy = coords[:, :2].T
    kde = gaussian_kde(xy)
    density = kde(xy)
    plot_manifold_attr(coords, density, "Manifold Density", cmap='magma')