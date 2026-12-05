import numpy as np
import matplotlib.pyplot as plt
import torch
from src.trajectory_generator import TrajectoryGenerator
from src.linear_transformations import rotation

#####################
### ACTIVITY MAPS ###
#####################

def compute_bin_indices(pos_test, base_bins=20, bounds=None):
    """
    Computes bin indices for 2D data (e.g. x/y coordinates) based on the data ranges, with a fixed number of bins. 
    Supplying the arena bounds makes bins comparable across independently sampled datasets. 
    If omitted, each dataset's observed range is used.
    
    Args:
        pos_test (tensor): tensor of x and y coordinates.
        base_bins (int): Base number of bins to use for the larger dimension.
        bounds (tuple or None): Optional fixed bounds as (x_min, x_max, y_min, y_max).
    
    Returns:
        x_bin (ndarray): Bin indices for x coordinates.
        y_bin (ndarray): Bin indices for y coordinates.
        num_bins_x (int): Number of bins used for x dimension.
        num_bins_y (int): Number of bins used for y dimension.
    """
    # This reshapes the tensor so each ROW is a data point and each COLUMN is a neuron.
    x_y = pos_test.reshape(-1, 2)

    # Extract x and y for the axes
    x = x_y[:, 0]
    y = x_y[:, 1]

    # Scale bins proportionally to data ranges
    #num_bins_x = max(int(base_bins * x_range / y_range), 5)  # At least 5 bins
    num_bins_x = base_bins
    num_bins_y = base_bins
    #print(f"Data ranges - X: {x_range:.3f}, Y: {y_range:.3f}")
    #print(f"Bin counts - X: {num_bins_x}, Y: {num_bins_y}")
    #print(f"Bin sizes - X: {x_range/num_bins_x:.3f}, Y: {y_range/num_bins_y:.3f}")

    # Use a common coordinate frame when comparing maps from different samples.
    if bounds is None:
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
    else:
        x_min, x_max, y_min, y_max = bounds
    edges_x = np.linspace(x_min, x_max, num_bins_x + 1)
    edges_y = np.linspace(y_min, y_max, num_bins_y + 1)

    # Digitize positions into bin indices: This gives us for all x, y coordinates the corresponding bin index, e.g. -9.7 would be in the first bin -> 1
    x_bin = np.digitize(x, edges_x) - 1  # subtract 1 so bins start indexing at 0 (digitize by default starts at 1)
    y_bin = np.digitize(y, edges_y) - 1

    # Clip indices in case values fall across boundary due to rounding -> Values can only be between 0 and num_bins-1
    x_bin = np.clip(x_bin, 0, num_bins_x - 1)
    y_bin = np.clip(y_bin, 0, num_bins_y - 1)
    return x_bin, y_bin, num_bins_x, num_bins_y

def compute_activity_map(options, neuron_index, h_out, x_bin, y_bin, num_bins_x, num_bins_y, data_set_size=None, shuffle=False):
    """
    Computes a 2D average activation map for a single neuron using by binning input data with respect to passed x and y bins.

    Args:
        neuron_index (int): Index of the neuron to analyze.
        h_out (tensor): 2D tensor of shape [time_steps, num_neurons, t] containing the activations of all hidden neurons
        x_bin (ndarray): 1D array of bin indices for x coordinates.
        y_bin (ndarray): 1D array of bin indices for y coordinates.
        num_bins_x (int): Number of bins in x dimension.
        num_bins_y (int): Number of bins in y dimension.
        data_set_size (int): optional dataset size, for test dataset
    
    Returns:
        activity_map (ndarray): 2D array of shape [num_bins_x, num_bins_y] containing the average activation of the specified neuron in each bin.
    """
    # Test data size can also be given
    if data_set_size is None:
        data_set_size = options.batch_size

    # This reshapes the tensor so each ROW is a data point and each COLUMN is a neuron.
    n_datapoints = data_set_size * options.sequence_length
    hidden_states = h_out.reshape(n_datapoints, -1)
    
    # Turn into numpy readable object
    activity = hidden_states[:, neuron_index].detach().numpy() if hasattr(hidden_states[:, neuron_index], 'numpy') else hidden_states[:, neuron_index]

    # Initialize the 2D map with NaNs (so unused areas stay blank)
    activity_map = np.full((num_bins_x, num_bins_y), np.nan)

    # Vectorized binning: map bin coordinates into a 1D index array for efficiency -> e.g. (3,5) becomes 65, if num_bins = 20
    bin_indices = x_bin * num_bins_y + y_bin

    # Use bincount to sum activations for each bin, then divide by counts to get mean
    sums = np.bincount(bin_indices, weights=activity, minlength=num_bins_x * num_bins_y)
    counts = np.bincount(bin_indices, minlength=num_bins_x * num_bins_y)
    
    # Reshape to 2D and compute means (avoid division by zero)
    activity_map.flat[counts > 0] = sums[counts > 0] / counts[counts > 0]

    # If shuffle==True, shuffle bins
    if shuffle:
        seed=0
        rng = np.random.default_rng(seed)
        filled = ~np.isnan(activity_map)
        flat = activity_map[filled] # only the valid values
        rng.shuffle(flat)
        activity_map[filled] = flat # reassigned to random filled bins

    return activity_map


##################
### BAND SCORE ###
##################

def generate_sinusoidal_band_patterns(k_low = -2.0, k_high = 2.0, k_step = 0.1, base_bins = 20, save_image = False, save_path = "graphics/all_band_patterns_to_compare.png"):
    """
    By iterating over two different values k1 & k2, we generates sinus-like patterns in 2D space with various orientations and spacings. 
    These are later compared with rate maps to identify "band cells".
    The relation of k1 and k2 yields different orientations of bands, the absolute sizes of k1 and k2 determines the spacing.
    For all parameters, default values are recommended.

    Args:
        k_low (float): lower (negative) bound of generated spacings (lower -> larger spacings included)
        k_high (float): upper (positive) bound of generated spacings (higher -> larger spacings included)
        k_step (float): step that says how many patterns should be created within an interval
        base_bins (int): base bins of one side of the activity map -> in total, there are base_bins x base_bins.
        save_image (Bool): whether to save the image
        save_path (str): where to save the image
    
    Returns:
        patterns (array): resulting patterns of shape (num_kx, num_ky, num_x, num_y)
    """
    # ---- Parameters ----
    K = np.arange(k_low, k_high + k_step, k_step)

    # ---- Grid ----
    x = np.linspace(0, 2, base_bins)
    y = np.linspace(0, 2, base_bins)
    X, Y = np.meshgrid(x, y)

    # Make result tensor and a very big figure
    patterns = torch.zeros((len(K), len(K), len(x), len(y)))
    num_plots_side = len(K)
    if save_image:
        fig, axs = plt.subplots(num_plots_side, num_plots_side, figsize=(num_plots_side*2, num_plots_side*2))

    # ---- 2D sinusoidal function ----
    for k1 in range(len(K)):
        for k2 in range(len(K)):   # -> their relation yields orientation of bands. The absolute size gives the spacing. Possible vallues: K= {0,0.1,...,2.0}
            kx = K[k1]
            ky = K[k2]
            if abs(kx) >=1.0 or abs(ky) >=1.0:  # omit patterns with both k close to zero -> are not "stripy" enough
                pattern = np.sin(2 * np.pi * (kx * X + ky * Y))
                patterns[k1, k2] = torch.tensor(pattern)

            # ---- Plot (top-down heatmap) ----
            if save_image:
                axs[k1, k2].set_title(f'kx={round(kx, 2)}, ky={round(ky, 2)}')
                axs[k1, k2].imshow(pattern, extent=[0,2,0,2], origin='lower', cmap='coolwarm')
                axs[k1, k2].set_xlabel("X")
                axs[k1, k2].set_ylabel("Y")

    # Save plot
    if save_image:
        plt.tight_layout()
        plt.savefig(save_path, format="png")
        plt.close(fig)

    return patterns # shape: (num_kx, num_ky, num_x, num_y), e.g. (41, 41, 100, 100)


def compute_band_scores(activity_maps, patterns):
    """
    Computes band scores for a list of activity maps by comparing them against given band patterns.
    Comparison is done by first normalizing, then computing Pearson correlation. 
    Returns the max correlation with any pattern, which is the band score, and also the index of this pattern for inspection.

    Args:
        activity_maps (list of arrays): list of length N, each (20,20) array
        patterns (tensor): band patterns of shape (K, K, 20, 20)

    Returns:
        max_corrs: tensor of shape (N,) -> max correlation per neuron
        best_idx: tensor of shape (N, 2) -> (k1, k2) index of best pattern
    """

    # Convert activity maps to tensor
    A = torch.tensor(np.stack(activity_maps), dtype=torch.float32)  # (N, 20, 20)
    
    # Make unvisited bins 0 instead of nan
    A = torch.nan_to_num(A, nan=0.0)
    for i, m in enumerate(A):
        if np.isnan(m).any():
            print(f"NaNs in activity map {i}")
            print("min:", np.nanmin(m))
            print("max:", np.nanmax(m))

    # Flatten
    A = A.view(A.shape[0], -1)                  # (N, 400)
    P = patterns.view(-1, patterns.shape[-2] * patterns.shape[-1])  # (K*K, 400)

    # Normalize (zero mean, unit std) for correlation
    A = (A - A.mean(dim=1, keepdim=True)) / (A.std(dim=1, keepdim=True) + 1e-8)
    P = (P - P.mean(dim=1, keepdim=True)) / (P.std(dim=1, keepdim=True) + 1e-8)

    # Number of elements
    n = A.shape[1]

    # Pearson correlation is dot product with normalization by n
    corr = torch.matmul(A, P.T) / n

    # Get max correlation and index
    max_corrs, best_flat_idx = corr.max(dim=1)

    # Convert flat index → (k1, k2)
    K = patterns.shape[0]
    k1 = best_flat_idx // K
    k2 = best_flat_idx % K
    best_idx = torch.stack([k1, k2], dim=1)

    return max_corrs, best_idx



##########################
#### PLACE CELL SCORE ####
##########################

def compute_place_cell_scores(activity_maps, sigma_min=1.0, sigma_max=3.0, softening_param=0.5):
    """
    Compute place cell scores for a list of rate maps by comparing rate maps with candidate Gaussians via correlation.
    Correlation with the best candidate Gaussian is the base of the place cell score.
    Activity in the rate map outside of the selected Gaussian is also penalized (for this, a softening parameter for the shape of the Gaussian is applied).
    A 0s activity map would have a score of zero, a negative score means a negative correlation, i.e. there is spatial tuning in other forms!
    
    Parameters:
        activity_maps (list of np.array): activity map for each neuron, each has shape (20, 20)
        sigma_min (float): min standard deviation for Gaussians
        sigma_max (float): max standard deviation for Gaussians
        softening_param (float): how much the Gaussian is softened when penalizing outside activity
    
    Returns:
        placeness (tensor): place cell score for each neuron
        best_sigmas (tensor): standard deviation of best candidate Gaussian, for each neuron
        center_indices (tensor): center of max activity/Gaussian, for each neuron
    """
    ams = torch.tensor(np.array(activity_maps), dtype=torch.float32) # shape [num_hidden, base_bins, base_bins]
    num_hidden = ams.shape[0]
    base_bins = ams.shape[1]

    # ---------- Step 1: Find bin with largest activity to fit Gaussian here ----------
    # Flatten the last two dimensions and get (flattened) index for max value
    flat_idx = ams.view(num_hidden, -1).argmax(dim=1)
    row_idx = flat_idx // base_bins
    col_idx = flat_idx % base_bins
    center_indices = torch.stack([row_idx, col_idx], dim=1).float() # shape [4096, 2]
    #max_vals = ams[torch.arange(num_hidden), row_idx, col_idx]

    # ---------- Step 2: Make 2D Gaussians over a range of sigma (std) values, centered around the max activity values ----------
    # Get bin coordinates (base_bins x base_bins)
    yy, xx = torch.meshgrid(torch.arange(base_bins), torch.arange(base_bins), indexing="ij")
    bin_coordinates = torch.stack([yy, xx], dim=-1).float()  # [num_bins, num_bins, 2]

    # Get sigmas
    sigmas = torch.arange(sigma_min, sigma_max, step=0.1)
    sigmas_flattened = sigmas.view(1, -1, 1, 1)

    # Compute the distance (in bins) from the max location (over all neurons) for each pair of bin coordinates
    # bin_coordinates: [B, B, 2], center_indices: [H, 2], sigmas_flattened: [1, S, 1, 1]    
    delta = bin_coordinates.unsqueeze(0).unsqueeze(0) - center_indices.unsqueeze(1).unsqueeze(1).unsqueeze(1)  # shape: [N, 1, B, B, 2] -> extra dim for sigma
    dist = (delta**2).sum(-1) # shape [N, 1, B, B]

    # Create 2D Gaussians with this distance to max for the whole tensor of sigmas
    gaussians = torch.exp(-dist/(2*sigmas_flattened**2)) # shape [N, S, B, B]

    # ---------- Step 3: Correlate activity maps with the 2D Gaussians to choose the best fitting sigma ----------
    # Normalize activity map
    ams_normalized = ams / (ams.sum(dim=(1,2), keepdim=True) + 1e-8)
    R_flat = ams_normalized.view(num_hidden, -1)  # [N, B*B]
    G_flat = gaussians.view(num_hidden, len(sigmas), -1)  # [N, S, B*B]

    # For the correlation we need the centered activity map and centered Gaussian
    R_mean = R_flat.mean(dim=1, keepdim=True) # shape [N, 1]
    R_centered = R_flat - R_mean # shape [N, B*B]
    G_mean = G_flat.mean(dim=2, keepdim=True) # shape [N, S, 1]
    G_centered = G_flat - G_mean # shape [N, S, B*B]

    # Pearson correlation of two matrices A and B is: ( sum( (a_i - a_mean) * (b_i - b_mean) ) / ( sqrt(sum( (a_i - a_mean) **2 )) * sqrt(sum( (b_i - b_mean) **2 )) )
    numerator = (R_centered.unsqueeze(1) * G_centered).sum(dim=2)  # we need an additional dim for R_centered because G is a list of gaussians
    denominator = (
        torch.norm(R_centered, dim=1, keepdim=True) *
        torch.norm(G_centered, dim=2)
    )

    # Avoid zero division
    corr = numerator / (denominator + 1e-8)  # [N, S]

    # Get best correlation over the possible sigmas -> best fitting Gaussian
    best_corr, best_sigmas_idx = corr.max(dim=1)
    best_sigmas = sigmas[best_sigmas_idx]

    # ---------- Step 4: Add outside field activity penalty ----------
    G_best = gaussians[torch.arange(num_hidden), best_sigmas_idx]  # [N, B, B]

    # Allow heavier tails by softening the tested Gaussian
    softening_param = softening_param
    G_best_soft = G_best ** softening_param
    outside_weight = 1.0 - G_best_soft

    outside_activity = (ams_normalized * outside_weight).sum(dim=(1,2))
    total_activity = ams_normalized.sum(dim=(1,2))
    outside_ratio = outside_activity / (total_activity + 1e-8)

    lambda_penalty = 1.0  # tuning parameter
    placeness = best_corr - lambda_penalty * outside_ratio
    # Normalized
    #placeness_z = (placeness - placeness.mean()) / (placeness.std() + 1e-8)
    
    print(f'Maximum placeness: {placeness.max()}, Minimum placeness: {placeness.min()}, Mean placeness: {placeness.mean()}')
    
    return placeness, best_sigmas, center_indices


def get_place_cell_idx(options, model, place_cells, landmarks, threshold = 0.3, social_place_cells = False, shuffle=False):
    # Iterate over environments to find place cells in each
    place_cells_idx_set = set()
    place_cell_top_tens = set()
    cell_types_idx_dict = {}

    # If separate_envs (result dictionary for place cells for each env)
    place_cells_per_env = {}

    batch_size_test = 40000
    options.sequence_length = 5
    options.num_envs = 1

    for env_id in range(landmarks.shape[0]):
        # choose one environment
        landmarks_env = landmarks[env_id,:,:].unsqueeze(0)
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
        inputs, _, self_pos, _, _, other_pos, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)

        # Inference
        with torch.no_grad():
            _, h_out = model.predict(inputs)
        num_neurons = h_out.shape[2]

        # Use fixed arena bounds so bins represent the same world coordinates.
        bounds = (-options.box_width / 2, options.box_width / 2,
                  -options.box_height / 2, options.box_height / 2)
        # Compute bin indices
        if social_place_cells: # -> based on other agent's position
            x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(other_pos, base_bins=20, bounds=bounds)
        else: # -> based on own position
            x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(self_pos, base_bins=20, bounds=bounds)
        
        # compute activity maps for all neurons
        activity_maps = [compute_activity_map(options, n, h_out, x_bin, y_bin, num_bins_x, num_bins_y, data_set_size=batch_size_test, shuffle=shuffle) for n in range(num_neurons)]
        
        # Compute (social) place cell scores and detect (social) place cells
        placeness, best_sigmas, center_indices = compute_place_cell_scores(activity_maps, sigma_min=1.0, sigma_max=5.0)
        place_cells_idx = torch.where(placeness >threshold)[0].tolist()
        place_cells_idx_set.update(place_cells_idx)

        # For separate_envs condition, add IDs to result dict entry for this env
        place_cells_per_env[env_id] = place_cells_idx

        # Get inactive cells and save with place cell ids to compare later
        inactive_idx = find_inactive_cells(activity_maps)
        cell_types_idx_dict[env_id] = {'inactive_idx': inactive_idx, 'place_cells_idx': place_cells_idx}
        
        # Get top ten place cells (top one for each env)
        for i in range(10):
            top = int(placeness.argsort(descending=True)[i].item())
            place_cell_top_tens.add(top)

    return place_cells_idx_set, place_cell_top_tens, cell_types_idx_dict, placeness, best_sigmas, center_indices, place_cells_per_env

######################
### INACTIVE CELLS ###
######################

def find_inactive_cells(activity_maps):
    """
    Returns indexes of inactive hidden cells for a list of rate maps.
    """
    ams = torch.tensor(np.array(activity_maps), dtype=torch.float32) # shape [num_hidden, base_bins, base_bins]
    num_hidden = ams.shape[0]
    base_bins = ams.shape[1]
    stds = ams.flatten(1).std(dim=1)
    dead_mask = stds < 1e-10
    dead_indices = torch.where(dead_mask)[0]
    return dead_indices


#####################
### FOR REMAPPING ###
#####################

def normalize_map(activity_map):
    """
    Normalizes a rate map to [0,1] so maps are comparable across cells/environments.

    mode="max":  divide by peak -> values in [0, 1] (standard for overlap)
    mode="sum":  divide by total -> probability-like map
    """
    m = np.nan_to_num(np.asarray(activity_map, dtype=np.float64), nan=0.0) # NaNs (unvisited bins) are set to 0
    peak = m.max()
    return m / peak if peak > 1e-12 else m * 0.0


def generate_spc_activity_maps_2_datasets(options, model, place_cells, landmarks, social_place_cell_idx_set, batch_size=40000, base_bins=20):
    """Generate two independent sets of social-cell maps for each environment.
    Maps are dictionaries keyed by social place cell IDs.
    The same fixed world-coordinate bins are used in every environment and
    dataset so corresponding map cells refer to the same positions.
    The two dictionaries have different datasets.
    """
    neuron_ids = sorted(social_place_cell_idx_set)
    # Make result dicts
    maps_by_dataset = [[dict() for _ in range(landmarks.shape[0])], [dict() for _ in range(landmarks.shape[0])]]

    previous_sequence_length = options.sequence_length
    previous_num_envs = options.num_envs
    options.sequence_length = 5
    options.num_envs = 1

    try:
        # Separate calls to get_test_batch sample independent trajectories.
        for dataset_maps in maps_by_dataset:
            for env_id in range(landmarks.shape[0]):
                # We generate new test data for each env
                landmarks_env = landmarks[env_id].unsqueeze(0)
                generator = TrajectoryGenerator(options, place_cells, landmarks_env)
                inputs, _, _, _, _, other_pos, _, _, _, _ = generator.get_test_batch(batch_size=batch_size)
                with torch.no_grad():
                    _, h_out = model.predict(inputs)

                # Generate activity maps for the social place cells 
                bounds = (-options.box_width / 2, options.box_width / 2,
                          -options.box_height / 2, options.box_height / 2)
                x_bin, y_bin, bins_x, bins_y = compute_bin_indices(
                    other_pos, base_bins=base_bins, bounds=bounds
                )
                for neuron_id in neuron_ids:
                    dataset_maps[env_id][neuron_id] = compute_activity_map(
                        options, neuron_id, h_out, x_bin, y_bin, bins_x, bins_y,
                        data_set_size=batch_size,
                    )
                del h_out
    finally:
        options.sequence_length = previous_sequence_length
        options.num_envs = previous_num_envs

    return maps_by_dataset[0], maps_by_dataset[1]


def field_center_distance(c1, c2):
    """
    Returns Euclidean distance between two field centers (in bins) (as returned by compute_place_cell_scores).
    c1, c2: [x,y] coordinates of two place cell centers.
    """
    d_row = abs(c1[0] - c2[0])
    d_col = abs(c1[1] - c2[1])

    return np.sqrt((d_row) ** 2 + (d_col) ** 2)

def map_correlation(map1, map2):
    """Return Pearson correlation between two flattened rate maps."""
    map1 = np.asarray(map1, dtype=np.float64)
    map2 = np.asarray(map2, dtype=np.float64)
    if map1.shape != map2.shape:
        raise ValueError("Rate maps must have the same shape to compute correlation")
    map1 = map1.ravel()
    map2 = map2.ravel()
    map1 = map1 - map1.mean()
    map2 = map2 - map2.mean()
    denominator = np.linalg.norm(map1) * np.linalg.norm(map2)
    return float(np.dot(map1, map2) / denominator) if denominator > 1e-12 else 0.0

def compute_remapping_matrices(activity_maps_1, activity_maps_2, social_place_cell_idx_set):
    """
    Calculates center-distance, Pearson-correlation, and Jaccard matrices for
    two different collections of activity-map matrices.
    Both input matrices have an activity map for each of the 10 envs and each social place cell.
    But they are e.g. made using different test data -> The activity maps of the same env can be slightly different in activity_maps_1 vs. activity_maps_2.

    Args:
        activity_maps_1, activity_maps_2: per-environment collections of maps,
            with one rate map per selected social place cell.
        social_place_cell_idx_set: set of social place cells (the same for both entries)

    Returns:
        center_dist_matrix: [n_env, n_env], distances in bins (lower is more similar)
        correlation_matrix: [n_env, n_env], mean Pearson correlations in [-1, 1]
        jaccard_matrix:     [n_env, n_env], mean fuzzy Jaccard similarities in [0, 1]
    """
    if len(activity_maps_1) != len(activity_maps_2):
        raise ValueError("Both datasets must contain the same number of environments")
    n_env = len(activity_maps_1)
    neuron_ids = sorted(social_place_cell_idx_set)

    # Make empty results matrices
    center_dist_matrix = np.full((n_env, n_env), np.nan)
    correlation_matrix = np.full((n_env, n_env), np.nan)

    # For both entry matrices, compute place field centers and normalized maps for each environment & spc
    centers_all_1, centers_all_2 = {}, {}     # centers_all[env][neuron] = (row, col)
    norm_maps_all_1, norm_maps_all_2 = {}, {}   # norm_maps_all[env][neuron] = normalized map
    for env in range(n_env):
        maps1 = activity_maps_1[env]
        maps2 = activity_maps_2[env]
        centers_all_1[env], centers_all_2[env] = {}, {}
        norm_maps_all_1[env], norm_maps_all_2[env] = {}, {}
        for n in neuron_ids:
            # Set all NaNs to 0.0
            m1 = np.nan_to_num(np.asarray(maps1[n], dtype=np.float64), nan=0.0)
            m2 = np.nan_to_num(np.asarray(maps2[n], dtype=np.float64), nan=0.0)
            # select center idx -> bin of max activity. Unravel index from 1D to 2D (argmax returns 1D index of the max) -> e.g., idx=[0,0] is top left
            idx1 = np.unravel_index(np.argmax(m1), m1.shape)
            idx2 = np.unravel_index(np.argmax(m2), m2.shape)
            centers_all_1[env][n] = idx1
            centers_all_2[env][n] = idx2
            # Normalize map -> [0,1]
            norm_maps_all_1[env][n] = normalize_map(m1)
            norm_maps_all_2[env][n] = normalize_map(m2)

    # For each environment pair, calculate metrics across selected cells.
    for i in range(n_env):
        for j in range(n_env):
            dists, correlations, jaccards = [], [], []
            for n in neuron_ids:
                dists.append(field_center_distance(centers_all_1[i][n], centers_all_2[j][n]))
                correlations.append(map_correlation(norm_maps_all_1[i][n], norm_maps_all_2[j][n]))
                jaccards.append(map_jaccard(norm_maps_all_1[i][n], norm_maps_all_2[j][n]))

            # Save average metrics across selected social place cells.
            center_dist_matrix[i, j] = np.nanmean(dists) if dists else np.nan
            correlation_matrix[i, j] = np.mean(correlations) if correlations else np.nan

    return center_dist_matrix, correlation_matrix