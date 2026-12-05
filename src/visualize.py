import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.lines import Line2D
import numpy as np
import json
import random
from src.trajectory_generator import TrajectoryGenerator, generate_landmarks
from src.place_cells import PlaceCells
from src.RNN import RNN
from src.own_scores import *
from src.linear_transformations import *
from src.module_redman.scores import *

# Fix fonts, so they match latex
mpl.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'mathtext.fontset': 'cm',
})

########################
### HELPER FUNCTIONS ###
########################

def _plot_rate_map(axis, activity_map, extent=None):
    """
    Plots a rate map on a specified axis for a matplotlib subplot.

    Args:
        axis (matplotlib.axes.Axes): Axis on which to draw the rate map.
        activity_map (array): two-dimensional activity map to plot.
        extent (list or None): extent of image given by min/max values [xmin, xmax, ymin, ymax].

    Returns:
        matplotlib.image.AxesImage: image object.
    """
    image = axis.imshow(
        activity_map.T,
        origin='lower',
        aspect='auto',
        extent=extent,
        cmap='viridis',
    )
    axis.set_box_aspect(1)
    axis.set_xticks([])
    axis.set_yticks([])
    return image


def _trajectory_error(model, place_cells, inputs, true_pos, pc_outputs, ablate_input, ablate_idx=None):
    '''
    Computes decoding error and cross-entropy loss per timestep.

    Args:
        model: trained RNN model.
        place_cells: place-cells of output layer.
        inputs (tensor): model inputs.
        true_pos (tensor): True positions with shape ``[T, B, 2]``.
        pc_outputs (tensor): Target place-cell activations.
        ablate_input (str or None): Input component to ablate, or ``None``.
        ablate_idx (tensor or None): Hidden neuron indices to ablate.

    Returns:
        loss (tensor): loss per timestep.
        error (tensor): error per timestep.
    '''
    with torch.no_grad():
        preds, _ = model.predict(inputs, ablate_input, ablate_idx)
    pred_pos = place_cells.get_nearest_cell_pos(preds)

    # Calculate distance [T, B, 2] -> [T,B]
    err = torch.sqrt(((true_pos - pred_pos)**2).sum(-1))

    # calculate loss
    yhat = model.softmax(preds)
    y = pc_outputs
    l = -(y*torch.log(yhat)).sum(-1)

    # average only over batches to get one error per timestep -> [T]
    error = err.mean(dim=1)
    loss = l.mean(dim=1)
    
    return loss, error


def _plot_ablation(error_values, save_path, legend = False, ylim_upper=None):
    '''
    Plots decoding error over time for one or more ablation conditions.

    Args:
        error_values (dict): dictionary with (ablation percentage: error) pairs.
        save_path (str): path to save the figure.
        legend (bool): Whether to include the plot legend.
        ylim_upper (float or None): Optional upper bound for the y-axis.

    Returns:
        None
    '''

    plt.figure(figsize=(7,5))
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.1, 0.9, len(error_values)))
    T = len(next(iter(error_values.values())))
    x = np.arange(T)

    for color, pct in zip(colors, sorted(error_values.keys())):
        plt.plot(x, error_values[pct], color=color, linewidth=2, label=f"{pct}% ablated")

    plt.xlabel("Timestep", fontsize=20)
    plt.ylabel("Mean decoding error", fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=12)
    if T > 20:
        plt.xticks(x[::5], [str(int(val)) for val in x[::5]])
    else:
        plt.xticks(x, [str(int(val)) for val in x])
    if legend:
        plt.legend(frameon=False, loc = 'upper left', fontsize=15)
    plt.tight_layout()
    if ylim_upper:
        plt.ylim(0.0,ylim_upper)
    plt.savefig(save_path, format="pdf")
    plt.close()


def _plot_trajectory(self_pos, other_pos, place_cells, pred_place_outputs, landmarks_batches, idx, env_width, dotted_size=3, decode_from_hidden_cells=False):
    '''
    Plots true and predicted trajectories together with landmarks and boundary box.

    Args:
        self_pos (tensor): self-agent positions with shape ``[T, B, 2]``.
        other_pos (tensor): Other-agent positions with shape ``[T, B, 2]``.
        place_cells: place cells of output layer.
        pred_place_outputs (tensor): Predicted place-cell activations.
        landmarks_batches (tensor): Landmark coordinates of expanded shape [seq_len, batch_size, 3, 2].
        idx (int): Batch trajectory index to plot.
        env_width (float): Width of the square environment.
        dotted_size (float): Line width for predicted trajectories.
        decode_from_hidden_cells (bool): whether to plot trajectory decoded from hidden cells.

    Returns:
        None
    '''
    # Getting true and predicted positions from the test batch
    idx = 2
    true_traj = self_pos[:, idx, :]
    true_traj_other = other_pos[:, idx, :]
    pred_traj = place_cells.get_nearest_cell_pos(pred_place_outputs)[:, idx, :]
    timesteps = true_traj.shape[0]

    # --- Outline Plot ---
    colors = cm.Blues(np.linspace(0, 1, timesteps))
    colors_other = cm.Reds(np.linspace(0, 1, timesteps))
    plt.figure(figsize=(8, 6))#, frameon=False)

    # --- Draw the square boundary (from -2.2 to +2.2 in x and y) ---
    square_x = [-env_width/2.0, env_width/2.0, env_width/2.0, -env_width/2.0, -env_width/2.0]
    square_y = [-env_width/2.0, -env_width/2.0, env_width/2.0, env_width/2.0, -env_width/2.0]
    plt.plot(square_x, square_y, color='grey', linewidth=2, label='Boundary')

    # --- Plot landmarks ---
    landmarks_to_plot = landmarks_batches[idx] # -> take landmarks for trajectory idx (if only one env, this doesn't matter)
    for i, o in enumerate(landmarks_to_plot):
        plt.scatter(o[0], o[1], s= 200, marker='*', color='black', linewidth=3, label='Landmark' if 'Landmark' not in plt.gca().get_legend_handles_labels()[1] else None)

    # --- Plot TRUE trajectories ---
    for t in range(timesteps - 1):
        plt.plot(true_traj[t:t+2, 0], true_traj[t:t+2, 1],
                color=colors[t], linestyle='solid', linewidth=3, label='Self, true' if t == (timesteps - 2) else None)
        plt.plot(true_traj_other[t:t+2, 0], true_traj_other[t:t+2, 1],
                color=colors_other[t], linestyle='solid', linewidth=3, label='Other, true' if t == (timesteps - 2) else None)
    
    # --- Plot PREDICTED trajectory ---
    for t in range(timesteps - 1):
        plt.plot(pred_traj[t:t+2, 0], pred_traj[t:t+2, 1],
                 color=colors[t], linestyle='dotted', linewidth=dotted_size, label='Self, predicted' if t == (timesteps - 2) else None)    
    
    plt.xticks([])
    plt.yticks([])
    plt.axis('off')
    plt.axis('equal')


##########################
### PLOTTING FUNCTIONS ###
##########################

def make_trajectory_plot(options, model, place_cells, landmarks, decode_from_hidden_cells= False, save_folder=None):
    '''
    (Figure 1a)
    Generates plot with true and predicted trajectory for the self agent and true trajectory for the other agent for th trained model.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks (tensor): all landmarks coordinates from training.
        decode_from_hidden_cells (bool): whether to plot trajectory decoded from hidden cells.
        save_folder (str or None): where to save the figure.

    Returns:
        None
    '''
    env_width = options.box_width
    #batch_size_test=options.num_envs*100 # 100 trajectories per env

    # Generate test trajectories using longer sequences for better visualization
    options.num_envs = 1
    options.sequence_length = 100
    batch_size_test = 100
    landmarks_env = landmarks[0,:,:].unsqueeze(0)
    trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
    inputs, _, self_pos, _, _, other_pos, _, _, _, landmarks_batches = trajectory_generator.get_test_batch(batch_size=batch_size_test)

    # Inference
    with torch.no_grad():
        pred_place_outputs, h_out = model.predict(inputs)

    # Plotting true and predicted positions
    idx = 2
    _plot_trajectory(self_pos, other_pos, place_cells, pred_place_outputs, landmarks_batches, idx, env_width, dotted_size=5, decode_from_hidden_cells=True)
    
    # Plot place cell centers
    plt.scatter(place_cells.centers[:, 0].cpu(), place_cells.centers[:, 1].cpu(), color='black', s=0.25, label='Place Cell Centers')

    # Title and legend
    plt.title('True vs Predicted Trajectory', fontsize=22)
    plt.legend(fontsize=15)

    if save_folder and decode_from_hidden_cells:
        path = save_folder + 'trajectory_plot_decoded.pdf'
        plt.savefig(path, format="pdf")
    elif save_folder and not decode_from_hidden_cells:
        path = save_folder + 'trajectory_plot_predicted.pdf'
        plt.savefig(path, format="pdf")
    plt.close()


def make_place_cell_plots(options, model, place_cells, landmarks, social_place_cells = False, save_folder=False):
    '''
    (Figure 2)
    Plots rate maps and firing fields for the hidden cells with highest regular place cell score and social place cell score.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks (tensor): all landmarks coordinates from training.
        social_place_cells (bool): True -> plot social place cells, False -> regular place cells.
        save_folder (str or False): where to save the figure.

    Returns:
        None
    '''
    # Generate test trajectories (we need a lot of data to cover the activity map space)
    # We choose seq_len=5 to decorrelate trajectories of agent 1 and 2 -> 40.000 trajectories to fill space
    options.sequence_length = 5
    batch_size_test = 40000

    # choose one environment
    landmarks_env = landmarks[0,:,:].unsqueeze(0)
    trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
    inputs, place_outputs, self_pos, self_hd, self_ang_vel, other_pos, other_hd, other_ang_vel, distance, landmarks_batches = trajectory_generator.get_test_batch(batch_size=batch_size_test)
    
    # We choose sequence_length = 5, in order to have positions as little correlated as possible. 
    # Let's check how much correlation there is left!
    # self_pos and other_pos have both shape [5, 40000, 2] -> flatten (timesteps, batch) into first axis, keep coordinates as second dimension
    a_flat = self_pos.reshape(-1, 2)   # [200000, 2]
    b_flat = other_pos.reshape(-1, 2)   # [200000, 2]

    # Pearson correlation per coordinate (x, y)
    a_c = a_flat - a_flat.mean(dim=0)
    b_c = b_flat - b_flat.mean(dim=0)
    corr_per_coord = (a_c * b_c).sum(dim=0) / (
        a_c.norm(dim=0) * b_c.norm(dim=0)
    )
    print('Correlation between self and other agent positions (x-coordinates and y-coordinates):', corr_per_coord)  # tensor([corr_x, corr_y])

    # Single overall scalar (average of the two):
    overall = corr_per_coord.mean()
    print('Mean between these two:', overall)

    # Inference
    with torch.no_grad():
        _, h_out = model.predict(inputs)

    num_neurons = h_out.shape[2]

    if social_place_cells:
        # Compute bin indices -> based on other agent's position
        x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(other_pos, base_bins=20)
        xs = other_pos[:, :, 0]
        ys = other_pos[:, :, 1]
    else:
        # Compute bin indices -> based on own position
        x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(self_pos, base_bins=20)
        xs = self_pos[:, :, 0]
        ys = self_pos[:, :, 1]
    
    # compute activity maps for all neurons
    activity_maps = [compute_activity_map(options, n, h_out, x_bin, y_bin, num_bins_x, num_bins_y, data_set_size=batch_size_test) for n in range(num_neurons)]
    
    # Compute (social) place cell scores
    placeness, best_sigmas, center_indices = compute_place_cell_scores(activity_maps, sigma_min=1.0, sigma_max=5.0)

    # Get ids of top ten neurons
    top_place_cells_idx = placeness.argsort(descending=True)[0:18]

    # Plot their activity maps
    fig, axs = plt.subplots(3, 6, figsize=(10,5))
    for t in range(len(top_place_cells_idx)):
        n = top_place_cells_idx[t]
        i = t // 6
        j = t % 6
        _plot_rate_map(axs[i, j], activity_maps[n],
                       extent=[xs.min(), xs.max(), ys.min(), ys.max()],)

    if social_place_cells:
        print(f"Social placeness scores in plotted rate maps: {placeness[top_place_cells_idx[0]]:.3f} - {placeness[top_place_cells_idx[17]]:.3f}")
    else:
        print(f"Placeness scores in plotted rate maps: {placeness[top_place_cells_idx[0]]:.3f} - {placeness[top_place_cells_idx[17]]:.3f}")
    plt.tight_layout()
    if save_folder:
        if social_place_cells:
            path = save_folder + 'rm_soc_pc.pdf'
        else:
            path = save_folder + 'rm_reg_pc.pdf'
        plt.savefig(path, format="pdf")
    plt.close()
    

    ############################## #
    # Now, make firing field plot! #
    ################################

    # Prepare sigma-dependent sizes for plotted centers
    best_sigmas_arr = np.array(best_sigmas)
    place_cells_idx = torch.where(placeness >0.3)[0]
    idx = np.array(place_cells_idx)

    # exclude global min and max
    mask = (best_sigmas_arr != best_sigmas_arr.min())# & (best_sigmas_arr != best_sigmas_arr.max())
    idx_selected_sigmas = np.where(mask)[0]
    
    # intersect with place cells
    idx = idx[np.isin(idx, idx_selected_sigmas)]

    sigmas = best_sigmas_arr[idx]
    # Normalize sigmas to a reasonable marker size range
    #norm = (sigmas - sigmas.min()) / (sigmas.max() - sigmas.min() + 1e-8)
    def sigma_to_size(s):
        return (s**2) * 10
    sizes = sigma_to_size(sigmas)  # s is the area of the point not the diameter by default

    fig = plt.figure(figsize=(12,10), constrained_layout=True)
    plt.scatter(center_indices[idx,0], center_indices[idx,1], s=sizes, alpha=0.5, color='#31688E')
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xticks([])
    plt.yticks([])

    # Make legend
    # --- compute reference values (unique-based mean) ---
    sigma_min = best_sigmas_arr.min()
    sigma_mean = best_sigmas_arr.mean()
    sigma_max = best_sigmas_arr.max()

    # proxy scatter points for legend
    helper = [
        plt.scatter([], [], s=sigma_to_size(sigma_min), c = 'grey', alpha=0.8, label=(r'$\sigma_{min}$' + f'={sigma_min:.1f}')),
        plt.scatter([], [], s=sigma_to_size(sigma_mean), c = 'grey', alpha=0.8, label=(r'$\sigma_{mean}$' + f'={sigma_mean:.1f}')),
        plt.scatter([], [], s=sigma_to_size(sigma_max), c = 'grey', alpha=0.8, label=(r'$\sigma_{max}$' + f'={sigma_max:.1f}')),
    ]

    fig.legend(handles=helper, title=r'$\sigma$ (of bins)', scatterpoints=1, framealpha=0.95, loc='outside right', fontsize=40, title_fontsize=45)
    plt.grid(True)

    if save_folder:
        if social_place_cells:
            path = save_folder + 'ff_soc_pc.pdf'
        else:
            path = save_folder + 'ff_reg_pc.pdf'
        plt.savefig(path, format="pdf")
    plt.close()


def make_weights_table(options, model, place_cells, landmarks, pc_threshold=0.3, save_folder=False,
                       regular_place_cell_results=None, social_place_cell_results=None):
    '''
    (Appendix: Table 3)
    Makes table with connections of (social) place cells and other layers, compared to average hidden cells.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks (tensor): all landmarks coordinates from training.
        save_folder (str or False): Folder in which to save ``table3.json``.
        regular_place_cell_results (tuple or None): Cached regular place-cell classification results.
        social_place_cell_results (tuple or None): Cached social place-cell classification results.

    Returns:
        None
    '''
    # First, get place cells idx, social place cell idx, hidden cells idx
    options.sequence_length = 5
    options.num_envs = 1
    if regular_place_cell_results is None:
        regular_place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, pc_threshold, social_place_cells=False)
    if social_place_cell_results is None:
        social_place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, pc_threshold, social_place_cells=True)
    place_cells_idx_set, _, _, placeness, _, _, _ = regular_place_cell_results
    social_place_cells_idx_set, _, _, _, _, _, _ = social_place_cell_results
    social_pc_idx = list(place_cells_idx_set)
    pc_idx = list(social_place_cells_idx_set)
    all_hidden_idx = torch.arange(placeness.shape[0])

    # get weights of model
    W_ih = model.RNN.weight_ih_l0.detach()        # [Nh, input_dim]
    W_hh = model.RNN.weight_hh_l0.detach()        # [Nh, Nh]
    W_out = model.decoder.weight.detach()         # [Np, Nh]

    # Landmark input -> hidden: landmark coordinate info to social place cells vs average hidden layer cell
    # first 2 inputs are velocity, then 3 distances, then 6 coordinate values (11 values in total)
    input_landmarks_weights = W_ih[:, 5:] # shape [4096, 11] -> [4096, 6]
    social_pc_input_landmarks_weights = input_landmarks_weights[social_pc_idx]
    pc_input_landmarks_weights = input_landmarks_weights[pc_idx]
    mean_lm_to_pc = round(torch.mean(torch.abs(pc_input_landmarks_weights)).item(), 4)
    mean_lm_to_spc = round(torch.mean(torch.abs(social_pc_input_landmarks_weights)).item(), 4)
    mean_lm_to_hidden = round(torch.mean(torch.abs(input_landmarks_weights)).item(), 4)

    print('Input (landmark coordinates) -> x:')
    print('  regular place cells mean abs weight:', mean_lm_to_pc)
    print('  social place cells mean abs weight:', mean_lm_to_spc)
    print('  average hidden mean abs weight:', mean_lm_to_hidden)

    # Other agent distances input -> hidden: other agent distances info to social place cells vs average hidden layer cell
    # first 2 inputs are velocity, then 3 distances, then 6 coordinate values (11 values in total)
    input_dist_weights = W_ih[:, 2:5] # shape [4096, 11] -> [4096, 6]
    social_pc_input_dist_weights = input_dist_weights[social_pc_idx]
    pc_input_dist_weights = input_dist_weights[pc_idx]
    mean_dist_to_pc = round(torch.mean(torch.abs(pc_input_dist_weights)).item(), 4)
    mean_dist_to_spc = round(torch.mean(torch.abs(social_pc_input_dist_weights)).item(), 4)
    mean_dist_to_hidden = round(torch.mean(torch.abs(input_dist_weights)).item(), 4)

    print('\nInput (distances to landmarks) -> x:')
    print('  regular place cells mean abs weight:', mean_dist_to_pc)
    print('  social place cells mean abs weight:', mean_dist_to_spc)
    print('  average hidden mean abs weight:', mean_dist_to_hidden)

    # Velocity input -> hidden: velocity info to social place cells vs average hidden layer cell
    # first 2 inputs are velocity, then 3 distances, then 6 coordinate values (11 values in total)
    input_vel_weights = W_ih[:, :2] # shape [4096, 11] -> [4096, 6]
    social_pc_input_vel_weights = input_vel_weights[social_pc_idx]
    pc_input_vel_weights = input_vel_weights[pc_idx]
    mean_vel_to_pc = round(torch.mean(torch.abs(pc_input_vel_weights)).item(), 4)
    mean_vel_to_spc = round(torch.mean(torch.abs(social_pc_input_vel_weights)).item(), 4)
    mean_vel_to_hidden = round(torch.mean(torch.abs(input_vel_weights)).item(), 4)

    print('\nInput (velocity) -> x:')
    print('  regular place cells mean abs weight:', mean_vel_to_pc)
    print('  social place cells mean abs weight:', mean_vel_to_spc)
    print('  average hidden mean abs weight:', mean_vel_to_hidden)

    # Hidden -> output: (social) place cells vs average hidden
    social_pc_output_weights = W_out[:, social_pc_idx].T  # [N_social, Np] -> compare by mean abs weight per hidden cell
    pc_output_weights = W_out[:, pc_idx].T  # [N_social, Np] -> compare by mean abs weight per hidden cell
    avg_hidden_to_output_weights = W_out[:, all_hidden_idx].T
    mean_pc_to_out = round(torch.mean(torch.abs(pc_output_weights)).item(), 4)
    mean_spc_to_out = round(torch.mean(torch.abs(social_pc_output_weights)).item(), 4)
    mean_hidden_to_out = round(torch.mean(torch.abs(avg_hidden_to_output_weights)).item(), 4)

    print('\nX -> output:')
    print('  regular place cells mean abs weight:', mean_pc_to_out)
    print('  social place cells mean abs weight:', mean_spc_to_out)
    print('  average hidden mean abs weight:', mean_hidden_to_out)

    # Hidden -> social place cells: place cells vs average hidden
    place_to_social = W_hh[pc_idx][:, social_pc_idx]
    social_to_social = W_hh[social_pc_idx][:, social_pc_idx]
    hidden_to_social = W_hh[all_hidden_idx][:, social_pc_idx]
    mean_pc_to_spc = round(torch.mean(torch.abs(place_to_social)).item(), 4)
    mean_spc_to_spc = round(torch.mean(torch.abs(social_to_social)).item(), 4)
    mean_hidden_to_spc = round(torch.mean(torch.abs(hidden_to_social)).item(), 4)

    print('\nX -> social place cells:')
    print('  regular place cells mean abs weight:', mean_pc_to_spc)
    print('  social place cells mean abs weight:', mean_spc_to_spc)
    print('  average hidden mean abs weight:', mean_hidden_to_spc)

    # Hidden -> place cells: social place cells vs average hidden
    place_to_place = W_hh[pc_idx][:, pc_idx]
    social_to_place = W_hh[social_pc_idx][:, pc_idx]
    hidden_to_place = W_hh[all_hidden_idx][:, pc_idx]
    mean_pc_to_pc = round(torch.mean(torch.abs(place_to_place)).item(), 4)
    mean_spc_to_pc = round(torch.mean(torch.abs(social_to_place)).item(), 4)
    mean_hidden_to_pc = round(torch.mean(torch.abs(hidden_to_place)).item(), 4)

    print('\nX -> place cells:')
    print('  regular place cells mean abs weight:', mean_pc_to_pc)
    print('  social place cells mean abs weight:', mean_spc_to_pc)
    print('  average hidden mean abs weight:', mean_hidden_to_pc)

    # Hidden -> hidden: social place cells vs place cells vs average hidden
    place_to_hidden = W_hh[pc_idx][:, all_hidden_idx]
    social_to_hidden = W_hh[social_pc_idx][:, all_hidden_idx]
    hidden_to_hidden = W_hh[all_hidden_idx][:, all_hidden_idx]
    mean_pc_to_hidden = round(torch.mean(torch.abs(place_to_hidden)).item(), 4)
    mean_spc_to_hidden = round(torch.mean(torch.abs(social_to_hidden)).item(), 4)
    mean_hidden_to_hidden = round(torch.mean(torch.abs(hidden_to_hidden)).item(), 4)

    print('\nX -> hidden:')
    print('  regular place cells mean abs weight:', mean_pc_to_hidden)
    print('  social place cells mean abs weight:', mean_spc_to_hidden)
    print('  average hidden mean abs weight:', mean_hidden_to_hidden)

    # store all results
    results_dicts = {
        'place cells': {
            'vel. -> x': mean_vel_to_pc,
            'lm. -> x': mean_lm_to_pc,
            'dist. -> x': mean_dist_to_pc,
            'pc. -> x': mean_pc_to_pc,
            'spc. -> x': mean_spc_to_pc,
            'hidden -> x': mean_hidden_to_pc,
            'x -> output': mean_pc_to_out
        },
        'social place cells': {
            'vel. -> x': mean_vel_to_spc,
            'lm. -> x': mean_lm_to_spc,
            'dist. -> x': mean_dist_to_spc,
            'pc. -> x': mean_pc_to_spc,
            'spc. -> x': mean_spc_to_spc,
            'hidden -> x': mean_hidden_to_spc,
            'x -> output': mean_spc_to_out
        },
        'average hidden cell': {
            'vel. -> x': mean_vel_to_hidden,
            'lm. -> x': mean_lm_to_hidden,
            'dist. -> x': mean_dist_to_hidden,
            'pc. -> x': mean_pc_to_hidden,
            'spc. -> x': mean_spc_to_hidden,
            'hidden -> x': mean_hidden_to_hidden,
            'x -> output': mean_hidden_to_out
        }
    }

    print('Making json for table...')
    if save_folder:
        path = save_folder + 'table3.json'
    with open(path, 'w') as f:
        json.dump(results_dicts, f)

    
def make_cell_types_table(options, model_descr, task_types, save_folder = None):
    '''
    (Table 1)
    Table where different set-ups are compared (allo-follow, allo-avoid, allo-ignore, ego-follow),
    with respect to error and number of different cell types.

    Args:
        options: options configuration defined in file.
        model_descr (list of str): Descriptions each model.
        task_types (list of str): task_types (model attributes).
        save_folder (str or None): where to save the result JSON.

    Returns:
        None
    '''
    results_dicts, results_dicts_one_type = {}, {}

    # We choose seq_len=5, so larger test set necessary
    batch_size_test = 40000
    base_bins = 20

    columns = ["error", "num_band_cells", "num_grid_cells", "num_border_cells", "num_place_cells", "num_social_place_cells"]  

    # Iterate over models
    for m in range(len(task_types)):
        for s in range(options.num_seeds):
            result = {}
            result['Description'] = model_descr[m]
            options.task = task_types[m]

            # Re-load saved place cell centers
            place_cell_centers = torch.load(f'models/place_cells/dual-agent-10-envs-{task_types[m]}-seed{s}-pc-centers.pth', map_location=torch.device('cpu'))
            place_cells = PlaceCells(options, centers=place_cell_centers)

            # choose one environment
            landmarks = torch.load(f'models/landmarks/dual-agent-10-envs-{task_types[m]}-seed{s}-landmarks.pth', map_location=torch.device('cpu'), weights_only=False)
            landmarks_env = landmarks[1,:,:].unsqueeze(0)
            options.num_envs = 1

            # Load saved model
            model = RNN(options, place_cells)
            model.load_state_dict(torch.load(f'models/dual-agent-10-envs-{task_types[m]}-seed{s}.pth', map_location=torch.device('cpu'), weights_only=True))
            print(f"Loading {m+1}. model: {task_types[m]}")
            
            # Generate test data
            print('Generating Data...')
            trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
            inputs, _, self_pos, _, _, other_pos, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)

            # Inference
            print('Inference...')
            with torch.no_grad():
                pred_place_output, h_out = model.predict(inputs)
            loss, error = model.loss(inputs, pred_place_output, self_pos)
            num_neurons = h_out.shape[2]

            # Compute bin indices -> based on own position
            print('Calculating activity maps...')
            x_bin_self, y_bin_self, num_bins_x_self, num_bins_y_self = compute_bin_indices(self_pos, base_bins=base_bins)
            xs_self = self_pos[:, :, 0]
            ys_self = self_pos[:, :, 1]

            # Compute bin indices -> based on other agent's position
            x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other = compute_bin_indices(other_pos, base_bins=base_bins)
        
            # compute activity maps for all neurons
            activity_maps_self = [compute_activity_map(options, n, h_out, x_bin_self, y_bin_self, num_bins_x_self, num_bins_y_self, data_set_size=batch_size_test) for n in range(num_neurons)]
            activity_maps_other = [compute_activity_map(options, n, h_out, x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other, data_set_size=batch_size_test) for n in range(num_neurons)]
            
            # Classify the band cells
            print('Band cell classification...')
            band_patterns = generate_sinusoidal_band_patterns(k_low=-2.0, k_high=2.0, k_step=0.1, base_bins = base_bins, save_image=False)
            bandedness_scores, _ = compute_band_scores(activity_maps_self, band_patterns)
            bandedness_scores = torch.tensor(bandedness_scores)
            band_cells_idx = torch.where(bandedness_scores > 0.5)[0]
            num_band_cells = len(band_cells_idx)

            # Classify grid cells
            print('Grid cell classification...')
            coord_range = ((xs_self.min(), xs_self.max()), (ys_self.min(), ys_self.max()))
            mask_min = [0.2] * 10  # Make mask parameters for the circle mask, which returns 1, if 
            mask_max = np.linspace(0.4, 1.0, num=10)
            mask_parameters = list(zip(mask_min, mask_max))
            scorer = GridScorer(base_bins, coord_range, mask_parameters)
            results = [scorer.get_scores(am) for am in activity_maps_self]
            score_60 = np.array([r[0] for r in results])
            gridness_scores = torch.tensor(score_60)
            grid_cells_idx = torch.where(gridness_scores > 0.8)[0]
            num_grid_cells = len(grid_cells_idx)

            # Classify border cells
            print('Border cell classification...')
            box_width = options.box_width
            border_scores, cm_vals, dm_vals = [], [], []
            for am in activity_maps_self:
                bs, cm, dm = scorer.border_score(am, base_bins, box_width)
                border_scores.append(bs)
                cm_vals.append(cm)
                dm_vals.append(dm)
            border_scores = torch.tensor(np.array(border_scores))
            border_cells_idx = torch.where(border_scores >0.7)[0]
            num_border_cells = len(border_cells_idx)

            # Compute (social) place cell scores
            print('Place cell and social place cell classification...')
            placeness_self, _, _ = compute_place_cell_scores(activity_maps_self, sigma_min=1.0, sigma_max=5.0)
            placeness_social, _, _ = compute_place_cell_scores(activity_maps_other, sigma_min=1.0, sigma_max=5.0)
            place_cells_idx = torch.where(placeness_self >0.3)[0]
            num_place_cells = len(place_cells_idx)
            social_place_cells_idx = torch.where(placeness_social >0.3)[0]
            num_social_place_cells = len(social_place_cells_idx)

            # store all results for this seed
            results_dicts_one_type[s] = {
                "error": float(error),
                "num_band_cells": int(num_band_cells),
                "num_grid_cells": int(num_grid_cells),
                "num_border_cells": int(num_border_cells),
                "num_place_cells": int(num_place_cells),
                "num_social_place_cells": int(num_social_place_cells)
            }
            # Free memory
            del model
            del h_out
            del activity_maps_self
            del activity_maps_other
            del pred_place_output
            print(f'Model at step {m}, seed {s} done.')

        # For each model type, calculate average and range for each value
        results_dicts[task_types[m]] = {}
        for c in columns: #iterate over variables (error, number of cells)
            values = [results_dicts_one_type[s][c] for s in results_dicts_one_type]
            results_dicts[task_types[m]][f"{c}_avg"] = float(np.mean(values))
            results_dicts[task_types[m]][f"{c}_min"] = float(np.min(values))
            results_dicts[task_types[m]][f"{c}_max"] = float(np.max(values))
            results_dicts[task_types[m]][f"{c}_std"] = float(np.std(values))


    print('Making json for table...')
    if save_folder:
        path = save_folder + 'table1.json'
    with open(path, 'w') as f:
        json.dump(results_dicts, f)
    options.task = "allow-follow"


def make_remapping_rm(options, model, place_cells, landmarks_old, landmarks_new, pc_threshold=0.3, social_place_cells=False, save_folder=None, place_cell_results=None):
    '''
    (Figure 4)
    Plots (social) place-cell rate maps across known and novel landmark environments.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks_old (tensor): all landmarks coordinates from training.
        landmarks_new (tensor): all novel landmarks coordinates.
        social_place_cells (bool): True -> plot social place cells, False -> plot regular place cells.
        save_folder (str or None): where to save figures.
        place_cell_results (tuple or None): Cached (social) place-cell classification results

    Returns:
        None
    '''
    # Generate test trajectories (we need a lot of data to cover the activity map space)
    # We choose seq_len=5 to decorrelate trajectories of agent 1 and 2 -> 40.000 trajectories to fill space
    options.sequence_length = 5
    options.num_envs = 1
    env_width = options.box_width

    # for unknown envs, generate new landmarks
    print('Old landmarks:')
    print(landmarks_old)
    print('New landmarks:')
    print(landmarks_new)

    # Get cells that are place cells in any of the environments
    if place_cell_results is None:
        place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks_old, pc_threshold, social_place_cells = social_place_cells)
    all_place_cell_idx, place_cell_top_tens, cell_types_idx_dict, _, _, _, _ = place_cell_results
    total_num_place_cells = len(all_place_cell_idx)
    if social_place_cells:
        print(f'{total_num_place_cells} social place cells found.')
    else:
        print(f'{total_num_place_cells} regular place cells found.')
    
    # Shuffle the top ten from each env and then draw ten
    place_cell_top_five = random.sample(list(place_cell_top_tens), k=5)
    print(place_cell_top_five)


    ######################################
    ### FIRST, ONE PLOT FOR KNOWN ENVS ###
    ######################################

    # Plot their activity maps
    fig, axs = plt.subplots(6, 10, figsize=(22, 12), constrained_layout=True)
    viridis_start = plt.cm.viridis(0.0)

    # add row description on the left for percent active place cells (bottom) and landmarks (top)
    axs[0, 0].text(-0.22, 0.5, 'Landmarks', transform=axs[0, 0].transAxes, ha='right', va='center', fontsize=30, color='black')
    if social_place_cells:
        axs[-1, 0].text(-0.22, -0.18, 'Percent active', transform=axs[-1, 0].transAxes, ha='right', va='top', fontsize=30, color='black')
    
    # Add neuron ids on the left
    for i, n in enumerate(place_cell_top_five):
        axs[i + 1, 0].text(-0.22, 0.5, f'Neuron {n}', transform=axs[i + 1, 0].transAxes,
                          ha='right', va='center', fontsize=30)

    # Iterate over environments to plot the rate maps of some of the social place cells (will be turned-off in some of the environments)
    for env_id in range(landmarks_old.shape[0]):

        # Add a landmark-layout plot with x for landmark positions above the remapping plots
        landmark_ax = axs[0, env_id]
        landmark_ax.set_facecolor(viridis_start)
        landmark_ax.set_xlim(-env_width / 2, env_width / 2)
        landmark_ax.set_ylim(-env_width / 2, env_width / 2)
        landmark_ax.set_aspect('equal', adjustable='box')
        landmark_ax.set_xticks([])
        landmark_ax.set_yticks([])
        landmarks_env = landmarks_old[env_id, :, :].unsqueeze(0)
        landmark_positions = landmarks_env[0].cpu().numpy()
        landmark_ax.scatter(landmark_positions[:, 0], landmark_positions[:, 1], marker='x', color='white', s=120, linewidths=2)

        # make data
        batch_size_test = 40000
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
        inputs, _, self_pos, _, _, other_pos, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)

        # Inference
        with torch.no_grad():
            pred_place_outputs, h_out = model.predict(inputs)

        # Compute bin indices
        if social_place_cells: # -> based on other agent's position
            x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(other_pos, base_bins=20)
        else: # -> based on own position
            x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(self_pos, base_bins=20)
        
        # compute activity maps for selected neurons
        activity_maps_top_ten = [compute_activity_map(options, n, h_out, x_bin, y_bin, num_bins_x, num_bins_y, data_set_size=batch_size_test) for n in place_cell_top_five]

        # Get the percentage of globally detected place cells that are active in this environment
        inactive_idx_here = cell_types_idx_dict[env_id]['inactive_idx'].tolist()
        inactive_place_cells_here = all_place_cell_idx.intersection(inactive_idx_here)
        num_inactive_place_cells = len(inactive_place_cells_here)
        num_active_place_cells = total_num_place_cells - num_inactive_place_cells
        percent_active = (num_active_place_cells / float(total_num_place_cells)) * 100
        print(f'In environment {env_id}, of {total_num_place_cells} social place cells, {num_active_place_cells} were active, which is {percent_active:.2f} %.')

        for t, n in enumerate(place_cell_top_five):
            i = t+1 # rows are the neurons, +1 because in first row, we plot the landmarks
            j = env_id # columns are the envs -> column 0-9 are the old envs (first column is the neuron id)
            _plot_rate_map(axs[i, j], activity_maps_top_ten[t],
                           extent=[-env_width/2, env_width/2, -env_width/2, env_width/2],)

        if social_place_cells:
            axs[-1, env_id].text(0.5, -0.18, f'{percent_active:.1f}%', transform=axs[-1, env_id].transAxes, ha='center', va='top', fontsize=30, color='black')

    plt.tight_layout()
    if save_folder:
        if social_place_cells:
            path = save_folder + 'remap_soc_pc_old_envs.pdf'
        else:
            path = save_folder + 'remap_reg_pc_old_envs.pdf'
        plt.savefig(path, format="pdf")
    plt.close()

    #######################################
    ### NEXT, ONE PLOT FOR UNKNOWN ENVS ###
    #######################################

    # (No neuron ID on the left)
    fig, axs = plt.subplots(6, 5, figsize=(10, 12), constrained_layout=True)
        
    # Iterate over environments to plot the rate maps of some of the social place cells (will be turned-off in some of the environments)
    for env_id in range(landmarks_new.shape[0]):

        # Add a landmark-layout plot with x for landmark positions above the remapping plots
        landmark_ax = axs[0, env_id]
        landmark_ax.set_facecolor(viridis_start)
        landmark_ax.set_xlim(-env_width / 2, env_width / 2)
        landmark_ax.set_ylim(-env_width / 2, env_width / 2)
        landmark_ax.set_aspect('equal', adjustable='box')
        landmark_ax.set_xticks([])
        landmark_ax.set_yticks([])
        landmarks_env = landmarks_new[env_id, :, :].unsqueeze(0)
        landmark_positions = landmarks_env[0].cpu().numpy()
        landmark_ax.scatter(landmark_positions[:, 0], landmark_positions[:, 1], marker='x', color='white', s=120, linewidths=2)

        # make data
        batch_size_test = 40000
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
        inputs, _, self_pos, _, _, other_pos, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)

        # Inference
        with torch.no_grad():
            _, h_out = model.predict(inputs)

        # Compute bin indices
        if social_place_cells: # -> based on other agent's position
            x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(other_pos, base_bins=20)
        else: # -> based on own position
            x_bin, y_bin, num_bins_x, num_bins_y = compute_bin_indices(self_pos, base_bins=20)

        # compute activity maps for selected neurons
        activity_maps_top_ten = [compute_activity_map(options, n, h_out, x_bin, y_bin, num_bins_x, num_bins_y, data_set_size=batch_size_test) for n in place_cell_top_five]
        
        # Get the percentage of globally detected place cells that are active in this environment
        place_cell_ids = list(all_place_cell_idx)
        activity_maps = [compute_activity_map(options, n, h_out, x_bin, y_bin, num_bins_x, num_bins_y, data_set_size=batch_size_test) for n in place_cell_ids]
        inactive_idx_here = find_inactive_cells(activity_maps)
        inactive_place_cells_here = {place_cell_ids[i] for i in inactive_idx_here.tolist()}
        num_inactive_place_cells = len(inactive_place_cells_here)
        num_active_place_cells = total_num_place_cells - num_inactive_place_cells
        percent_active = (num_active_place_cells / float(total_num_place_cells)) * 100
        print(f'In NEW environment {env_id}, of {total_num_place_cells} social place cells, {num_active_place_cells} were active, which is {percent_active:.2f} %.')

        for t, n in enumerate(place_cell_top_five):
            i = t+1 # rows are the neurons
            j = env_id # columns are the envs -> column 10-19 are the new envs (first column is the neuron id)
            _plot_rate_map(axs[i, j], activity_maps_top_ten[t],
                           extent=[-env_width/2, env_width/2, -env_width/2, env_width/2],)

        if social_place_cells:
            axs[-1, env_id].text(0.5, -0.18, f'{percent_active:.1f}%', transform=axs[-1, env_id].transAxes, ha='center', va='top', fontsize=30, color='black')

    plt.tight_layout()
    if save_folder:
        if social_place_cells:
            path = save_folder + 'remap_soc_pc_new_envs.pdf'
        else:
            path = save_folder + 'remap_reg_pc_new_envs.pdf'
        plt.savefig(path, format="pdf")
    plt.close()
    

def gradual_remapping_plots(options, model, place_cells, landmarks_old, transformation_type, pc_threshold=0.3, save_folder=None, base_bins = 20, place_cell_results=None):
    '''
    (Appendix: Figure 9)
    Plots remapping in rate maps after landmark geometry changes gradually, after linear transformations are applied.
    Also makes plot with decoding error. Can be done for scaling and rotation.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks_old (tensor): all landmarks coordinates from training.
        transformation_type (str): Either ``'rotation'`` or ``'scaling'``.
        save_folder (str or None): where to save generated figures.
        base_bins (int): Number of bins used per side of activity maps (total: base_bins x base_bins).
        place_cell_results (tuple or None): Cached (social) place-cell classification results.

    Returns:
        None
    '''
    options.sequence_length = 5
    options.num_envs = 1
    batch_size_test = 40000
    env_width = options.box_width
    landmarks = landmarks_old[0, :, :]
    landmarks_env = landmarks.unsqueeze(0)
    
    # make scaling/rotation matrices for stepwise remapping
    # let's iterate in ten steps from 9° to 90°
    transformed_landmarks = []
    if transformation_type == 'rotation':
        values = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180]
    elif transformation_type == 'scaling':
        values = [(1/1.0), (1/2.0), (1/4.0), (1/8.0), (1/16.0), (1/32.0), (1/64.0), (1/128.0), (1/256.0), (1/512.0)]
    result_dict = {}
    print(values)

    # Get five place cells to plot (just for first environment)
    if place_cell_results is None:
        place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks_env, pc_threshold, social_place_cells = True)
    all_place_cell_idx, place_cell_top_tens, _, placeness, _, _, _ = place_cell_results
    total_num_place_cells = len(all_place_cell_idx)
    print(f'{total_num_place_cells} social place cells found.')
    
    # Shuffle the top ten from each env and then draw ten
    place_cell_top_five = random.sample(list(place_cell_top_tens), k=5)

    # Make figure for activity maps
    fig, axs = plt.subplots(6, 10, figsize=(22, 12), constrained_layout=True)
    viridis_start = plt.cm.viridis(0.0)

    # add row description on the left landmarks (top)
    axs[0, 0].text(-0.22, 0.5, 'Landmarks', transform=axs[0, 0].transAxes, ha='right', va='center', fontsize=30, color='black')
    
    # Add neuron ids on the left
    for i, n in enumerate(place_cell_top_five):
        axs[i + 1, 0].text(-0.22, 0.5, f'Neuron {n}', transform=axs[i + 1, 0].transAxes, ha='right', va='center', fontsize=30)

    for i, v in enumerate(values):

        # Make data with transformed landmarks
        if transformation_type == 'scaling':
            transformed = scaling(landmarks, v)
        elif transformation_type == 'rotation':
            transformed = rotation(landmarks, v)
        transformed_landmarks.append(transformed)
        landmarks_env = transformed.unsqueeze(0)
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
        inputs, place_outputs, self_pos, _, _, other_pos, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)
        
        # Add a landmark-layout plot with x for landmark positions above the remapping plots
        landmark_ax = axs[0, i]
        landmark_ax.set_facecolor(viridis_start)
        landmark_ax.set_xlim(-env_width / 2, env_width / 2)
        landmark_ax.set_ylim(-env_width / 2, env_width / 2)
        landmark_ax.set_aspect('equal', adjustable='box')
        landmark_ax.set_xticks([])
        landmark_ax.set_yticks([])
        landmark_positions = landmarks_env[0].cpu().numpy()
        if v == 0 or v == 1.0:
            color = 'white'
        else:
            color = 'red'
        landmark_ax.scatter(landmark_positions[:, 0], landmark_positions[:, 1], marker='x', color=color, s=120, linewidths=2)
        
        # for each transformation, do inference with new landmarks (on same test data!)
        with torch.no_grad():
            place_outputs, h_out = model.predict(inputs)
        
        # Calculate decoding error
        _, error = model.loss(inputs, place_outputs, self_pos)
        
        # Calculate activity maps
        x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other = compute_bin_indices(other_pos, base_bins=base_bins)
        x_bin_self, y_bin_self, num_bins_x_self, num_bins_y_self = compute_bin_indices(self_pos, base_bins=base_bins)
        num_neurons = h_out.shape[2]
        activity_maps_self = [compute_activity_map(options, n, h_out, x_bin_self, y_bin_self, num_bins_x_self, num_bins_y_self, data_set_size=batch_size_test) for n in range(num_neurons)]
        activity_maps_other = [compute_activity_map(options, n, h_out, x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other, data_set_size=batch_size_test) for n in range(num_neurons)]

        # Classify place cells
        placeness, _, _ = compute_place_cell_scores(activity_maps_self, sigma_min=1.0, sigma_max=5.0)
        place_cells_idx = torch.where(placeness >0.3)[0]
        num_place_cells = len(place_cells_idx)

        # Classify social place cells
        placeness_social, _, _ = compute_place_cell_scores(activity_maps_other, sigma_min=1.0, sigma_max=5.0)
        place_cells_idx_social = torch.where(placeness_social >0.3)[0]
        num_social_place_cells = len(place_cells_idx_social)
    
        # Save everything in dict
        result_dict[v] = {
            "error": error,
            "place_cells_idx": place_cells_idx,
            "num_place_cells": num_place_cells,
            "place_cells_idx_social": place_cells_idx_social,
            "num_social_place_cells": num_social_place_cells
        }

        # plot rate maps of the five selected cells
        for t, n in enumerate(place_cell_top_five):
            row_i = t+1 # rows are the neurons, +1 because in first row, we plot the landmarks
            col_i = i # columns are the values -> column 0-9
            _plot_rate_map(axs[row_i, col_i], activity_maps_other[n], 
                           extent=[-env_width/2, env_width/2, -env_width/2, env_width/2],)

        print('Done for value', v)

    # Make rate maps plot
    if save_folder and transformation_type == 'scaling':
        path_rm = save_folder + 'scaling_effects_rm.pdf'
        plt.savefig(path_rm, format='pdf')
    elif save_folder and transformation_type == 'rotation':
        path_rm = save_folder + 'rotation_effects_rm.pdf'
        plt.savefig(path_rm, format='pdf')
    plt.close()

    # Make graph with error and number of cell types
    fig, ax1 = plt.subplots(figsize=(10, 6), constrained_layout=True)

    # Get values to plot
    error_plot = [result_dict[v]['error'] for v in values] 
    num_place_cells_plot = [result_dict[v]["num_place_cells"] for v in values] 
    num_social_place_cells_plot = [result_dict[v]["num_social_place_cells"] for v in values]

    if transformation_type == 'scaling':
        # Left y-axis: cell counts
        ax1.set_xlabel("Transformation strength (scalar k)", fontsize=30)
        x_positions = np.arange(len(values)) # this makes x-axis plot the scalars at equal distances (no linear axis)
        ax1.plot(x_positions, num_place_cells_plot, linewidth=2,
            label='Place cells', c='steelblue', marker='o')
        ax1.plot(x_positions, num_social_place_cells_plot, linewidth=2,
            label='Social place cells', c='lightblue', marker='o')
        ax1.set_xticks(x_positions)
        # Right y-axis: error
        ax2 = ax1.twinx()
        ax2.set_ylabel("Error", fontsize=30)
        ax2.plot(x_positions, error_plot, linewidth=4, linestyle=':', label='Error', c='black')
        ax1.set_xticklabels(['1.0' if v == 1 else f'{v:.3f}'.lstrip('0') for v in values])
    elif transformation_type == 'rotation':
        ax1.set_xlabel("Transformation strength (rotation by \u03B8)", fontsize=30) # unicode for theta
        ax1.plot(values, num_place_cells_plot, linewidth=2,
            label='Place cells', c='steelblue', marker='o')
        ax1.plot(values, num_social_place_cells_plot, linewidth=2,
            label='Social place cells', c='lightblue', marker='o')
        ax1.set_xticks(values)
        ax2 = ax1.twinx()
        ax2.set_ylabel("Error", fontsize=30)
        ax2.plot(values, error_plot, linewidth=4, linestyle=':', label='Error', c='black')
        ax1.set_xticklabels([f'{v}' for v in values])

    # Make fontsizes larger
    ax1.tick_params(axis="both", labelsize=20)
    ax2.tick_params(axis="both", labelsize=20)
    ax1.set_ylabel("Number of cells", fontsize=30)
    ax1.grid(True, alpha=0.3)

    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')

    #plt.title("Effect of Scaling Landmarks on Place Cells and Error")
    if save_folder and transformation_type == 'scaling':
        path_graph = save_folder + 'scaling_effects_graph.pdf'
        plt.savefig(path_graph, format='pdf')
    elif save_folder and transformation_type == 'rotation':
        path_graph = save_folder + 'rotation_effects_graph.pdf'
        plt.savefig(path_graph, format='pdf')
    plt.close()


def transf_types_remapping_plots(options, model, place_cells, landmarks_old, pc_threshold=0.3, save_folder=None, base_bins = 20, place_cell_results=None):
    '''
    (Appendix: Figure 8)
    Plots remapping in rate maps after linear transformations are applied.
    Also makes plot with decoding error. Can be done for permutation and reflection.
    
    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks_old (tensor): all landmarks coordinates from training.
        save_folder (str or None): where to save generated figures.
        base_bins (int): Number of bins used per side of activity maps (total: base_bins x base_bins).
        place_cell_results (tuple or None): Cached (social) place-cell classification results.

    Returns:
        None
    '''
    options.sequence_length = 5
    options.num_envs = 1
    batch_size_test = 40000
    env_width = options.box_width
    landmarks = landmarks_old[0, :, :]
    landmarks_env = landmarks.unsqueeze(0)
    
    # make reflection/permutation matrices
    transformed_landmarks = []
    transformation_types = ['original', 'reflection', 'permutation']
    result_dict = {}

    # Get five place cells to plot (just for first environment)
    if place_cell_results is None:
        place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks_env, pc_threshold, social_place_cells = True)
    all_place_cell_idx, place_cell_top_tens, _, placeness, _, _, _ = place_cell_results
    total_num_place_cells = len(all_place_cell_idx)
    print(f'{total_num_place_cells} social place cells found.')
    
    # Shuffle the top ten from each env and then draw ten
    place_cell_top_five = random.sample(list(place_cell_top_tens), k=5)

    # Make figure for activity maps
    fig, axs = plt.subplots(6, 3, figsize=(8, 12), constrained_layout=True)
    viridis_start = plt.cm.viridis(0.0)

    # add row description on the left for landmarks (top) and transformation type (bottom)
    axs[0, 0].text(-0.22, 0.5, 'Landmarks', transform=axs[0, 0].transAxes, ha='right', va='center', fontsize=30, color='black')
    axs[-1, 0].text(-0.22, -0.18, 'Transf. type', transform=axs[-1, 0].transAxes, ha='right', va='top', fontsize=30, color='black')
    
    # Add neuron ids on the left
    for i, n in enumerate(place_cell_top_five):
        axs[i + 1, 0].text(-0.22, 0.5, f'Neuron {n}', transform=axs[i + 1, 0].transAxes, ha='right', va='center', fontsize=30)
    
    for i, transformation_type in enumerate(transformation_types):

        # Make data with transformed landmarks
        if transformation_type == 'reflection':
            transformed = reflection(landmarks)
            color = 'red'
        elif transformation_type == 'permutation':
            transformed = permutation(landmarks)
            color = 'red'
        else:
            transformed = landmarks
            color = 'white'
        transformed_landmarks.append(transformed)
        landmarks_env = transformed.unsqueeze(0)
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
        inputs, place_outputs, self_pos, _, _, other_pos, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)
        
        # Add a landmark-layout plot with x for landmark positions above the remapping plots
        landmark_ax = axs[0, i]
        landmark_ax.set_facecolor(viridis_start)
        landmark_ax.set_xlim(-env_width / 2, env_width / 2)
        landmark_ax.set_ylim(-env_width / 2, env_width / 2)
        landmark_ax.set_aspect('equal', adjustable='box')
        landmark_ax.set_xticks([])
        landmark_ax.set_yticks([])
        landmark_positions = landmarks_env[0].cpu().numpy()
        landmark_ax.scatter(landmark_positions[:, 0], landmark_positions[:, 1], marker='x', color=color, s=120, linewidths=2)
        
        # for each transformation, do inference with new landmarks (on same test data!)
        with torch.no_grad():
            place_outputs, h_out = model.predict(inputs)
        
        # Calculate decoding error
        _, error = model.loss(inputs, place_outputs, self_pos)
        
        # Calculate activity maps
        x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other = compute_bin_indices(other_pos, base_bins=base_bins)
        x_bin_self, y_bin_self, num_bins_x_self, num_bins_y_self = compute_bin_indices(self_pos, base_bins=base_bins)
        num_neurons = h_out.shape[2]
        activity_maps_self = [compute_activity_map(options, n, h_out, x_bin_self, y_bin_self, num_bins_x_self, num_bins_y_self, data_set_size=batch_size_test) for n in range(num_neurons)]
        activity_maps_other = [compute_activity_map(options, n, h_out, x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other, data_set_size=batch_size_test) for n in range(num_neurons)]

        # Classify place cells
        placeness, _, _ = compute_place_cell_scores(activity_maps_self, sigma_min=1.0, sigma_max=5.0)
        place_cells_idx = torch.where(placeness >0.3)[0]
        num_place_cells = len(place_cells_idx)

        # Classify social place cells
        placeness_social, _, _ = compute_place_cell_scores(activity_maps_other, sigma_min=1.0, sigma_max=5.0)
        place_cells_idx_social = torch.where(placeness_social >0.3)[0]
        num_social_place_cells = len(place_cells_idx_social)
    
        # Save everything in dict
        result_dict[transformation_type] = {
            "error": error,
            "place_cells_idx": place_cells_idx,
            "num_place_cells": num_place_cells,
            "place_cells_idx_social": place_cells_idx_social,
            "num_social_place_cells": num_social_place_cells
        }

        # plot rate maps of the five selected cells
        for t, n in enumerate(place_cell_top_five):
            row_i = t+1 # rows are the neurons, +1 because in first row, we plot the landmarks
            col_i = i # columns are the values -> column 0-9
            _plot_rate_map(axs[row_i, col_i], activity_maps_other[n], 
                           extent=[-env_width/2, env_width/2, -env_width/2, env_width/2],)

        # Add transformation type on the bottom of the rate maps
        display_names = {
            'original': 'original',
            'reflection': 'refl.',
            'permutation': 'perm.'
        }
        axs[-1, i].text(0.5, -0.18, display_names[transformation_type], transform=axs[-1, i].transAxes, ha='center', va='top', fontsize=30, color='black')
        print('Done for ', transformation_type)
        plt.tight_layout()

    # Make rate maps plot
    if save_folder:
        path_rm = save_folder + 'transf_effects_rm.pdf'
        plt.savefig(path_rm, format='pdf')
    plt.close()
    


    # Make graph with error and number of cell types
    fig, ax1 = plt.subplots(figsize=(10, 6), constrained_layout=True)

    # Get values to plot
    error_plot = [result_dict[t]['error'] for t in transformation_types] 
    num_place_cells_plot = [result_dict[t]["num_place_cells"] for t in transformation_types] 
    num_social_place_cells_plot = [result_dict[t]["num_social_place_cells"] for t in transformation_types]

    ax1.set_xlabel("Transformation type", fontsize=30) # unicode for theta
    ax1.plot(transformation_types, num_place_cells_plot,
        label='Place cells', c='steelblue', linestyle='', marker='o')
    ax1.plot(transformation_types, num_social_place_cells_plot, linestyle='',
        label='Social place cells', c='lightblue', marker='o')
    ax1.set_xticks(transformation_types)
    ax2 = ax1.twinx()
    ax2.set_ylabel("Error", fontsize=30)
    ax2.plot(transformation_types, error_plot, linestyle=':', label='Error', c='black')
    ax1.set_xticklabels([f'{t}' for t in transformation_types])

    # Make fontsizes larger
    ax1.tick_params(axis="both", labelsize=20)
    ax2.tick_params(axis="both", labelsize=20)
    ax1.set_ylabel("Number of cells", fontsize=30)
    ax1.grid(True, alpha=0.3)

    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')

    if save_folder:
        path_graph = save_folder + 'transf_effects_graph.pdf'
        plt.savefig(path_graph, format='pdf')
    plt.close()


def ablation_hidden_cells_plot(options, model, place_cells, landmarks, pc_threshold=0.3, social_place_cells = False, save_folder=None, seq_len=20, place_cell_results=None):
    '''
    (Appendix: Figure 6)
    Plots decoding error as a function of timesteps, for different percentages of ablated hidden-cell. 
    Compares ablating social place cells, regular place cells and random hidden cells.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks_old (tensor): all landmarks coordinates from training.
        social_place_cells (bool): True -> ablate social place cells, False -> ablate regular place cells.
        save_folder (str or None): where to save generated PDFs.
        seq_len (int): trajectory length tested.
        place_cell_results (tuple or None): Cached (social) place cell-classification results.

    Returns:
        None
    '''
    options.sequence_length = 5
    options.num_envs = 1

    # get (normal) placeness of hidden cells and sort 
    env_id = 0
    landmarks_env = landmarks[env_id, :, :].unsqueeze(0) # we only need the active place cells within this environment
    if place_cell_results is None:
        place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, pc_threshold, social_place_cells = social_place_cells)
    _, _, _, placeness, _, _, _ = place_cell_results
    highest = placeness.argsort(descending=True) # tensor of IDs
    random_h = torch.randperm(placeness.size(0), device=placeness.device) # shuffle IDs

    # choose percentages to ablate
    percentages = [0,5,10,15,20,25]
    ablation_sets_random, ablation_sets_highest = {}, {}
    num_neurons = int(placeness.shape[0])

    # choose ablation idx, depending on percentage ablated, for each three sets
    for p in percentages:
        num_ablate = int(round(p/100.0 * num_neurons))
        ablation_sets_highest[p] = highest[:num_ablate]
        ablation_sets_random[p] = random_h[:num_ablate]
    
    # make test data, now with longer trajectories
    batch_size_test = 1000
    options.sequence_length = seq_len
    trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
    inputs, place_outputs, self_pos, _, _, _, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)

    # run over ablation sets and calculate errors (one per timestep)
    errors_highest, errors_random = {}, {}

    for p, idx in ablation_sets_highest.items():
        _, err = _trajectory_error(model, place_cells, inputs, self_pos, place_outputs, ablate_input=None, ablate_idx=idx)
        errors_highest[p] = err
    for p, idx in ablation_sets_random.items():
        _, err = _trajectory_error(model, place_cells, inputs, self_pos, place_outputs, ablate_input=None, ablate_idx=idx)
        errors_random[p] = err

    # Plot errors
    if social_place_cells:
        if seq_len == 20: # only add legend in the first plot
            _plot_ablation(error_values=errors_random, save_path=(save_folder + 'abl_random_' + str(seq_len) + '.pdf'), legend=True, ylim_upper=1.1)
        else:
            _plot_ablation(error_values=errors_random, save_path=(save_folder + 'abl_random_' + str(seq_len) + '.pdf'), legend=False, ylim_upper=1.1)
        _plot_ablation(error_values=errors_highest, save_path=(save_folder + 'abl_high_social_place_' + str(seq_len) + '.pdf'), legend=False, ylim_upper=1.1)
    else:
        if seq_len == 20: # only add legend in the first plot
            _plot_ablation(error_values=errors_random, save_path=(save_folder + 'abl_random_' + str(seq_len) + '.pdf'), legend=True, ylim_upper=1.1)
        else:
            _plot_ablation(error_values=errors_random, save_path=(save_folder + 'abl_random_' + str(seq_len) + '.pdf'), legend=False, ylim_upper=1.1)
        _plot_ablation(error_values=errors_highest, save_path=(save_folder + 'abl_high_place_' + str(seq_len) + '.pdf'), legend=False, ylim_upper=1.1)


def make_generalization_plots(options, model, place_cells, landmarks, save_folder=None):
    '''
    (Figure 3)
    Makes one trajectory plot for each generalization test.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks (tensor): all landmarks coordinates from training.
        save_folder (str or None): where to save generated PDFs.

    Returns:
        None
    '''
    env_width = options.box_width
    options.num_envs = 1
    batch_size_test = 100

    # Make one plot for the baseline then one per generalization experiment:
    generalization_types = ['baseline', '200_steps', 'own_speed_2x', 'other_speed_2x', 'own_speed_5x', 'other_speed_5x', 'other_stagnant', 'new_landmarks']
    for generalization_type in generalization_types:
        if generalization_type == '200_steps':
            options.sequence_length = 200
            model = RNN(options, place_cells) # we need to instantiate the model again because we changed the options
            model.load_state_dict(torch.load('models/dual-agent-10-envs-allo-follow.pth', weights_only=True))

        if generalization_type == 'new_landmarks':
            new_landmarks = generate_landmarks()
            landmarks_env = new_landmarks[0,:,:].unsqueeze(0)
        else:
            landmarks_env = landmarks[0,:,:].unsqueeze(0)
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env, generalization_type)
        inputs, place_outputs, self_pos, self_hd, self_ang_vel, other_pos, other_hd, other_ang_vel, distance, landmarks_batches = trajectory_generator.get_test_batch(batch_size=batch_size_test)

        # Inference
        with torch.no_grad():
            pred_place_outputs, _ = model.predict(inputs)
        _, error = model.loss(inputs, place_outputs, self_pos)

        # Reset
        if generalization_type == '200_steps':
            options.sequence_length = 50
            model = RNN(options, place_cells) # we need to instantiate the model again because we changed the options
            model.load_state_dict(torch.load('models/dual-agent-10-envs-allo-follow.pth', weights_only=True))

        # plot true and predicted trajectories
        idx = 2
        _plot_trajectory(self_pos, other_pos, place_cells, pred_place_outputs, landmarks_batches, idx, env_width)
        
        # Add text below the figure
        ax = plt.gca()
        ax.text(0.5, -0.01, f'Decoding error: {round(error.item(),4)}', transform=ax.transAxes, ha='center', va='top', fontsize=25)

        if save_folder:
            path = save_folder + 'gen_' + generalization_type + '.pdf'
            plt.savefig(path, format="pdf")
        plt.close()


def rotation_plots(options, model, place_cells, landmarks_old, pc_threshold=0.3, save_folder=None, base_bins = 20, place_cell_results=None):
    '''
    (Figure 6)
    Plots rate-map changes of social place cells for joint and single-landmark rotations. 
    Single-landmark rotations are only done for 90°.

    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks_old (tensor): all landmarks coordinates from training.
        save_folder (str or None): where to save generated PDFs.
        base_bins (int): Number of bins used for per side of the activity maps (in total, base_bins x base_bins).
        place_cell_results (tuple or None): Cached social place-cell classification results.

    Returns:
        None
    '''
    options.sequence_length = 5
    options.num_envs = 1
    batch_size_test = 40000
    env_width = options.box_width
    landmarks = landmarks_old[0, :, :]
    landmarks_env = landmarks.unsqueeze(0)

    # make rotation matrices for stepwise remapping
    transformed_landmarks = []
    values = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180]
    
    # Get five place cells to plot (just for first environment)
    if place_cell_results is None:
        place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks_env, pc_threshold, social_place_cells = True)
    all_place_cell_idx, place_cell_top_tens, _, _, _, _, _ = place_cell_results
    total_num_place_cells = len(all_place_cell_idx)
    print(f'{total_num_place_cells} social place cells found.')
    
    # Shuffle the top ten from each env and then draw ten
    place_cell_top_five = random.sample(list(place_cell_top_tens), k=5)

    # Make figure for activity maps
    fig, axs = plt.subplots(6, 10, figsize=(22, 12), constrained_layout=True)
    viridis_start = plt.cm.viridis(0.0)

    # add row description on the left landmarks (top)
    axs[0, 0].text(-0.22, 0.5, 'Landmarks', transform=axs[0, 0].transAxes, ha='right', va='center', fontsize=30, color='black')
    
    # Add neuron ids on the left
    for i, n in enumerate(place_cell_top_five):
        axs[i + 1, 0].text(-0.22, 0.5, f'Neuron {n}', transform=axs[i + 1, 0].transAxes, ha='right', va='center', fontsize=30)
    for i, v in enumerate(values):

        # Make data with transformed landmarks
        transformed = rotation(landmarks, v)
        transformed_landmarks.append(transformed)
        landmarks_env = transformed.unsqueeze(0)
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
        inputs, place_outputs, self_pos, self_hd, self_ang_vel, other_pos, other_hd, other_ang_vel, distance, landmarks_batches = trajectory_generator.get_test_batch(batch_size=batch_size_test)
        
        # Add a landmark-layout plot with x for landmark positions above the remapping plots
        landmark_ax = axs[0, i]
        landmark_ax.set_facecolor(viridis_start)
        landmark_ax.set_xlim(-env_width / 2, env_width / 2)
        landmark_ax.set_ylim(-env_width / 2, env_width / 2)
        landmark_ax.set_aspect('equal', adjustable='box')
        landmark_ax.set_xticks([])
        landmark_ax.set_yticks([])
        landmark_positions = landmarks_env[0].cpu().numpy()
        if v == 0:
            color = 'white'
        else:
            color = 'red'
        landmark_ax.scatter(landmark_positions[:, 0], landmark_positions[:, 1], marker='x', color=color, s=120, linewidths=2)
        
        # inference with new landmarks
        with torch.no_grad():
            _, h_out = model.predict(inputs)
        
        # Calculate activity maps
        x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other = compute_bin_indices(other_pos, base_bins=base_bins)
        num_neurons = h_out.shape[2]
        activity_maps_other = [compute_activity_map(options, n, h_out, x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other, data_set_size=batch_size_test) for n in range(num_neurons)]

        # plot rate maps of the five selected cells
        for t, n in enumerate(place_cell_top_five):
            row_i = t+1 # rows are the neurons, +1 because in first row, we plot the landmarks
            col_i = i # columns are the values -> column 0-9
            _plot_rate_map(axs[row_i, col_i], activity_maps_other[n], 
                           extent=[-env_width/2, env_width/2, -env_width/2, env_width/2])

        print('Done for value', v)

    # Make rate maps plot
    if save_folder:
        path_rm = save_folder + 'rotation_effects_rm.pdf'
        plt.savefig(path_rm, format='pdf')
    plt.close()
        

    ######################################################################################
    
    # make rotation matrices for 90° for only one landmark
    transformed_landmarks = []

    # Make figure for activity maps
    fig, axs = plt.subplots(6, 4, figsize=(12, 12), constrained_layout=True)
    viridis_start = plt.cm.viridis(0.0)

    # add row description on the left landmarks (top)
    axs[0, 0].text(-0.22, 0.5, 'Landmarks', transform=axs[0, 0].transAxes,
                   ha='right', va='center', fontsize=30, color='black')
    
    # Add neuron ids on the left
    for i, n in enumerate(place_cell_top_five):
        axs[i + 1, 0].text(-0.22, 0.5, f'Neuron {n}', transform=axs[i + 1, 0].transAxes,
                          ha='right', va='center', fontsize=30)
    landmarks_to_rotate = [None, 0,1,2]
    for i, lm_to_rotate in enumerate(landmarks_to_rotate):

        # Make data with transformed landmarks -> here, we rotate only one landmark by 90 degrees
        transformed = rotation_one(landmarks, 90, lm_to_rotate)
        landmarks_env = transformed.unsqueeze(0)
        transformed_landmarks.append(transformed)
        trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks_env)
        inputs, _, _, _, _, other_pos, _, _, _, _ = trajectory_generator.get_test_batch(batch_size=batch_size_test)
        
        # Add a landmark-layout plot with x for landmark positions above the remapping plots
        landmark_ax = axs[0, i]
        landmark_ax.set_facecolor(viridis_start)
        landmark_ax.set_xlim(-env_width / 2, env_width / 2)
        landmark_ax.set_ylim(-env_width / 2, env_width / 2)
        landmark_ax.set_aspect('equal', adjustable='box')
        landmark_ax.set_xticks([])
        landmark_ax.set_yticks([])
        landmark_positions = landmarks_env[0].cpu().numpy()

        # Make the changed positions red, the others white
        colors = ['white'] * len(landmark_positions)
        if lm_to_rotate is not None:
            colors[lm_to_rotate] = 'red'
        landmark_ax.scatter(landmark_positions[:, 0], landmark_positions[:, 1],
                                marker='x', color=colors, s=120, linewidths=2)
        
        # for each transformation, do inference with new landmarks (on same test data!)
        with torch.no_grad():
            _, h_out = model.predict(inputs)
        
        # Calculate activity maps
        x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other = compute_bin_indices(other_pos, base_bins=base_bins)
        num_neurons = h_out.shape[2]
        activity_maps_other = [compute_activity_map(options, n, h_out, x_bin_other, y_bin_other, num_bins_x_other, num_bins_y_other, data_set_size=batch_size_test) for n in range(num_neurons)]

        # plot rate maps of the five selected cells
        for t, n in enumerate(place_cell_top_five):
            row_i = t+1 # rows are the neurons, +1 because in first row, we plot the landmarks
            col_i = i # columns are the values -> column 0-9
            _plot_rate_map(axs[row_i, col_i], activity_maps_other[n], 
                           extent=[-env_width/2, env_width/2, -env_width/2, env_width/2])

        print(f'Done for landmark {lm_to_rotate}.')

    # Make rate maps plot
    if save_folder:
        path_rm = save_folder + 'partial_rotation_effects_rm.pdf'
        plt.savefig(path_rm, format='pdf')
    plt.close() 


def plot_remapping_heatmaps(center_dist_matrix, correlation_matrix, x_axis_name="Test data 1", y_axis_name="Test data 2", annotate=True, save_path=None):
    """
    Plot center distance and Pearson correlation for every environment pair,
    using viridis for both panels.
    """
    center_dist_matrix = np.asarray(center_dist_matrix)
    correlation_matrix = np.asarray(correlation_matrix)
    #jaccard_matrix = np.asarray(jaccard_matrix)
    if center_dist_matrix.ndim != 2 or center_dist_matrix.shape[0] != center_dist_matrix.shape[1]:
        raise ValueError("center_dist_matrix must be a square 2D matrix")
    matrices = [correlation_matrix]#, jaccard_matrix]
    if any(matrix.shape != center_dist_matrix.shape for matrix in matrices):
        raise ValueError("All metric matrices must have the same shape")
    n_env = center_dist_matrix.shape[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    titles = ["Mean field-center distance (bins)", "Mean Pearson correlation"]
    data = [center_dist_matrix, correlation_matrix]#, jaccard_matrix]
    env_labels = [f"Env {k}" for k in range(n_env)]
    for index, (ax, matrix, title) in enumerate(zip(axes, data, titles)):
        im = ax.imshow(matrix, cmap="viridis")
        ax.set_title(title, fontsize=20)
        ax.set_xticks(range(n_env))
        ax.set_xticklabels(env_labels, rotation=45, ha="right", fontsize=12) # x-axis labels rotated
        ax.set_yticks(range(n_env))
        ax.set_yticklabels(env_labels, fontsize=12) # y-axis labels vertical
        ax.set_xlabel(x_axis_name, fontsize=15)
        ax.set_ylabel(y_axis_name, fontsize=15)
        if annotate:
            for row in range(n_env):
                for col in range(n_env):
                    value = matrix[row, col]
                    if np.isfinite(value):
                        rgba = im.cmap(im.norm(value))
                        luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                        fmt = ".1f" if index == 0 else ".2f"
                        ax.text(col, row, format(value, fmt), ha="center", va="center", fontsize=11,
                                color="black" if luminance > 0.55 else "white")
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.tick_params(labelsize=15)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    return fig


def make_table_pc_counts_across_envs(options, task_types, save_folder, seed=0, pc_threshold=0.3, base_bins = 20):
    '''
    In the rest of the paper, we count (social) place cells as units that were classified as place cells in any of the ten environments.
    Here, we print the counts per environment, as a comparison.
    
    Args:
        options: options configuration defined in file.
        model: Trained RNN model.
        place_cells: place cells of the output layer.
        landmarks_all (tensor): all landmarks coordinates from training.
        base_bins (int): Number of bins used per side of activity maps (total: base_bins x base_bins).
        place_cell_results (tuple or None): Cached (social) place-cell classification results.

    Returns:
        None
    '''
    options.sequence_length = 5
    results = {}

    # Loop over task types
    for m in range(len(task_types)):
        # get model
        place_cell_centers = torch.load(f'models/place_cells/dual-agent-10-envs-{task_types[m]}-seed{seed}-pc-centers.pth', map_location=torch.device('cpu'))
        place_cells = PlaceCells(options, centers=place_cell_centers)
        landmarks = torch.load(f'models/landmarks/dual-agent-10-envs-{task_types[m]}-seed{seed}-landmarks.pth', map_location=torch.device('cpu'), weights_only=False)
        
        options.task = task_types[m]
        model = RNN(options, place_cells)
        model.load_state_dict(torch.load(f'models/dual-agent-10-envs-{task_types[m]}-seed{seed}.pth', map_location=torch.device('cpu'), weights_only=True))
        print(f"Loading {m+1}. model: {task_types[m]}")

        # Get place cell counts per env
        place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, pc_threshold, social_place_cells = False)
        _, _, _, _, _, _, place_cells_per_env = place_cell_results
        social_place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, pc_threshold, social_place_cells = True)
        _, _, _, _, _, _, social_place_cells_per_env = social_place_cell_results

        # Also print counts per environment
        for env, pc_ids in place_cells_per_env.items():
            print(f"For {task_types[m]}, environment {env}, we found {len(pc_ids)} place cells.")
        counts = [len(pc_ids) for pc_ids in place_cells_per_env.values()]
        print(f"On average, an environment has {np.mean(counts)} place cells, range: {np.min(counts)}-{np.max(counts)}.")

        for env, pc_ids in social_place_cells_per_env.items():
            print(f"For {task_types[m]}, environment {env}, we found {len(pc_ids)} social place cells.")
        counts_social = [len(pc_ids) for pc_ids in social_place_cells_per_env.values()]
        print(f"On average, an environment has {np.mean(counts_social)} social place cells, range: {np.min(counts_social)}-{np.max(counts_social)}.")

        # add to result array
        results[task_types[m]] = {}
        results[task_types[m]][f"N_PC_avg"] = float(np.mean(counts))
        results[task_types[m]][f"N_SPC_avg"] = float(np.mean(counts_social))
        results[task_types[m]][f"N_PC_max"] = float(np.max(counts))
        results[task_types[m]][f"N_PC_min"] = float(np.min(counts))
        results[task_types[m]][f"N_SPC_max"] = float(np.max(counts_social))
        results[task_types[m]][f"N_SPC_min"] = float(np.min(counts_social))

        # If allo-follow, also use shuffled rate_maps as baseline
        # We repeat the steps above but with shuffle=True
        if task_types[m]=='allo-follow':
            # Get place cell counts per env
            place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, pc_threshold, social_place_cells = False, shuffle=True)
            _, _, _, _, _, _, place_cells_per_env = place_cell_results
            social_place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, pc_threshold, social_place_cells = True, shuffle=True)
            _, _, _, _, _, _, social_place_cells_per_env = social_place_cell_results
    
            # Also print counts per environment
            for env, pc_ids in place_cells_per_env.items():
                print(f"For the shuffled rate maps, environment, {env}, we found {len(pc_ids)} place cells.")
            counts = [len(pc_ids) for pc_ids in place_cells_per_env.values()]
            print(f"On average, an environment has {np.mean(counts)} place cells, range: {np.min(counts)}-{np.max(counts)}.")
    
            for env, pc_ids in social_place_cells_per_env.items():
                print(f"For the shuffled rate maps, environment {env}, we found {len(pc_ids)} social place cells.")
            counts_social = [len(pc_ids) for pc_ids in social_place_cells_per_env.values()]
            print(f"On average, an environment has {np.mean(counts_social)} social place cells, range: {np.min(counts_social)}-{np.max(counts_social)}.")
    
            # add to result array
            results['shuffled-baseline'] = {}
            results['shuffled-baseline'][f"N_PC_avg"] = float(np.mean(counts))
            results['shuffled-baseline'][f"N_SPC_avg"] = float(np.mean(counts_social))
            results['shuffled-baseline'][f"N_PC_max"] = float(np.max(counts))
            results['shuffled-baseline'][f"N_PC_min"] = float(np.min(counts))
            results['shuffled-baseline'][f"N_SPC_max"] = float(np.max(counts_social))
            results['shuffled-baseline'][f"N_SPC_min"] = float(np.min(counts_social))


    print('Making json for table...')
    if save_folder:
        path = save_folder + 'table4.json'
    with open(path, 'w') as f:
        json.dump(results, f)
    options.task = 'allo-follow'