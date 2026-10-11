import torch
import numpy as np
import os
from types import SimpleNamespace
from src.RNN import RNN
from src.place_cells import PlaceCells
from src.visualize import *
from src.own_scores import *
from src.trajectory_generator import generate_landmarks

device = torch.device('cpu')  # change to 'cuda' if using GPU
np.random.seed(0)
torch.manual_seed(0)

options_dict = {'model_type': "dual_agent", 'task': 'allo-follow', 'n_steps': 1000, 'batch_size': 200, 
                'Np': 512, 'Nh': 4096, 'weight_decay': 1e-7, 'place_cell_rf': 0.12, 'surround_scale': 2, 
                'box_width': 2.2, 'box_height': 2.2, 'DoG': True, 'device': device, 'activation': 'relu', 
                'sequence_length': 5, 'n_epochs': 20, 'num_envs': 1}
options = SimpleNamespace(**options_dict)
num_place_cells = options.Np

# Re-load saved place cell centers and objects
place_cell_centers = torch.load('models/place_cells/dual-agent-10-envs-allo-follow-pc-centers.pth')
place_cells = PlaceCells(options, centers=place_cell_centers)
landmarks = torch.load('models/landmarks/dual-agent-10-envs-allo-follow-landmarks.pth', weights_only=False)

# Load saved model
model = RNN(options, place_cells)
model.load_state_dict(torch.load('models/dual-agent-10-envs-allo-follow.pth', weights_only=True))

# Make figures folder
if not os.path.exists('figures'):
    os.makedirs('figures')


###################################
### DETECT (SOCIAL) PLACE CELLS ###
###################################
# we reuse this, as it is the computationally heaviest part
regular_place_cell_results = get_place_cell_idx(
    options, model, place_cells, landmarks, social_place_cells=False)
social_place_cell_results = get_place_cell_idx(
    options, model, place_cells, landmarks, social_place_cells=True)

# only social place cells of the first env
social_first_env_results = get_place_cell_idx(
    options, model, place_cells, landmarks[:1], social_place_cells=True)


##########################
### REMAPPING HEATMAPS ###
##########################

# Compare two different datasets and the environments with each other
social_place_cell_idx_set = social_place_cell_results[0]
activity_maps_1, activity_maps_2 = generate_spc_activity_maps_2_datasets(options, model, place_cells, landmarks, social_place_cell_idx_set)
center_dist_matrix, correlation_matrix = compute_remapping_matrices(
    activity_maps_1, activity_maps_2, social_place_cell_idx_set
)
plot_remapping_heatmaps(
    center_dist_matrix, correlation_matrix,
    x_axis_name='Test data 2', y_axis_name='Test data 1',
    save_path=os.path.join('figures', 'remapping_heatmaps.pdf'),
)

##############################
### GLOBAL REMAPPING PLOTS ###
##############################
print('Making remapping plots...')
path = 'figures/'
landmarks_new = generate_landmarks(num_envs=5, num_landmarks=3, box_width=2.2)
make_remapping_rm(options, model, place_cells, landmarks, landmarks_new, social_place_cells=False,  # for regular place cells
                  save_folder=path, place_cell_results=regular_place_cell_results)
make_remapping_rm(options, model, place_cells, landmarks, landmarks_new, social_place_cells=True,  # for social place cells
                  save_folder=path, place_cell_results=social_place_cell_results)


##############################################
### LINEAR TRANSFORMATIONS REMAPPING PLOTS ###
##############################################

print('Making gradual remapping plots...')
# GRADUAL REMAPPING for scaling and rotation
gradual_remapping_plots(options, model, place_cells, landmarks, transformation_type='scaling', save_folder=path,
                        place_cell_results=social_first_env_results)
gradual_remapping_plots(options, model, place_cells, landmarks, transformation_type='rotation', save_folder=path,
                        place_cell_results=social_first_env_results)
# and for shear, reflection, permutation
transf_types_remapping_plots(options, model, place_cells, landmarks, save_folder=path,
                             place_cell_results=social_first_env_results)

# for partial vs. joint rotation
rotation_plots(options, model, place_cells, landmarks, save_folder=path,
               place_cell_results=social_first_env_results)