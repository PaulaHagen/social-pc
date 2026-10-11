import torch
import os
import numpy as np
from types import SimpleNamespace
from src.RNN import RNN
from src.place_cells import PlaceCells
from src.visualize import *
from src.own_scores import get_place_cell_idx

device = torch.device('cpu')  # change to 'cuda' if using GPU
torch.manual_seed(0)
np.random.seed(0)

options_dict = {'model_type': "dual_agent", 'task': 'allo-follow', 'n_steps': 1000, 'batch_size': 200, 
                'Np': 512, 'Nh': 4096, 'weight_decay': 1e-7, 'place_cell_rf': 0.12, 'surround_scale': 2, 
                'box_width': 2.2, 'box_height': 2.2, 'DoG': True, 'device': device, 'activation': 'relu', 
                'sequence_length': 100, 'n_epochs': 20, 'num_envs': 10}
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



#######################
### TRAJECTORY PLOT ###
#######################

# Make trajectory plot with true trajectory of both agents, predicted trajectory for self agent and decoded trajectories for both using hidden layer neurons
options.num_envs = 1
path = 'figures/'
# decode_from_hidden_cells -> add estimated trajectories from hidden layer activations also (social place cells, place cells in hidden layer)
make_trajectory_plot(options, model, place_cells, landmarks, decode_from_hidden_cells= False, save_folder = path)
print('Successfully made figure 1!')



##############################################
### PLACE CELL VS SOCIAL PLACE CELL FIGURE ###
##############################################

# Make rate maps for hidden layer cells with high placeness scores and also firing field plots
make_place_cell_plots(options, model, place_cells, landmarks, social_place_cells = False, save_folder=path)
make_place_cell_plots(options, model, place_cells, landmarks, social_place_cells = True, save_folder=path)

print('Successfully made figure 2!')



##################################################
### DETECT (SOCIAL PLACE CELLS IN HIDDEN LAYER ###
##################################################
# Detecting social place cells in any environments
# we reuse the results, as this is the computationally heaviest part
regular_place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, social_place_cells=False)
social_place_cell_results = get_place_cell_idx(options, model, place_cells, landmarks, social_place_cells=True)



###############
### TABLE I ###
###############

# We make a weight table comparing connections of (social) place cells, compared to average hidden cells (appendix)
make_weights_table(options, model, place_cells, landmarks, save_folder=path, regular_place_cell_results=regular_place_cell_results, social_place_cell_results=social_place_cell_results)
print('Successfully made table!')



######################
### ABLATION PLOTS ###
######################

print('Making ablation plots...')
if not os.path.exists('figures/ablations'):
    os.makedirs('figures/ablations')
path = 'figures/ablations/'

# Ablate (social) place cells and compare with ablating random hidden cells
ablation_hidden_cells_plot(options, model, place_cells, landmarks, social_place_cells=False,   # regular place cells
    save_folder=path, seq_len=20, place_cell_results=regular_place_cell_results)
ablation_hidden_cells_plot(options, model, place_cells, landmarks, social_place_cells=True,   # social place cell
    save_folder=path, seq_len = 20, place_cell_results=social_place_cell_results)

# Repeat everything for longer sequences
options.sequence_length = 100
model = RNN(options, place_cells) # we need to instantiate the model again because we changed the options
model.load_state_dict(torch.load('models/dual-agent-10-envs-allo-follow.pth', weights_only=True))
ablation_hidden_cells_plot(options, model, place_cells, landmarks, social_place_cells=False,   # regular place cells
    save_folder=path, seq_len=100, place_cell_results=regular_place_cell_results)
ablation_hidden_cells_plot(options, model, place_cells, landmarks, social_place_cells=True,   # social place cell
    save_folder=path, seq_len=100, place_cell_results=social_place_cell_results)