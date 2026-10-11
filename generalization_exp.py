import torch
import os
import numpy as np
from types import SimpleNamespace
from src.RNN import RNN
from src.place_cells import PlaceCells
from src.visualize import make_generalization_plots

device = torch.device('cpu')  # change to 'cuda' if using GPU
torch.manual_seed(0)
np.random.seed(0)

options_dict = {'model_type': "dual_agent", 'task': 'allo-follow', 'n_steps': 1000, 'batch_size': 200, 
                'Np': 512, 'Nh': 4096, 'weight_decay': 1e-7, 'place_cell_rf': 0.12, 'surround_scale': 2, 
                'box_width': 2.2, 'box_height': 2.2, 'DoG': True, 'device': device, 'activation': 'relu', 
                'sequence_length': 50, 'n_epochs': 20, 'num_envs': 10}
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
if not os.path.exists('figures/generalization'):
    os.makedirs('figures/generalization')


#############################
### GENERALIZATION FIGURE ###
#############################

# Make trajectory plots, one for baseline plus four for four experiments = five figures
path = 'figures/generalization/'
make_generalization_plots(options, model, place_cells, landmarks, save_folder = path)
