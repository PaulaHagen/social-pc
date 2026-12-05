import torch
import os
import numpy as np
from types import SimpleNamespace
from src.visualize import make_cell_types_table, make_table_pc_counts_across_envs

device = torch.device('cpu')  # change to 'cuda' if using GPU
np.random.seed(0)
torch.manual_seed(0)

# Make figures folder
os.makedirs('figures', exist_ok=True)

# options
options_dict = {'model_type': "dual_agent", 'task': 'allo-follow', 'n_steps': 1000, 'batch_size': 200, 
                'Np': 512, 'Nh': 4096, 'weight_decay': 1e-7, 'place_cell_rf': 0.12, 'surround_scale': 2, 
                'box_width': 2.2, 'box_height': 2.2, 'DoG': True, 'device': device, 'activation': 'relu', 
                'sequence_length': 5, 'n_epochs': 20, 'num_envs': 10, 'num_seeds': 10}
options = SimpleNamespace(**options_dict)


###############
### TABLE I ###
###############

# Models to compare
model_descr = ["Landmark Input\nFollowing Task", "Avoidance Task\n(With Landmarks)", "Ignoring other agent\n(With Landmarks)", 'Egocentric Input\n(No Landmarks)']
task_types = ['allo-follow', 'allo-avoid', 'allo-ignore', 'ego-follow']

# Make figures folder
if not os.path.exists('figures'):
    os.makedirs('figures')
path = 'figures/'

make_cell_types_table(options, model_descr, task_types, save_folder = path)
print('Successfully made table!')


#######################
# TABLE 4 in APPENDIX #
#######################

make_table_pc_counts_across_envs(options, task_types, save_folder=path)