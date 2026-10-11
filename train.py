import torch
import os
import numpy as np
import torch.optim as optim
from types import SimpleNamespace
from torch.utils.tensorboard import SummaryWriter
from src.trajectory_generator import TrajectoryGenerator, generate_landmarks
from src.RNN import RNN
from src.place_cells import PlaceCells

device = torch.device('cpu')  # change to 'cuda' if using GPU
torch.manual_seed(0)
np.random.seed(0)

# Make models folder
if not os.path.exists('models/landmarks'):
    os.makedirs('models/landmarks')
if not os.path.exists('models/place_cells'):
    os.makedirs('models/place_cells')

# Set options (could also be done with argparse)
# model_type can be "single_agent", "dual_agent", "before_dual_agent" (like single_agent but input size is already including landmarks and so on for second part of training)
# task can be "ego", "allo_avoid", "allo_follow"
options_dict = {'model_type': "dual_agent", 'task': 'allo-follow', 'n_steps': 1000, 'batch_size': 200, 
                'Np': 512, 'Nh': 4096, 'weight_decay': 1e-7, 'place_cell_rf': 0.12, 'surround_scale': 2, 
                'box_width': 2.2, 'box_height': 2.2, 'DoG': True, 'device': device, 'activation': 'relu', 
                'sequence_length': 20, 'n_epochs': 20, 'num_envs': 10}
options = SimpleNamespace(**options_dict)

# Make model and optimizer
place_cells = PlaceCells(options)
model = RNN(options, place_cells)
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=options.weight_decay)

# Make landmarks and trajectory generator
print('Landmark coordinates used for training:')
landmarks = generate_landmarks(num_envs=options.num_envs, num_landmarks=3, box_width=options.box_width)
print(landmarks)
trajectory_generator = TrajectoryGenerator(options, place_cells, landmarks)
gen = trajectory_generator.get_generator()

# TensorBoard writer for logging training progress
writer = SummaryWriter(log_dir='runs/dual-agent-10-envs-allo-avoid')

# Training loop
global_step = 0
for epoch in range(options.n_epochs):   # ~20 epochs should be enough for convergence
    epoch_loss = 0
    for step in range(options.n_steps):
        inputs, pc_outputs, pos = next(gen)
        model.zero_grad()
        loss, _ = model.loss(inputs=inputs, pc_outputs=pc_outputs)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        writer.add_scalar('Loss/train_batch', loss.item(), global_step)
        global_step += 1
        print(f"epoch {epoch}, step {step}: loss = {loss.item()}")

    avg_loss = epoch_loss / options.n_steps
    print(f"epoch {epoch}: loss = {avg_loss}")

    writer.add_scalar('Loss/train_epoch', avg_loss, epoch)
    # log histograms of parameters
    for name, param in model.named_parameters():
        writer.add_histogram(name, param.detach().cpu().numpy(), epoch)
    # log learning rates
    for i, param_group in enumerate(optimizer.param_groups):
        writer.add_scalar(f'LR/group_{i}', param_group.get('lr', 0.0), epoch)

# Save model
torch.save(model.state_dict(), 'models/dual-agent-10-envs-allo-avoid.pth')

# Save place cells centers (new place cells can be made passing centers in argument "centers") and walls
torch.save(place_cells.centers, 'models/place_cells/dual-agent-10-envs-allo-avoid-pc-centers.pth')
if landmarks is not None:
    torch.save(landmarks, 'models/landmarks/dual-agent-10-envs-allo-avoid-landmarks.pth')
writer.close()