import torch
import os
import random, json, time
import numpy as np
import torch.optim as optim
from types import SimpleNamespace
from torch.utils.tensorboard import SummaryWriter
from src.trajectory_generator import TrajectoryGenerator, generate_landmarks
from src.RNN import RNN
from src.place_cells import PlaceCells

# for running on the compute cluster
device = torch.device('cuda')  # change to 'cpu' if using CPU
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))

# train on multiple seeds
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

# Make models folder
if not os.path.exists('models/landmarks'):
    os.makedirs('models/landmarks')
if not os.path.exists('models/place_cells'):
    os.makedirs('models/place_cells')

# Set options (could also be done with argparse)
# model_type can be "single_agent", "dual_agent", "before_dual_agent" (like single_agent but input size is already including landmarks and so on for second part of training)
# task can be "ego-follow", "allo-avoid", "allo-ignore", "allo-follow"
options_dict = {'model_type': "dual_agent", 'task': 'allo-ignore', 'n_steps': 1000, 'batch_size': 200, 
                'Np': 512, 'Nh': 4096, 'weight_decay': 1e-7, 'place_cell_rf': 0.12, 'surround_scale': 2, 
                'box_width': 2.2, 'box_height': 2.2, 'DoG': True, 'device': device, 'activation': 'relu', 
                'sequence_length': 20, 'n_epochs': 20, 'num_envs': 10}
options = SimpleNamespace(**options_dict)

# Function for training one seed, this can be put in a loop or job array
def train_one_seed(seed, options):

    print('Seed: ', seed) 
    # Make model and optimizer
    place_cells = PlaceCells(options)
    model = RNN(options, place_cells).to(device)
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
            #print(f"epoch {epoch}, step {step}: loss = {loss.item()}")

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
    tag = f'dual-agent-10-envs-{options.task}-seed{seed}'
    torch.save(model.state_dict(), f'models/{tag}.pth')

    # Save place cells centers (new place cells can be made passing centers in argument "centers") and walls
    torch.save(place_cells.centers, f'models/place_cells/{tag}-pc-centers.pth')
    if landmarks is not None:
        torch.save(landmarks, f'models/landmarks/{tag}-landmarks.pth')
    writer.close()

    return {'seed': seed, 'avg_loss': avg_loss}


# LOOP OVER SEEDS AND TRAIN
results = []
#for seed in range(10):
#    print(f'=== seed {seed} ===')
#    results.append(train_one_seed(seed, options))

# instead of loop, parallelize with a job array (in that case, to submit job, use command: sbatch --array=0-9 train.sh)
seed = int(os.environ['SLURM_ARRAY_TASK_ID'])   # instead of the for loop
results = [train_one_seed(seed, options)]

# save results
with open('models/{options.task}-seeds.json', 'w') as f:
    json.dump(results, f, indent=2)

losses = np.array([r['avg_loss'] for r in results])
print(f'mean={losses.mean():.4f}  std={losses.std(ddof=1):.4f}  '
      f'sem={losses.std(ddof=1)/np.sqrt(len(losses)):.4f}  '
      f'min={losses.min():.4f}  max={losses.max():.4f}')