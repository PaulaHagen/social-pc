# Social-Place-Cells

This is the code for "Emergence and Remapping of Social Place Cells in Recurrent Neural Networks", accepted at the UniReps 2026 workshop in Paris.
The project is based on PyTorch and trains recurrent neural networks (RNNs) to learn place cell-like representations for social spatial navigation. The code supports both single-agent and dual-agent scenarios and compares e.g. following/avoidance.

## Overview

This project explores how RNNs can develop emergent spatial representations (social place cells) when trained on navigation tasks that include another agent. The framework supports:

- **Single-agent navigation**: Agent navigates based on self motion cues
- **Dual-agent navigation**: Two agents with social interactions and relative positioning
- **Multiple tasks**: Ego-centric following, allocentric (environment-centric) avoidance, following, and ignoring
- **Landmark-based navigation**: input about other agent are anchored in visual landmarks
- **Multi-environment training**: Training on multiple environments/different landmarks

## Project Structure

```
multi-grid/
├── src/                             # Core modules
│   ├── RNN.py                       # RNN architecture for spatial navigation
│   ├── place_cells.py               # Place cell implementation with Gaussian receptive fields
│   ├── trajectory_generator.py      # Trajectory generation and environment simulation
│   ├── visualize.py                 # Visualization and analysis utilities
│   ├── own_scores.py                # Model evaluation metrics
│   ├── linear_transformations.py    # Linear transformation matrices for remapping analysis
│   └── module_redman/
│       └── scores_redman.py         # Used for gridness score
├── models/                          # Pre-trained model weights
│   ├── *.pth                        # Model checkpoints
│   ├── landmarks/                   # Landmark positions for models
│   └── place_cells/                 # Place cell centers of output layer
├── runs/                            # TensorBoard logs
│   └── */                           # Training runs with event files
├── figures/                         # Generated figures and results
├── train.py                         # Main training script
├── compare_models.py                # Comparing models (task set-ups)
├── analyse_remapping.py             # Analyze environment remapping
├── visualize_model.py               # Generate model visualizations, e.g. trajectory plot
├── generalization_exp.py            # Generalization experiments
├── pyproject.TOML                   # Python dependencies
└── requirements.txt                 # Python dependencies
```

## Installation

See TOML or requirements file. For example, if you have python and pip installed, run:
```bash
pip install .
```

## Training

### Basic Training

Run the main training script to train a dual-agent model on an allocentric avoidance task:

```bash
python train.py
```

The training script is configurable. Modify the `options_dict` in `train.py` to change:

- `model_type`: "single_agent" or "dual_agent"
- `task`: "ego", "allo_avoid", "allo_follow", "allo_ignore"
- `n_steps`: Number of training steps per epoch
- `batch_size`: Batch size for training
- `Np`: Number of place cells (512 default)
- `Nh`: Number of hidden units in RNN (4096 default)
- `num_envs`: Number of environments to train on (10 default)
- `n_epochs`: Number of training epochs
- `sequence_length`: Length of trajectory sequences
- `place_cell_rf`: Place cell receptive field size (0.12 default)

### TensorBoard Monitoring

Monitor training progress with TensorBoard:

```bash
tensorboard --logdir=runs
```


## File Descriptions

- **train.py**: Main training loop
- **visualize_model.py**: Run to make general figures in first section of the paper. 
    - (Figure 1, Figure 2, Table 3, Figure 6, Figure 7)
- **compare_models.py**: Run for comparing models 
    - (Table 1)
- **generalization_exp.py**: Run for generalization experiments
    - (Figure 3)
- **analyse_remapping.py**: Run to make remapping figures
    - (Figure 4, Figure 5, Figure 8)

## References

Some of the code is adapted from:
- Ganguli Lab (Stanford): https://github.com/ganguli-lab/grid-pattern-formation
- Gridness measure is from William Redman https://github.com/william-redman/Not-So-Griddy