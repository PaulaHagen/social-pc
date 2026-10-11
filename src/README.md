# src/ - Core Modules

This directory contains the core modules for training and analyzing the RNN model.

## Modules

### RNN.py

**Description**: Implements the recurrent neural network architecture for learning spatial representations.

**Key Classes**:
- `RNN`: Main RNN module with encoder-RNN-place-cell output architecture

**Architecture**:
```
Place Cell Input (Np dims)
  → Encoder (Linear: Np → Nh)
    → RNN Cell (input_size varies, hidden=Nh)
      → Decoder (Linear: Nh → Np)
        → Softmax Normalization
          → Place Cell Output (Np dims)
```

**Features**:
- Supports single-agent (velocity input only) and dual-agent (velocity + other agent info) modes
- Multiple task variants (ego-follow, allo-avoid, allo-follow, allo-ignore)
- Input sizes vary by task:
  - Single-agent: 2D (x, y velocity)
  - Dual-agent allo tasks: 11D (2D velocity + 3 landmarks × 3 distance/coordinates)
  - Dual-agent ego task: 4D (2D velocity + relative positioning info)

**Key Methods**:
- `pass_h(inputs)`: Forward pass through RNN
- `compute_loss(pc_outputs, targets)`: Calculate training loss

**References**: Parts are modified from Ganguli Lab (Stanford)

---

### place_cells.py

**Description**: Difference-of-Gaussian-based labels for training the model, representing locations in the environment.

**Key Classes**:
- `PlaceCells`: Manages place cell centers and Gaussian tuning

**Features**:
- Random or pre-defined place cell centers tiled across environment
- Gaussian receptive fields with configurable width (sigma)
- Difference-of-Gaussians (DoG) surround suppression support
- Soft-max normalization of activations
- Pre-trained centers can be loaded to maintain fixed place cell tuning

**Configuration Parameters**:
- `Np`: Number of place cells (typically 512)
- `place_cell_rf`: Receptive field width (sigma) - typically 0.12
- `surround_scale`: Scale factor for surround suppression - typically 2
- `box_width/height`: Environment dimensions (2.2 x 2.2 typical)

**Key Methods**:
- `place_cell_activations(pos)`: Compute activations given 2D positions


**References**: Parts are modified from Ganguli Lab (Stanford)

---

### trajectory_generator.py

**Description**: Simulates agent trajectories in multi-agent environments with landmarks.

**Key Functions**:
- `generate_landmarks()`: Create random landmark positions within environment bounds

**Key Classes**:
- `TrajectoryGenerator`: Generates trajectories with different "behaviors"

**Features**:
- Multi-environment support (=different landmarks)
- Landmark-anchoring
- Support for ego-centric and allocentric inputs

**Model Types**:
- `single_agent`: Only one trajectory generated, input is self velocity
- `dual_agent`: Two trajectories generated, input depends on task type
- `before_dual_agent`: Like single agent, but already has dual agent input structure to allow retraining the model in a second stage

**Task Types**:
- `ego-follow`: Ego-centric inputs (relative heading, distance between agents) with following behavior
- `allo_avoid`: Landmark-anchored input about other agent, avoiding other agent
- `allo_follow`: Landmark-anchored input about other agent, following other agent
- `allo_ignore`: Landmark-anchored input about other agent, ignoring other agent

**Key Methods**:
- `get_generator()`: Returns a Python generator for trajectory batches for training
- `get_test_data()`: Retuns test data


**References**: Parts are modified from Ganguli Lab (Stanford)

---

### visualize.py

**Description**: Utilities for making figures during analysis

**Key Functions**:
- `make_trajectory_plot()`: Make trajectory plot with true, predicted and decoded trajectories
- `make_place_cell_plots()`: Show rate maps and firing fields for (social) place cells with highest placeness
- `make_cell_types_table()`: Make table with number of different cell types for each model
- `make_remapping_rm()`: Generate rate maps across known and novel environments
- `make_generalization_plots()`: Generate trajectory plots for out-of-distribution model inputs to demonstrate generalization capabilities
- `rotation_plots()`: Generate rate maps of social place cells for rotated landmarks, both, for joint and partial rotation

---

### own_scores.py

**Description**: Evaluation metrics and scoring functions for detecting cell types.
**Metrics**:
- Place cell score ("placeness")
- Band cell score
- Detecting inactive cells

---

### linear_transformations.py

**Description**: Linear transformation matrices for remapping analysis.

---

### module_redman/scores.py

**Description**: Using only gridness metric from this file (Code from https://github.com/william-redman/Not-So-Griddy).

---


## Configuration

Standard options dictionary structure:

```python
options = {
    'model_type': 'dual_agent',      # or 'single_agent'
    'task': 'allo_avoid',            # or 'ego', 'allo_follow', 'allo_ignore'
    'Np': 512,                       # Number of place cells
    'Nh': 4096,                      # RNN hidden units
    'batch_size': 200,
    'n_steps': 1000,                 # Steps per epoch
    'n_epochs': 20,
    'sequence_length': 20,
    'place_cell_rf': 0.12,           # Receptive field
    'surround_scale': 2,             # DoG surround
    'weight_decay': 1e-7,
    'activation': 'relu',
    'box_width': 2.2,
    'box_height': 2.2,
    'num_envs': 10,
    'DoG': True,                     # Difference of Gaussians
    'device': torch.device('cpu')    # or 'cuda'
}
```

## Notes


- Random seeds are set for reproducibility
