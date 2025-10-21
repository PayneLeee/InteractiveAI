# Coding Assignment 1: Imitation Learning

This repository contains implementations of **Behavioral Cloning (BC)** and **DAgger** algorithms for imitation learning in continuous control environments. The project focuses on training neural network policies to mimic expert behavior in MuJoCo environments.

## 🎯 Project Overview

This assignment implements two key imitation learning algorithms:

1. **Behavioral Cloning (BC)**: Supervised learning approach that trains a policy to directly mimic expert demonstrations
2. **DAgger**: Interactive learning algorithm that iteratively collects new data by querying the expert on states visited by the current policy

### Supported Environments
- **Ant-v4**: 6-legged ant locomotion
- **HalfCheetah-v4**: 2D cheetah running
- **Hopper-v4**: 1-legged hopping robot
- **Walker2d-v4**: 2-legged walking robot

## 📁 Project Structure

```
CodingAssignment1/
├── codebase/
│   ├── iai/                          # Main package
│   │   ├── expert_data/              # Expert demonstration data
│   │   │   ├── expert_data_Ant-v4.pkl
│   │   │   ├── expert_data_HalfCheetah-v4.pkl
│   │   │   ├── expert_data_Hopper-v4.pkl
│   │   │   └── expert_data_Walker2d-v4.pkl
│   │   ├── infrastructure/            # Core utilities
│   │   │   ├── logger.py             # TensorBoard logging
│   │   │   ├── pytorch_util.py       # PyTorch utilities
│   │   │   ├── replay_buffer.py     # Experience replay buffer
│   │   │   └── utils.py              # General utilities
│   │   ├── policies/                 # Policy implementations
│   │   │   ├── base_policy.py        # Abstract base policy
│   │   │   ├── MLP_policy.py         # Multi-layer perceptron policy
│   │   │   ├── loaded_gaussian_policy.py  # Expert policy loader
│   │   │   └── experts/              # Pre-trained expert policies
│   │   └── scripts/                  # Main execution scripts
│   │       ├── run_hw1.py            # Main training script
│   │       └── plot_learning_curves.py  # Plotting utilities
│   ├── logs_submission/               # Training results and plots
│   │   ├── plots/                    # Learning curves and comparisons
│   │   └── runs/                     # TensorBoard logs
│   ├── requirements.txt              # Python dependencies
│   ├── setup.py                      # Package setup
│   └── run_hw.sh                     # Convenience run script
├── Requirements.pdf                   # Assignment requirements
└── 李沛岩_coding_assignment.pdf      # Assignment submission
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Anaconda (recommended)
- CUDA-capable GPU (optional, for faster training)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/PayneLeee/InteractiveAI.git
   cd InteractiveAI
   ```

2. **Create and activate conda environment:**
   ```bash
   conda create -n iai25 python=3.9 -y
   conda activate iai25
   ```

3. **Install dependencies:**
   ```bash
   cd CodingAssignment1/codebase
   pip install -r requirements.txt
   
   # Install PyTorch (choose appropriate version for your system)
   conda install pytorch cpuonly -c pytorch -y
   # OR for GPU support:
   # conda install pytorch pytorch-cuda=11.8 -c pytorch -c nvidia -y
   
   # Install the package in editable mode
   pip install -e .
   ```

## 🏃‍♂️ Running Experiments

### Behavioral Cloning (BC)

Train a policy using only expert demonstrations:

```bash
python iai/scripts/run_hw1.py \
    --expert_policy_file iai/policies/experts/Ant.pkl \
    --env_name Ant-v4 \
    --exp_name bc_ant \
    --expert_data iai/expert_data/expert_data_Ant-v4.pkl \
    --video_log_freq -1
```

### DAgger

Train a policy using interactive learning with expert feedback:

```bash
python iai/scripts/run_hw1.py \
    --expert_policy_file iai/policies/experts/Ant.pkl \
    --env_name Ant-v4 \
    --exp_name dagger_ant \
    --expert_data iai/expert_data/expert_data_Ant-v4.pkl \
    --do_dagger \
    --n_iter 10 \
    --video_log_freq -1
```

### Key Parameters

- `--env_name`: Environment to train on (`Ant-v4`, `HalfCheetah-v4`, `Hopper-v4`, `Walker2d-v4`)
- `--do_dagger`: Enable DAgger algorithm (omit for BC only)
- `--n_iter`: Number of DAgger iterations (default: 1)
- `--num_agent_train_steps_per_iter`: Training steps per iteration (default: 1000)
- `--batch_size`: Data collection batch size (default: 1000)
- `--learning_rate`: Learning rate for policy training (default: 5e-3)
- `--video_log_freq`: Frequency of video logging (-1 to disable)

## 📊 Results

The repository includes comprehensive results from both BC and DAgger experiments across all environments:

### Learning Curves
- **BC Results**: `logs_submission/plots/q1_bc_*.png`
- **DAgger Results**: `logs_submission/plots/q2_dagger_*.png`
- **Combined Comparisons**: `logs_submission/plots/*_combined.png`

### Key Findings
- DAgger typically outperforms BC by leveraging expert feedback during training
- Performance varies across environments based on complexity and dynamics
- Interactive learning reduces distribution shift between training and testing

## 🔧 Implementation Details

### Core Components

1. **MLP Policy** (`iai/policies/MLP_policy.py`):
   - Multi-layer perceptron with configurable depth and width
   - Gaussian action distribution for continuous control
   - Supervised learning loss for imitation

2. **Replay Buffer** (`iai/infrastructure/replay_buffer.py`):
   - Efficient storage and sampling of experience data
   - Supports both expert demonstrations and collected trajectories

3. **Training Loop** (`iai/scripts/run_hw1.py`):
   - Implements both BC and DAgger training procedures
   - Comprehensive logging and evaluation
   - Video generation for policy visualization

### Algorithm Comparison

| Algorithm | Data Source | Advantages | Limitations |
|-----------|-------------|------------|-------------|
| **BC** | Expert demonstrations only | Simple, fast training | Distribution shift |
| **DAgger** | Expert + Interactive feedback | Better generalization | Requires expert availability |

## 📈 Monitoring Training

### TensorBoard Logging
```bash
tensorboard --logdir logs_submission/runs
```

View training metrics, learning curves, and policy rollouts in your browser.

### Key Metrics
- **Return**: Episode cumulative reward
- **Loss**: Supervised learning loss
- **Expert Return**: Performance of expert policy
- **Video Rollouts**: Visual policy evaluation

## 🛠️ Development

### Main Files to Modify
- `iai/scripts/run_hw1.py`: Training loop implementation
- `iai/policies/MLP_policy.py`: Policy architecture
- `iai/infrastructure/replay_buffer.py`: Data management
- `iai/infrastructure/utils.py`: Utility functions

### Adding New Environments
1. Add environment name to `MJ_ENV_NAMES` in `run_hw1.py`
2. Provide expert policy and demonstration data
3. Update environment-specific parameters as needed

## 📚 References

- **Original Course**: [CS285 Deep Reinforcement Learning](http://rail.eecs.berkeley.edu/deeprlcourse/) at UC Berkeley
- **DAgger Paper**: "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (Ross et al., 2011)
- **MuJoCo**: [Multi-Joint dynamics with Contact](https://mujoco.org/)

## 📄 License

This project is adapted from the CS285 course materials and is intended for educational purposes.

## 👨‍💻 Author

**李沛岩** - Coding Assignment 1 Submission

---

*For questions or issues, please refer to the course materials or create an issue in this repository.*
