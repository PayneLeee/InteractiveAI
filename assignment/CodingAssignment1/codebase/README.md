# Coding Assignment 1: Imitation Learning

## Setup Instructions

For environment setup, we recommend using Anaconda. Follow these steps to set up your environment:

- Create a new conda environment and install all the required packages:
    ```bash
    conda create -n iai25 python=3.9 -y
    conda activate iai25
    pip install -r requirements.txt

    # Install the package iai in editable mode
    pip install -e .
    ```

- Install PyTorch (choose the appropriate command for your system from [PyTorch Get Started](https://pytorch.org/get-started/locally/)):
    ```bash
    # for example, for CPU-only:
    conda install pytorch cpuonly -c pytorch -y
    ```

## How to run the code

We provide a simple run script in `run_hw.sh`. You can run it using the command:
```bash
python iai/scripts/run_hw1.py \
    --expert_policy_file iai/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name dagger_ant --n_iter 10 \
    --expert_data iai/expert_data/expert_data_Ant-v4.pkl \
    --do_dagger \
    --video_log_freq -1
```

- If you want to save runs with rollout videos, you should drop the `--video_log_freq -1` flag. When debugging, you can keep it to avoid saving videos for speed.
- The parameter `--do_dagger` controls whether to run DAgger. Remove it to run Behavior Cloning only.

## Start your coding!

You should complete the TODOs in the codes, mainly the following files:
- `iai/scripts/run_hw1.py`
- `iai/policies/MLP_policy.py`
- `iai/infrastructure/replay_buffer.py`
- `iai/infrastructure/utils.py`


## Reference

This repo is adapted from the CS285 course at UC Berkeley. The original course website is at http://rail.eecs.berkeley.edu/deeprlcourse/. 