#!/bin/bash

# Ensure wandb is logged in (optional, un-comment if needed)
# wandb login

# Set specific environment variables for stability
export OMP_NUM_THREADS=8
export ACCELERATE_LOG_LEVEL=INFO

# Launch command
# Uses the config file generated above
accelerate launch --config_file accelerate_config.yaml train.py