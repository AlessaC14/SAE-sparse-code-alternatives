#!/bin/bash
#SBATCH --job-name=modality
#SBATCH --time=2:00:00
#SBATCH --mem=100G
#SBATCH --output=modality_%j.out
#SBATCH --error=modality_%j.err
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4

# Load Conda Environment
eval "$(conda shell.bash hook)"
conda activate mechanistic_int  # Replace with your environment

# Create logs directory
mkdir -p logs

python /home/acarbol1/scratchenalisn1/acarbol1/MATS_application/SAE_workflow/base_sae.py