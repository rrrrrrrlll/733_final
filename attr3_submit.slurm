#!/bin/bash
#SBATCH --job-name=attr3_maple      
#SBATCH --nodes=1                   # Request 1 compute node
#SBATCH --ntasks-per-node=48        # Request 50 CPU cores on that node
#SBATCH --time=10:00:00             # Give it a 5 hour time limit
#SBATCH --mem=64G                   # Request 64 GB of RAM total
#SBATCH --output=sa_output.log      # Terminal output will be saved to this file
#SBATCH --partition=parallel

module load intel/2023.2.1
module load python/3.10.13

python attr3_label.py