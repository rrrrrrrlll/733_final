#!/bin/bash
#SBATCH --job-name=sa_debug      
#SBATCH --nodes=1                   
#SBATCH --ntasks-per-node=1         # Just 1 core needed for debugging
#SBATCH --time=01:30:00             # 30 minute limit
#SBATCH --mem=8G                    # 8 GB is plenty for one core
#SBATCH --output=debug_output.log   
#SBATCH --partition=shared          

module load intel/2023.2.1
module load intel/2023.2.1-dpcpp
module load python/3.10.13
python -u attr3_debug.py