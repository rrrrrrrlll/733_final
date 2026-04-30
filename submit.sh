#!/bin/bash
#SBATCH --job-name=attr3_maple      
#SBATCH --nodes=1                   # Request 1 compute node
#SBATCH --ntasks-per-node=50        # Request 50 CPU cores on that node
#SBATCH --time=05:00:00             # Give it a 5 hour time limit
#SBATCH --mem=32G                   # Request 32 GB of RAM total
#SBATCH --output=sa_output.log      # Terminal output will be saved to this file

# Load whatever Python module your cluster uses
module load python/3.12  

# Run your script
python attr3_label.py