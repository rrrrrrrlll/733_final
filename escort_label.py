from maple import *
import random
import numpy as np
import pandas as pd
import concurrent.futures
import warnings

warnings.filterwarnings("ignore", module="lifelines")

# --- 1. Import Data --- 
# Ensure these CSVs contain the reconstructed data specifically for the ESCORT cohort
escort_chemo = pd.read_csv('data/ESCORT Chemo.csv')
escort_io = pd.read_csv('data/ESCORT Camrelizumab.csv')

# Explicitly map treatment values for lifelines (0 = Chemo, 1 = Camrelizumab)
escort_chemo['Z'] = 0
escort_io['Z'] = 1
escort = pd.concat([escort_chemo, escort_io], ignore_index=True)

if 'status' in escort.columns:
    escort['event'] = escort['status']


# --- 2. Define Targets ---

# ------------------------------------------
# TASK 1: PD-L1 Subgroups
# ------------------------------------------
# Source: RESOLVE-IPD Table S3 (image_701008.png)
# High PD-L1: Chemo N=98 (85 ev), Camrelizumab N=93 (68 ev)
escort_pdl1_reqs = GroupConstraints(
    n_z0=98, events_z0=85, 
    n_z1=93, events_z1=68
)

escort_pdl1_targets = [
    # 1. High PD-L1 (Group 0)
    KaplanMeierTarget(target_value=6.3, target_group=0, treatment_val=0, metric='median'),
    KaplanMeierTarget(target_value=5.5, target_group=0, treatment_val=0, metric='lcl'),
    KaplanMeierTarget(target_value=7.5, target_group=0, treatment_val=0, metric='ucl'),
    KaplanMeierTarget(target_value=9.2, target_group=0, treatment_val=1, metric='median'),
    KaplanMeierTarget(target_value=7.0, target_group=0, treatment_val=1, metric='lcl'),
    KaplanMeierTarget(target_value=11.2, target_group=0, treatment_val=1, metric='ucl'),
    CoxHRTarget(target_value=0.58, target_group=0, metric='hr'),
    CoxHRTarget(target_value=0.42, target_group=0, metric='lcl'),
    CoxHRTarget(target_value=0.81, target_group=0, metric='ucl'),

    # 2. Low PD-L1 (Group 1)
    # Note: RESOLVE-IPD paper did not report mOS for ESCORT Low PD-L1 ("-"), so we only use HR.
    CoxHRTarget(target_value=0.82, target_group=1, metric='hr'),
    CoxHRTarget(target_value=0.62, target_group=1, metric='lcl'),
    CoxHRTarget(target_value=1.09, target_group=1, metric='ucl')
]

# ------------------------------------------
# TASK 2: AGE Subgroups
# ------------------------------------------
# Chemo Age < 65 N=164 (139 ev), Camre N=166 (128 ev)
escort_age_reqs = GroupConstraints(
    n_z0=164, events_z0=139,
    n_z1=166, events_z1=128
)

escort_age_targets = [
    # 1. Age < 65 (Group 0)
    CoxHRTarget(target_value=0.75, target_group=0, metric='hr', name="HR_Age<65"),
    CoxHRTarget(target_value=0.59, target_group=0, metric='lcl', name="LCL_Age<65"),
    CoxHRTarget(target_value=0.96, target_group=0, metric='ucl', name="UCL_Age<65"),
    
    # 2. Age >= 65 (Group 1)
    CoxHRTarget(target_value=0.60, target_group=1, metric='hr', name="HR_Age>=65"),
    CoxHRTarget(target_value=0.39, target_group=1, metric='lcl', name="LCL_Age>=65"),
    CoxHRTarget(target_value=0.91, target_group=1, metric='ucl', name="UCL_Age>=65")
]

# ------------------------------------------
# TASK 3: SEX Subgroups
# ------------------------------------------
# Chemo Male N=192 (166 ev), Camre N=208 (160 ev)
escort_sex_reqs = GroupConstraints(
    n_z0=193, events_z0=166,
    n_z1=208, events_z1=160
)

escort_sex_targets = [
    # 1. Male (Group 0)
    CoxHRTarget(target_value=0.75, target_group=0, metric='hr', name="HR_Male"),
    CoxHRTarget(target_value=0.60, target_group=0, metric='lcl', name="LCL_Male"),
    CoxHRTarget(target_value=0.93, target_group=0, metric='ucl', name="UCL_Male"),
    
    # 2. Female (Group 1)
    CoxHRTarget(target_value=0.45, target_group=1, metric='hr', name="HR_Female"),
    CoxHRTarget(target_value=0.21, target_group=1, metric='lcl', name="LCL_Female"),
    CoxHRTarget(target_value=0.93, target_group=1, metric='ucl', name="UCL_Female")
]


# --- 3. Wrapper Functions for Multiprocessing ---

def pdl1_cluster(seeds_for_this_worker: list):
    """
    This function runs on a single, independent CPU core.
    """
    # 1. Initialize a fresh instance of your class for this core
    escort_pdl1_sa = MapleTask(df=escort, targets=escort_pdl1_targets, group_0_reqs=escort_pdl1_reqs)
    
    # 2. Run a chunk of the total seeds
    result = escort_pdl1_sa.run_ensemble(
        seed_list=seeds_for_this_worker,
        error_tolerance=0.05, 
        verbose=False 
    )
    return result

def age_cluster(seeds_for_this_worker: list):
    """
    This function runs on a single, independent CPU core.
    """
    # 1. Initialize a fresh instance of your class for this core
    escort_age_sa = MapleTask(df=escort, targets=escort_age_targets, group_0_reqs=escort_age_reqs)
    
    # 2. Run a chunk of the total seeds
    result = escort_age_sa.run_ensemble(
        seed_list=seeds_for_this_worker,
        error_tolerance=0.05, 
        verbose=False 
    )
    return result

def sex_cluster(seeds_for_this_worker: list):
    """
    This function runs on a single, independent CPU core.
    """
    # 1. Initialize a fresh instance of your class for this core
    escort_sex_sa = MapleTask(df=escort, targets=escort_sex_targets, group_0_reqs=escort_sex_reqs)
    
    # 2. Run a chunk of the total seeds
    result = escort_sex_sa.run_ensemble(
        seed_list=seeds_for_this_worker,
        error_tolerance=0.05, 
        verbose=False 
    )
    return result

def save_task_data(runs_list, task_name, original_df):
    if not runs_list:
        print(f"WARNING: No data to save for {task_name}")
        return
    matrix = np.column_stack(runs_list) 
    col_names = [f"run_{i}" for i in range(matrix.shape[1])]
    runs_df = pd.DataFrame(matrix, columns=col_names)
    final_df = pd.concat([original_df.reset_index(drop=True), runs_df], axis=1)
    
    filename = f"escort_{task_name}_labels.csv.gz"
    final_df.to_csv(filename, index=False, compression='gzip')
    print(f"SUCCESS: Saved {matrix.shape[1]} successful runs to {filename}\n")

# --- 4. Execution ---
if __name__ == "__main__":
    
    num_seeds = 960
    chunk_size = 20
    num_cores = 48 
    
    seeds = list(range(num_seeds))
    seed_chunks = [seeds[i:i + chunk_size] for i in range(0, len(seeds), chunk_size)]

    
    escort_pdl1 = []
    escort_age = []
    escort_sex = []
    
    print(f"Running MAPLE for ESCORT across {num_seeds} seeds...")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        for result in executor.map(pdl1_cluster, seed_chunks):
            escort_pdl1.extend(result)
    save_task_data(escort_pdl1, "pdl1", escort)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        for result in executor.map(age_cluster, seed_chunks):
            escort_age.extend(result)
    save_task_data(escort_age, "age", escort)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        for result in executor.map(sex_cluster, seed_chunks):
            escort_sex.extend(result)
    save_task_data(escort_sex, "sex", escort)