from maple import *
import random
import numpy as np
import pandas as pd
import concurrent.futures
import warnings

# --- 1. Import Data --- 

k181_chemo = pd.read_csv('data/Keynote181 Chemo.csv')
k181_io = pd.read_csv('data/Keynote181 Pembrolizumab.csv')

k181_chemo['Z'] = 0
k181_io['Z'] = 1
k181 = pd.concat([k181_chemo, k181_io], ignore_index=True)

# --- 2. Define Targets ---

# ------------------------------------------
# TASK 1: PD-L1 Subgroups
# ------------------------------------------
# EXACT SPLIT KNOWN from Table S2: Chemo N=82 (72 ev), Pembro N=85 (68 ev)
k181_pdl1_reqs = GroupConstraints(
    n_z0=82, n_z1=85, total_events=140
)

k181_pdl1_targets = [
    # 1. High PD-L1 (Group 0)
    KaplanMeierTarget(target_value=6.7, target_group=0, treatment_val=0, metric='median'),
    KaplanMeierTarget(target_value=4.8, target_group=0, treatment_val=0, metric='lcl'),
    KaplanMeierTarget(target_value=8.6, target_group=0, treatment_val=0, metric='ucl'),
    KaplanMeierTarget(target_value=10.3, target_group=0, treatment_val=1, metric='median'),
    KaplanMeierTarget(target_value=7.0, target_group=0, treatment_val=1, metric='lcl'),
    KaplanMeierTarget(target_value=13.5, target_group=0, treatment_val=1, metric='ucl'),
    CoxHRTarget(target_value=0.64, target_group=0, metric='hr'),
    CoxHRTarget(target_value=0.46, target_group=0, metric='lcl'),
    CoxHRTarget(target_value=0.90, target_group=0, metric='ucl'),

    # 2. Low PD-L1 (Group 1)
    KaplanMeierTarget(target_value=7.5, target_group=1, treatment_val=0, metric='median'),
    KaplanMeierTarget(target_value=6.3, target_group=1, treatment_val=0, metric='lcl'),
    KaplanMeierTarget(target_value=8.3, target_group=1, treatment_val=0, metric='ucl'),
    KaplanMeierTarget(target_value=7.3, target_group=1, treatment_val=1, metric='median'),
    KaplanMeierTarget(target_value=5.7, target_group=1, treatment_val=1, metric='lcl'),
    KaplanMeierTarget(target_value=9.2, target_group=1, treatment_val=1, metric='ucl'),
    CoxHRTarget(target_value=0.88, target_group=1, metric='hr'),
    CoxHRTarget(target_value=0.66, target_group=1, metric='lcl'),
    CoxHRTarget(target_value=1.16, target_group=1, metric='ucl')
]

# ------------------------------------------
# TASK 2: AGE Subgroups
# ------------------------------------------
# EXACT SPLIT UNKNOWN: Only total events (188) provided.
k181_age_reqs = GroupConstraints(
    n_z0=105, n_z1=110, total_events=188
)

k181_age_targets = [
    # 1. Age < 65 (Group 0)
    CoxHRTarget(target_value=0.81, target_group=0, metric='hr', name="HR_Age<65"),
    CoxHRTarget(target_value=0.61, target_group=0, metric='lcl', name="LCL_Age<65"),
    CoxHRTarget(target_value=1.07, target_group=0, metric='ucl', name="UCL_Age<65"),
    
    # 2. Age >= 65 (Group 1)
    CoxHRTarget(target_value=0.76, target_group=1, metric='hr', name="HR_Age>=65"),
    CoxHRTarget(target_value=0.55, target_group=1, metric='lcl', name="LCL_Age>=65"),
    CoxHRTarget(target_value=1.06, target_group=1, metric='ucl', name="UCL_Age>=65")
]

# ------------------------------------------
# TASK 3: SEX Subgroups
# ------------------------------------------
# EXACT SPLIT UNKNOWN: Only total events (301) provided.
k181_sex_reqs = GroupConstraints(
    n_z0=169, n_z1=174, total_events=301
)

k181_sex_targets = [
    # 1. Male (Group 0)
    CoxHRTarget(target_value=0.78, target_group=0, metric='hr', name="HR_Male"),
    CoxHRTarget(target_value=0.62, target_group=0, metric='lcl', name="LCL_Male"),
    CoxHRTarget(target_value=0.98, target_group=0, metric='ucl', name="UCL_Male"),
    
    # 2. Female (Group 1)
    CoxHRTarget(target_value=0.80, target_group=1, metric='hr', name="HR_Female"),
    CoxHRTarget(target_value=0.47, target_group=1, metric='lcl', name="LCL_Female"),
    CoxHRTarget(target_value=1.36, target_group=1, metric='ucl', name="UCL_Female")
]


# --- 3. define clusters ---
def pdl1_cluster(seeds_for_this_worker: list):
    """
    This function runs on a single, independent CPU core.
    """
    # 1. Initialize a fresh instance of your class for this core
    k181_pdl1_sa = MapleTask(df=k181, targets=k181_pdl1_targets, group_0_reqs=k181_pdl1_reqs)
    
    # 2. Run a chunk of the total seeds
    result = k181_pdl1_sa.run_ensemble(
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
    k181_age_sa = MapleTask(df=k181, targets=k181_age_targets, group_0_reqs=k181_age_reqs)
    
    # 2. Run a chunk of the total seeds
    result = k181_age_sa.run_ensemble(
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
    k181_sex_sa = MapleTask(df=k181, targets=k181_sex_targets, group_0_reqs=k181_sex_reqs)
    
    # 2. Run a chunk of the total seeds
    result = k181_sex_sa.run_ensemble(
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
    
    filename = f"k181_{task_name}_labels.csv.gz"
    final_df.to_csv(filename, index=False, compression='gzip')
    print(f"SUCCESS: Saved {matrix.shape[1]} successful runs to {filename}\n")


if __name__ == '__main__':
    total_seeds = 960
    num_cores = 48
    
    chunk_size = total_seeds // num_cores
    seed_chunks = [list(range(i * chunk_size, (i + 1) * chunk_size)) for i in range(num_cores)]
    
    print(f"Starting parallel run across {num_cores} cores...")
    
    k181_pdl1 = []
    k181_age = []
    k181_sex = []
    
    # ProcessPoolExecutor creates separate Python processes, bypassing Python's GIL
    #with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        # executor.map automatically distributes the chunks to the available cores
        #for result in executor.map(pdl1_cluster, seed_chunks):
            #k181_pdl1.extend(result)
    
    #save_task_data(k181_pdl1, "pdl1", k181)

    #with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        # executor.map automatically distributes the chunks to the available cores
        #for result in executor.map(age_cluster, seed_chunks):
            #k181_age.extend(result)

    save_task_data(k181_age, "age", k181)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        # executor.map automatically distributes the chunks to the available cores
        for result in executor.map(sex_cluster, seed_chunks):
            k181_sex.extend(result)

    save_task_data(k181_sex, "sex", k181)
            
    print("Parallel execution complete!")