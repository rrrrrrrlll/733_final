from maple import *
import random
import numpy as np
import pandas as pd
import concurrent.futures
import warnings

# --- 1. Import Data --- 

attr3_chemo = pd.read_csv('data/Attraction3 Chemo.csv')
attr3_io = pd.read_csv('data/Attraction3 Nivolumab.csv')

attr3_chemo['Z'] = 0
attr3_io['Z'] = 1
attr3 = pd.concat([attr3_chemo, attr3_io], ignore_index=True)


# --- 2. Define Targets ---

# ------------------------------------------
# TASK 0: PD-L1 Subgroups
# ------------------------------------------
# Group 0: < 1%
# Constraints: Chemo N=102 (89 ev), Nivo N=101 (77 ev)

attr3_pdl1_reqs = GroupConstraints(
    n_z0=102, events_z0=89, 
    n_z1=101, events_z1=77
)

attr3_pdl1_targets = [
    # 1. high PDL1
    # Chemo mOS
    KaplanMeierTarget(target_value=8.1, target_group=0, treatment_val=0, metric='median'),
    KaplanMeierTarget(target_value=6.0, target_group=0, treatment_val=0, metric='lcl'),
    KaplanMeierTarget(target_value=9.9, target_group=0, treatment_val=0, metric='ucl'),
    # IO mOS
    KaplanMeierTarget(target_value=10.9, target_group=0, treatment_val=1, metric='median'),
    KaplanMeierTarget(target_value=8.0, target_group=0, treatment_val=1, metric='lcl'),
    KaplanMeierTarget(target_value=14.2, target_group=0, treatment_val=1, metric='ucl'),
    # HR
    CoxHRTarget(target_value=0.69, target_group=0, metric='hr'),
    CoxHRTarget(target_value=0.51, target_group=0, metric='lcl'),
    CoxHRTarget(target_value=0.94, target_group=0, metric='ucl'),

    # 2. low PDL1
    # Chemo mOS
    KaplanMeierTarget(target_value=9.3, target_group=1, treatment_val=0, metric='median'),
    KaplanMeierTarget(target_value=7.2, target_group=1, treatment_val=0, metric='lcl'),
    KaplanMeierTarget(target_value=12.0, target_group=1, treatment_val=0, metric='ucl'),
    # IO mOS
    KaplanMeierTarget(target_value=10.9, target_group=1, treatment_val=1, metric='median'),
    KaplanMeierTarget(target_value=8.4, target_group=1, treatment_val=1, metric='lcl'),
    KaplanMeierTarget(target_value=13.9, target_group=1, treatment_val=1, metric='ucl'),
    # HR
    CoxHRTarget(target_value=0.84, target_group=1, metric='hr'),
    CoxHRTarget(target_value=0.62, target_group=1, metric='lcl'),
    CoxHRTarget(target_value=1.14, target_group=1, metric='ucl')
]

# ------------------------------------------
# TASK 1: AGE Subgroups (<65 vs >=65)
# ------------------------------------------
# Group 0: Age < 65 
# Constraints: Chemo N=85 (73 ev), Nivo N=112 (86 ev)

attr3_age_reqs = GroupConstraints(n_z0=85, events_z0=73, n_z1=112, events_z1=86)
    
attr3_age_targets = [
    # Group 0 (< 65) HR Targets
    CoxHRTarget(target_value=0.65, target_group=0, metric='hr', name="HR_Age<65"),
    CoxHRTarget(target_value=0.47, target_group=0, metric='lcl', name="LCL_Age<65"),
    CoxHRTarget(target_value=0.89, target_group=0, metric='ucl', name="UCL_Age<65"),
        
    # Group 1 (>= 65) HR Targets
    CoxHRTarget(target_value=0.86, target_group=1, metric='hr', name="HR_Age>=65"),
    CoxHRTarget(target_value=0.63, target_group=1, metric='lcl', name="LCL_Age>=65"),
    CoxHRTarget(target_value=1.16, target_group=1, metric='ucl', name="UCL_Age>=65")
]

# ------------------------------------------
# TASK 2: GENDER Subgroups (Male vs Female)
# ------------------------------------------
# Group 0: Male
# Constraints: Chemo N=185 (156 ev), Nivo N=179 (139 ev)

attr3_gender_reqs = GroupConstraints(n_z0=185, events_z0=156, n_z1=179, events_z1=139)
    
attr3_gender_targets = [
    # Group 0 (Male) HR Targets
    CoxHRTarget(target_value=0.79, target_group=0, metric='hr', name="HR_Male"),
    CoxHRTarget(target_value=0.63, target_group=0, metric='lcl', name="LCL_Male"),
    CoxHRTarget(target_value=0.99, target_group=0, metric='ucl', name="UCL_Male"),
        
    # Group 1 (Female) HR Targets
    CoxHRTarget(target_value=0.72, target_group=1, metric='hr', name="HR_Female"),
    CoxHRTarget(target_value=0.38, target_group=1, metric='lcl', name="LCL_Female"),
    CoxHRTarget(target_value=1.36, target_group=1, metric='ucl', name="UCL_Female")
]

# ------------------------------------------
# TASK 3: RACE Subgroups (Asian vs White)
# ------------------------------------------
# Group 0: Asian
# Constraints: Chemo N=200 (165 ev), Nivo N=201 (153 ev)

attr3_race_reqs = GroupConstraints(n_z0=200, events_z0=165, n_z1=201, events_z1=153)
    
attr3_race_targets = [
    # Group 0 (Asian) HR Targets
    CoxHRTarget(target_value=0.78, target_group=0, metric='hr', name="HR_Asian"),
    CoxHRTarget(target_value=0.62, target_group=0, metric='lcl', name="LCL_Asian"),
    CoxHRTarget(target_value=0.97, target_group=0, metric='ucl', name="UCL_Asian"),
        
    # Group 1 (White) HR Targets
    CoxHRTarget(target_value=0.53, target_group=1, metric='hr', name="HR_White"),
    CoxHRTarget(target_value=0.17, target_group=1, metric='lcl', name="LCL_White"),
    CoxHRTarget(target_value=1.65, target_group=1, metric='ucl', name="UCL_White")
]


# --- 3. define clusters ---
def pdl1_cluster(seeds_for_this_worker: list):
    """
    This function runs on a single, independent CPU core.
    """
    # 1. Initialize a fresh instance of your class for this core
    attr3_pdl1_sa = MapleTask(df=attr3, targets=attr3_pdl1_targets, group_0_reqs=attr3_pdl1_reqs)
    
    # 2. Run a chunk of the total seeds
    result = attr3_pdl1_sa.run_ensemble(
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
    attr3_age_sa = MapleTask(df=attr3, targets=attr3_age_targets, group_0_reqs=attr3_age_reqs)
    
    # 2. Run a chunk of the total seeds
    result = attr3_age_sa.run_ensemble(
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
    attr3_sex_sa = MapleTask(df=attr3, targets=attr3_gender_targets, group_0_reqs=attr3_gender_reqs)
    
    # 2. Run a chunk of the total seeds
    result = attr3_sex_sa.run_ensemble(
        seed_list=seeds_for_this_worker,
        error_tolerance=0.05, 
        verbose=False 
    )
    return result

def race_cluster(seeds_for_this_worker: list):
    """
    This function runs on a single, independent CPU core.
    """
    # 1. Initialize a fresh instance of your class for this core
    attr3_race_sa = MapleTask(df=attr3, targets=attr3_race_targets, group_0_reqs=attr3_race_reqs)
    
    # 2. Run a chunk of the total seeds
    result = attr3_race_sa.run_ensemble(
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
    
    filename = f"attr3_{task_name}_labels.csv.gz"
    final_df.to_csv(filename, index=False, compression='gzip')
    print(f"SUCCESS: Saved {matrix.shape[1]} successful runs to {filename}\n")


if __name__ == '__main__':
    total_seeds = 960
    num_cores = 48
    
    chunk_size = total_seeds // num_cores
    seed_chunks = [list(range(i * chunk_size, (i + 1) * chunk_size)) for i in range(num_cores)]
    
    print(f"Starting parallel run across {num_cores} cores...")
    
    attr3_pdl1 = []
    attr3_age = []
    attr3_sex = []
    attr3_race = []
    
    # ProcessPoolExecutor creates separate Python processes, bypassing Python's GIL
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        # executor.map automatically distributes the chunks to the available cores
        for result in executor.map(pdl1_cluster, seed_chunks):
            attr3_pdl1.extend(result)
    
    save_task_data(attr3_pdl1, "pdl1", attr3)

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        # executor.map automatically distributes the chunks to the available cores
        for result in executor.map(age_cluster, seed_chunks):
            attr3_age.extend(result)

    save_task_data(attr3_age, "age", attr3)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        # executor.map automatically distributes the chunks to the available cores
        for result in executor.map(sex_cluster, seed_chunks):
            attr3_sex.extend(result)

    save_task_data(attr3_sex, "sex", attr3)

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:    
        # executor.map automatically distributes the chunks to the available cores
        for result in executor.map(race_cluster, seed_chunks):
            attr3_race.extend(result)

    save_task_data(attr3_race, "race", attr3)
            
    print("Parallel execution complete!")