from maple import *
import time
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

# --- 3. Debugging Harness ---
def debug_task(task_name, targets, reqs):
    print(f"\n{'='*50}")
    print(f"DEBUGGING TASK: {task_name}")
    print(f"{'='*50}")
    
    sa_task = MapleTask(df=attr3, targets=targets, group_0_reqs=reqs)
    
    start_time = time.time()
    
    # Run EXACTLY ONE seed (seed 42) with verbose=True so we can watch the loss function
    result = sa_task.run_ensemble(seed_list=[42], error_tolerance=0.05, verbose=True)
    
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n>>> TASK {task_name} STOPWATCH: 1 seed took {duration:.2f} seconds.")
    if result:
        print(">>> STATUS: SUCCESS! It reached the 0.05 error tolerance.")
    else:
        print(">>> STATUS: FAILED! It could not reach 0.05 before hitting the maximum iteration limit.")


if __name__ == '__main__':
    print("Starting Diagnostic Run...")
    
    # Run a single test for each group
    debug_task("PDL1", attr3_pdl1_targets, attr3_pdl1_reqs)
    debug_task("AGE", attr3_age_targets, attr3_age_reqs)
    debug_task("SEX", attr3_gender_targets, attr3_gender_reqs)
    debug_task("RACE", attr3_race_targets, attr3_race_reqs)
    
    print("\nAll diagnostics complete!")