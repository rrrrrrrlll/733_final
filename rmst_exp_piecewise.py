import numpy as np
import pandas as pd
import scipy.optimize as opt
import os

class RMSTMetaAnalysis:
    def __init__(self, intervals, t_star=60):
        """
        Initialize the Piecewise Meta-analysis framework.
        :param intervals: List of tuples defining the time intervals (e.g., [(0,6), (6,12)...])
        :param t_star: The maximum time horizon for RMST.
        """
        self.intervals = intervals
        self.t_star = t_star
        self.trials = []
        self.data = {}
        
    def load_real_data(self, file_paths_dict, base_dir='output'):
        """
        Loads real trial data from multiple CSV/Excel files per trial.
        """
        print(f"Loading real data for trials from '{base_dir}' directory...")
        self.data = {}
        self.trials = list(file_paths_dict.keys())
        
        for trial, file_list in file_paths_dict.items():
            base_df = None
            reconstructions = {}
            
            if isinstance(file_list, str):
                file_list = [file_list]
                
            for file_idx, file_path in enumerate(file_list):
                full_path = os.path.join(base_dir, file_path) if base_dir else file_path
                try:
                    if full_path.endswith('.csv'):
                        df_full = pd.read_csv(full_path)
                    elif full_path.endswith(('.xls', '.xlsx')):
                        df_full = pd.read_excel(full_path)
                    else:
                        continue
                except Exception as e:
                    print(f"Error loading {full_path}: {e}")
                    continue
                    
                if base_df is None:
                    base_df = df_full[['time', 'event', 'Z']].copy()
                
                run_cols = [col for col in df_full.columns if col not in ['time', 'event', 'Z'] and not str(col).startswith('Unnamed')]
                file_name = os.path.splitext(os.path.basename(full_path))[0]
                
                for col in run_cols:
                    reconstructions[f"{file_name}_{col}"] = df_full[col].values
                    
            if base_df is not None:
                self.data[trial] = {'base_df': base_df, 'reconstructions': reconstructions}
                print(f"  -> Trial {trial}: Loaded {len(base_df)} patients, {len(reconstructions)} reconstructions.")
            
        print(f"Successfully loaded data for {len(self.data)} trials.\n")

    def _negative_log_likelihood(self, params, Z, X1, X2, X3, time_in, event_in):
        alpha, beta, g1, g2, g3 = params
        log_lambda = alpha + beta * Z + g1 * X1 + g2 * X2 + g3 * X3
        lambd = np.exp(log_lambda)
        return -np.sum(event_in * log_lambda - lambd * time_in)

    def fit_interval_model(self, df, X1_arr, X2_arr, X3_arr, start_t, end_t):
        mask = (df['time'] > start_t).values
        if not mask.any():
            return -5.0, 0.0, 0.0, 0.0, 0.0, 10.0
            
        Z = df.loc[mask, 'Z'].values
        X1 = X1_arr[mask]
        X2 = X2_arr[mask]
        X3 = X3_arr[mask]
        
        t_in = np.clip(df.loc[mask, 'time'] - start_t, 0, end_t - start_t).values
        e_in = ((df.loc[mask, 'event'] == 1) & (df.loc[mask, 'time'] <= end_t)).values
        
        # FIX 1: The Zero-Event Trap. 
        # If there are no events, skip optimization to prevent it from hanging.
        if np.sum(e_in) == 0:
            return -10.0, 0.0, 0.0, 0.0, 0.0, 10.0
            
        bounds = [(-10, 5), (-5, 5), (-5, 5), (-5, 5), (-5, 5)] 
        init_params = [-2.0, 0.0, 0.0, 0.0, 0.0]
        
        res = opt.minimize(
            self._negative_log_likelihood, 
            init_params, 
            args=(Z, X1, X2, X3, t_in, e_in),
            method='L-BFGS-B',
            bounds=bounds,
            # FIX 2: Relax optimizer tolerance to speed up convergence
            options={'ftol': 1e-4, 'maxiter': 50} 
        )
        
        alpha, beta, g1, g2, g3 = res.x
        try:
            se_beta = np.sqrt(res.hess_inv.todense()[1, 1])
        except:
            se_beta = 10.0 
            
        return alpha, beta, g1, g2, g3, se_beta

    def calculate_piecewise_rmst(self, params_list, X1_val=0, X2_val=0, X3_val=0):
        rmst_0, rmst_1 = 0.0, 0.0
        S0, S1 = 1.0, 1.0 
        
        for k, (start_t, end_t) in enumerate(self.intervals):
            alpha, beta, g1, g2, g3, _ = params_list[k]
            
            lambda_0 = np.exp(alpha + beta * 0 + g1 * X1_val + g2 * X2_val + g3 * X3_val)
            lambda_1 = np.exp(alpha + beta * 1 + g1 * X1_val + g2 * X2_val + g3 * X3_val)
            
            length = end_t - start_t
            rmst_0 += S0 * (1 - np.exp(-lambda_0 * length)) / lambda_0
            rmst_1 += S1 * (1 - np.exp(-lambda_1 * length)) / lambda_1
            
            S0 *= np.exp(-lambda_0 * length)
            S1 *= np.exp(-lambda_1 * length)
            
        if isinstance(rmst_0, np.ndarray):
            return np.mean(rmst_0), np.mean(rmst_1)
        return rmst_0, rmst_1

    def _run_coordinate_ascent(self, base_df, reconstructions, pools, pool_names, max_iter, mode='max'):
        """Helper to run piecewise coordinate ascent to maximize or minimize RMST difference."""
        current_selection = {p: pools[p][0] for p in pool_names}
        best_interval_params_overall = []
        best_rmst_overall = (0, 0, 0)
        
        for iteration in range(max_iter):
            changed = False
            
            for target_pool in pool_names:
                best_pool_metric = -np.inf if mode == 'max' else np.inf
                best_pool_selection = current_selection[target_pool]
                
                for candidate in pools[target_pool]:
                    test_selection = current_selection.copy()
                    test_selection[target_pool] = candidate
                    
                    X1 = reconstructions[test_selection[pool_names[0]]]
                    X2 = reconstructions[test_selection[pool_names[1]]]
                    X3 = reconstructions[test_selection[pool_names[2]]]
                    
                    interval_params = []
                    for (start_t, end_t) in self.intervals:
                        res = self.fit_interval_model(base_df, X1, X2, X3, start_t, end_t)
                        interval_params.append(res)
                    
                    rmst_0, rmst_1 = self.calculate_piecewise_rmst(interval_params, X1, X2, X3)
                    abs_diff = rmst_1 - rmst_0
                    
                    # Update if we find a larger diff (max mode) OR smaller diff (min mode)
                    if (mode == 'max' and abs_diff > best_pool_metric) or (mode == 'min' and abs_diff < best_pool_metric):
                        best_pool_metric = abs_diff
                        best_pool_selection = candidate
                        best_interval_params_overall = interval_params
                        best_rmst_overall = (rmst_0, rmst_1, abs_diff)
                
                if best_pool_selection != current_selection[target_pool]:
                    current_selection[target_pool] = best_pool_selection
                    changed = True
            
            if not changed:
                break
                
        return current_selection, best_rmst_overall, best_interval_params_overall

    def stage_1_optimize(self, max_iter=10):
        """
        STAGE 1: Piecewise Bounding Optimization.
        Runs twice per trial to establish both the Max and Min RMST bounds across intervals.
        """
        print("--- STAGE 1: Trial-Level Piecewise Bounding Optimization (Max & Min) ---")
        self.optimal_results = {}
        
        for trial in self.trials:
            base_df = self.data[trial]['base_df']
            reconstructions = self.data[trial]['reconstructions']
            
            import re
            pools = {}
            for key in reconstructions.keys():
                prefix = re.sub(r'_run_\d+.*$', '', key)
                if prefix not in pools: pools[prefix] = []
                pools[prefix].append(key)
                
            pool_names = list(pools.keys())
            if len(pool_names) != 3:
                continue

            print(f"\nEvaluating Trial: {trial}")
            
            # Run MAX Bound (Most Radical)
            max_sel, max_rmst, max_params = self._run_coordinate_ascent(
                base_df, reconstructions, pools, pool_names, max_iter, mode='max'
            )
            print(f"  -> MAX Bound Converged: {max_sel}")
            print(f"  -> MAX RMST {self.t_star}m Diff: {max_rmst[2]:.4f} months")
            
            # Run MIN Bound (Most Conservative)
            min_sel, min_rmst, min_params = self._run_coordinate_ascent(
                base_df, reconstructions, pools, pool_names, max_iter, mode='min'
            )
            print(f"  -> MIN Bound Converged: {min_sel}")
            print(f"  -> MIN RMST {self.t_star}m Diff: {min_rmst[2]:.4f} months")
            
            self.optimal_results[trial] = {
                'max': {
                    'recon_name': str(max_sel),
                    'rmst_0': max_rmst[0], 'rmst_1': max_rmst[1], 'abs_diff': max_rmst[2],
                    'interval_params': max_params
                },
                'min': {
                    'recon_name': str(min_sel),
                    'rmst_0': min_rmst[0], 'rmst_1': min_rmst[1], 'abs_diff': min_rmst[2],
                    'interval_params': min_params
                }
            }

    def stage_2_meta_analysis(self):
        """
        STAGE 2: Bounded Time-Varying Meta-Analytic Pooling.
        """
        print("\n--- STAGE 2: Bounded Time-Varying Meta-Analytic Pooling ---")
        self.pooled_results = {'max': {}, 'min': {}}
        
        for mode in ['max', 'min']:
            print(f"\n--- Pooling {mode.upper()} Bound ---")
            for k, (start_t, end_t) in enumerate(self.intervals):
                interval_name = f"{start_t}-{end_t} months"
                
                betas = np.array([self.optimal_results[t][mode]['interval_params'][k][1] for t in self.trials])
                ses = np.array([self.optimal_results[t][mode]['interval_params'][k][5] for t in self.trials])
                
                valid_mask = (ses > 1e-4) & (ses < 5.0) 
                if not valid_mask.any():
                    print(f"Interval {interval_name}: Not enough valid data to pool.")
                    continue
                    
                b_valid = betas[valid_mask]
                se_valid = ses[valid_mask]
                variances = se_valid ** 2
                
                W_fixed = 1 / variances
                beta_fixed = np.sum(W_fixed * b_valid) / np.sum(W_fixed)
                
                Q = np.sum(W_fixed * (b_valid - beta_fixed) ** 2)
                df = len(b_valid) - 1
                
                if df > 0:
                    C = np.sum(W_fixed) - (np.sum(W_fixed ** 2) / np.sum(W_fixed))
                    tau2 = max(0, (Q - df) / C)
                else:
                    tau2 = 0
                    
                W_random = 1 / (variances + tau2)
                beta_random = np.sum(W_random * b_valid) / np.sum(W_random)
                se_random = np.sqrt(1 / np.sum(W_random))
                
                ci_lower = beta_random - 1.96 * se_random
                ci_upper = beta_random + 1.96 * se_random
                hr = np.exp(beta_random)
                
                sig_flag = "*" if ci_upper < 0 else ""
                
                print(f"Interval {interval_name}: Pooled Log-HR = {beta_random:>6.4f} {sig_flag} | HR = {hr:>4.2f} (95% CI: {np.exp(ci_lower):.2f}-{np.exp(ci_upper):.2f}) | Tau2 = {tau2:.4f}")
                
                self.pooled_results[mode][interval_name] = {
                    'beta': beta_random, 'ci_lower': ci_lower, 'ci_upper': ci_upper, 'tau2': tau2
                }

    def save_results(self, output_dir='output'):
        """
        Saves the Bounded Stage 1 optimal results and Stage 2 piecewise meta-analysis results.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n--- Saving Bounded Results to '{output_dir}/' ---")
        
        if hasattr(self, 'optimal_results') and self.optimal_results:
            export_data = {}
            for trial, bounds in self.optimal_results.items():
                export_data[f"{trial}_MAX"] = {k: v for k, v in bounds['max'].items() if k != 'interval_params'}
                export_data[f"{trial}_MIN"] = {k: v for k, v in bounds['min'].items() if k != 'interval_params'}
                
            df_stage1 = pd.DataFrame(export_data).T
            df_stage1.index.name = 'Trial_Bound'
            stage1_path = os.path.join(output_dir, 'stage1_piecewise_bounded_results.csv')
            df_stage1.to_csv(stage1_path)
            print(f"Saved Stage 1 Bounded selections to: {stage1_path}")
            
        if hasattr(self, 'pooled_results') and self.pooled_results:
            stage2_path = os.path.join(output_dir, 'stage2_piecewise_bounded_results.txt')
            with open(stage2_path, 'w') as f:
                f.write("--- Stage 2: Bounded Time-Varying Meta-Analytic Pooling Results ---\n")
                
                for mode in ['max', 'min']:
                    f.write(f"\n[{mode.upper()} BOUND]\n")
                    for interval_name, res in self.pooled_results[mode].items():
                        hr = np.exp(res['beta'])
                        ci_lower = np.exp(res['ci_lower'])
                        ci_upper = np.exp(res['ci_upper'])
                        sig_flag = "*" if res['ci_upper'] < 0 else ""
                        
                        f.write(f"Interval {interval_name}: Pooled Log-HR = {res['beta']:>6.4f} {sig_flag} | "
                                f"HR = {hr:>4.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f}) | "
                                f"Tau2 = {res['tau2']:.4f}\n")
            print(f"Saved Stage 2 Bounded summary to: {stage2_path}")

# === Execution ===
if __name__ == "__main__":
    # Define truncated time intervals focusing purely on the highly-powered 2-year window
    intervals = [(0, 6), (6, 12), (12, 18), (18, 24)]
    
    # Initialize framework with administrative truncation at t* = 24 months
    analysis = RMSTMetaAnalysis(intervals=intervals, t_star=24)
    
    # Target real clinical trial data
    real_files = {
        'attr3': ['attr3_pdl1_labels.csv', 'attr3_age_labels.csv', 'attr3_sex_labels.csv'],
        'escort': ['escort_pdl1_labels.csv', 'escort_age_labels.csv', 'escort_sex_labels.csv'],
        'k181': ['k181_pdl1_labels.csv', 'k181_age_labels.csv', 'k181_sex_labels.csv']
    }
    analysis.load_real_data(real_files, base_dir='output')
    
    if analysis.data:
        analysis.stage_1_optimize()
        analysis.stage_2_meta_analysis()
        analysis.save_results(output_dir='output')