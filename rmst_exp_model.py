import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.stats as stats
import os

class RMSTMetaAnalysis:
    def __init__(self, t_star=60):
        """
        Initialize the meta-analysis framework.
        :param t_star: The time horizon for the RMST calculation.
        """
        self.t_star = t_star
        self.trials = [1, 2, 3, 4]
        self.data = {}
        
    def load_real_data(self, file_paths_dict, base_dir='output'):
        """
        Loads real trial data from multiple CSV/Excel files per trial.
        Handles cases where base data (time, event, Z) is repeated across files,
        and each file contains different covariate reconstructions/labels.
        
        :param file_paths_dict: Dictionary mapping trial ID to a LIST of file paths. 
                                e.g., {1: ['trial1_cov1.csv', 'trial1_cov2.csv'], ...}
        :param base_dir: The directory where the data files are located.
        """
        print(f"Loading real data for trials from '{base_dir}' directory...")
        self.data = {}
        self.trials = list(file_paths_dict.keys())
        
        for trial, file_list in file_paths_dict.items():
            base_df = None
            reconstructions = {}
            
            # Ensure file_list is iterable (in case a single string is passed)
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
                        print(f"Unsupported file format for {full_path}. Please use .csv or .xlsx")
                        continue
                except Exception as e:
                    print(f"Error loading {full_path}: {e}")
                    continue
                    
                # Extract base data only from the FIRST file for this trial
                if base_df is None:
                    base_df = df_full[['time', 'event', 'Z']].copy()
                
                # Extract covariate reconstructions (all columns except the base ones)
                run_cols = [col for col in df_full.columns if col not in ['time', 'event', 'Z'] and not str(col).startswith('Unnamed')]
                
                # Extract file name without extension for prefixing to avoid column name collisions
                file_name = os.path.splitext(os.path.basename(full_path))[0]
                
                for col in run_cols:
                    # Prefix the column with the filename (e.g., 'cov1_run_0')
                    unique_col_name = f"{file_name}_{col}"
                    reconstructions[unique_col_name] = df_full[col].values
                    
            if base_df is not None:
                self.data[trial] = {
                    'base_df': base_df,
                    'reconstructions': reconstructions
                }
                print(f"  -> Trial {trial}: Loaded {len(base_df)} patients and {len(reconstructions)} total reconstructions across {len(file_list)} files.")
            else:
                print(f"  -> Trial {trial}: Failed to load data.")
            
        print(f"Successfully loaded data for {len(self.data)} trials.\n")

    def generate_mock_data(self, n_patients_per_trial=200, N_reconstructions=10):
        """
        Generates simulated trial data and N covariate reconstructions for testing.
        """
        print(f"Generating mock data for 4 trials with {N_reconstructions} covariate reconstructions each...\n")
        self.data = {}
        np.random.seed(42)
        
        for trial in self.trials:
            # Baseline data
            Z = np.random.binomial(1, 0.5, n_patients_per_trial) # Treatment 0 or 1
            
            # Generate simulated true survival times based on a hidden true model
            true_alpha, true_beta, true_gamma = -3.0, -0.4, 0.5
            true_X = np.random.binomial(1, 0.3, n_patients_per_trial)
            true_lambda = np.exp(true_alpha + true_beta * Z + true_gamma * true_X)
            
            # Exponential survival times
            T = np.random.exponential(1 / true_lambda) 
            
            # Censoring at random times or max follow-up
            C = np.random.uniform(10, 100, n_patients_per_trial)
            time = np.minimum(T, C)
            event = (T <= C).astype(int)
            
            df = pd.DataFrame({'Z': Z, 'time': time, 'event': event})
            
            # Generate N reconstructions of the covariate X
            reconstructions = {}
            for i in range(N_reconstructions):
                # Add some noise to the true X to simulate different reconstructions
                noise_flip = np.random.binomial(1, 0.2, n_patients_per_trial)
                recon_X = np.abs(true_X - noise_flip) # randomly flip 20% of bits
                reconstructions[f'X_{i}'] = recon_X
                
            self.data[trial] = {
                'base_df': df,
                'reconstructions': reconstructions
            }

    def _negative_log_likelihood(self, params, Z, X1, X2, X3, time, event):
            """Calculates negative log-likelihood for 3 covariates."""
            alpha, beta, g1, g2, g3 = params
            log_lambda = alpha + beta * Z + g1 * X1 + g2 * X2 + g3 * X3
            lambd = np.exp(log_lambda)
            ll = np.sum(event * log_lambda - lambd * time)
            return -ll

    def fit_trial_model(self, df, X1, X2, X3):
        """Fits the exponential regression model for 3 covariates simultaneously."""
        Z = df['Z'].values
        time = df['time'].values
        event = df['event'].values
        
        # Initial guess for [alpha, beta, gamma1, gamma2, gamma3]
        init_params = [-2.0, 0.0, 0.0, 0.0, 0.0]
        
        res = opt.minimize(
            self._negative_log_likelihood, 
            init_params, 
            args=(Z, X1, X2, X3, time, event),
            method='BFGS'
        )
        
        alpha, beta, g1, g2, g3 = res.x
        se_beta = np.sqrt(res.hess_inv[1, 1]) if hasattr(res, 'hess_inv') else 10.0
        
        return alpha, beta, g1, g2, g3, se_beta

    def calculate_rmst(self, alpha, beta, g1, g2, g3, X1_val=0, X2_val=0, X3_val=0):
        """Calculates RMST. If arrays are passed, returns the marginal (mean) RMST."""
        lambda_0 = np.exp(alpha + beta * 0 + g1 * X1_val + g2 * X2_val + g3 * X3_val)
        lambda_1 = np.exp(alpha + beta * 1 + g1 * X1_val + g2 * X2_val + g3 * X3_val)
        
        rmst_0 = (1 - np.exp(-lambda_0 * self.t_star)) / lambda_0
        rmst_1 = (1 - np.exp(-lambda_1 * self.t_star)) / lambda_1
        
        if isinstance(rmst_0, np.ndarray):
            return np.mean(rmst_0), np.mean(rmst_1)
        return rmst_0, rmst_1

    def _run_coordinate_ascent(self, base_df, reconstructions, pools, pool_names, max_iter, mode='max'):
        """Helper to run coordinate ascent to either maximize or minimize RMST difference."""
        current_selection = {p: pools[p][0] for p in pool_names}
        best_params_overall = {}
        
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
                    
                    alpha, beta, g1, g2, g3, se_beta = self.fit_trial_model(base_df, X1, X2, X3)
                    
                    # FIX: Pass the actual arrays to calculate the Marginal Population RMST
                    rmst_0, rmst_1 = self.calculate_rmst(alpha, beta, g1, g2, g3, X1, X2, X3)
                    abs_diff = rmst_1 - rmst_0
                    
                    # Update if we find a larger diff (max mode) OR smaller diff (min mode)
                    if (mode == 'max' and abs_diff > best_pool_metric) or (mode == 'min' and abs_diff < best_pool_metric):
                        best_pool_metric = abs_diff
                        best_pool_selection = candidate
                        best_params_overall = {
                            'alpha': alpha, 'beta': beta, 'se_beta': se_beta,
                            'rmst_0': rmst_0, 'rmst_1': rmst_1, 'abs_diff': abs_diff
                        }
                
                if best_pool_selection != current_selection[target_pool]:
                    current_selection[target_pool] = best_pool_selection
                    changed = True
            
            if not changed:
                break
                
        return current_selection, best_params_overall

    def stage_1_optimize(self, max_iter=10):
        """
        STAGE 1: Iterative Coordinate Ascent.
        Runs twice per trial to establish both the Max and Min RMST bounds.
        """
        print("--- STAGE 1: Trial-Level Bounding Optimization (Max & Min bounds) ---")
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
                print(f"Warning: Trial {trial} has {len(pool_names)} covariate pools instead of 3.")
                continue

            print(f"\nEvaluating Trial: {trial}")
            
            # Run MAX Bound (Most Radical)
            max_sel, max_params = self._run_coordinate_ascent(
                base_df, reconstructions, pools, pool_names, max_iter, mode='max'
            )
            print(f"  -> MAX Bound Converged: {max_sel}")
            print(f"  -> MAX RMST Diff: {max_params['abs_diff']:.4f} months")
            
            # Run MIN Bound (Most Conservative)
            min_sel, min_params = self._run_coordinate_ascent(
                base_df, reconstructions, pools, pool_names, max_iter, mode='min'
            )
            print(f"  -> MIN Bound Converged: {min_sel}")
            print(f"  -> MIN RMST Diff: {min_params['abs_diff']:.4f} months")
            
            self.optimal_results[trial] = {
                'max': {**max_params, 'recon_name': str(max_sel)},
                'min': {**min_params, 'recon_name': str(min_sel)}
            }

    def stage_2_meta_analysis(self):
        """
        STAGE 2: Bounded Meta-Analytic Pooling.
        Pools the treatment effects for both the max and min bounds.
        """
        print("\n--- STAGE 2: Bounded Random-Effects Meta-Analytic Pooling ---")
        self.pooled_results = {}
        
        for mode in ['max', 'min']:
            print(f"\n--- Pooling {mode.upper()} Bound ---")
            betas = np.array([self.optimal_results[t][mode]['beta'] for t in self.trials])
            ses = np.array([self.optimal_results[t][mode]['se_beta'] for t in self.trials])
            variances = ses ** 2
            
            W_fixed = 1 / variances
            beta_fixed = np.sum(W_fixed * betas) / np.sum(W_fixed)
            
            Q = np.sum(W_fixed * (betas - beta_fixed) ** 2)
            K = len(self.trials)
            df = K - 1
            
            C = np.sum(W_fixed) - (np.sum(W_fixed ** 2) / np.sum(W_fixed))
            tau2 = max(0, (Q - df) / C) if df > 0 else 0
            
            W_random = 1 / (variances + tau2)
            beta_random = np.sum(W_random * betas) / np.sum(W_random)
            se_random = np.sqrt(1 / np.sum(W_random))
            
            ci_lower = beta_random - 1.96 * se_random
            ci_upper = beta_random + 1.96 * se_random
            
            print(f"Pooled Treatment Effect (Log-HR): {beta_random:.4f}")
            print(f"95% Confidence Interval: [{ci_lower:.4f}, {ci_upper:.4f}]")
            print(f"Tau-squared: {tau2:.4f}")
            
            self.pooled_results[mode] = {
                'beta_random': beta_random, 'ci_lower': ci_lower, 'ci_upper': ci_upper, 'tau2': tau2, 'Q': Q
            }
        
        return self.pooled_results

    def save_results(self, output_dir='output'):
        """
        Saves the Bounded Stage 1 optimal results and Stage 2 meta-analysis results.
        """
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n--- Saving Bounded Results to '{output_dir}/' ---")
        
        if hasattr(self, 'optimal_results') and self.optimal_results:
            export_data = {}
            for trial, bounds in self.optimal_results.items():
                export_data[f"{trial}_MAX"] = bounds['max']
                export_data[f"{trial}_MIN"] = bounds['min']
                
            df_stage1 = pd.DataFrame(export_data).T
            df_stage1.index.name = 'Trial_Bound'
            stage1_path = os.path.join(output_dir, 'stage1_bounded_results.csv')
            df_stage1.to_csv(stage1_path)
            print(f"Saved Stage 1 bounded selections to: {stage1_path}")
            
        if hasattr(self, 'pooled_results') and self.pooled_results:
            stage2_path = os.path.join(output_dir, 'stage2_bounded_pooled_results.txt')
            with open(stage2_path, 'w') as f:
                f.write("--- Stage 2: Bounded Random-Effects Meta-Analytic Pooling Results ---\n")
                for mode in ['max', 'min']:
                    res = self.pooled_results[mode]
                    f.write(f"\n[{mode.upper()} BOUND]\n")
                    f.write(f"Pooled Treatment Effect (Log-HR): {res['beta_random']:.4f}\n")
                    f.write(f"95% Confidence Interval: [{res['ci_lower']:.4f}, {res['ci_upper']:.4f}]\n")
                    f.write(f"Tau-squared: {res['tau2']:.4f}\n")
            print(f"Saved Stage 2 bounded summary to: {stage2_path}")

# === Execution ===
if __name__ == "__main__":
    # Ensure administrative truncation at 24 months is applied here as well
    analysis = RMSTMetaAnalysis(t_star=24)
    
    # Using the mock files as requested
    real_files = {
        'trial1': ['mock_trial_1_cov1.csv', 'mock_trial_1_cov2.csv', 'mock_trial_1_cov3.csv'],
        'trial2': ['mock_trial_2_cov1.csv', 'mock_trial_2_cov2.csv', 'mock_trial_2_cov3.csv'],
        'trial3': ['mock_trial_3_cov1.csv', 'mock_trial_3_cov2.csv', 'mock_trial_3_cov3.csv']
    }
    analysis.load_real_data(real_files, base_dir='mock_output')
    
    # Check if data was loaded successfully before proceeding
    if analysis.data:
        # Run Stage 1 
        analysis.stage_1_optimize()
        
        # Run Stage 2 
        analysis.stage_2_meta_analysis()
        
        # Save results to the mock_output folder
        analysis.save_results(output_dir='mock_output')
    else:
        print("No data available to run the analysis. Please check your file paths.")