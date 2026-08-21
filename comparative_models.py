import numpy as np
import pandas as pd
import scipy.optimize as opt
import os
import random

class ComparativeMetaAnalysis:
    def __init__(self, intervals, t_star=60):
        self.intervals = intervals
        self.t_star = t_star
        self.trials = []
        self.data = {}
        
    def load_real_data(self, file_paths_dict, base_dir='output'):
        """Loads data exactly like your previous framework."""
        print(f"Loading real data for trials from '{base_dir}' directory...")
        self.data = {}
        self.trials = list(file_paths_dict.keys())
        
        for trial, file_list in file_paths_dict.items():
            base_df = None
            reconstructions = {}
            if isinstance(file_list, str): file_list = [file_list]
                
            for file_path in file_list:
                full_path = os.path.join(base_dir, file_path) if base_dir else file_path
                try:
                    df_full = pd.read_csv(full_path)
                except:
                    continue
                    
                if base_df is None:
                    base_df = df_full[['time', 'event', 'Z']].copy()
                
                run_cols = [col for col in df_full.columns if col not in ['time', 'event', 'Z'] and not str(col).startswith('Unnamed')]
                file_name = os.path.splitext(os.path.basename(full_path))[0]
                
                for col in run_cols:
                    reconstructions[f"{file_name}_{col}"] = df_full[col].values
                    
            if base_df is not None:
                self.data[trial] = {'base_df': base_df, 'reconstructions': reconstructions}
                
        print(f"Loaded {len(self.data)} trials.\n")

    # ---------------------------------------------------------
    # SHARED MATH FUNCTIONS (From previous model)
    # ---------------------------------------------------------
    def _negative_log_likelihood(self, params, Z, X, time_in, event_in):
        alpha, beta, gamma = params
        log_lambda = alpha + beta * Z + gamma * X
        lambd = np.exp(log_lambda)
        return -np.sum(event_in * log_lambda - lambd * time_in)

    def fit_interval_model(self, df, X_col, start_t, end_t):
        mask = df['time'] > start_t
        if not mask.any(): return -5.0, 0.0, 0.0, 10.0 
            
        Z = df.loc[mask, 'Z'].values
        X = X_col.loc[mask].values
        t_in = np.clip(df.loc[mask, 'time'] - start_t, 0, end_t - start_t)
        e_in = (df.loc[mask, 'event'].values == 1) & (df.loc[mask, 'time'].values <= end_t)
        
        res = opt.minimize(
            self._negative_log_likelihood, [-2.0, 0.0, 0.0], 
            args=(Z, X, t_in, e_in), method='L-BFGS-B',
            bounds=[(-10, 5), (-5, 5), (-5, 5)]
        )
        try:
            se_beta = np.sqrt(res.hess_inv.todense()[1, 1])
        except:
            se_beta = 10.0 
        return res.x[0], res.x[1], res.x[2], se_beta

    # ---------------------------------------------------------
    # BASELINE 1: RANDOM / AVERAGE LABEL (Non-Adversarial)
    # ---------------------------------------------------------
    def run_average_label_baseline(self, iterations=10):
        print(f"=== BASELINE 1: Average Label Piecewise Meta-Analysis ({iterations} iterations) ===")
        print("Selecting labels randomly to find the 'average' expected outcome...\n")
        
        # Dictionary to accumulate betas and SEs for averaging
        interval_accumulators = {f"{s}-{e}": {'betas': [], 'ses': []} for s, e in self.intervals}
        
        np.random.seed(42)
        random.seed(42)
        
        for i in range(iterations):
            # 1. Randomly select one reconstruction per trial
            optimal_results = {}
            for trial in self.trials:
                reconstructions = self.data[trial]['reconstructions']
                random_recon_name = random.choice(list(reconstructions.keys()))
                X_col = pd.Series(reconstructions[random_recon_name])
                
                interval_params = []
                for (start_t, end_t) in self.intervals:
                    res = self.fit_interval_model(self.data[trial]['base_df'], X_col, start_t, end_t)
                    interval_params.append(res)
                
                optimal_results[trial] = {'interval_params': interval_params}
            
            # 2. Pool the intervals for this specific random draw
            for k, (start_t, end_t) in enumerate(self.intervals):
                interval_name = f"{start_t}-{end_t}"
                betas = np.array([optimal_results[t]['interval_params'][k][1] for t in self.trials])
                ses = np.array([optimal_results[t]['interval_params'][k][3] for t in self.trials])
                
                valid_mask = ses < 5.0 
                if valid_mask.any():
                    b_valid, se_valid = betas[valid_mask], ses[valid_mask]
                    variances = se_valid ** 2
                    
                    W_fixed = 1 / variances
                    beta_fixed = np.sum(W_fixed * b_valid) / np.sum(W_fixed)
                    Q = np.sum(W_fixed * (b_valid - beta_fixed) ** 2)
                    df = len(b_valid) - 1
                    
                    C = np.sum(W_fixed) - (np.sum(W_fixed ** 2) / np.sum(W_fixed)) if df > 0 else 1
                    tau2 = max(0, (Q - df) / C) if df > 0 else 0
                    
                    W_random = 1 / (variances + tau2)
                    beta_random = np.sum(W_random * b_valid) / np.sum(W_random)
                    se_random = np.sqrt(1 / np.sum(W_random))
                    
                    interval_accumulators[interval_name]['betas'].append(beta_random)
                    interval_accumulators[interval_name]['ses'].append(se_random)

        # 3. Print the Averaged Results
        for interval_name, data in interval_accumulators.items():
            if data['betas']:
                avg_beta = np.mean(data['betas'])
                avg_se = np.mean(data['ses'])
                ci_lower = avg_beta - 1.96 * avg_se
                ci_upper = avg_beta + 1.96 * avg_se
                hr = np.exp(avg_beta)
                sig = "*" if ci_upper < 0 else ""
                print(f"Interval {interval_name} months: Avg Pooled Log-HR = {avg_beta:>6.4f} {sig} | HR = {hr:>4.2f} (95% CI: {np.exp(ci_lower):.2f}-{np.exp(ci_upper):.2f})")
            else:
                print(f"Interval {interval_name} months: Not enough data.")
        print("\n")

    # ---------------------------------------------------------
    # BASELINE 2: ONE-STAGE POOLED GLMM (Naive Constant Hazard)
    # ---------------------------------------------------------
    def _one_stage_nll(self, params, df_pooled):
        """
        Likelihood for a stratified one-stage model:
        ln(lambda) = alpha_trial + beta*Z + gamma*X
        params: [alpha_1, alpha_2, ..., alpha_K, global_beta, global_gamma]
        """
        K = len(self.trials)
        alphas = params[:K]
        beta = params[K]
        gamma = params[K+1]
        
        ll = 0
        for i, trial in enumerate(self.trials):
            mask = df_pooled['trial'] == trial
            Z = df_pooled.loc[mask, 'Z'].values
            X = df_pooled.loc[mask, 'X'].values
            time = df_pooled.loc[mask, 'time'].values
            event = df_pooled.loc[mask, 'event'].values
            
            log_lambda = alphas[i] + beta * Z + gamma * X
            lambd = np.exp(log_lambda)
            ll += np.sum(event * log_lambda - lambd * time)
            
        return -ll

    def run_one_stage_glmm(self):
        print("=== BASELINE 2: One-Stage Pooled Model (Constant Hazard & Shared Covariate) ===")
        print("Pooling all trials into a single dataset with one global Treatment and Covariate effect...\n")
        
        # 1. Randomly pick one set of labels to act as the "true" data for this test
        random.seed(100)
        pooled_data = []
        for trial in self.trials:
            base_df = self.data[trial]['base_df'].copy()
            reconstructions = self.data[trial]['reconstructions']
            random_recon = random.choice(list(reconstructions.keys()))
            
            base_df['X'] = reconstructions[random_recon]
            base_df['trial'] = trial
            pooled_data.append(base_df)
            
        df_pooled = pd.concat(pooled_data, ignore_index=True)
        
        # 2. Setup Optimization
        K = len(self.trials)
        # Init params: K alphas, 1 beta, 1 gamma
        init_params = [-2.0] * K + [0.0, 0.0] 
        bounds = [(-10, 5)] * K + [(-5, 5), (-5, 5)]
        
        res = opt.minimize(
            self._one_stage_nll, init_params, 
            args=(df_pooled,), method='L-BFGS-B', bounds=bounds
        )
        
        global_beta = res.x[K]
        global_gamma = res.x[K+1]
        
        try:
            se_beta = np.sqrt(res.hess_inv.todense()[K, K])
        except:
            se_beta = np.nan
            
        ci_lower = global_beta - 1.96 * se_beta
        ci_upper = global_beta + 1.96 * se_beta
        
        sig = "*" if ci_upper < 0 else ""
        
        print(f"Global Pooled Log-HR (Beta): {global_beta:.4f} {sig}")
        print(f"Global Pooled HR: {np.exp(global_beta):.4f} (95% CI: {np.exp(ci_lower):.4f} - {np.exp(ci_upper):.4f})")
        print(f"Global Covariate Effect (Gamma): {global_gamma:.4f}")
        print("\nNote: This model forces a constant hazard across 60 months and entangles the covariate effect across trials. It entirely misses the 6-12 month 'sweet spot'.")


# === Execution ===
if __name__ == "__main__":
    intervals = [(0, 6), (6, 12), (12, 18), (18, 24), (24, 30), (30, 36), (36, 60)]
    analysis = ComparativeMetaAnalysis(intervals=intervals, t_star=60)
    
    real_files = {
        'attr3': ['attr3_pdl1_labels.csv', 'attr3_age_labels.csv', 'attr3_sex_labels.csv'],
        'escort': ['escort_pdl1_labels.csv', 'escort_age_labels.csv', 'escort_sex_labels.csv'],
        'k181': ['k181_pdl1_labels.csv', 'k181_age_labels.csv', 'k181_sex_labels.csv'],
    }
    
    # Run from the 'output' directory just like before
    analysis.load_real_data(real_files, base_dir='output')
    
    if analysis.data:
        # Run Baseline 1
        analysis.run_average_label_baseline(iterations=10)
        
        # Run Baseline 2
        analysis.run_one_stage_glmm()