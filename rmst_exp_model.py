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

    def _negative_log_likelihood(self, params, Z, X, time, event):
        """
        Calculates the negative log-likelihood for the Exponential survival model.
        ln(lambda) = alpha + beta*Z + gamma*X
        """
        alpha, beta, gamma = params
        
        # Calculate log hazard and hazard
        log_lambda = alpha + beta * Z + gamma * X
        lambd = np.exp(log_lambda)
        
        # Log-likelihood formula for exponential distribution
        # LL = sum( D * ln(lambda) - lambda * T )
        ll = np.sum(event * log_lambda - lambd * time)
        
        return -ll

    def fit_trial_model(self, df, X_col):
        """
        Fits the exponential regression model for a given dataset and covariate.
        """
        Z = df['Z'].values
        X = X_col.values
        time = df['time'].values
        event = df['event'].values
        
        # Initial guess for [alpha, beta, gamma]
        init_params = [-2.0, 0.0, 0.0]
        
        # Minimize the negative log-likelihood
        res = opt.minimize(
            self._negative_log_likelihood, 
            init_params, 
            args=(Z, X, time, event),
            method='BFGS'
        )
        
        alpha, beta, gamma = res.x
        
        # Extract Standard Error for beta from the inverse Hessian matrix
        # BFGS provides an approximation of the inverse Hessian
        inv_hessian = res.hess_inv
        se_beta = np.sqrt(inv_hessian[1, 1])
        
        return alpha, beta, gamma, se_beta

    def calculate_rmst(self, alpha, beta, gamma, X_val=0):
        """
        Calculates RMST at t_star for Treatment (Z=1) and Control (Z=0).
        Assuming reference level for covariate X (e.g., X=0).
        """
        lambda_0 = np.exp(alpha + beta * 0 + gamma * X_val)
        lambda_1 = np.exp(alpha + beta * 1 + gamma * X_val)
        
        rmst_0 = (1 - np.exp(-lambda_0 * self.t_star)) / lambda_0
        rmst_1 = (1 - np.exp(-lambda_1 * self.t_star)) / lambda_1
        
        return rmst_0, rmst_1

    def stage_1_optimize(self, criterion='absolute_difference'):
        """
        STAGE 1: 4 x N Optimization.
        Finds the most radical covariate reconstruction for each trial independently.
        """
        print("--- STAGE 1: Trial-Level Independent Optimization ---")
        self.optimal_results = {}
        
        for trial in self.trials:
            base_df = self.data[trial]['base_df']
            reconstructions = self.data[trial]['reconstructions']
            
            best_recon_name = None
            best_metric = -np.inf
            best_params = {}
            
            # Iterate through the N reconstructions (Total iterations: 4 trials * N recons)
            for recon_name, X_array in reconstructions.items():
                X_col = pd.Series(X_array)
                
                # Fit Model
                alpha, beta, gamma, se_beta = self.fit_trial_model(base_df, X_col)
                
                # Calculate RMST (evaluating at X=0)
                rmst_0, rmst_1 = self.calculate_rmst(alpha, beta, gamma, X_val=0)
                
                # Evaluate Difference (Most "radical")
                abs_diff = abs(rmst_1 - rmst_0)
                
                if abs_diff > best_metric:
                    best_metric = abs_diff
                    best_recon_name = recon_name
                    best_params = {
                        'alpha': alpha, 'beta': beta, 'gamma': gamma, 'se_beta': se_beta,
                        'rmst_0': rmst_0, 'rmst_1': rmst_1, 'abs_diff': abs_diff
                    }
                    
            print(f"Trial {trial}: Most radical reconstruction is '{best_recon_name}'")
            print(f"   -> Beta: {best_params['beta']:.4f} (SE: {best_params['se_beta']:.4f})")
            print(f"   -> RMST Diff: {best_params['abs_diff']:.4f} months\n")
            
            self.optimal_results[trial] = best_params

    def stage_2_meta_analysis(self):
        """
        STAGE 2: Meta-Analytic Pooling (DerSimonian-Laird Random Effects).
        Pools the optimally selected beta parameters.
        """
        print("--- STAGE 2: Random-Effects Meta-Analytic Pooling ---")
        
        betas = np.array([self.optimal_results[t]['beta'] for t in self.trials])
        ses = np.array([self.optimal_results[t]['se_beta'] for t in self.trials])
        variances = ses ** 2
        
        # DerSimonian-Laird Weights (Fixed Effects initially)
        W_fixed = 1 / variances
        beta_fixed = np.sum(W_fixed * betas) / np.sum(W_fixed)
        
        # Calculate Q statistic
        Q = np.sum(W_fixed * (betas - beta_fixed) ** 2)
        K = len(self.trials)
        df = K - 1
        
        # Calculate Tau-squared (between-trial variance)
        C = np.sum(W_fixed) - (np.sum(W_fixed ** 2) / np.sum(W_fixed))
        tau2 = max(0, (Q - df) / C)
        
        # Random Effects Weights
        W_random = 1 / (variances + tau2)
        beta_random = np.sum(W_random * betas) / np.sum(W_random)
        se_random = np.sqrt(1 / np.sum(W_random))
        
        # Calculate 95% CI
        ci_lower = beta_random - 1.96 * se_random
        ci_upper = beta_random + 1.96 * se_random
        
        print(f"Pooled Treatment Effect (Log-Hazard Ratio, Beta): {beta_random:.4f}")
        print(f"95% Confidence Interval: [{ci_lower:.4f}, {ci_upper:.4f}]")
        print(f"Between-trial Variance (Tau-squared): {tau2:.4f}")
        print(f"Q-statistic: {Q:.4f}")
        
        # Save for exporting later
        self.pooled_results = {
            'beta_random': beta_random,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'tau2': tau2,
            'Q': Q
        }
        
        return beta_random, ci_lower, ci_upper, tau2

    def save_results(self, output_dir='output'):
        """
        Saves the Stage 1 optimal results and Stage 2 meta-analysis results to the specified directory.
        """
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n--- Saving Results to '{output_dir}/' ---")
        
        # Save Stage 1 Results
        if hasattr(self, 'optimal_results') and self.optimal_results:
            stage1_path = os.path.join(output_dir, 'stage1_optimal_results.csv')
            df_stage1 = pd.DataFrame(self.optimal_results).T
            df_stage1.index.name = 'Trial'
            df_stage1.to_csv(stage1_path)
            print(f"Saved Stage 1 optimal selections to: {stage1_path}")
            
        # Save Stage 2 Results
        if hasattr(self, 'pooled_results') and self.pooled_results:
            stage2_path = os.path.join(output_dir, 'stage2_pooled_results.txt')
            with open(stage2_path, 'w') as f:
                f.write("--- Stage 2: Random-Effects Meta-Analytic Pooling Results ---\n")
                f.write(f"Pooled Treatment Effect (Log-Hazard Ratio, Beta): {self.pooled_results['beta_random']:.4f}\n")
                f.write(f"95% Confidence Interval: [{self.pooled_results['ci_lower']:.4f}, {self.pooled_results['ci_upper']:.4f}]\n")
                f.write(f"Between-trial Variance (Tau-squared): {self.pooled_results['tau2']:.4f}\n")
                f.write(f"Q-statistic: {self.pooled_results['Q']:.4f}\n")
            print(f"Saved Stage 2 summary to: {stage2_path}")

# === Execution ===
if __name__ == "__main__":
    # Initialize framework with t* = 60 months
    analysis = RMSTMetaAnalysis(t_star=60)
    
    # Provide a list of file names for each trial here. 
    # The script will look for these inside the 'base_dir' (default is 'output' folder).
    real_files = {
        'attr3': ['attr3_pdl1_labels.csv', 'attr3_age_labels.csv', 'attr3_sex_labels.csv'],
        'escort': ['escort_pdl1_labels.csv', 'escort_age_labels.csv', 'escort_sex_labels.csv'],
        'k181': ['k181_pdl1_labels.csv', 'k181_age_labels.csv', 'k181_sex_labels.csv']
    }
    analysis.load_real_data(real_files, base_dir='output')
    
    # Check if data was loaded successfully before proceeding
    if analysis.data:
        # Run Stage 1 
        analysis.stage_1_optimize()
        
        # Run Stage 2 (1 iteration pooling)
        analysis.stage_2_meta_analysis()
        
        # Save results to the 'output' folder
        analysis.save_results(output_dir='output')
    else:
        print("No data available to run the analysis. Please check your file paths.")