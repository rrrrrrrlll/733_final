import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.stats as stats

class RMSTMetaAnalysis:
    def __init__(self, t_star=60, trials=[1, 2, 3, 4]):
        """
        Initialize the meta-analysis framework.
        :param t_star: The time horizon for the RMST calculation.
        """
        self.t_star = t_star
        self.trials = trials
    
    def load_real_data(self, file_paths_dict):
        """
        Loads real trial data from CSV/Excel files based on the provided format.
        Expects columns: time, event, Z, and multiple reconstruction columns (e.g., run_0, run_1...)
        
        :param file_paths_dict: Dictionary mapping trial ID to file path. 
                                e.g., {1: 'data_trial_1.csv', 2: 'data_trial_2.csv'}
        """
        print("Loading real data for trials...")
        self.data = {}
        self.trials = list(file_paths_dict.keys())
        
        for trial, file_path in file_paths_dict.items():
            try:
                # Support both CSV and Excel based on file extension
                if file_path.endswith('.csv'):
                    df_full = pd.read_csv(file_path)
                elif file_path.endswith(('.xls', '.xlsx')):
                    df_full = pd.read_excel(file_path)
                else:
                    print(f"Unsupported file format for {file_path}. Please use .csv or .xlsx")
                    continue
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue
                
            # Extract base data
            base_df = df_full[['time', 'event', 'Z']].copy()
            
            # Extract covariate reconstructions (all columns except the base ones)
            run_cols = [col for col in df_full.columns if col not in ['time', 'event', 'Z'] and not str(col).startswith('Unnamed')]
            
            reconstructions = {}
            for col in run_cols:
                reconstructions[col] = df_full[col].values
                
            self.data[trial] = {
                'base_df': base_df,
                'reconstructions': reconstructions
            }
            print(f"  -> Trial {trial}: Loaded {len(base_df)} patients and {len(run_cols)} reconstructions.")
            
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
        
        return beta_random, ci_lower, ci_upper, tau2

# === Execution ===
if __name__ == "__main__":
    # Initialize framework with t* = 60 months
    analysis = RMSTMetaAnalysis(t_star=60)
    
    # Generate mock IPD data and N=10 covariate reconstructions per trial
    analysis.generate_mock_data(n_patients_per_trial=300, N_reconstructions=10)
    
    # Run Stage 1 (4 x 10 = 40 iterations)
    analysis.stage_1_optimize()
    
    # Run Stage 2 (1 iteration pooling)
    analysis.stage_2_meta_analysis()