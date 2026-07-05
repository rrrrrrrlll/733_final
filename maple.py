import random
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Literal, Optional, List, Tuple, Dict, Any, Union
from dataclasses import dataclass
from lifelines import KaplanMeierFitter, CoxPHFitter # type: ignore
from lifelines.utils import median_survival_times # type: ignore
import warnings


# ==========================================
# 1. Base Target Class
# ==========================================
class Target(ABC):
    def __init__(self, target_value: float, name: str = ""):
        self.target_value = target_value
        self.name = name

    @abstractmethod
    def estimate(self, time_arr: np.ndarray, event_arr: np.ndarray, z_arr: np.ndarray, labels: np.ndarray, cache: Dict[str, Any]) -> float:
        pass

    def compute_loss(self, time_arr: np.ndarray, event_arr: np.ndarray, z_arr: np.ndarray, labels: np.ndarray, cache: Dict[str, Any]) -> float:
        est = self.estimate(time_arr, event_arr, z_arr, labels, cache)
        
        # Penalize heavily if the estimator fails
        if np.isinf(est) or pd.isna(est):
            return 1e6 
            
        return abs(est - self.target_value) / max(abs(self.target_value), 1e-8)


# ==========================================
# 2. Fast Caching Target Implementations
# ==========================================

class KaplanMeierTarget(Target):
    def __init__(self, target_value: float, target_group: int, treatment_val: int, metric: Literal['median', 'lcl', 'ucl'] = 'median', name: str = ""):
        super().__init__(target_value, name or f"KM_{metric}_G{target_group}_Z{treatment_val}")
        self.target_group = target_group
        self.treatment_val = treatment_val
        self.metric = metric

    def estimate(self, time_arr: np.ndarray, event_arr: np.ndarray, z_arr: np.ndarray, labels: np.ndarray, cache: Dict[str, Any]) -> float:
        # Check cache first to avoid re-fitting the exact same KM curve
        cache_key = f"KM_G{self.target_group}_Z{self.treatment_val}"
        
        if cache_key not in cache:
            mask = (labels == self.target_group) & (z_arr == self.treatment_val)
            if not mask.any(): 
                cache[cache_key] = None
            else:
                kmf = KaplanMeierFitter()
                try:
                    # Fit directly on numpy arrays (Fastest method)
                    kmf.fit(durations=time_arr[mask], event_observed=event_arr[mask])
                    cache[cache_key] = kmf
                except Exception:
                    cache[cache_key] = None
        
        kmf = cache[cache_key]
        if kmf is None: return float('inf')

        if self.metric == 'median':
            val = kmf.median_survival_time_
            return val if not np.isinf(val) else float('inf')

        median_ci = median_survival_times(kmf.confidence_interval_)
        cols = median_ci.columns
        lower_col = next(c for c in cols if 'lower' in c.lower())
        upper_col = next(c for c in cols if 'upper' in c.lower())

        val = median_ci[lower_col].iloc[0] if self.metric == 'lcl' else median_ci[upper_col].iloc[0]
        return val if not np.isinf(val) else float('inf')


class CoxHRTarget(Target):
    def __init__(self, target_value: float, target_group: int, metric: Literal['hr', 'lcl', 'ucl'] = 'hr', name: str = ""):
        super().__init__(target_value, name or f"Cox_{metric}_G{target_group}")
        self.target_group = target_group
        self.metric = metric

    def estimate(self, time_arr: np.ndarray, event_arr: np.ndarray, z_arr: np.ndarray, labels: np.ndarray, cache: Dict[str, Any]) -> float:
        # Check cache to avoid re-fitting Cox models 3 times per step
        cache_key = f"COX_G{self.target_group}"
        
        if cache_key not in cache:
            mask = (labels == self.target_group)
            z_sub = z_arr[mask]
            
            if len(z_sub) == 0 or len(np.unique(z_sub)) < 2:
                cache[cache_key] = None
            else:
                # Create a minimal dataframe solely for the lifelines CoxPHFitter requirement
                sub_df = pd.DataFrame({'time': time_arr[mask], 'event': event_arr[mask], 'Z': z_sub})
                cph = CoxPHFitter()
                try:
                    cph.fit(sub_df, duration_col='time', event_col='event')
                    cache[cache_key] = cph
                except Exception:
                    cache[cache_key] = None
                    
        cph = cache[cache_key]
        if cph is None: return float('inf')

        if self.metric == 'hr':
            return np.exp(cph.params_['Z'])

        ci = cph.confidence_intervals_
        cols = ci.columns
        lower_col = next(c for c in cols if 'lower' in c.lower())
        upper_col = next(c for c in cols if 'upper' in c.lower())

        val = np.exp(ci.loc['Z', lower_col]) if self.metric == 'lcl' else np.exp(ci.loc['Z', upper_col])
        return val



# ==========================================
# 3. Task Management & Optimization
# ==========================================

@dataclass
class GroupConstraints:
    """STRICT per-treatment constraints to prevent locking ratios"""
    n_z0: int       
    n_z1: int       
    events_z0: Optional[int] = None  # Make these optional
    events_z1: Optional[int] = None  
    total_events: Optional[int] = None # Provide this if exact split is unknown

class MapleTask:
    def __init__(self, df: pd.DataFrame, targets: List[Target], group_0_reqs: GroupConstraints):
        self.targets = targets
        self.group_0_reqs = group_0_reqs
        self.n_samples = len(df)
        
        self.time_arr = df['time'].values
        self.event_arr = df['event'].values
        self.z_arr = df['Z'].values
        
        self.strata_indices = []
        for (z, e), indices in df.groupby(['Z', 'event']).groups.items():
            self.strata_indices.append(np.array(indices))
            
        # Separate indices by Treatment AND Event for strict initialization
        self.z0_e1_indices = np.where((self.z_arr == 0) & (self.event_arr == 1))[0].tolist()
        self.z0_e0_indices = np.where((self.z_arr == 0) & (self.event_arr == 0))[0].tolist()
        self.z1_e1_indices = np.where((self.z_arr == 1) & (self.event_arr == 1))[0].tolist()
        self.z1_e0_indices = np.where((self.z_arr == 1) & (self.event_arr == 0))[0].tolist()

    def initialize_labels(self) -> np.ndarray:
        labels = np.full(self.n_samples, 1, dtype=int)
        
        e_z0 = self.group_0_reqs.events_z0
        e_z1 = self.group_0_reqs.events_z1
        
        # DYNAMIC EVENT SPLIT: If exact events per arm are unknown, randomly generate a valid split!
        if e_z0 is None or e_z1 is None:
            tot_ev = self.group_0_reqs.total_events
            
            # Calculate the strict minimum and maximum possible events for the Chemo (Z=0) arm
            min_e0 = max(
                0, 
                tot_ev - self.group_0_reqs.n_z1, 
                tot_ev - len(self.z1_e1_indices),
                self.group_0_reqs.n_z0 - len(self.z0_e0_indices) # FIX: Prevent needing more Z=0 non-events than exist
            )
            max_e0 = min(
                tot_ev, 
                self.group_0_reqs.n_z0, 
                len(self.z0_e1_indices),
                tot_ev - self.group_0_reqs.n_z1 + len(self.z1_e0_indices) # FIX: Prevent needing more Z=1 non-events than exist
            )
            
            if min_e0 > max_e0:
                raise ValueError(f"Incompatible constraints! min_e0 ({min_e0}) > max_e0 ({max_e0}). Check cohort sizes.")
            
            # Center the search normally around the proportional patient ratio
            prob_z0 = self.group_0_reqs.n_z0 / (self.group_0_reqs.n_z0 + self.group_0_reqs.n_z1)
            mu = tot_ev * prob_z0 
            sigma = max(1.0, np.sqrt(tot_ev * prob_z0 * (1 - prob_z0))) # Binomial standard deviation
            
            # Sample from normal distribution and clamp to valid mathematical bounds
            e_z0_sampled = int(round(random.gauss(mu, sigma)))
            e_z0 = max(min_e0, min(max_e0, e_z0_sampled))
            
            e_z1 = tot_ev - e_z0
        
        # Strictly enforce treatment/event counts for Group 0
        g0_z0_e1 = random.sample(self.z0_e1_indices, e_z0)
        g0_z0_e0 = random.sample(self.z0_e0_indices, self.group_0_reqs.n_z0 - e_z0)
        
        g0_z1_e1 = random.sample(self.z1_e1_indices, e_z1)
        g0_z1_e0 = random.sample(self.z1_e0_indices, self.group_0_reqs.n_z1 - e_z1)
        
        for idx_list in [g0_z0_e1, g0_z0_e0, g0_z1_e1, g0_z1_e0]:
            if idx_list: labels[idx_list] = 0
                
        return labels

    def evaluate_total_loss(self, labels: np.ndarray) -> float:
        if not self.targets: return 0.0
        
        # Shared cache dict allows models to be fitted only ONCE per group per iteration
        cache = {} 
        return max(t.compute_loss(self.time_arr, self.event_arr, self.z_arr, labels, cache) for t in self.targets)

    def propose_swap(self, labels: np.ndarray) -> Optional[Tuple[int, int]]:
        valid_strata = []
        # Fast numpy filtering replacing slow Pandas groupby
        for idxs in self.strata_indices:
            lbls = labels[idxs]
            if 0 in lbls and 1 in lbls:
                valid_strata.append((idxs, lbls))
                
        if not valid_strata: 
            return None
            
        chosen_idxs, chosen_lbls = random.choice(valid_strata)
        idx_label_0 = chosen_idxs[chosen_lbls == 0]
        idx_label_1 = chosen_idxs[chosen_lbls == 1]
        
        return random.choice(idx_label_0), random.choice(idx_label_1)

    def optimize_simulated_annealing(self, 
                                     t0: float = 1.0, 
                                     cooling: float = 0.995, 
                                     min_iter: int = 1000, 
                                     max_iter: int = 10000, 
                                     stagnation: int = 1000,
                                     verbose: bool = True) -> Tuple[np.ndarray, float]:
        
        current_labels = self.initialize_labels()
        current_loss = self.evaluate_total_loss(current_labels)
        
        best_labels = current_labels.copy()
        best_loss = current_loss
        
        temp = t0
        stagnation_counter = 0
        accept_count = 0
        
        if verbose: print(f"Starting SA: Initial Loss = {current_loss:.4g}")

        for iteration in range(max_iter):
            swap = self.propose_swap(current_labels)
            if not swap:
                temp *= cooling
                continue
                
            i, j = swap
            proposed_labels = current_labels.copy()
            proposed_labels[i], proposed_labels[j] = proposed_labels[j], proposed_labels[i]
            
            proposed_loss = self.evaluate_total_loss(proposed_labels)
            
            delta_loss = proposed_loss - current_loss
            accept = (delta_loss <= 0) or (random.random() < np.exp(-delta_loss / max(temp, 1e-12)))
            
            if accept:
                current_labels = proposed_labels
                current_loss = proposed_loss
                accept_count += 1
                
            # Mirrors SA.R's exact stagnation & cooling logic
            if current_loss <= best_loss:
                best_loss = current_loss
                best_labels = current_labels.copy()
                stagnation_counter = 0
            else:
                stagnation_counter += 1
                
            if verbose and iteration > 0 and iteration % 1000 == 0:
                print(f"[it={iteration}] T={temp:.4g} cur={current_loss:.4g} best={best_loss:.4g} acc={accept_count}")
                accept_count = 0
                    
            if best_loss == 0: 
                if verbose: print(f"[it={iteration}] Perfect match found (Loss = 0) -> stopping early.")
                break
            
            if iteration >= min_iter and stagnation_counter > stagnation: 
                if verbose: print(f"[it={iteration}] No improvement for {stagnation} iterations -> stopping.")
                break
                
            temp *= cooling
            
        return best_labels, best_loss

    def run_ensemble(self, seed_list: List[int], error_tolerance: float = 0.05, return_frequency: bool = False, verbose: bool = True) -> Union[List[np.ndarray], np.ndarray]:
        ensemble = []
        # Loop over the specific list of seeds provided
        for seed in seed_list: 
            random.seed(seed)
            np.random.seed(seed)
            
            if verbose: print(f"\n--- Running Seed {seed} ---")
            best_labels, best_loss = self.optimize_simulated_annealing(verbose=verbose)
            
            if best_loss <= error_tolerance:
                ensemble.append(best_labels)
            elif verbose:
                print(f"Seed {seed} rejected (Loss {best_loss:.4g} > Tolerance {error_tolerance})")
                
        if not return_frequency:
            return ensemble
            
        if not ensemble:
            warnings.warn("No ensemble runs met the error tolerance. Returning NaNs.")
            return np.full(self.n_samples, np.nan)
            
        # Calculate frequency of 1s across all accepted runs
        ensemble_matrix = np.vstack(ensemble)
        frequencies = np.mean(ensemble_matrix, axis=0)
        
        return frequencies
    
def measure_uncertainty(frequencies: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Calculates patient-level Bernoulli Variance and Shannon Entropy.
    Expects frequencies to be in the range [0.0, 1.0].
    """
    # 1. Bernoulli Variance: Var(X) = p * (1 - p)
    # Max uncertainty (0.25) is at p = 0.5
    variance = frequencies * (1.0 - frequencies)
        
    # 2. Shannon Entropy: H = -p*log2(p) - (1-p)*log2(1-p)
    entropy = np.zeros_like(frequencies)
        
    # Mask to prevent log2(0) calculations which result in NaNs/Warnings
    # Entropy at exactly 0 or 1 is strictly 0.
    mask = (frequencies > 0) & (frequencies < 1)
    p_safe = frequencies[mask]
        
    entropy[mask] = -(p_safe * np.log2(p_safe) + (1.0 - p_safe) * np.log2(1.0 - p_safe))
        
    return {
        'variance': variance,
        'entropy': entropy
    }

