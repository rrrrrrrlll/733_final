# Load required libraries
# Ensure you have 'R6' and 'survival' installed: install.packages(c("R6", "survival"))
library(R6)
library(survival)

# ==========================================
# 1. Base Target Class
# ==========================================
Target <- R6Class("Target",
                  public = list(
                      target_value = NULL,
                      name = NULL,
                      
                      initialize = function(target_value, name = "") {
                          self$target_value <- target_value
                          self$name <- name
                      },
                      
                      # Abstract method equivalent
                      estimate = function(time_arr, event_arr, z_arr, labels, cache) {
                          stop("Method 'estimate' must be implemented by subclass.")
                      },
                      
                      compute_loss = function(time_arr, event_arr, z_arr, labels, cache) {
                          est <- self$estimate(time_arr, event_arr, z_arr, labels, cache)
                          
                          # Penalize heavily if the estimator fails
                          if (is.na(est) || is.infinite(est)) {
                              return(1e6)
                          }
                          
                          return(abs(est - self$target_value) / max(abs(self$target_value), 1e-8))
                      }
                  )
)

# ==========================================
# 2. Fast Caching Target Implementations
# ==========================================
KaplanMeierTarget <- R6Class("KaplanMeierTarget",
                             inherit = Target,
                             public = list(
                                 target_group = NULL,
                                 treatment_val = NULL,
                                 metric = NULL,
                                 
                                 initialize = function(target_value, target_group, treatment_val, metric = "median", name = "") {
                                     if (name == "") name <- sprintf("KM_%s_G%d_Z%d", metric, target_group, treatment_val)
                                     super$initialize(target_value, name)
                                     self$target_group <- target_group
                                     self$treatment_val <- treatment_val
                                     self$metric <- metric
                                 },
                                 
                                 estimate = function(time_arr, event_arr, z_arr, labels, cache) {
                                     cache_key <- sprintf("KM_G%d_Z%d", self$target_group, self$treatment_val)
                                     
                                     # Check cache first using R's environment (passed by reference)
                                     if (is.null(cache[[cache_key]])) {
                                         mask <- (labels == self$target_group) & (z_arr == self$treatment_val)
                                         
                                         if (!any(mask)) {
                                             cache[[cache_key]] <- list(valid = FALSE)
                                         } else {
                                             # Fit survfit wrapped in tryCatch for safety
                                             fit <- tryCatch({
                                                 survfit(Surv(time_arr[mask], event_arr[mask]) ~ 1, conf.type = "log-log")
                                             }, error = function(e) NULL)
                                             
                                             if (is.null(fit)) {
                                                 cache[[cache_key]] <- list(valid = FALSE)
                                             } else {
                                                 tab <- tryCatch(summary(fit)$table, error = function(e) NULL)
                                                 if (is.null(tab)) {
                                                     cache[[cache_key]] <- list(valid = FALSE)
                                                 } else {
                                                     # Handle standard vector table extraction
                                                     med <- suppressWarnings(as.numeric(tab["median"]))
                                                     lcl <- suppressWarnings(as.numeric(tab["0.95LCL"]))
                                                     ucl <- suppressWarnings(as.numeric(tab["0.95UCL"]))
                                                     cache[[cache_key]] <- list(valid = TRUE, median = med, lcl = lcl, ucl = ucl)
                                                 }
                                             }
                                         }
                                     }
                                     
                                     res <- cache[[cache_key]]
                                     if (!res$valid) return(Inf)
                                     
                                     val <- switch(self$metric,
                                                   "median" = res$median,
                                                   "lcl" = res$lcl,
                                                   "ucl" = res$ucl,
                                                   Inf
                                     )
                                     
                                     if (is.na(val)) return(Inf)
                                     return(val)
                                 }
                             )
)

CoxHRTarget <- R6Class("CoxHRTarget",
                       inherit = Target,
                       public = list(
                           target_group = NULL,
                           metric = NULL,
                           
                           initialize = function(target_value, target_group, metric = "hr", name = "") {
                               if (name == "") name <- sprintf("Cox_%s_G%d", metric, target_group)
                               super$initialize(target_value, name)
                               self$target_group <- target_group
                               self$metric <- metric
                           },
                           
                           estimate = function(time_arr, event_arr, z_arr, labels, cache) {
                               cache_key <- sprintf("COX_G%d", self$target_group)
                               
                               if (is.null(cache[[cache_key]])) {
                                   mask <- (labels == self$target_group)
                                   z_sub <- z_arr[mask]
                                   
                                   if (length(z_sub) == 0 || length(unique(z_sub)) < 2) {
                                       cache[[cache_key]] <- list(valid = FALSE)
                                   } else {
                                       df_sub <- data.frame(time = time_arr[mask], event = event_arr[mask], Z = z_sub)
                                       
                                       fit <- tryCatch({
                                           coxph(Surv(time, event) ~ Z, data = df_sub)
                                       }, error = function(e) NULL)
                                       
                                       if (is.null(fit)) {
                                           cache[[cache_key]] <- list(valid = FALSE)
                                       } else {
                                           beta <- coef(fit)
                                           if (length(beta) == 0 || anyNA(beta)) {
                                               cache[[cache_key]] <- list(valid = FALSE)
                                           } else {
                                               hr <- as.numeric(exp(beta[1]))
                                               ci <- tryCatch(confint(fit), error = function(e) NULL)
                                               if (is.null(ci) || anyNA(ci[1,])) {
                                                   cache[[cache_key]] <- list(valid = TRUE, hr = hr, lcl = NA_real_, ucl = NA_real_)
                                               } else {
                                                   cache[[cache_key]] <- list(valid = TRUE, hr = hr, lcl = exp(ci[1,1]), ucl = exp(ci[1,2]))
                                               }
                                           }
                                       }
                                   }
                               }
                               
                               res <- cache[[cache_key]]
                               if (!res$valid) return(Inf)
                               
                               val <- switch(self$metric,
                                             "hr" = res$hr,
                                             "lcl" = res$lcl,
                                             "ucl" = res$ucl,
                                             Inf
                               )
                               
                               if (is.na(val)) return(Inf)
                               return(val)
                           }
                       )
)

# ==========================================
# 3. Fast Task Management & Optimization
# ==========================================

# Simple helper function to act like the Python dataclass
GroupConstraints <- function(total_n, total_events) {
    list(total_n = total_n, total_events = total_events)
}

MapleTask <- R6Class("MapleTask",
                     public = list(
                         targets = NULL,
                         group_0_reqs = NULL,
                         n_samples = NULL,
                         time_arr = NULL,
                         event_arr = NULL,
                         z_arr = NULL,
                         strata_indices = NULL,
                         event_1_indices = NULL,
                         event_0_indices = NULL,
                         
                         initialize = function(df, targets, group_0_reqs) {
                             self$targets <- targets
                             self$group_0_reqs <- group_0_reqs
                             self$n_samples <- nrow(df)
                             
                             # Extract arrays for C-level speed in R
                             self$time_arr <- df$time
                             self$event_arr <- df$event
                             self$z_arr <- df$Z
                             
                             # Pre-compute swapping strata directly into lists
                             strata_factor <- interaction(self$z_arr, self$event_arr, drop = TRUE)
                             self$strata_indices <- split(seq_len(self$n_samples), strata_factor)
                             
                             self$event_1_indices <- which(self$event_arr == 1)
                             self$event_0_indices <- which(self$event_arr == 0)
                         },
                         
                         initialize_labels = function() {
                             labels <- rep(1L, self$n_samples)
                             
                             g0_events <- sample(self$event_1_indices, self$group_0_reqs$total_events)
                             g0_censored <- sample(self$event_0_indices, self$group_0_reqs$total_n - self$group_0_reqs$total_events)
                             
                             labels[g0_events] <- 0L
                             labels[g0_censored] <- 0L
                             return(labels)
                         },
                         
                         evaluate_total_loss = function(labels) {
                             if (length(self$targets) == 0) return(0.0)
                             
                             # Environment acts exactly like Python's shared dict cache
                             cache <- new.env(parent = emptyenv()) 
                             max_loss <- 0.0
                             
                             for (tgt in self$targets) {
                                 loss <- tgt$compute_loss(self$time_arr, self$event_arr, self$z_arr, labels, cache)
                                 if (loss > max_loss) max_loss <- loss
                             }
                             return(max_loss)
                         },
                         
                         propose_swap = function(labels) {
                             valid_strata <- list()
                             
                             # Filter strata that contain both 0 and 1 labels
                             for (idxs in self$strata_indices) {
                                 lbls <- labels[idxs]
                                 if (any(lbls == 0) && any(lbls == 1)) {
                                     valid_strata[[length(valid_strata) + 1]] <- list(idxs = idxs, lbls = lbls)
                                 }
                             }
                             
                             if (length(valid_strata) == 0) return(NULL)
                             
                             # Pick random stratum
                             chosen <- valid_strata[[sample(length(valid_strata), 1)]]
                             idx_label_0 <- chosen$idxs[chosen$lbls == 0]
                             idx_label_1 <- chosen$idxs[chosen$lbls == 1]
                             
                             # R's sample(x, 1) behaves badly if length(x) == 1, so we must handle it
                             i <- if(length(idx_label_0) == 1) idx_label_0 else sample(idx_label_0, 1)
                             j <- if(length(idx_label_1) == 1) idx_label_1 else sample(idx_label_1, 1)
                             
                             return(c(i, j))
                         },
                         
                         optimize_simulated_annealing = function(t0 = 1.0, cooling = 0.995, 
                                                                 min_iter = 1000L, max_iter = 10000L, 
                                                                 stagnation = 2000L, verbose = TRUE) {
                             
                             current_labels <- self$initialize_labels()
                             current_loss <- self$evaluate_total_loss(current_labels)
                             
                             best_labels <- current_labels
                             best_loss <- current_loss
                             
                             temp <- t0
                             stagnation_counter <- 0L
                             accept_count <- 0L
                             
                             if (verbose) message(sprintf("Starting SA: Initial Loss = %.4g", current_loss))
                             
                             for (iteration in seq_len(max_iter)) {
                                 swap <- self$propose_swap(current_labels)
                                 if (is.null(swap)) {
                                     temp <- temp * cooling
                                     next
                                 }
                                 
                                 i <- swap[1]
                                 j <- swap[2]
                                 proposed_labels <- current_labels
                                 
                                 # Apply proposed swap
                                 tmp <- proposed_labels[i]
                                 proposed_labels[i] <- proposed_labels[j]
                                 proposed_labels[j] <- tmp
                                 
                                 proposed_loss <- self$evaluate_total_loss(proposed_labels)
                                 
                                 # Metropolis Acceptance Criterion
                                 delta_loss <- proposed_loss - current_loss
                                 accept <- (delta_loss <= 0) || (runif(1) < exp(-delta_loss / max(temp, 1e-12)))
                                 
                                 if (accept) {
                                     current_labels <- proposed_labels
                                     current_loss <- proposed_loss
                                     accept_count <- accept_count + 1L
                                 }
                                 
                                 # Stagnation & cooling logic mirroring SA.R
                                 if (current_loss < best_loss) {
                                     best_loss <- current_loss
                                     best_labels <- current_labels
                                     stagnation_counter <- 0L
                                 } else {
                                     stagnation_counter <- stagnation_counter + 1L
                                 }
                                 
                                 if (verbose && iteration > 1 && iteration %% 1000 == 0) {
                                     message(sprintf("[it=%d] T=%.4g cur=%.4g best=%.4g acc=%d", iteration, temp, current_loss, best_loss, accept_count))
                                     accept_count <- 0L
                                 }
                                 
                                 if (best_loss == 0) {
                                     if (verbose) message(sprintf("[it=%d] Perfect match found (Loss = 0) -> stopping early.", iteration))
                                     break
                                 }
                                 
                                 if (iteration >= min_iter && stagnation_counter > stagnation) {
                                     if (verbose) message(sprintf("[it=%d] No improvement for %d iterations -> stopping.", iteration, stagnation))
                                     break
                                 }
                                 
                                 temp <- temp * cooling
                             }
                             
                             return(list(labels = best_labels, loss = best_loss))
                         },
                         
                         run_ensemble = function(num_seeds = 5, error_tolerance = 0.05, verbose = TRUE) {
                             ensemble <- list()
                             
                             for (s in seq_len(num_seeds)) {
                                 set.seed(s)
                                 
                                 if (verbose) message(sprintf("\n--- Running Seed %d ---", s))
                                 res <- self$optimize_simulated_annealing(verbose = verbose)
                                 
                                 if (verbose) message(sprintf("Seed %d complete. Best Loss: %.4g", s, res$loss))
                                 
                                 if (res$loss <= error_tolerance) {
                                     ensemble[[length(ensemble) + 1]] <- res$labels
                                 } else if (verbose) {
                                     message(sprintf("Seed %d rejected (Loss %.4g > Tolerance %.4g)", s, res$loss, error_tolerance))
                                 }
                             }
                             return(ensemble)
                         }
                     )
)
