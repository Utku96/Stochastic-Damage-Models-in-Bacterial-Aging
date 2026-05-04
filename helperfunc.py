import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from simulation import FlexibleSimVectorized
from analytical_solution import analy_sol
from scipy.optimize import differential_evolution
from scipy.special import gammaln
from scipy.stats import gaussian_kde
import cma
from skopt import gp_minimize
from scipy.optimize import minimize
from scipy.stats import skew, kurtosis, chisquare, ks_2samp
from mpl_toolkits.axes_grid1 import make_axes_locatable
import multiprocessing

# --- Worker for Parallelism ---

def _bootstrap_worker(args):
    """Worker function to run a single bootstrap optimization dynamically."""
    idx, emp_data, optimal_params, bootstrap_n, smethod = args
    
    # Unique seed for resampling
    np.random.seed(4000 + idx)
    boot_sample = np.random.choice(emp_data, size=len(emp_data), replace=True)
    
    # 2% Jitter to break precision lock
    jittered_start = optimal_params * (1 + np.random.uniform(-0.02, 0.02, len(optimal_params)))

    def local_obj(params, current_boot_sample):
        np.random.seed(1234) # results uses 42
        
        # Unpack core 7 parameters
        x0, xc, r, eps, gam, sig, h0 = params[:7]
        
        # Handle 8 vs 9 parameters dynamically
        if smethod in ["deterministic", "deterministic2"]:
            c_val = 0
            sigr = params[7]
        else:
            c_val = params[7]
            sigr = params[8]

        sim = FlexibleSimVectorized( 
            method="poissonmin", x0=x0, xc=xc, r=r, eps=eps, gam=gam, 
            sig=sig, sigr=sigr, dt=0.01, runnum=bootstrap_n, tmax=125, h0=h0, 
            smethod=smethod
        )
        sim_data = sim.simulatepois(coupling_factor=c_val)
        
        if len(sim_data) < 50: return 1e12
        return inverse_gaussian_kde_mle(sim_data, current_boot_sample)

    # Bounds: [x0, xc, r, eps, gam, sig, h0, (c), sigr]
    strict_bounds = [
        (0.01, 0.9), (0.2, 10.0), (0.1, 5.0), (0.001, 1.0), 
        (0.001, 1.0), (0.05, 0.5), (0, 2)
    ]
    if smethod not in ["deterministic", "deterministic2"]:
        strict_bounds.append((0.001, 2.0)) # coupling factor c
    strict_bounds.append((0.01, 2.0)) # sigr

    res = minimize(
        local_obj, x0=jittered_start, args=(boot_sample,), 
        method='Nelder-Mead', bounds=strict_bounds,
        options={'xatol': 5e-3, 'fatol': 5e-3}
    )
    
    if res.success:
        return {"params": res.x, "nll": res.fun}
    return None

def run_bootstrap_uncertainty_parallel(emp_data, optimal_params, iterations=30, bootstrap_n=4000, smethod="deterministic2"):
    param_names = ["x0", "xc", "r", "eps", "gam", "sig", "h0"]
    if smethod not in ["deterministic", "deterministic2"]:
        param_names.append("c")
    param_names.append("sigr")

    num_cores = max(1, multiprocessing.cpu_count() - 2) 
    print(f"\n>>> Starting {iterations} bootstrap iterations in PARALLEL...")
    print(f">>> Utilizing {num_cores} CPU cores (N_sim={bootstrap_n}).")

    tasks = [(i, emp_data, optimal_params, bootstrap_n, smethod) for i in range(iterations)]
    
    with multiprocessing.Pool(processes=num_cores) as pool:
        results = pool.map(_bootstrap_worker, tasks)
    
    # Filter valid runs
    valid_results = [r for r in results if r is not None]
    boot_params = np.array([r["params"] for r in valid_results])
    
    k = len(optimal_params)
    boot_aics = np.array([2 * k + 2 * r["nll"] for r in valid_results])
    
    # 1. Parameter Uncertainty Report
    print("\n" + "="*45)
    print(f"{'Parameter':<10} | {'Lower 95% CI':<15} | {'Upper 95% CI':<15}")
    print("-" * 45)
    for idx, name in enumerate(param_names):
        low, high = np.percentile(boot_params[:, idx], [2.5, 97.5])
        print(f"{name:<10} | {low:<15.4f} | {high:<15.4f}")
    
    # 2. AIC Uncertainty Report
    aic_mean = np.mean(boot_aics)
    aic_std = np.std(boot_aics)
    aic_low, aic_high = np.percentile(boot_aics, [2.5, 97.5])
    
    print("-" * 45)
    print(f"{'AIC Metric':<10} | {'Value / Range':<32}")
    print("-" * 45)
    print(f"{'AIC Mean':<10} | {aic_mean:<32.4f}")
    print(f"{'AIC StdDev':<10} | {aic_std:<32.4f}")
    print(f"{'AIC 95% CI':<10} | [{aic_low:.2f}, {aic_high:.2f}]")
    print("="*45)


RUN_NUM = 50000      
TMAX = 100           
DT = 0.01            
X0 = 0.1            
XC = 1.0            
SIGR = 0.5          
SMOOTH = 1e-10  

  


def compute_kl_simulation_fd(p_data, q_data):

    global_min = min(np.min(p_data), np.min(q_data))
    global_max = max(np.max(p_data), np.max(q_data))
    bin_width = 0.1 
    bins = np.arange(global_min, global_max+bin_width,bin_width)

    p_hist, _ = np.histogram(p_data, bins=bins, density=True)
    q_hist, _ = np.histogram(q_data, bins=bins, density=True)

    # Smoothing (avoid log(0))
    p_hist += SMOOTH
    q_hist += SMOOTH
    

    p_hist /= np.sum(p_hist)
    q_hist /= np.sum(q_hist)

    kl_values = p_hist * np.log(p_hist / q_hist)
    return np.sum(kl_values)

def run_sweep_fd(smethod, c_label, c_range, x_label, x_range, fixed_params, seed=True, method="gaussian"):
    if seed == True:
        np.random.seed(1234)
    print(f"\n--- Running Sweep: {smethod} ---")
    dt = 0.01                 
    sigr = 0.5   
    
    kl_matrix = np.zeros((len(c_range), len(x_range)))
    
    f_r = fixed_params.get('r', 1.0)
    f_eps = fixed_params.get('eps', 0.1)
    f_gam = fixed_params.get('gam', 0.1)
    f_sig = fixed_params.get('sig', 0.1)
    run_num = 1000      


    for i, c_val in enumerate(c_range):
        for j, x_val in enumerate(x_range):
            
            curr_r = x_val if x_label == 'r' else f_r
            curr_eps = x_val if x_label == 'eps' else f_eps
            curr_gam = x_val if x_label == 'gam' else f_gam
            curr_sig = x_val if x_label == 'sig' else f_sig 
            
            sim_base = FlexibleSimVectorized(
                "deterministic", X0, XC, curr_r, curr_eps, curr_gam, 
                curr_sig, sigr, dt, run_num, TMAX,0, smethod=smethod 
            )
            p_data = sim_base.simulatepois(coupling_factor=c_val)
            
            sim_coupled = FlexibleSimVectorized(
                "deterministic", X0, XC, curr_r, curr_eps, curr_gam, 
                curr_sig, sigr, dt, run_num, TMAX,0, smethod=None
            )
            q_data = sim_coupled.simulatepois(coupling_factor=0)
            
            if len(p_data) > 50 and len(q_data) > 50:
                kl_matrix[i, j] = compute_kl_simulation_fd(p_data, q_data)
            else:
                kl_matrix[i, j] = np.nan
                
    return kl_matrix

def run_sweep_fdqp(smethod, c_label, c_range, x_label, x_range, fixed_params, seed=True, method="gaussian"):
    if seed == True:
        np.random.seed(1234)
    print(f"\n--- Running Sweep: {smethod} ---")
    dt = 0.01                 
    sigr = 0.5   
    
    kl_matrix = np.zeros((len(c_range), len(x_range)))
    
    f_r = fixed_params.get('r', 1.0)
    f_eps = fixed_params.get('eps', 0.1)
    f_gam = fixed_params.get('gam', 0.1)
    f_sig = fixed_params.get('sig', 0.1)

    for i, c_val in enumerate(c_range):
        for j, x_val in enumerate(x_range):
            
            curr_r = x_val if x_label == 'r' else f_r
            curr_eps = x_val if x_label == 'eps' else f_eps
            curr_gam = x_val if x_label == 'gam' else f_gam
       
            sim_base = FlexibleSimVectorized(
                "deterministic", X0, XC, curr_r, curr_eps, curr_gam, 
                f_sig, sigr, dt, RUN_NUM, TMAX,0, smethod=None 
            )
            p_data = sim_base.simulatepois(coupling_factor=0, method=method)
            
            sim_coupled = FlexibleSimVectorized(
                "deterministic", X0, XC, curr_r, curr_eps, curr_gam, 
                f_sig, sigr, dt, RUN_NUM, TMAX,0, smethod=smethod
            )
            q_data = sim_coupled.simulatepois(coupling_factor=c_val, method=method)
            
            if len(p_data) > 50 and len(q_data) > 50:
                kl_matrix[i, j] = compute_kl_simulation_fd(p_data, q_data)
            else:
                kl_matrix[i, j] = np.nan
                
    return kl_matrix




def plot_heatmap(x_vals, y_vals, matrix, x_label, y_label, title, cmap=None):
    plt.rcParams.update({
    'font.size': 20,           
    'axes.labelsize': 20,      
    'xtick.labelsize': 16,     
    'ytick.labelsize': 16,     
    'legend.fontsize': 15,     
    'axes.titlesize': 20       
})
    plt.figure(figsize=(10, 8))
    x_str = [f"{x:.2f}" for x in x_vals]
    y_str = [f"{y:.2f}" for y in y_vals]
    df = pd.DataFrame(matrix, index=y_str, columns=x_str)
    if cmap == None:
        sns.heatmap(df, annot=False, fmt=".2f", cmap="viridis", vmin=0, vmax=25)
    else:
        sns.heatmap(df, annot=False, fmt=".2f", cmap=cmap)

    ##plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def get_analytical_mean(r, eps, gam, sig,sigr,tmax,x0,xc,dt):
    analy = analy_sol(x0, xc, tmax, r, eps, gam, sig, sigr, dt)
    dist = analy.calculate() 
    mean = 0
    total_prob = 0
    for prob, t in dist:
        mean += t * prob * dt
        total_prob += prob * dt
    if total_prob > 0:
        return mean / total_prob
    return 0

def run_and_plotmeans(smethod, c_label, c_range, fixed_params, title):
    print(f"Running {title}...")
    
    dt = 0.01                 
    sigr = 0.5   
    means = []
    stds = []
    analy_means = []
    
    r = fixed_params.get('r', 1.0)
    eps = fixed_params.get('eps', 0.1)
    gam = fixed_params.get('gam', 0.1)
    sig = fixed_params.get('sig', 0.1)
    
    sim = FlexibleSimVectorized("deterministic", X0, XC, r, eps, gam, sig, sigr, dt, RUN_NUM, TMAX, smethod=smethod)
    baseline_mean = get_analytical_mean(r, eps, gam, sig)
    
    for c in c_range:
        times = sim.simulate(coupling_factor=c)
        if len(times) > 10:
            means.append(np.mean(times))
            stds.append(np.std(times))
        else:
            means.append(np.nan)
            stds.append(np.nan)
        analy_means.append(baseline_mean)

    plt.figure(figsize=(8, 6))
    
    # 1. Analytical Baseline
    plt.plot(c_range, analy_means, label='Analytic Mean (Baseline)', 
             color='red', linestyle='--', linewidth=2, zorder=1)
            
    # 2. Simulation Mean
    plt.plot(c_range, means, label='Sim Mean', 
             color='navy', marker='o', markersize=4, zorder=3)
    
    # 3. Simulation Std Dev Value
    plt.plot(c_range, stds, label='Sim Std Dev Value', 
             color='darkorange', marker='o', markersize=4, linestyle='-', zorder=4)

    # 4. Range (Mean +/- Std)
    plt.fill_between(c_range, 
                     np.array(means) - np.array(stds), 
                     np.array(means) + np.array(stds), 
                     color='blue', alpha=0.1, label='Range (Mean ± 1σ)')
    
    plt.title(title, fontsize=14)
    plt.xlabel(f"Coupling Coefficient (${c_label}$)", fontsize=12)
    plt.ylabel("Time (Hours)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.show()



def run_gamma_r_sweep(method):

    gamma_values = np.linspace(0, 1, 20)
    r_values = np.linspace(0.2, 2, 20)   
    eps_fixed = 0.1
    sig_fixed = 0.1
    dt = 0.1                 
    sigr = 0.5 
    run_num = 50000         

        
    kl_matrix = np.zeros((len(gamma_values), len(r_values)))
    
    for i, gam in enumerate(gamma_values):        
        for j, r in enumerate(r_values):

            analy = analy_sol(X0, XC, TMAX, r, eps_fixed, gam, sig_fixed, sigr, dt)

            sim = FlexibleSimVectorized("deterministic", X0, XC, r, eps_fixed, gam, sig_fixed, sigr, dt, run_num, TMAX,0)
            
            try:
                death_times = sim.simulatepois(None)

                if len(death_times) > 50:
                    
                    kl_matrix[i, j], _ = analy.kl_divergence(deathtimessim=death_times)
                else:

                    kl_matrix[i, j] = np.nan

            except Exception as e:
                print(f"Error at Gam={gam}, R={r}: {e}")
                kl_matrix[i, j] = np.nan

    return gamma_values, r_values, kl_matrix

def run_epsilon_sigma_sweep(method="gaussian"):

    # Define Ranges 
    epsilon_values = np.linspace(0.1, 2, 20)
    sigma_values = np.linspace(0.1, 2, 20)
    
    # Fixed parameters for this sweep
    gam_fixed = 0.1
    r_fixed = 1.0
    dt = 0.1                 
    sigr = 0.5   
    dt = 0.01                 
    sigr = 0.5 
    run_num = 50000    
    
    kl_matrix = np.zeros((len(epsilon_values), len(sigma_values)))
    
    for i, eps in enumerate(epsilon_values):        
        for j, sig in enumerate(sigma_values):

            analy = analy_sol(X0, XC, TMAX, r_fixed, eps, gam_fixed, sig, sigr, dt)
            
            sim = FlexibleSimVectorized("deterministic", X0, XC, r_fixed, eps, gam_fixed, sig, sigr, dt, run_num, TMAX,0)
            
            try:
                death_times = sim.simulatepois(None)
                
                if len(death_times) > 50:
                    kl_matrix[i, j], _ = analy.kl_divergence(deathtimessim=death_times)
                else:
                    kl_matrix[i, j] = np.nan
            except Exception as e:
                print(f"Error at Eps={eps}, Sig={sig}: {e}")
                kl_matrix[i, j] = np.nan
                
    return epsilon_values, sigma_values, kl_matrix



def run_x0_xc_sweep(method):
    
    # Define Ranges 
    x0_values = np.linspace(0.1, 1, 20)
    xc_values = np.linspace(1.2, 10, 20)
    
    # Fixed parameters for this sweep
    gam_fixed = 0.1
    r_fixed = 1.0
    eps_fixed = 0.1
    sig_fixed = 0.1
    dt = 0.01                 
    sigr = 0.5   
    sigr = 0.5 
    run_num = 50000    
    
    kl_matrix = np.zeros((len(x0_values), len(xc_values)))
    
    for i, eps in enumerate(x0_values):
        
        for j, sig in enumerate(xc_values):
            analy = analy_sol(eps, sig, TMAX, r_fixed, eps_fixed, gam_fixed, sig_fixed, sigr, dt)
            
            sim = FlexibleSimVectorized("deterministic", eps, sig, r_fixed, eps_fixed, gam_fixed, sig_fixed, sigr, dt, run_num, TMAX,0)
            
            try:
                death_times = sim.simulatepois(None)
                
                # 3. Calculate KL Divergence
                if len(death_times) > 50:
                    kl_matrix[i, j], _ = analy.kl_divergence(deathtimessim=death_times)
                else:
                    kl_matrix[i, j] = np.nan
            except Exception as e:
                print(f"Error at Eps={eps}, Sig={sig}: {e}")
                kl_matrix[i, j] = np.nan
                
    return x0_values, xc_values, kl_matrix



def robust_hybrid_metric(sim_data, empirical_data):

    if len(sim_data) < 10 or np.all(sim_data == sim_data[0]) or np.any(np.isnan(sim_data)):
        return 1e15  # Return a massive penalty to steer the optimizer away


    kde_score = inverse_gaussian_kde_mle(sim_data, empirical_data)
    
    if np.isnan(kde_score) or np.isinf(kde_score):
        return 1e15

    try:
        s_mean = np.mean(sim_data)
        s_var = np.var(sim_data)
        
        # Guard against zero variance before skew/kurtosis
        if s_var < 1e-9:
            return 1e15
            
        s_skew = skew(sim_data)
        s_kurt = kurtosis(sim_data)
        
        s_stats = np.array([s_mean, s_var, s_skew, s_kurt])
        e_stats = np.array([
            np.mean(empirical_data), 
            np.var(empirical_data), 
            skew(empirical_data), 
            kurtosis(empirical_data)
        ])
        
        rel_errors = np.abs((s_stats - e_stats) / (np.abs(e_stats) + 1e-6))
        
        total_penalty = np.sum(rel_errors * np.array([1.0, 1.0, 1.5, 0.5]))
        
        final_score = kde_score * (1 + total_penalty)
        
        return final_score if not np.isnan(final_score) else 1e15
        
    except Exception:
        return 1e15

def robust_super_hybrid_metric(sim_data, empirical_data):

    if len(sim_data) < 10 or np.var(sim_data) < 1e-9:
        return 1e18  

    try:
        kde_score = inverse_gaussian_kde_mle(sim_data, empirical_data)
        if np.isnan(kde_score): kde_score = 1e10

        bsl_score = bayesian_synthetic_likelihood(sim_data, empirical_data)
        bsl_penalty = abs(bsl_score) if not np.isnan(bsl_score) else 1e12

        s_stats = np.array([np.mean(sim_data), np.var(sim_data), skew(sim_data), kurtosis(sim_data)])
        e_stats = np.array([np.mean(empirical_data), np.var(empirical_data), skew(empirical_data), kurtosis(empirical_data)])
        
        rel_errors = np.abs((s_stats - e_stats) / (np.abs(e_stats) + 1e-6))
        
        moment_penalty = np.sum(rel_errors * np.array([3.0, 1.0, 0.5, 1.5]))
        
        total_score = kde_score * (1 + moment_penalty) + bsl_penalty
        
        return total_score if np.isfinite(total_score) else 1e18

    except Exception:
        return 1e18
    
def fit_model_to_data(params, empirical_data, smethod, metric='poisson', fixed_bins=None,method="gaussian"):


    if len(params) == 9:
        x0, xc, r, eps, gam, sig, h0, coupling_factor,sigr = params
    else:
        x0, xc, r, eps, gam, sig, h0,sigr = params
        coupling_factor = 0

    sim = FlexibleSimVectorized( 
        method="poissonmin", x0=x0, xc=xc, r=r, eps=eps, gam=gam, 
        sig=sig, sigr=sigr, dt=0.01, runnum=5000, tmax=125, h0=h0, 
        smethod=smethod,trunc=1
    )
    sim_data = sim.simulatepois(coupling_factor=coupling_factor)
    
    if len(sim_data) < 50:
        survival_penalty = (5000 - len(sim_data)) * 1e5
        return 1e10 + survival_penalty 

    if metric == 'poisson':
        if fixed_bins is None:
            global_min, global_max = np.min(empirical_data), np.max(empirical_data) * 1.05
            bins = np.linspace(global_min, global_max, 50)
        else:
            bins = fixed_bins
        emp_counts, _ = np.histogram(empirical_data, bins=bins)
        sim_counts, _ = np.histogram(sim_data, bins=bins)
        expected_counts = (len(empirical_data) / max(len(sim_data), 1)) * sim_counts 
        eps_smooth = 1e-9 
        lam = expected_counts + eps_smooth
        log_likelihood = np.sum(emp_counts * np.log(lam) - lam - gammaln(emp_counts + 1))
        return -log_likelihood 
  
    elif metric == 'kde_mle':
        try:
            kernel = gaussian_kde(sim_data, bw_method='scott')
            densities = kernel.evaluate(empirical_data)
            mle_score = -np.sum(np.log(densities + 1e-10))
            
            sim_var = np.var(sim_data)
            emp_var = np.var(empirical_data)
            var_penalty = abs(sim_var - emp_var) / emp_var
            
            return mle_score * (1 + 0.2 * var_penalty)
        except:
            return 1e10

    elif metric == 'cdf_distance':
        # Minimizes geometric distance between survival curves
        all_t = np.sort(np.unique(np.concatenate([sim_data, empirical_data])))
        emp_cdf = np.searchsorted(np.sort(empirical_data), all_t, side='right') / len(empirical_data)
        sim_cdf = np.searchsorted(np.sort(sim_data), all_t, side='right') / len(sim_data)
        return np.trapz((emp_cdf - sim_cdf)**2, x=all_t)
    
    elif metric == 'kde_mle2':
        return inverse_gaussian_kde_mle(sim_data, empirical_data)
        
    elif metric == 'moments':
        return moment_matching_objective(sim_data, empirical_data)
        
    elif metric == 'bayesian_bsl':
        return bayesian_synthetic_likelihood(sim_data, empirical_data)
    elif metric == 'hybrid':
        return robust_hybrid_metric(sim_data, empirical_data)
    elif metric == "superhybrid":
        return robust_super_hybrid_metric(sim_data, empirical_data)
    else:
        raise ValueError("Metric must be 'kl', 'poisson', or 'chi_square'.")


def evaluate_fit(sim_data, empirical_data):
    """
    Quantifies how well the simulation matches empirical data.
    """
    ks_stat, p_val = ks_2samp(sim_data, empirical_data)
    
    mean_err = abs(np.mean(sim_data) - np.mean(empirical_data)) / np.mean(empirical_data) * 100
    var_err = abs(np.var(sim_data) - np.var(empirical_data)) / np.var(empirical_data) * 100
    
    

    print("\n--- Agreement Report ---")
    print(f"KS Statistic: {ks_stat:.4f} (Lower is better)")
    print(f"P-Value: {p_val:.4f} (High p-value > 0.05 means indistinguishable distributions)")
    print(f"Mean Error: {mean_err:.2f}%")
    print(f"Variance Error: {var_err:.2f}%")
    
    return {"ks": ks_stat, "mean_err": mean_err}


def objective1(params_to_test, empirical_data, smethod, metric, fixed_bins,method):
    """
    Top-level objective function that can be serialized by multiprocessing.
    """
 
    np.random.seed(123) #the resuls are using 42 
    
    return fit_model_to_data(
        params=params_to_test, 
        empirical_data=empirical_data, 
        smethod=smethod, 
        metric=metric,
        fixed_bins=fixed_bins,
        method=method
    )

def optimize_coefficients1(empirical_data, metric='poisson', smethod='repair', maxiter=100,method="gaussian"):
    """
    Finds the optimal parameters to match the simulation to empirical data.
    """
    global_min, global_max = np.min(empirical_data), np.max(empirical_data) * 1.05
    num_bins = int(2 * (len(empirical_data)**(1/3)))
    fixed_bins = np.linspace(global_min, global_max, num_bins)

    # 1. Define Search Space

    if smethod == "deterministic":
        bounds = [
            (0.01, 0.9),  # x0
            (0.2, 5.0),   # xc
            (0.1, 5.0),   # r
            (0.01, 1.0),  # eps
            (0.01, 0.14), # gam
            (0.05, 0.3),  # sig
            (0, 2)       # h0
        ]
    if smethod == "deterministic2":
        bounds = [
            (0.01, 0.9),  # x0
            (0.2, 10.0),   # xc
            (0.1, 5.0),   # r
            (0.001, 1.0),  # eps
            (0.001, 1.0),  # gam
            #(0.001, 0.2), #gam varr optimization range
            (0.05, 0.3),  # sig
            (0,2), #h0
        ]
    elif smethod == "varr":
        bounds = [
            (0.01, 0.9),  # x0
            (0.2, 5.0),   # xc
            (0.1, 0.5),   # r
            (0.01, 1.0),  # eps
            (0.01, 0.14), # gam
            (0.05, 0.3),  # sig
            (0, 2),       # h0
            (0.0, 0.1)    # c
        ]
    else:
        bounds = [
            (0.01, 0.9),  # x0
            (0.2, 10.0),   # xc
            (0.1, 5.0),   # r
            (0.001, 1),  # eps
            (0.001, 1),  # gam
            (0.05, 0.3), # sig
            (0, 2),       # h0
            (0.001, 2)    # c
        ]

    if method == "gaussian":
        bounds.append((0.01,2))

    print(f"Starting {metric} optimization for {smethod} model...")
    
    result = differential_evolution(
        objective1, 
        bounds, 
        args=(empirical_data, smethod, metric, fixed_bins,method), 
        strategy='best1bin',
        maxiter=maxiter,         
        popsize=15,          
        mutation=(0.5, 1.0),   
        recombination=0.7,   
        tol=1e-7,
        polish=True,       
        disp=True,
        workers=10        
    )
    
    #Reporting
    best_params = result.x
    if method == "gaussian":
        if (smethod == "deterministic" or smethod == "deterministic2"):
            param_names = ["x0", "xc", "r", "eps", "gam", "sig", "h0","sigr"]
        else:
            param_names = ["x0", "xc", "r", "eps", "gam", "sig", "h0", "c","sigr"]
    else:
        if (smethod == "deterministic" or smethod == "deterministic2"):
            param_names = ["x0", "xc", "r", "eps", "gam", "sig", "h0"]
        else:
            param_names = ["x0", "xc", "r", "eps", "gam", "sig", "h0", "c"]

    print("\n--- Parameter Range ---")
    for i in range(len(param_names)):
        print(f"Parameter {param_names[i]} range: {bounds[i]}")
    
    print("\n--- Optimization Results ---")
    for name, val in zip(param_names, best_params):
        print(f"Optimal {name}: {val:.4f}")
    print(f"Minimized Score ({metric}): {result.fun:.4f}")
    print(smethod)

    return best_params

def inverse_gaussian_kde_mle(sim_data, empirical_data, bandwidth=None):
    """
    Computes MLE score using an Inverse Gaussian Kernel.
    Fixes the Scipy broadcasting error by using the explicit formula.
    """
    n_sim = len(sim_data)
    n_emp = len(empirical_data)
    
    if bandwidth is None:
        bandwidth = np.std(sim_data) * (n_sim**(-1/5)) + 1e-5

    x = empirical_data.reshape(-1, 1) 
    sim = sim_data.reshape(1, -1)     
    
    mu = sim
    lam = (sim**3) / (bandwidth**2)
    exponent = -lam * (x - mu)**2 / (2 * (mu**2) * x + 1e-10)
    coeff = np.sqrt(lam / (2 * np.pi * x**3 + 1e-10))
    log_densities = np.log(coeff + 1e-10) + exponent
    

    max_log = np.max(log_densities, axis=1, keepdims=True)
    sum_exp = np.sum(np.exp(log_densities - max_log), axis=1)
    log_f_hat = (max_log.flatten() + np.log(sum_exp)) - np.log(n_sim)
    

    return -np.sum(log_f_hat)

def moment_matching_objective(sim_data, empirical_data):

    metrics = [np.mean, np.var, skew, kurtosis]
    weights = [1.0, 0.8, 0.5, 0.3] 
    
    score = 0
    for func, w in zip(metrics, weights):
        emp_val = func(empirical_data)
        sim_val = func(sim_data)
        
        # Avoid division by zero for higher moments
        denom = abs(emp_val) if abs(emp_val) > 1e-6 else 1.0
        relative_error = ((sim_val - emp_val) / denom)**2
        score += w * relative_error
        
    return score

def bayesian_synthetic_likelihood(sim_data, empirical_data):

    def get_stats(data):
        return np.array([np.mean(data), np.var(data)])

    s_obs = get_stats(empirical_data)
    s_sim = get_stats(sim_data)
    

    cov = np.diag([np.var(sim_data)/len(sim_data), 
                np.var(sim_data**2)/len(sim_data)]) 
    
    diff = s_obs - s_sim
    try:
        inv_cov = np.linalg.inv(cov + np.eye(2)*1e-6)
        log_lik = -0.5 * (diff.T @ inv_cov @ diff + np.log(np.linalg.det(cov) + 1e-6))
        return -log_lik 
    except np.linalg.LinAlgError:
        return 1e10
    

def optimize_cmaes(empirical_data, smethod='deterministic2', metric='superhybrid',maxiter=100,method="gaussian"):
    # [x0, xc, r, eps, gam, sig, h0]
    if method == "gaussian":
        if smethod == "deterministic2":
            lower_bounds = [0.01, 0.2, 0.1, 0.001, 0.001, 0.05, 0, 0.01]
            upper_bounds = [0.9, 10.0, 5.0, 1.0, 0.2, 0.3, 2, 2]
        else: 
            lower_bounds = [0.01, 0.2, 0.1, 0.001, 0.001, 0.05, 0, 0.001, 0.01]
            upper_bounds = [0.9, 10.0, 5.0, 1.0, 0.2, 0.3, 2, 2, 2]
    else:    
        if smethod == "deterministic2":
            lower_bounds = [0.01, 0.2, 0.1, 0.001, 0.001, 0.05, 0]
            upper_bounds = [0.9, 10.0, 5.0, 1.0, 0.2, 0.3, 2]
        else: 
            lower_bounds = [0.01, 0.2, 0.1, 0.001, 0.001, 0.05, 0, 0.001]
            upper_bounds = [0.9, 10.0, 5.0, 1.0, 0.2, 0.3, 2, 2]

    x0_start = [(l + u) / 2 for l, u in zip(lower_bounds, upper_bounds)]
    sigma0 = 0.25 

    def cma_objective(x):
        return objective1(x, empirical_data, smethod, metric, None,method=method)

    es = cma.fmin(cma_objective, x0_start, sigma0, 
                  options={'bounds': [lower_bounds, upper_bounds], 'maxiter': maxiter})
    return es[0]


def optimize_bayesian(empirical_data, smethod='deterministic2', metric='superhybrid',maxiter=100,method="gaussian"):
    if method == "gaussian":
        if smethod == "deterministic2":
            bounds = [
            (0.01, 0.9), (0.2, 10.0), (0.1, 5.0), 
            (0.001, 1.0), (0.001, 0.2), (0.05, 0.3), (0, 2), (0.01,2)
        ]
        else:
            bounds = [
                (0.01, 0.9), (0.2, 10.0), (0.1, 5.0), 
                (0.001, 1.0), (0.001, 0.2), (0.05, 0.3), (0, 2),(0.001,2), (0.01,2)
            ]
        
    else:
        if smethod == "deterministic2":
                bounds = [
                (0.01, 0.9), (0.2, 10.0), (0.1, 5.0), 
                (0.001, 1.0), (0.001, 0.2), (0.05, 0.3), (0, 2)
            ]
        else:
            bounds = [
                (0.01, 0.9), (0.2, 10.0), (0.1, 5.0), 
                (0.001, 1.0), (0.001, 0.2), (0.05, 0.3), (0, 2),(0.001,2)
            ]


    def bayes_objective(params):
        return objective1(params, empirical_data, smethod, metric, None,method=method)

    res = gp_minimize(bayes_objective, bounds, n_calls=maxiter, random_state=42)
    return res.x


def gompertz_makeham_pdf(t, alpha, beta, lambd):
    hazard = alpha * np.exp(beta * t) + lambd
    survival = np.exp(-(alpha/beta) * (np.exp(beta * t) - 1) - lambd * t)
    return hazard * survival

def fit_gompertz_makeham(empirical_data):
    def neg_log_lik(params):
        alpha, beta, lambd = params
        if alpha <= 0 or beta <= 0 or lambd < 0: return 1e10
        pdf_vals = gompertz_makeham_pdf(empirical_data, alpha, beta, lambd)
        return -np.sum(np.log(pdf_vals + 1e-10))

    res = minimize(neg_log_lik, x0=[0.01, 0.01, 0.001], bounds=[(1e-6, 1), (1e-6, 1), (0, 1)])
    return res

from scipy.optimize import fsolve


def agreement_report_higher_moments(sim_data, empirical_data, fixed_bins):
   
    emp_counts, _ = np.histogram(empirical_data, bins=fixed_bins)
    sim_counts, _ = np.histogram(sim_data, bins=fixed_bins)
    
    expected_counts = (len(empirical_data) / max(len(sim_data), 1)) * sim_counts 
    
    expected_counts += 1e-12 
    expected_counts = expected_counts * (np.sum(emp_counts) / np.sum(expected_counts))
    
    chi_stat, chi_p = chisquare(f_obs=emp_counts, f_exp=expected_counts)
    ks_stat, ks_p = ks_2samp(sim_data, empirical_data)
    
    p = emp_counts / np.sum(emp_counts)
    q = expected_counts / np.sum(expected_counts)
    hellinger_dist = np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q))**2))
    
    mean_err = abs(np.mean(sim_data) - np.mean(empirical_data)) / abs(np.mean(empirical_data)) * 100
    var_err = abs(np.var(sim_data) - np.var(empirical_data)) / abs(np.var(empirical_data)) * 100
    
    sim_skew = skew(sim_data)
    emp_skew = skew(empirical_data)
    skew_err = abs(sim_skew - emp_skew) / abs(emp_skew) * 100 if emp_skew != 0 else np.nan
    
    sim_kurt = kurtosis(sim_data)
    emp_kurt = kurtosis(empirical_data)
    kurt_err = abs(sim_kurt - emp_kurt) / abs(emp_kurt) * 100 if emp_kurt != 0 else np.nan

    print("\n" + "="*40)
    print("      ULTRA-EXPANDED AGREEMENT REPORT")
    print("="*40)
    print(f"{'Metric':<20} | {'Value':<15}")
    print("-" * 40)
    print(f"{'KS Statistic':<20} | {ks_stat:.4f} (p={ks_p:.2e})")
    print(f"{'Chi-Square Stat':<20} | {chi_stat:.2f} (p={chi_p:.2e})")
    print(f"{'Hellinger Dist':<20} | {hellinger_dist:.4f}")
    print("-" * 40)
    print(f"{'Mean Error':<20} | {mean_err:.2f}%")
    print(f"{'Variance Error':<20} | {var_err:.2f}%")
    print(f"{'Skewness Error':<20} | {skew_err:.2f}%")
    print(f"{'Kurtosis Error':<20} | {kurt_err:.2f}%")
    print("="*40)
    
    return {"skew_err": skew_err, "kurt_err": kurt_err}

def sample_gompertz_makeham(alpha, beta, lambd, n_samples=10000):
  
    def survival_func(t, alpha, beta, lambd):
        return np.exp(-(alpha/beta) * (np.exp(beta * t) - 1) - lambd * t)

    def solve_t(u):
        return fsolve(lambda t: survival_func(t, alpha, beta, lambd) - u, x0=40)[0]

    u_samples = np.random.uniform(1e-5, 1, n_samples)
    return np.array([solve_t(u) for u in u_samples])

def get_analytical_meant(dt,analytical_sol):
    dist = analytical_sol.calculate() 
    mean = 0
    total_prob = 0
    for prob, t in dist:
        mean += t * prob * dt
        total_prob += prob * dt
    if total_prob > 0:
        return mean / total_prob
    return 0

def run_sweep_moments(smethod, c_label, c_range, x_label, x_range, fixed_params, seed=True, method="gaussian"):
    run_num = 10000
    dt = 0.01
    sigr = 0.5
    if seed: np.random.seed(1234)
    
    mean_matrix = np.zeros((len(c_range), len(x_range)))
    std_matrix  = np.zeros((len(c_range), len(x_range)))
    mean_const_vec = np.zeros(len(x_range))
    std_const_vec  = np.zeros(len(x_range))
    
    f_r = fixed_params.get('r', 1.0); f_eps = fixed_params.get('eps', 0.1)
    f_gam = fixed_params.get('gam', 0.1); f_sig = fixed_params.get('sig', 0.1); f_h0 = fixed_params.get('h0', 0.0)

    for j, x_val in enumerate(x_range):
        curr_r = x_val if x_label == 'r' else f_r
        curr_eps = x_val if x_label == 'eps' else f_eps
        curr_gam = x_val if x_label == 'gam' else f_gam
        curr_sig = x_val if x_label == 'sig' else f_sig 
        
        sim_const = FlexibleSimVectorized("deterministic", X0, XC, curr_r, curr_eps, curr_gam, curr_sig, sigr, dt, run_num, TMAX, f_h0, smethod=None)
        c_data = sim_const.simulatepois(coupling_factor=0)
        mean_const_vec[j] = np.mean(c_data) if len(c_data) > 10 else np.nan
        std_const_vec[j]  = np.std(c_data)  if len(c_data) > 10 else np.nan

        for i, c_val in enumerate(c_range):
            sim_coup = FlexibleSimVectorized("deterministic", X0, XC, curr_r, curr_eps, curr_gam, curr_sig, sigr, dt, run_num, TMAX, f_h0, smethod=smethod)
            data = sim_coup.simulatepois(coupling_factor=c_val)
            mean_matrix[i, j] = np.mean(data) if len(data) > 10 else np.nan
            std_matrix[i, j]  = np.std(data)  if len(data) > 10 else np.nan
                
    return mean_matrix, std_matrix, mean_const_vec, std_const_vec


def plot_combined_moments(x_vals, y_vals, m_matrix, s_matrix, cm_vector, cs_vector, x_label, y_label, cmap_m="Reds", cmap_s="Blues"):
    plt.rcParams.update({
        'font.size': 13,           
        'axes.labelsize': 13,      
        'xtick.labelsize': 10,     
        'ytick.labelsize': 10,     
        'legend.fontsize': 10,     
        'axes.titlesize': 16 
    })
    
    vmax_m = max(m_matrix.max(), cm_vector.max())
    vmin_m = min(m_matrix.min(), cm_vector.min())
    
    vmax_s = max(s_matrix.max(), cs_vector.max())
    vmin_s = min(s_matrix.min(), cs_vector.min())

    fig, axes = plt.subplots(2, 2, figsize=(18, 14), 
                             gridspec_kw={'height_ratios': [6, 1], 'hspace': 0.01, 'wspace': 0.2})
    
    x_str = [f"{x:.2f}" for x in x_vals]
    y_str = [f"{y:.2f}" for y in y_vals]
    base_params = {"annot": True, "fmt": ".2f", "square": True}

    def draw_heatmap(data, ax, cmap, vmin, vmax, is_baseline=False):
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        
        sns.heatmap(data, ax=ax, cmap=cmap, cbar_ax=cax, **base_params, vmin=vmin, vmax=vmax)
        
        if is_baseline:
            ax.set_anchor('N')
            pos = ax.get_position()
        else:
            ax.set_anchor('S')

    axes[0, 0].set_title("Mean of Lifespans", pad=20)
    draw_heatmap(pd.DataFrame(m_matrix, index=y_str, columns=x_str), 
                 axes[0, 0], cmap_m, vmin_m, vmax_m)
    axes[0, 0].set_ylabel(y_label)
    axes[0, 0].invert_yaxis()
    
    draw_heatmap(pd.DataFrame(cm_vector.reshape(1, -1), index=["Base"], columns=x_str), 
                 axes[1, 0], cmap_m, vmin_m, vmax_m, is_baseline=True)
    axes[1, 0].set_xlabel(x_label)

    axes[0, 1].set_title("Std of Lifespans", pad=20)
    draw_heatmap(pd.DataFrame(s_matrix, index=y_str, columns=x_str), 
                 axes[0, 1], cmap_s, vmin_s, vmax_s)
    axes[0, 1].set_ylabel("")
    axes[0, 1].invert_yaxis()
    
    draw_heatmap(pd.DataFrame(cs_vector.reshape(1, -1), index=["Base"], columns=x_str), 
                 axes[1, 1], cmap_s, vmin_s, vmax_s, is_baseline=True)
    axes[1, 1].set_xlabel(x_label)

    plt.show()
