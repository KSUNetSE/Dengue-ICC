# -*- coding: utf-8 -*-
"""
Created on Thu Aug 21 19:04:03 2025

@author: shosseini
"""



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib.ticker as mticker
from scipy.signal import fftconvolve
from scipy.special import erf
from tqdm import trange 
from matplotlib import gridspec
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde


# ---------------------------------------------------------------------
# helper: single‑chain diagnostics  (unchanged from your original code)
# ---------------------------------------------------------------------
def drawlogistic_error(y, m, d, L, a, b, ref_data):
   
    m = m + startingpoint
    delta = d
    pre_ct00 = L / (1 + np.exp(-(delta * (10*(a+b-1) / 10 - m))))
    F=np.cumsum(ref_data[a:(a+b)])[-1]
    #error_check=(pre_ct00-F)
    error_check=np.abs(pre_ct00-F)
    
    
    return error_check


def _diag_1d(x):
    """
    Diagnostics for one vector *x* (NumPy 1‑D array).
    Split‑R‑hat is computed by cutting the chain in half (m = 2).
    """
    x = np.asarray(x, float).ravel()
    n = x.size
    if n < 1:
        raise ValueError("Trace is too short for reliable diagnostics (<100).")

    # ---------- split‑R‑hat (2 halves) ------------------------------
    if n % 2:                      # force even length
        x = x[:-1]
        n -= 1
    mid   = n // 2
    splits = np.stack((x[:mid], x[mid:]))     # (2, mid)

    chain_means = splits.mean(axis=1)
    chain_vars  = splits.var(axis=1, ddof=1)
    W = chain_vars.mean()
    B = mid * chain_means.var(ddof=1)
    var_hat = (mid - 1)/mid * W + B / mid
    R_hat = np.sqrt(var_hat / W)

    # ---------- autocorrelation → τ_int & ESS -----------------------
    x_centered = x - x.mean()
    f = fftconvolve(x_centered, x_centered[::-1], mode='full')
    acov = f[f.size // 2:] / np.arange(n, 0, -1)
    acov /= acov[0]

    tau_int = 1 + 2 * acov[1:][acov[1:] > 0].sum()
    ESS = n / tau_int

    # ---------- Geweke Z (first 10 % vs last 50 %) ------------------
    first = x[: n // 10]
    last  = x[-n // 2:]
    z_geweke = (first.mean() - last.mean()) / np.sqrt(
        first.var(ddof=1)/len(first) + last.var(ddof=1)/len(last)
    )

    return dict(R_hat=R_hat, ESS=ESS, Geweke_Z=z_geweke, tau_int=tau_int)


# ---------------------------------------------------------------------
# public function: accepts 1‑D *or* 2‑D array OR list of 1‑D arrays
# ---------------------------------------------------------------------
def mcmc_diagnostics(trace_or_mat):
    """
    Diagnostics for one or many MCMC chains.

    Parameters
    ----------
    trace_or_mat : array‑like
        • 1‑D array  → diagnostics for that single chain.
        • list / 2‑D array of shape (n_chains, n_iter)
          → returns per‑chain stats **and** a pooled Gelman–Rubin R‑hat.

    Returns
    -------
    dict
        If 1‑D input:  {'R_hat', 'ESS', 'Geweke_Z', 'tau_int'}.

        If ≥2 chains:
        {
          'per_chain': [dict, …, dict],   # one entry per chain
          'R_hat_pooled': float,          # Gelman–Rubin across chains
          'ESS_total'  : float            # sum of per‑chain ESS
        }
    """
    # ---- normalise input -----------------------------------------
    if isinstance(trace_or_mat, (list, tuple)):
        chains = [np.asarray(c, float).ravel() for c in trace_or_mat]
    else:
        arr = np.asarray(trace_or_mat)
        if arr.ndim == 1:
            return _diag_1d(arr)          # single chain, done
        chains = [c for c in arr]         # split rows

    # ---- ensure we have ≥2 chains --------------------------------
    m = len(chains)
    if m < 2:
        return _diag_1d(chains[0])

    # ---- truncate to common length -------------------------------
    min_len = min(len(c) for c in chains)
    if min_len < 1:
        raise ValueError("Every chain must have at least 100 draws.")
    chains = [c[:min_len] for c in chains]

    # ---- per‑chain stats -----------------------------------------
    per_stats = [_diag_1d(c) for c in chains]

    # ---- pooled Gelman–Rubin using whole chains ------------------
    mat = np.vstack(chains)              # shape (m, min_len)
    chain_means = mat.mean(axis=1)
    chain_vars  = mat.var(axis=1, ddof=1)
    W = chain_vars.mean()
    B = min_len * chain_means.var(ddof=1)
    var_hat = ((min_len - 1)/min_len) * W + B / min_len
    R_hat_pooled = np.sqrt(var_hat / W)

    ESS_total = sum(d['ESS'] for d in per_stats)

    return dict(per_chain=per_stats,
                R_hat_pooled=R_hat_pooled,
                ESS_total=ESS_total)



def get_cases_vector(file_path, city_name):
    data = pd.read_csv(file_path)
    if city_name not in data.columns:
        raise ValueError(f"City '{city_name}' not found in the CSV file.")
    cases_vector = data[city_name].tolist()
    return cases_vector

def moving_average(vector, window_size):
    if window_size < 1:
        raise ValueError("Window size must be at least 1.")
    vector = np.array(vector)
    window = np.ones(window_size) / window_size
    smoothed_vector = np.convolve(vector, window, mode='same')
    return smoothed_vector



def Parabola1(x, y):
    # if remove_zeros==0:
    #     y=y
    # else:
    #     y=remove_zeros_list(y)
    
    def parabola(x, A, L):
        return A * x**2 - A * L * x
    initial_guess = [-1, 1]  # A is negative, L is positive
    popt, _ = curve_fit(parabola, x, y, p0=initial_guess, maxfev=10000)
    A_fit, L_fit = popt
    x_fit = np.linspace(min(x), int(L_fit), 10000)
    y_fit = parabola(x_fit, A_fit, L_fit)

    return A_fit, L_fit

def logidticpython3(y,L):
    # if remove_zeros==0:
    #     y=y
    # else:
    #     y=remove_zeros_list(y) 
    
    def Logistic(x,m,delta):
        return L / (1 + np.exp(-(delta * (x-m))))
    x=[i for i in range(0, len(y))]
    # x = np.append(x,52)
    # y = np.append(y,L)
    # print(x)
    initial_guess = [np.median(x),1]  # delta around 1, m around the median of x, r around 1
    try:
        parameters, covariance = curve_fit(Logistic, x, y, p0=initial_guess, maxfev=10000)
    except RuntimeError as e:
        print("Optimal parameters not found:", e)
        return None, None, None
    m_fit,delta_fit= parameters
    return m_fit,delta_fit


def parapoladrawing(A,L,x,y):
    #plt.figure(figsize=(12, 8))
    plt.plot(x,y, '.',label=f'Data used to fit the parabola')    
    t=[i/10 for i in range(0,int(10*L)+1)]
    para=[A*(i/10)**2-A*L*(i/10) for i in range(0,int(10*L)+1)]
    plt.plot(t,para,'--',label='Fitted parabola function')
    plt.xlabel('Cumulative value of cases')
    plt.ylabel('Value of new cases')
    #plt.grid()
    plt.legend()
    #plt.savefig(f'parabola prediction-third outbreak-{usedweeknumber}.pdf', format='pdf')
    plt.gca().yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    #plt.savefig('parabolicfunction.pdf', format='pdf', bbox_inches='tight')
    plt.show()
    return()

def logidticpython6(y,L) :                 #*********** fiting based on tail of the epidemic and L
    def calculate_mu_delta(t_a, t_b, C_a, C_b,L):
        A = np.log((L - C_a) / C_a) / np.log((L - C_b) / C_b)
        mu = (t_a - A * t_b) / (1 - A)
        delta = np.log(L / C_a - 1) / -(t_a - mu)
        return mu, delta
    t_a=len(y)-2
    t_b=len(y)-1
    C_a=y[-2]
    C_b=y[-1]
    m,delta = calculate_mu_delta(t_a, t_b, C_a, C_b,L)
    #print("m,delta 5",m,delta)
    return m,delta
    

def remove_zeros_list(vec):
    return [x for x in vec if x != 0]


def drawlogistic(x,L,m,delta,X):  # x = cumulative case
    print(m, delta)
    K=len(x)
    jjj = 700
    T = [i/10 for i in range(0, jjj)]
    ct = [L/ (1 + np.exp(-(delta * (i/10 - m)))) for i in range(0, jjj)]
    predictiontime=1
    plt.plot(T, ct, '--b',label='Prediction based on logistic curve ')
    plt.plot(K+(predictiontime-1),X[K+(predictiontime-1)],'g*',label=f'prediction-{int(ct[10*(K+(predictiontime-1))])}'  )
    plt.plot(x,'*r',label=f'real value {X[K+(predictiontime-1)]}')
    #plt.plot(X[K:endingpoint],'.k',label=f'Future data: week number {startingpoint+K-1} to {endingpoint}')
    plt.axvline(K+(predictiontime-1), color='green', linestyle='--')
    plt.xlabel('Weeks')
    plt.ylabel('Cumulative number of new cases')
    plt.gca().yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:.0f}'))
    plt.legend(loc='lower right')
    plt.show()    
    
    #return ct[10*(K+(predictiontime-1))]
    return ct[10*(K+(predictiontime-1))],X[K+(predictiontime-1)]
#****************************************************************************************************************************
#*****************************************************prior densities********************************************************
#****************************************************************************************************************************
def posteriorfunction(x,Cl,muCl,VV,t0):
    m=logidticpython6(x,Cl)[0]
    d=logidticpython6(x,Cl)[1]
    R=Cl/(1+np.exp(-d*(t0-m)))
    return ((d*np.exp(-d*(t0-m)))*np.exp(-(1/(2*(VV**2)))*((Cl-muCl)**2)))/((1+np.exp(-d*(t0-m)))**2),R 
    #return ((d*np.exp(-d*(t0-m))))/((1+np.exp(-d*(t0-m)))**2),Cl 


def clean_nan_values(vector):
    vector = np.array(vector)
    clean_vector = vector[~np.isnan(vector)]
    return clean_vector
def hpd(postf, credible_interval=0.9):
    sorted_postf = np.sort(postf)
    ci_idx = int(credible_interval * len(postf))
    intervals = sorted_postf[ci_idx:] - sorted_postf[:-ci_idx]
    min_interval_idx = np.argmin(intervals)
    hpd_min = sorted_postf[min_interval_idx]
    hpd_max = sorted_postf[min_interval_idx + ci_idx]
    return hpd_min, hpd_max
def RMS(pre, real):
    pre = np.array(pre)
    real = np.array(real)
    return np.sqrt(np.mean((pre - real) ** 2))
def rate(real,index):
    cases=[real]
    for i in range(index,len(real)):
        cases.append(real[i]-real[i-1])
        print(real[i]-real[i-1])
    return(cases)


def plot_logistic(mmm, ddd, x_min=None, x_max=None, num_points=1000):
    """
    Plot the logistic distribution PDF with location mu and shape parameter delta.
    Uses the PDF: f(x) = delta * exp(-delta*(x - mu)) / (1 + exp(-delta*(x - mu)))^2
    """
    # Determine plotting range if not provided
    if x_min is None:
        x_min = mmm - 10.0 / ddd
    if x_max is None:
        x_max = mmm + 10.0 / ddd

    # Generate x values and compute PDF
    x = np.linspace(x_min, x_max, num_points)
    pdf = ddd * np.exp(-ddd * (x - mmm)) / (1 + np.exp(-ddd * (x - mmm)))**2

    # Plot
    plt.figure()
    plt.plot(x, pdf)
    plt.xlabel('x')
    plt.ylabel('Density')
    plt.title(f'Logistic PDF (μ={mmm}, δ={ddd})')
    plt.show()
    
  
def logistic_pdf(y, mu, delta):
    """Logistic density at x with location mu and rate delta."""
    z = delta * (y - mu)
    return delta * np.exp(-z) / (1 + np.exp(-z))**2


def plot_chain_s_histograms(chain_s_dicts, y, burn_in,thin, colours=("tab:blue", "tab:orange","tab:green", "tab:red")):
    """
    Parameters
    ----------
    chain_s_dicts : list[dict]
        Five raw MCMC chains (dicts).  Burn-in removal and thinning are done
        here, not beforehand.
    y : array-like
        Observed counts; y[i] is shown in the histogram.
    burn_in : int, default 0
        Number of initial samples to discard from every chain.
    thin : int, default 1
        Keep every ‘thin-th’ sample (after burn-in).
    colours : tuple[str]
        Colours for the four retained chains.

    Procedure
    ---------
    1.  Apply burn-in and thinning to all five chains.
    2.  For each s-component keep the four chains with the smallest |Geweke Z|.
    3.  Plot pooled histogram + four trace panels, each annotated with
        chain-specific ℛ̂, ESS, and Geweke Z.
    """

    keys = sorted(chain_s_dicts[0].keys(), key=lambda k: int(k[1:]))

    for i, key in enumerate(keys):

        # ----------------------------------------------------------
        # 1. collect samples with burn-in + thinning applied
        # ----------------------------------------------------------
        all_samples = [
            np.asarray(d[key], float)[burn_in::thin] for d in chain_s_dicts
        ]

        # Geweke Z per chain
        z_stats = mcmc_diagnostics(all_samples)
        z_vals  = np.array([d["Geweke_Z"] for d in z_stats["per_chain"]])

        # four chains with the smallest |Z|
        keep_idx      = np.argsort(np.abs(z_vals))[:4]
        kept_samples  = [all_samples[j] for j in keep_idx]
        kept_z        = z_vals[keep_idx]
        pooled_stats  = mcmc_diagnostics(kept_samples)   # for R̂

        # ----------------------------------------------------------
        # 2. figure layout: histogram + four trace panels
        # ----------------------------------------------------------
        fig = plt.figure(figsize=(10, 10))
        gs  = gridspec.GridSpec(5, 1, height_ratios=[2, 1, 1, 1, 1],
                                hspace=0.45)

        # -- row 0: posterior histogram of pooled kept samples -----
        ax_hist = fig.add_subplot(gs[0])
        combined = np.concatenate(kept_samples)
        mean_val, median_val = np.mean(combined), np.median(combined)
        true_val = y[i]

        ax_hist.hist(combined, bins=100, color="lightgray",
                     edgecolor="black", alpha=0.7)
        ax_hist.axvline(mean_val,   color="blue",  ls="--",
                        label=f"Mean: {np.ceil(mean_val):.0f}")
        ax_hist.axvline(median_val, color="green", ls=":",
                        label=f"Median: {np.ceil(median_val):.0f}")
        ax_hist.axvline(true_val,   color="magenta", ls="-",
                        label=f"Reported: {true_val:.0f}")
        ax_hist.set_title(f"Posterior of $s[{i}]$ (week {35+1+i})")
        ax_hist.set_xlabel("Value")
        ax_hist.set_ylabel("Frequency")
        ax_hist.legend()

        # -- rows 1-4: individual trace panels ---------------------
        for row, (k, samp, z_val) in enumerate(
                zip(range(4), kept_samples, kept_z), start=1):

            ax = fig.add_subplot(gs[row])
            clr = colours[(row - 1) % len(colours)]
            ax.plot(samp, lw=0.5, color=clr)
            ax.set_ylabel("Value")
            if row == 4:
                ax.set_xlabel("Iteration")
            ax.set_title(f"Chain {keep_idx[k] + 1} trace")

            # single-chain ESS
            single = mcmc_diagnostics([samp])
            if "ESS" in single:
                ess = single["ESS"]
            elif "per_chain" in single:
                ess = single["per_chain"][0]["ESS"]
            else:
                ess = single.get("ESS_total", np.nan)

            # chain-specific R̂ from pooled four-chain diagnostics
            rhat = pooled_stats["per_chain"][k]["R_hat"]

            info = (f"$\\hat R$ = {rhat:.2f}\n"
                    f"ESS = {ess:.0f}\n"
                    f"Z = {z_val:+.2f}")

            ax.text(0.02, 0.95, info,
                    transform=ax.transAxes,
                    va="top", ha="left",
                    fontsize=9,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"),
                    clip_on=False)

        plt.tight_layout()
        plt.show()





def posterior(l, s, y, s0, l0, sigma_prior, sigma_prior_s):
    """
    Log (unnormalised) posterior with:

    • Likelihood      : logistic  (unchanged).
    • Prior on l      : left‑truncated Normal  TN_[a,∞)(l0, sigma_prior^2),
                        where a = max(cumsum(y)).
    • Prior on s_i    : ordinary Normal      N(s0_i, sigma_prior_s_i^2).
    """

    # ---------------- basic array conversions -----------------
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    s0 = np.asarray(s0, dtype=float)
    sigma_prior_s = np.asarray(sigma_prior_s, dtype=float)

    if s.shape != y.shape or s.shape != s0.shape or s.shape != sigma_prior_s.shape:
        raise ValueError("s, y, s0, sigma_prior_s must have the same length")
    if np.any(sigma_prior_s <= 0):
        raise ValueError("All sigma_prior_s must be positive")

    # ---------------- 1) logistic parameters ------------------
    mu, delta = logidticpython3(np.cumsum(s), l)

    # ---------------- 2) log‑likelihood (unchanged) ----------
    #z = delta * (len(y) - mu)
    #z = delta * ([i for i in range(0,len(y))] - mu)
    z = delta * (np.arange(len(y)+step-1, dtype=float) - mu)
    log_lik = np.sum(np.log(delta) - z - 2.0 * np.log1p(np.exp(-z)))

    # ---------------- 3) truncated‑Normal prior for l --------
    a = np.max(np.cumsum(y))             # lower bound
    if l < a:
        return -np.inf                   # zero density outside support

    z_l   = (l - l0) / sigma_prior
    a_std = (a - l0) / sigma_prior

    # Φ(a_std) = 0.5 * (1 + erf(a_std / √2))
    Phi_a = 0.5 * (1.0 + erf(a_std / np.sqrt(2.0)))
    Phi_a = max(Phi_a, 1e-300)          # avoid log(0)

    log_prior_l = (
        -0.5 * z_l**2
        - np.log(sigma_prior)
        - 0.5 * np.log(2.0 * np.pi)
        - np.log(1.0 - Phi_a)           # truncation correction
    )

    # ---------------- 4) Logistic prior for s ---------
    log_prior_s = np.sum(
        -np.log(sigma_prior_s)
        - (s - s0) / sigma_prior_s
        - 2.0 * np.log1p(np.exp(-(s - s0) / sigma_prior_s))
    )

    # ---------------- total ----------------------------------
    return float(log_lik + log_prior_l + log_prior_s)






def sample_posterior(
    y, l0, s0, sigma_prior, sigma_prior_s,
    proposal_sigma_s, proposal_sigma,
    num_iterations=20_000, init_l=None
):
    """
    Metropolis–Hastings sampler for
      π(l, s | y)  with   s_i ≥ 0  (truncated prior).

    Proposal:
      l* ~  N(l_curr, proposal_sigma²)               (no constraint)
      s* = | N(s_curr, proposal_sigma_s²) |          (reflection at 0)
    """
    y   = np.asarray(y,  float)
    s0  = np.asarray(s0, float)
    sig = np.asarray(sigma_prior_s, float)

    # ---------- initial state ----------
    l_curr = l0 if init_l is None else init_l
    s_curr = np.maximum(0.0, np.ones_like(y))        # start at 1 (≥0)
    logpost_curr = posterior(l_curr, s_curr, y,
                              s0, l0, sigma_prior, sig)
    chain_s = {}

    for i in range(0, len(y) ):
        chain_s[f"s{i}"] = []  # Create empty list

    chain_C = []   # store diagnostic for l
    #chain_s = []   # store s[3] diagnostic (as in your original code)
    chain_l = []
    num=0

    for t in trange(num_iterations, desc="M‑H sampling", unit="iter"):
        num += 1
        

        # ------- propose (reflect to keep s ≥ 0) --------------------------
        l_prop = np.random.normal(l_curr, proposal_sigma)
        s_prop = np.abs(                       # reflection at zero
            np.random.normal(s_curr, proposal_sigma_s)
        )

        # ------- log‑posterior of proposal --------------------------------
        logpost_prop = posterior(l_prop, s_prop, y,
                                  s0, l0, sigma_prior, sig)

        # ------- MH acceptance step ---------------------------------------
        if np.log(np.random.rand()) < (logpost_prop - logpost_curr):
            #print(num)
            l_curr, s_curr, logpost_curr = l_prop, s_prop, logpost_prop

            # ------- record diagnostics ---------------------------------------
            mu,  delta  = logidticpython3(np.cumsum(s_curr), l_curr)
            Ct_diag = l_curr / (1.0 + np.exp(-delta * (len(y) - mu)))
            chain_C.append(Ct_diag)
            #chain_s.append(s_curr[3])   # keep your original metric
            chain_l.append(l_curr)
            for i in range(0,len(y)):
                chain_s[f"s{i}"].append(s_curr[i])


    return np.asarray(chain_C), chain_s, np.asarray(chain_l)





#************************************************************************************************************

startingpoint=13
used_week_number=4
step=1
remove_zeros=0
file_path = 'Bngladesh2024.csv'  # Replace with your actual file path

num_iterations = 4_000_000  # fixed underscore placement
burn_in = 10
thin    = 5
# num_iterations = 5000#5_000_000  # fixed underscore placement
# burn_in = 1
# thin    = 1
file_path = 'Bngladesh2024.csv'  # Replace with your actual file path
data = list(get_cases_vector(file_path, 'F2223'))
data_ref =list(get_cases_vector(file_path, 'F2223'))


y=data[startingpoint:startingpoint+used_week_number]
#y=[2,5,9,8,16]
print("index on next week = ",startingpoint+used_week_number)
print("Data used  = ", y)
XX=np.cumsum(data_ref[startingpoint:startingpoint+used_week_number+1])
XXX=np.cumsum(data_ref[startingpoint:startingpoint+used_week_number+2])
XXXX=np.cumsum(data_ref[startingpoint:startingpoint+used_week_number+3])
XXXXX=np.cumsum(data_ref[startingpoint:startingpoint+used_week_number+4])
X=np.cumsum(data_ref[startingpoint:])
x=np.cumsum(y)
print("used cumulative numbers = ",x)
print("Data to the the next week = ",data_ref[startingpoint:startingpoint+used_week_number+1])
print("Cumulative data to the the one next week = ",XX)
print("Cumulative data to the the two next week = ",XXX)
print("Cumulative data to the the three next week = ",XXXX)
print("Cumulative data to the the four next week = ",XXXXX)

print("hhh",np.cumsum(data_ref[startingpoint:startingpoint+used_week_number+1])[-1])

#*****************************************************************************************************************************
# T = []
# for k in range(1, 4):
#     yy = data[startingpoint:startingpoint+used_week_number]
#     xx = np.cumsum(yy)
#     yy = moving_average(yy, window_size=k)

#     A, L = Parabola1(xx, yy)
#     m, d = logidticpython3(xx, L)

#     print(f"k={k}, L={L}")

#     erro = drawlogistic_error(yy, m, d, L, startingpoint, used_week_number, data_ref)
#     T.append((k, erro, A, L, m, d))

# print("Errors by k (before filtering):", T)

# # filter to only k=2,3 and L > 0
# subset = [t for t in T if t[0] in (2, 3) and t[3] > 0]

# if not subset:
#     raise RuntimeError("No valid k=2 or k=3 with positive L found")

# best_result = min(subset, key=lambda t: t[1])
# k, best_error, A, L, m, d = best_result

# print(f"Best k (from 2 or 3, L>0) = {k} with error = {best_error}")
# print(f"Parabola params: A = {A}, L = {L}")
# print(f"Logistic params: m = {m}, d = {d}")



k=1
y = data[startingpoint:startingpoint+used_week_number]
yy = moving_average(y, window_size=k)
x = np.cumsum(yy)
print("x",x)

A,L=Parabola1(x, yy)#,window_size=k)
print("A,L",A,L)

parapoladrawing(A,L,x,yy)
m,d=logidticpython3(x,L)
print("m,d",m,d)


plt.plot(data,'-b')
plt.plot(list(range(startingpoint,startingpoint+used_week_number)),y,'-r')
plt.xlabel('Weeks')
plt.ylabel('Number of new cases')
plt.title('Time series of dengue cases in Florida 2022-2023')
# Vertical dashed lines
plt.axvline(x=0, color='k', linestyle='--')
plt.axvline(x=23, color='k', linestyle='--')
plt.axvline(x=71, color='k', linestyle='--')
plt.axvline(x=87, color='k', linestyle='--')
plt.axvline(x=105, color='k', linestyle='--')
# Horizontal double arrows & labels
arrow_y = 19  # position below the plot
arrow_text_y = 20  # position for text labels
# 1st segment
plt.annotate('', xy=(0, arrow_y), xytext=(23, arrow_y),arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
plt.text((0 + 23) / 2, arrow_text_y, 'Season 1', ha='center', va='top', fontsize=10, color='black')
# 2nd segment
plt.annotate('', xy=(23, arrow_y), xytext=(71, arrow_y),arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
plt.text((23 + 71) / 2, arrow_text_y, 'Season 2', ha='center', va='top', fontsize=10, color='black')
# 3rd segment
plt.annotate('', xy=(71, arrow_y), xytext=(71+17, arrow_y),arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
plt.text((71 + 87) / 2, arrow_text_y, 'Season 3', ha='center', va='top', fontsize=10, color='black')
# 4th segment
plt.annotate('', xy=(87, arrow_y), xytext=(105, arrow_y),arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
plt.text((87 + 105) / 2, arrow_text_y, 'Season 4', ha='center', va='top', fontsize=10, color='black')
plt.gca().yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
plt.show()



AA=X[used_week_number-1]
print("AA",AA)




# L=Parabola1(x,y)[1]
# mu=logidticpython3(x,L)[0]
# delta=logidticpython3(x,L)[1]
#print(mu,delta)
parapoladrawing(A, L, x, y)
print("L",L)
print("estimation",np.round(L/(1+np.exp(-d*(len(y)-m))),decimals=0))
print("value of the next week = ",(X[used_week_number]))
print("Last of sample used", np.cumsum(y)[-1])


l0=L
s0=y#[0 for i in range(0,len(y))]


sigma_prior=100000#30*l0#*np.sqrt(l0)
sigma_prior_s=[]
for i in range(0,len(y)): 
    if y[i]==0:
        sigma_prior_s.append(0.1)
        
    else:
        sigma_prior_s.append(0.3)#int(np.sqrt(y[i])))


print("sigma_prior L0",sigma_prior)        
print("A",sigma_prior_s)       

# proposal_sigma=0.7*sigma_prior#50
# proposal_sigma_s=0.5*sigma_prior_s#[1 for i in range(0,len(y))]

sigma_prior     = np.asarray(sigma_prior, dtype=float)      # if sigma_prior might be a list
sigma_prior_s   = np.asarray(sigma_prior_s, dtype=float)    # list -> array of floats
#*****************************************************************************************************************************
proposal_sigma   =4#sigma_prior
proposal_sigma_s =4*sigma_prior_s





raw_C, raw_l = [], []
raw_s = []  # must be a list if we want to append per chain_s

# for chain_idx in range(5):
#     np.random.seed(chain_idx * 100)
#     init_l = l0 + chain_idx * 10.0

#     chain_C, chain_s, chain_l = sample_posterior(
#         y, l0, s0,
#         sigma_prior, sigma_prior_s,
#         proposal_sigma_s, proposal_sigma,
#         num_iterations=num_iterations,
#         init_l=init_l
#     )

#     raw_C.append(chain_C)
#     raw_s.append(chain_s)  # now works because raw_s is a list
#     raw_l.append(chain_l)

#     print(f"Chain {chain_idx}: {len(chain_l)} draws recorded")

# # ------------------------------------------------------------
# # 2. SAVE raw chains to disk (compressed NPZ)
# # ------------------------------------------------------------

# fname = f"multi_logistics_1st_{startingpoint+used_week_number}_{step}_ahead.npz"  


# startingpoint
# np.savez_compressed(
#     fname,
#     **{f"C{i}": c for i, c in enumerate(raw_C)},
#     **{f"s{i}": s for i, s in enumerate(raw_s)},
#     **{f"l{i}": l for i, l in enumerate(raw_l)}
# )

# print(f"Raw chains saved to {fname}")





# ------------------------------------------------------------
# 3. Load later in any session
# ------------------------------------------------------------
fname = f"multi_logistics_1st_{startingpoint+used_week_number}_{step}_ahead.npz"       # <‑‑ pick the file you just saved"
data  = np.load(fname, allow_pickle=True)  # <-- REQUIRED
chains_C = [np.array([v for v in data[f"C{i}"][burn_in::thin] if v > AA]) for i in range(5)]
chain_s = [data[f"s{i}"].item() for i in range(5)]  # dict restored
chains_l = [data[f"l{i}"][burn_in::thin] for i in range(5)]

print("Post‑trim sample sizes:", [len(c) for c in chains_l])

# --------------------------------- diagnostics for the 5 chains of C ---
diag_C = mcmc_diagnostics(chains_C)  

print("Pooled R-hat :", diag_C ['R_hat_pooled'])

# show diagnostics for the first four chains only
for j, d in enumerate(diag_C ['per_chain'][:4], start=1):
    print(f"chain {j}:  R̂={d['R_hat']:.3f}  ESS={d['ESS']:.0f}"
          f"  Z={d['Geweke_Z']:+.2f}  τ={d['tau_int']:.1f}")

# total ESS across the same four chains
ess_total_four = sum(d['ESS'] for d in diag_C ['per_chain'][:4])
print("Total ESS across the four chains:")
print(int(ess_total_four))
               # uses your function
perC   = diag_C['per_chain']                     # list of dicts, one per chain

# pick indices of 4 chains with smallest |Geweke Z|
z_abs  = np.abs([d['Geweke_Z'] for d in perC])
best4  = np.argsort(z_abs)[:4]

print("Best 4 chains by |Geweke Z|:", best4.tolist())

# --- plot traces for those 4 chains ---
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=False, sharey=False)

for ax, idx in zip(axes.ravel(), best4):
    tr = np.asarray(chains_C[idx], float).ravel()
    d  = perC[idx]  # diagnostics for this chain

    ax.plot(tr, lw=0.9)
    ax.axhline(tr.mean(), ls='--', alpha=0.6)

    ax.set_title(
        f"Chain {idx} | R̂={d['R_hat']:.3f}, ESS={int(d['ESS'])}, "
        f"Z={d['Geweke_Z']:.2f}"
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("C")
    ax.grid(False)

# hide any unused axes (in case <4 chains)
for ax in axes.ravel()[len(best4):]:
    ax.axis('off')

plt.suptitle(f"C traces • pooled R̂={diag_C['R_hat_pooled']:.3f}", y=1.02)
plt.tight_layout()
#plt.savefig("C_traces_best4.pdf")
plt.show()



chain0 = np.concatenate([chains_C[i] for i in best4]).tolist()
chain2 = np.concatenate([chains_l[i] for i in best4]).tolist()



# ---------------- Global font size for all plot elements ----------------
plt.rcParams.update({
    'font.size': 12,            # base font size for text
    'axes.titlesize': 12,       # title
    'axes.labelsize': 12,       # x/y labels
    'xtick.labelsize': 12,      # x‐tick labels
    'ytick.labelsize': 12,      # y‐tick labels
    'legend.fontsize': 12,      # legend text
})
# -------------------------------------------------------------------------






# --- inputs expected to exist: chain0, X, used_week_number, startingpoint, AA ---
# chain0: posterior predictive samples of cases (1D array)
# X[used_week_number]: the reported (observed) weekly cases (a scalar)
# AA: the CDC-binning offset "a"

# -----------------------------
# 1) Core summaries and domain
# -----------------------------------------------------------------------------------------------
real_value = float(X[used_week_number+step-1])
median = np.median(chain0)
mean   = np.mean(chain0)

# 99.99% interval for "meaningful domain" + small pad
q_low, q_high = np.percentile(chain0, [0.005, 99.995])
pad = 0.5  # small numerical pad to avoid clipping
xmin = q_low  - pad
xmax = q_high + pad

# -----------------------------
# 2) 100-bin histogram (density)
# -----------------------------
counts, bin_edges = np.histogram(chain0, bins=100, range=(xmin, xmax), density=True)
max_density = counts.max() if counts.size else 1.0

# -----------------------------
# 3) CDC bins with a = AA
#    [a,a+5), [a+5,a+10), ... [a+45,a+50), [a+50,a+100), [a+100,a+150), [a+150,a+200), [a+200,a+250)
# -----------------------------
a = float(AA)
cdc_bins = [(start, start + 5) for start in range(int(a), int(a + 50), 5)]
cdc_bins += [(a + 50,  a + 100),
             (a + 100, a + 150),
             (a + 150, a + 200),
             (a + 200, a + 250)]

# posterior mass per CDC bin (empirical from samples)
# use half-open intervals [L, R) as specified
chain0 = np.asarray(chain0, dtype=float)
n = chain0.size
cdc_probs = []
for (L, R) in cdc_bins:
    prob = np.mean((chain0 >= L) & (chain0 < R)) if n > 0 else 0.0
    cdc_probs.append(prob)

winner_idx = int(np.argmax(cdc_probs)) if len(cdc_probs) else 0
# winner_L, winner_R = cdc_bins[winner_idx]

# -----------------------------
# 4) Logarithmic score
#     log p(Y=real_value | posterior predictive)
#     If counts are discrete, use integer mass.
#     Otherwise, approximate with [y-0.5, y+0.5).
# -----------------------------
# -----------------------------
# Bin-aware logarithmic score
#   Uses the CDC bins (or any bins you pass in)
#   Finds the bin [L, R) that contains y, then
#   p = P(L <= Y < R | posterior predictive)
#   returns (log p, p, idx, (L, R))
# -----------------------------
def log_score(samples, y, bins):
    s = np.asarray(samples, float)
    bins = list(bins)
    idx = None
    L = R = None

    # Find the bin that contains y:
    # use [L, R) for all but include the right edge for the last bin to avoid missing exact endpoint
    for i, (Li, Ri) in enumerate(bins):
        if (y >= Li and y < Ri) or (i == len(bins) - 1 and np.isclose(y, Ri)):
            idx, L, R = i, Li, Ri
            break
    print("L,R",L,R)
    if idx is None:
        # y is outside all provided bins
        return float('-inf'), 0.0, L, R

    # Empirical probability mass of samples inside that bin
    p = np.mean((s >= L) & (s < R))
    # numerical floor to avoid log(0)
    p = max(p, 1e-300)
    return float(np.log(p)), float(p),L,R


logscore, point_prob,winner_L,winner_R = log_score(chain0, real_value,cdc_bins)

# -----------------------------
# 5) KDE pdf over meaningful domain only
# -----------------------------
# Guard against pathological cases (e.g., too few unique points for KDE)
pdf_x = np.linspace(xmin, xmax, 800)
pdf_y = None
try:
    if np.unique(chain0).size >= 2:
        kde = gaussian_kde(chain0)
        pdf_y = kde(pdf_x)
    else:
        pdf_y = np.zeros_like(pdf_x)
except Exception:
    pdf_y = np.zeros_like(pdf_x)

# -----------------------------
# 6) Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 4.5))

# histogram (density) with 100 bins over meaningful domain
ax.hist(chain0, bins=100, range=(xmin, xmax), density=True, alpha=0.7)

# pdf only on meaningful domain (where it's defined above)
if pdf_y is not None:
    ax.plot(pdf_x, pdf_y, linewidth=2, label='Posterior pdf')

# vertical lines: observed, median, mean
ax.axvline(real_value+0.05, color='red', linestyle='-', linewidth=3,
           label=f'Reported = {round(real_value)}')
ax.axvline(median, color='black', linestyle='--', linewidth=2,
           label=f'Posterior median = {median:.0f}')
ax.axvline(mean, color='blue', linestyle='-', linewidth=2,
           label=f'Posterior mean = {mean:.0f}')

# winner CDC bin boundaries as two vertical dashed lines
ax.axvline(winner_L, color='purple', linestyle='--', linewidth=2)
ax.axvline(winner_R, color='purple', linestyle='--', linewidth=2)
# ax.text((winner_L + winner_R)/2, max_density*0.5,
#         f'CDC winner bin [{winner_L:.0f}, {winner_R:.0f})\n(p={point_prob:.3f})',
#         ha='center', va='top', fontsize=9, color='purple')
# Create a dummy line (not plotted) just to carry the legend entry
winner_label = f'CDC winner bin [{winner_L:.0f}, {winner_R:.0f}) (p={point_prob:.3f})'
ax.plot([], [], color='purple', linestyle='--', label=winner_label)

# Then when you call legend, it will include this entry
ax.legend(loc='upper right')

print("aaaaaaaaaa",real_value)
# a light horizontal band to visually anchor the "meaningful domain" (99.99%)
# (kept minimal; you asked not to paint inside bins, this is just a baseline label)
# ax.annotate('99.99% posterior domain',
#             xy=(xmin, 0), xytext=(xmin, max_density*0.06),
#             arrowprops=dict(arrowstyle='-|>'), fontsize=9)
# ax.annotate('', xy=(xmax, 0), xytext=(xmax, max_density*0.06),
#             arrowprops=dict(arrowstyle='-|>'))

# -----------------------------
# 95% posterior interval
# -----------------------------
q95_low, q95_high = np.percentile(chain0, [0, 99])

# Add shaded band at the bottom to indicate the 95% interval
ax.fill_betweenx(
    [0, max(max_density, (pdf_y.max() if pdf_y is not None else 0))*0.08],
    q95_low, q95_high,
    color='black', alpha=0.8, label='99% posterior interval'
)

# # Vertical dashed lines for 95% bounds
# ax.axvline(q95_low,  color='green', linestyle='--', linewidth=1.5)
# ax.axvline(q95_high, color='green', linestyle='--', linewidth=1.5)

# axis formatting
ax.set_xlim(xmin, xmax)
ax.set_ylim(0, max(max_density, (pdf_y.max() if pdf_y is not None else 0))*1.08)
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_xlabel('C(t)')
ax.set_ylabel('Density')
ax.set_title(f'Florida – week {startingpoint + used_week_number}')
             
             #***{startingpoint + used_week_number+step-1}')

# legend (put log-score there for quick reference)
leg = ax.legend(loc='upper right', title=f'Log score = {logscore:.3f}')
plt.tight_layout()
plt.show()

# If you also want the raw values printed:
print(f"Logarithmic score: {logscore:.6f}")
print(f"Posterior predictive P(Y={int(round(real_value))}): {point_prob:.6f}")
print(f"CDC winner bin: [{winner_L:.0f}, {winner_R:.0f}) with mass {cdc_probs[winner_idx]:.6f}")










# plt.figure(figsize=(8,3))
# plt.plot(chain2, alpha=0.7)
# plt.xlabel('Thinned iteration')
# plt.ylabel('s')
# plt.title('Trace of l (burn-in removed, thinned by 10)')
# plt.tight_layout()
# plt.show()

# # 2) Histogram / density
# plt.figure(figsize=(6,4))
# plt.hist(chain2, bins=100, density=True)
# plt.xlabel('s')
# plt.ylabel('Density')
# plt.title('Posterior of l (thinned)')
# plt.tight_layout()
# #plt.xlim(20000,25000)
# plt.show()





# print("estimation",L/(1+np.exp(-delta*(len(y)-mu))))
# print(np.cumsum(y)[-1])
# print("real value",X[used_week_number])

# s_dicts = [data[f"s{i}"].item() for i in range(4)]

# plot_chain_s_histograms(s_dicts, y,
#                         burn_in, thin)



# plot_chain_s_histograms(chain_s, y, burn_in, thin)
