# -*- coding: utf-8 -*-
"""
Created on Sun Aug  3 11:23:33 2025

@author: shosseini
"""



import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
import matplotlib.ticker as mticker
from matplotlib.ticker import MaxNLocator
from math import lgamma



def get_cases_vector(file_path, city_name):
    data = pd.read_csv(file_path)
    
    if city_name not in data.columns:
        raise ValueError(f"City '{city_name}' not found in the CSV file.")
    
    cases_vector = data[city_name].tolist()
    return cases_vector




def moving_average(vector, window_size):
    if window_size < 1:
        raise ValueError("Window size must be at least 1.")
    
    # Convert the vector to a NumPy array if it isn't one already
    vector = np.array(vector)
    
    # Calculate the moving average using a convolution with a window of ones
    window = np.ones(window_size) / window_size
    smoothed_vector = np.convolve(vector, window, mode='same')
    
    return smoothed_vector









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

def remove_zeros_list(vec):
    return [x for x in vec if x != 0]

# def Parabola1(x, y):
    
#     def parabola(x, A, L):
#         return A * x**2 - A * L * x
#     initial_guess = [-1, 1]  # A is negative, L is positive
#     popt, _ = curve_fit(parabola, x, y, p0=initial_guess, maxfev=100000)
#     A_fit, L_fit = popt
#     x_fit = np.linspace(min(x), int(L_fit), 10000)
#     y_fit = parabola(x_fit, A_fit, L_fit)
#     plt.show()
#     return A_fit, L_fit

def Parabola1(x, y):
    def parabola(x, A, L):
        return A * x**2 - A * L * x

    initial_guess = [-1, 1]  # A is negative, L is positive
    popt, pcov = curve_fit(parabola, x, y, p0=initial_guess, maxfev=1000000)
    A_fit, L_fit = popt
    L_fit=40
    # predictions on the original x and error metrics
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    y_hat = parabola(x_arr, A_fit, L_fit)

    resid = y_arr - y_hat
    n = resid.size


    SSE  = float(np.sum(resid**2))
    MSE  = SSE / n if n > 0 else np.nan





    # parameter standard errors (if covariance is well-estimated)
    se_A, se_L = np.nan, np.nan
    if pcov is not None and np.all(np.isfinite(pcov)):
        se_A, se_L = np.sqrt(np.diag(pcov))

    #print(f"A = {A_fit:.6g} ± {se_A:.3g},  L = {L_fit:.6g} ± {se_L:.3g}")
    print(f"RMSE = {MSE:.4g}")

    # keep your original plotting lines
    #x_fit = np.linspace(min(x), int(L_fit), 10000)
    #y_fit = parabola(x_fit, A_fit, L_fit)
    #plt.show()

    return A_fit, L_fit


def logidticpython(y,L):
    if remove_zeros==0:
        y=y
    else:
        y=remove_zeros_list(y) 
    
    def Logistic(x,m,delta):
        return L / (1 + np.exp(-(delta * (x-m))))
    x=[i for i in range(0, len(y))]
    # x = np.append(x,52)
    # y = np.append(y,L)
    # print(x)
    initial_guess = [np.median(x),1]  # delta around 1, m around the median of x, r around 1
    try:
        parameters, covariance = curve_fit(Logistic, x, y, p0=initial_guess, maxfev=100000)
    except RuntimeError as e:
        print("Optimal parameters not found:", e)
        return None, None, None
    m_fit,delta_fit= parameters
    return m_fit,delta_fit



def drawlogistic(y, m, d, L, a, b, ref_data,title_fontsize=20,label_fontsize=18,tick_fontsize=18,legend_fontsize=18):
    jjj = 2000   
    #time = len(y)


    T = [i / 10 for i in range(0, jjj)]
    t = [i for i in range(a, a+b)]
    
    m = m + startingpoint
    delta = d

    ct = [L / (1 + np.exp(-(delta * (i / 10 - m)))) for i in range(0, jjj)]

    pre_ct1 = L / (1 + np.exp(-(delta * (10*(a+b) / 10 - m))))
    pre_ct2 = L / (1 + np.exp(-(delta * (10*(a+b+1) / 10 - m))))
    pre_ct3 = L / (1 + np.exp(-(delta * (10*(a+b+2) / 10 - m))))
    pre_ct4 = L / (1 + np.exp(-(delta * (10*(a+b+3) / 10 - m))))
    
    pre_ct00 = L / (1 + np.exp(-(delta * (10*(a+b-1) / 10 - m))))
    pre_ct11 = L / (1 + np.exp(-(delta * (10*(a+b) / 10 - m))))
    pre_ct22 = L / (1 + np.exp(-(delta * (10*(a+b+1) / 10 - m))))
    pre_ct33 = L / (1 + np.exp(-(delta * (10*(a+b+2) / 10 - m))))

    F=np.cumsum(ref_data[a:(a+b)])[-1]
 
    if pre_ct1<F:        
        pre_ct1=F
        # print("ttt")
        # print(pre_ct1 )
    if pre_ct2<pre_ct1:
        pre_ct2=pre_ct1   
    if pre_ct3<pre_ct2:
            pre_ct3=pre_ct2
    if pre_ct4<pre_ct3:
            pre_ct4=pre_ct3
    #print("pre_ct1,pre_ct1,pre_ct1,pre_ct1",pre_ct1,pre_ct2,pre_ct3,pre_ct4)
        
        
    fig, (ax_main, ax_legend) = plt.subplots(
        1, 2, figsize=(20, 8), gridspec_kw={'width_ratios': [3, 1]}
    )

    marker_size = 10

    # Predictions
    ax_main.plot(a+b-1,   pre_ct00, '*k',  markersize=15,
                     label=f'Estimation of the curve for the\n last value of traning data, \n week number {a+b-1}: {np.round(pre_ct00,0)}')
    ax_main.plot(a+b,   pre_ct1, '.r',  markersize=15,
                  label=f'Prediction for week {a+b}: {np.round(pre_ct1,0)}')
    ax_main.plot(a+b+1, pre_ct2, '*r',  markersize=marker_size,
                  label=f'Prediction for week {a+b+1}: {np.round(pre_ct2,0)}')
    ax_main.plot(a+b+2, pre_ct3, 's',   color='red', markersize=10,
                  label=f'Prediction for week {a+b+2}: {np.round(pre_ct3,0)}')
    ax_main.plot(a+b+3, pre_ct4, '^',   color='red', markersize=marker_size,
                  label=f'Prediction for week {a+b+3}: {np.round(pre_ct4,0)}')

    # Real data
    ax_main.plot(a+b,   np.cumsum(ref_data[a:(a+b+1)])[-1], '.b',
                 label=f'Real reported case week {a+b}: {np.cumsum(ref_data[a:(a+b+1)])[-1]}',markersize=15)
    ax_main.plot(a+b+1, np.cumsum(ref_data[a:(a+b+2)])[-1], '*b',
                  label=f'Real reported case week {a+b+1}: {np.cumsum(ref_data[a:(a+b+2)])[-1]}',markersize=10)
    ax_main.plot(a+b+2, np.cumsum(ref_data[a:(a+b+3)])[-1], 'sb',
                  label=f'Real reported case week {a+b+2}: {np.cumsum(ref_data[a:(a+b+3)])[-1]}',markersize=10)
    ax_main.plot(a+b+3, np.cumsum(ref_data[a:(a+b+4)])[-1], '^b',
                  label=f'Real reported case week {a+b+3}: {np.cumsum(ref_data[a:(a+b+4)])[-1]}',markersize=10)

    # Logistic fit
    ax_main.plot(T, ct, '--k', label='Fitted logistic',  markersize=10)
    ax_main.plot(t, np.cumsum(ref_data[a:(a+b)]), '*g',label='Data used to fit logistic function',  markersize=15)

    # Labels and formatting
    ax_main.set_title(
        f"Prediction for week number {a+b}, {a+b+1}, {a+b+2}, and {a+b+3}",     fontsize=title_fontsize)
    ax_main.set_xlabel("Weeks", fontsize=label_fontsize)
    ax_main.set_ylabel("Cumulative number of new cases", fontsize=label_fontsize)

    ax_main.set_xticks(np.arange(0, a+b+5))
    ax_main.set_xticklabels(np.arange(0, a+b+5), rotation=60, fontsize=tick_fontsize)
    ax_main.tick_params(axis='y', labelsize=tick_fontsize)
    ax_main.set_xlim(a-4, a+b+5)
    ax_main.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Legend
    ax_legend.axis('off')
    handles, labels = ax_main.get_legend_handles_labels()
    ax_legend.legend(handles, labels,loc='center left',frameon=False, fontsize=legend_fontsize)
    
    # compute mean absolute error for 4 week predictions
    real_vals = [
        np.cumsum(ref_data[a:(a+b+1)])[-1],
        np.cumsum(ref_data[a:(a+b+2)])[-1],
        np.cumsum(ref_data[a:(a+b+3)])[-1],
        np.cumsum(ref_data[a:(a+b+4)])[-1]
    ]
    pred_vals = [
    int(np.round(pre_ct1, decimals=0)),
    int(np.round(pre_ct2, decimals=0)),
    int(np.round(pre_ct3, decimals=0)),
    int(np.round(pre_ct4, decimals=0))
    ]

    abs_errors = [abs(p - r) for p, r in zip(pred_vals, real_vals)]

    mae = np.mean(abs_errors)
    
    # add MAE info to the plot
    ax_main.text(
        0.05, 0.95,
        f"Mean Abs Error (4 weeks) , {mae:.2f}",
        transform=ax_main.transAxes,
        fontsize=14,
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.3", edgecolor="black", facecolor="lightyellow")
    )
    plt.tight_layout()
    plt.savefig('logisticefunction.pdf', format='pdf', bbox_inches='tight')
    plt.show()
    
    
    
    
    weeks=[(a+b),(a+b+1),(a+b+2),(a+b+3)]
    Cumulative_predictions=[int(np.round(pre_ct1, decimals=0)),int(np.round(pre_ct2, decimals=0)),int(np.round(pre_ct3, decimals=0)),int(np.round(pre_ct4, decimals=0))]
    
    
    
    
    
    #limitation=[np.cumsum(ref_data[a:(a+b)])[-1],int(np.round(pre_ct1, decimals=0)),int(np.round(pre_ct2, decimals=0)),int(np.round(pre_ct3, decimals=0))]
    cumulative_observation=[np.cumsum(ref_data[a:(a+b+1)])[-1],np.cumsum(ref_data[a:(a+b+2)])[-1],np.cumsum(ref_data[a:(a+b+3)])[-1],np.cumsum(ref_data[a:(a+b+4)])[-1]]
    
    
    print("Prediction indices",a+b,":",a+b+3)
    print("real values of 4 weeks",cumulative_observation)
    
    limitation=[np.cumsum(ref_data[a:(a+b)])[-1],np.cumsum(ref_data[a:(a+b)])[-1],np.cumsum(ref_data[a:(a+b)])[-1],np.cumsum(ref_data[a:(a+b)])[-1]]

    newcase_observation=[ref_data[a+b]]#,ref_data[a+b+1],ref_data[a+b+2],ref_data[a+b+3]]
    rate=[pre_ct00,pre_ct11,pre_ct22,pre_ct33]

    
    
    return weeks,Cumulative_predictions,cumulative_observation,limitation,newcase_observation,rate
  

 


def drawlogistic_error(y, m, d, L, a, b, ref_data):
   
    m = m + startingpoint
    delta = d
    pre_ct00 = L / (1 + np.exp(-(delta * (10*(a+b-1) / 10 - m))))
    F=np.cumsum(ref_data[a:(a+b)])[-1]
    #error_check=(pre_ct00-F)
    error_check=np.abs(pre_ct00-F)
    
    
    return error_check




def plot_poisson_forecasts(weeks, lambdas, observations, lowers,
                            ncols=2, figsize=(19, 5),
                            title_fs=14, label_fs=12, tick_fs=11, legend_fs=11,
                            spread=4, kmax=600):
    """
    Poisson forecasts with left-truncation at per-week lower bounds (for plotting),
    and logarithmic score computed on the same truncated (conditional) distribution.

    CDC-style scoring bins (left-closed, right-open):
      [a+0,a+5), [a+5,a+10), …, [a+45,a+50), [a+50,a+100),
      [a+100,a+150), [a+150,a+200), [a+200,a+250), overflow [a+250, +∞)
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from math import lgamma

    def poisson_pmf_vector(lam, K):
        """Return pmf[0..K] for Poisson(λ) in a numerically stable way."""
        if lam <= 0:
            pmf = np.zeros(K+1, dtype=float); pmf[0] = 1.0
            return pmf
        k = np.arange(K+1, dtype=float)
        logpmf = -lam + k * np.log(lam) - np.vectorize(lgamma)(k + 1.0)
        pmf = np.exp(logpmf)
        s = pmf.sum()
        if s > 0:
            pmf /= s
        return pmf

    weeks        = list(weeks)
    lambdas      = np.asarray(lambdas, dtype=float)
    observations = np.asarray(observations, dtype=int)
    print(observations)
    lowers       = np.asarray(lowers, dtype=int)

    n = len(weeks)
    ncols = int(ncols)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    for i, (wk, lam, obs, a) in enumerate(zip(weeks, lambdas, observations, lowers)):
        ax = axes[i]
        a = int(a)

        # --- CDC bins left-closed, right-open, represented as inclusive integer pairs ---
        # small 5-wide blocks: [a+0,a+5) -> integers a..a+4, etc
        cdc_bins_i = [(start, start + 4) for start in range(a, a + 50, 5)]
        # wider blocks: [a+50,a+100), [a+100,a+150), [a+150,a+200), [a+200,a+250)
        cdc_bins_i += [
            (a + 50,  a + 99),
            (a + 100, a + 149),
            (a + 150, a + 199),
            (a + 200, a + 249),
        ]
        # overflow is handled separately: [a+250, +∞)

        def find_bin_i(x: int):
            """Return (lo, hi_inclusive) for integer x if it lies in a finite bin, else None."""
            for (lo, hi) in cdc_bins_i:
                if lo <= x <= hi:
                    return (lo, hi)
            return None  # -> overflow if x >= a+250

        def bin_label_i(b):
            """Pretty label for right-open interval."""
            lo, hi = b
            return f"[{lo},{hi+1})"

        # ---- Full (non-truncated) pmf on 0..K ----
        sd = np.sqrt(max(lam, 1e-12))
        pad = max(2, int(np.ceil(0.5 * sd)))
        K_vis_hi = int(np.ceil(max(lam + spread * sd, obs, a + 250, a + spread * sd))) + pad
        K = max(int(kmax), K_vis_hi)
        pmf_full = poisson_pmf_vector(float(lam), K)

        # ---- Left-truncate for plotting and for scoring (X >= a) ----
        a_clip = max(0, a)
        S = pmf_full[a_clip:].sum()
        if S <= 0:
            pmf_trunc = np.zeros_like(pmf_full); pmf_trunc[a_clip] = 1.0
        else:
            pmf_trunc = np.zeros_like(pmf_full)
            pmf_trunc[a_clip:] = pmf_full[a_clip:] / S  # conditional on X >= a

        # ---- Visible integer support for plotting ----
        lo = max(a_clip, int(np.floor(lam - spread * sd)) - pad); lo = max(lo, 0)
        hi = min(K, int(np.ceil(lam + spread * sd)) + pad)
        lo = min(lo, obs); hi = max(hi, obs)

        k = np.arange(lo, hi + 1, dtype=int)
        ax.plot(k, pmf_trunc[lo:hi+1], '-o', linewidth=2, markersize=5, label='Poisson PMF')

        # Observation & prediction markers
        ax.axvline(obs, linestyle='-', linewidth=3, color='red',   label=f'Observed = {obs}')
        ax.axvline(lam, linestyle='-', linewidth=3, color='black', label=f'Prediction = {int(np.round(lam))}')

        # =======================
        # Q25–Q90 cues (unchanged)
        # =======================
        cdf_trunc = np.cumsum(pmf_trunc)
        def q_from_pmf(cdf, q):
            return int(np.searchsorted(cdf, q, side='left'))
        q25 = q_from_pmf(cdf_trunc, 0.01)
        q75 = q_from_pmf(cdf_trunc, 0.90)
        ax.axvline(q25, color='tab:purple', linestyle='--', linewidth=2, label='')
        ax.axvline(q75, color='tab:purple', linestyle='--', linewidth=2, label='Q90')
        y_box = 0.92 * np.max(pmf_trunc[lo:hi+1]) if hi >= lo else 0.0
        ax.hlines(y_box, q25, q75, colors='tab:purple', linewidth=3)
        ax.vlines([q25, q75], [y_box*0.96, y_box*0.96], [y_box*1.04, y_box*1.04],
                  colors='tab:purple', linewidth=3)

        # ---- Shade observed CDC bin & compute log score (logic unchanged) ----
        if obs >= a + 250:  # overflow bin [a+250, +∞)
            bin_name = f"[{a+250},∞)"
            shade_lo, shade_hi = max(a + 250, lo), hi
            if shade_lo <= shade_hi:
                ax.axvspan(shade_lo, shade_hi, color='green', alpha=0.5, label=f'Obs bin {bin_name}')
            P_bin = pmf_trunc[a + 250:].sum()
        else:
            this_bin = find_bin_i(int(obs))
            bin_name = bin_label_i(this_bin) if this_bin else "out of range"
            if this_bin:
                blo, bhi = this_bin  # inclusive hi
                shade_lo = max(blo, lo, a_clip); shade_hi = min(bhi, hi)
                if shade_lo <= shade_hi:
                    ax.axvspan(shade_lo, shade_hi, color='green', alpha=0.5, label=f'Obs bin {bin_name}')
                blo_eff = max(blo, a_clip); bhi_eff = min(bhi, K)
                P_bin = pmf_trunc[blo_eff:bhi_eff+1].sum()
            else:
                P_bin = 0.0

        # ---- Log score (unchanged) ----
        if P_bin > 0:
            log_score = np.log(P_bin)
            if log_score<-10:
                log_score=-10
            score_text = f"Log score: {log_score:.2f}"
        else:
            score_text = "Log score: -10 (out of range)"

        ax.text(0.98, 0.95, score_text, transform=ax.transAxes,
                ha='right', va='top', fontsize=legend_fs, color='tab:blue')

        # Cosmetics
        ax.set_title(rf"Week {wk} – Domain $[{a}, +\infty)$", fontsize=title_fs)
        ax.set_xlabel("Number of cumulative cases", fontsize=label_fs)
        ax.set_ylabel("PMF", fontsize=label_fs)
        ax.tick_params(axis='both', labelsize=tick_fs)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=legend_fs, loc='center right')
        ax.grid(alpha=0.25, linestyle=':')

    # Hide extras if any
    for j in range(i + 1, nrows * ncols):
        axes[j].axis('off')

    fig.suptitle("Logarithmic Score for Classical Point Prediction",
                  fontsize=title_fs + 2, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('EXp-cencored.pdf', format='pdf', bbox_inches='tight')
    plt.show()







startingpoint=25
#used_week_number=10
Control=0
a=14
k=2
remove_zeros=0
file_path = 'Bngladesh2024.csv'  # Replace with your actual file path
data = list(get_cases_vector(file_path, 'F2223'))
ref_data = list(get_cases_vector(file_path, 'F2223'))
for used_week_number in range(a,a+1):
    print("week = ",startingpoint+used_week_number)
    




    

    
    y=data[startingpoint:startingpoint+used_week_number]
    print("indices", startingpoint,":",startingpoint+used_week_number-1)
    print("data in use",y)
    x=np.cumsum(y)
    # if len(y)>4:
    #T = []
    #     for k in range(2, 4):
    yy = data[startingpoint:startingpoint+used_week_number]
    #print(yy)
    xx = np.cumsum(yy)
    yy = moving_average(yy, window_size=k)

    A, L = Parabola1(xx, yy)
    print("L,K= ",L,k)
    m, d = logidticpython(xx, L)
    #L=39
    
    
    #print(f"k={k}, L={L}")

    erro = drawlogistic_error(yy, m, d, L, startingpoint, used_week_number, ref_data)
    #T.append((k, erro, A, L, m, d))
    
        
        # #print("Errors by k (before filtering):", T)
        
        # # filter to only k=2,3 and L > 0
        # subset = [t for t in T if t[0] in (1, 3) and t[3] > 0]
        
        # if not subset:
        #     raise RuntimeError("No valid k=2 or k=3 with positive L found")
        
        # best_result = min(subset, key=lambda t: t[1])
        # k, best_error, A, L, m, d = best_result
        
        
        # print(f"Best k (from 2 or 3, L>0) = {k} with error = {best_error}")
        # print(f"Parabola params: A = {A}, L = {L}")
        # # print(f"Logistic params: m = {m}, d = {d}")

        
        # if L<Control:
        #     L=Control
        #     print("week",used_week_number+startingpoint,"yes, L =",L,Control)
        # Control=L
        
    parapoladrawing(A,L,xx,yy)

    
    # else:
    #     k=1
    #     y = data[startingpoint:startingpoint+used_week_number]
        
    #     yy = moving_average(y, window_size=k)
    #     x = np.cumsum(yy)
    #     print("y",y)
        
    #     A,L=Parabola1(x, yy)#,window_size=k)
    #     # print("A,L",A,L)
    #     m,d=logidticpython(x,L)
    #     # print("m,d",m,d)
    #     if L<Control:
    #         L=Control
    #         print("week",used_week_number+startingpoint,"yes, L =",L,Control)
    #     Control=L
        
    #     parapoladrawing(A,L,x,yy)
    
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
    plt.annotate('', xy=(0, arrow_y), xytext=(23, arrow_y), arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
    plt.text((0 + 23) / 2, arrow_text_y, 'Season 1', ha='center', va='top', fontsize=10, color='black')
    
    # 2nd segment
    plt.annotate(
        '', xy=(23, arrow_y), xytext=(71, arrow_y),
        arrowprops=dict(arrowstyle='<->', color='black', lw=1.5)
    )
    plt.text((23 + 71) / 2, arrow_text_y, 'Season 2', ha='center', va='top', fontsize=10, color='black')
    
    # 3rd segment
    plt.annotate(
        '', xy=(71, arrow_y), xytext=(71+17, arrow_y),
        arrowprops=dict(arrowstyle='<->', color='black', lw=1.5)
    )
    plt.text((71 + 87) / 2, arrow_text_y, 'Season 3', ha='center', va='top', fontsize=10, color='black')
    
    #plt.ylim(-10, 10)  # extend bottom margin for arrows
    
    # 4th segment
    plt.annotate(
        '', xy=(87, arrow_y), xytext=(105, arrow_y),
        arrowprops=dict(arrowstyle='<->', color='black', lw=1.5)
    )
    plt.text((87 + 105) / 2, arrow_text_y, 'Season 4', ha='center', va='top', fontsize=10, color='black')
    
    plt.gca().yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    
    plt.show()
    
    
    
    
    
    
    
    
    
    
    
    
    
    weeks, Cumulative_predictions, cumulative_observation,limitation,newcase_observation,rate=drawlogistic(y,m,d,L,startingpoint,used_week_number,ref_data,title_fontsize=22,label_fontsize=22,tick_fontsize=22,legend_fontsize=22)
    
    
    
    
    
    plot_poisson_forecasts(weeks, Cumulative_predictions,cumulative_observation, limitation,
                                ncols=2, figsize=(19, 12),
                                title_fs=20, label_fs=20, tick_fs=20, legend_fs=20,
                                spread=4)
    
    
    
    # plot_poisson_new_cases(weeks,Cumulative_predictions,rate, newcase_observation,
    #                             ncols=2, figsize=(12, 6),
    #                             title_fs=14, label_fs=12, tick_fs=11, legend_fs=11,
    #                             spread=4, kmax=400)











































# def _poisson_pmf_vec(lam, K):
#     """Return Poisson(λ) pmf for k=0..K using log/γ for numerical stability."""
#     lam = float(lam)
#     if lam <= 0:
#         pmf = np.zeros(K+1, dtype=float)
#         pmf[0] = 1.0
#         return pmf
#     k = np.arange(K+1, dtype=float)
#     # log pmf = -λ + k log λ - log(k!)
#     logpmf = -lam + k * np.log(lam) - np.vectorize(lgamma)(k + 1.0)
#     pmf = np.exp(logpmf)
#     s = pmf.sum()
#     if s > 0:
#         pmf /= s
#     return pmf


# def plot_poisson_new_cases(weeks, lambdas, cumulative_observations, newcase_observations,
#                            ncols=2, figsize=(12, 6),
#                            title_fs=14, label_fs=12, tick_fs=11, legend_fs=11,
#                            spread=4, kmax=400):
#     """
#     Plot Poisson PMFs for *new cases* where the mean is:
#         new_cases_lambda[i] = max(lambdas[i] - cumulative_observations[i], 0)

#     A vertical red line marks newcase_observations[i] for each subplot.

#     Returns
#     -------
#     np.ndarray
#         The array of new_cases_lambdas used for the PMFs.
#     """

#     # ---- validate & coerce ----
#     weeks = list(weeks)
#     lambdas = np.asarray(lambdas, dtype=float)
#     cum_obs = np.asarray(cumulative_observations, dtype=float)
#     new_obs = np.asarray(newcase_observations, dtype=int)

#     if not (len(weeks) == len(lambdas) == len(cum_obs) == len(new_obs)):
#         raise ValueError("All inputs must have the same length.")

#     # new-cases Poisson means
#     new_means = np.ceil(np.maximum(0.0, lambdas - cum_obs))

#     def poisson_pmf_0K(lam, K):
#         """Return pmf[0..K] for Poisson(λ) (stable via log & lgamma)."""
#         if lam <= 0:
#             pmf = np.zeros(K + 1, float)
#             pmf[0] = 1.0
#             return pmf
#         k = np.arange(K + 1, dtype=float)
#         logpmf = -lam + k * np.log(lam) - np.vectorize(lgamma)(k + 1.0)
#         pmf = np.exp(logpmf)
#         s = pmf.sum()
#         if s > 0:
#             pmf /= s
#         return pmf

#     n = len(weeks)
#     ncols = int(ncols)
#     nrows = int(np.ceil(n / ncols))

#     fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
#     axes = axes.ravel()

#     for i, (wk, lam_nc, obs_nc) in enumerate(zip(weeks, new_means, new_obs)):
#         ax = axes[i]

#         # Full pmf on 0..K
#         sd = np.sqrt(max(lam_nc, 1e-12))
#         # Visible range around λ (ensure obs is included); a little padding
#         pad = max(2, int(np.ceil(0.5 * sd)))
#         K_vis_hi = int(np.ceil(max(lam_nc + spread * sd, obs_nc))) + pad
#         K = max(int(kmax), K_vis_hi)
#         pmf = poisson_pmf_0K(float(lam_nc), K)

#         lo = max(0, int(np.floor(lam_nc - spread * sd)) - pad)
#         hi = min(K, int(np.ceil(lam_nc + spread * sd)) + pad)
#         lo = min(lo, int(obs_nc))
#         hi = max(hi, int(obs_nc))

#         k = np.arange(lo, hi + 1, dtype=int)
#         ax.plot(k, pmf[lo:hi+1], '-o', linewidth=2, markersize=5, label='Poisson PMF (new cases)')

#         # Observation (new cases) as vertical line
#         ax.axvline(int(obs_nc), linestyle='-', linewidth=2, color='red',
#                    label=f'Observed new = {int(obs_nc)}')

#         # Mean (λ for new cases)
#         ax.axvline(lam_nc, linestyle=':', linewidth=3, color='black',
#                    label=f'λ (new) = {lam_nc:.1f}')

#         ax.set_title(f"Week {wk} — New cases PMF", fontsize=title_fs)
#         ax.set_xlabel("New cases", fontsize=label_fs)
#         ax.set_ylabel("PMF", fontsize=label_fs)
#         ax.tick_params(axis='both', labelsize=tick_fs)
#         ax.xaxis.set_major_locator(MaxNLocator(integer=True))
#         ax.legend(frameon=False, fontsize=legend_fs, loc='upper right')
#         ax.grid(alpha=0.25, linestyle=':')

#     # Hide any extra axes
#     for j in range(i + 1, nrows * ncols):
#         axes[j].axis('off')

#     fig.suptitle("Poisson PMFs for New Cases (per week)", fontsize=title_fs + 2, y=0.98)
#     fig.tight_layout(rect=[0, 0, 1, 0.96])
#     plt.show()

#     return new_means