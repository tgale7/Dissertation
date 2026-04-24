import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

# =========================================================
# Settings you might tweak
# =========================================================
USE_TWO_STAGE_OPT = True           # Nelder–Mead warm start then L-BFGS-B polish
N_PARTICLES_OBJ = 4000             # particles during optimization (objective eval)
N_PARTICLES_FILTER = 5000          # particles for final filtering pass / plotting
OBS_VAR = 1e-3                     # observation noise variance C_zeta (was 1e-4)
V_NOISE_SCALE = 1e-3               # scale for v-noise (alpha=2 ~ Gaussian), was 1e-8
SEED_CRN = 20250827                # seed for CRN
MAXITER_WARM = 250
MAXITER_POLISH = 120

# =========================================================
# Data (initial asset)
# =========================================================
SPY = yf.download("SPY", period="5y")
y_data = np.log(SPY['Close'].dropna().values).astype(float)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Observation model: observe price only (Gaussian obs noise)
Z = np.array([[1.0, 0.0, 0.0]], dtype=float)
C_zeta = OBS_VAR
LOG_NORM_CONST = -0.5 * np.log(2.0 * np.pi * C_zeta)

# =========================================================
# Utilities
# =========================================================
def weighted_quantile(values, weights, q):
    """Weighted quantile for q in [0,1] on 1D arrays."""
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        idx = int(np.clip(np.round(q*(len(v)-1)), 0, len(v)-1))
        return v[idx]
    cw /= cw[-1]
    return np.interp(q, cw, v)

# Symmetric alpha-stable transform (Chambers–Mallows–Muck, S0, beta=0)
def stable_from_UW(alpha, scale, U, W):
    """
    Deterministic transform to S_alpha(0, scale) symmetric alpha-stable,
    using given U ~ Uniform(-pi/2, pi/2), W ~ Exp(1).
    """
    a = alpha
    if np.isclose(a, 1.0):
        return scale * np.tan(U)
    numerator = np.sin(a * U)
    denom = (np.cos(U)) ** (1.0 / a)
    factor = (np.cos((1.0 - a) * U) / W) ** ((1.0 - a) / a)
    return scale * (numerator / denom) * factor

# CRN container: pre-draw U,W for each (t, particle) and resampling uniforms
class CRN:
    def __init__(self, N, n_steps, seed):
        rng = np.random.default_rng(seed)
        # For p- and m-noise
        self.U_p = rng.uniform(-np.pi/2, np.pi/2, size=(n_steps, N))
        self.W_p = rng.exponential(1.0, size=(n_steps, N))
        self.U_m = rng.uniform(-np.pi/2, np.pi/2, size=(n_steps, N))
        self.W_m = rng.exponential(1.0, size=(n_steps, N))
        # For v-noise (we'll use alpha=2 but keep same structure)
        self.U_v = rng.uniform(-np.pi/2, np.pi/2, size=(n_steps, N))
        self.W_v = rng.exponential(1.0, size=(n_steps, N))
        # Systematic resampling needs a single U in [0,1)
        self.u_sys = rng.random(size=n_steps)

# =========================================================
# Model matrices (linear dynamics)
# x = [price p, momentum m, value v]
# =========================================================
def build_phi(params, dt):
    k, beta_coef, a, b, lam, alpha_p, c_p, alpha_m, c_m = params
    A = np.array([
        [-k,        beta_coef,          k     ],
        [-lam * k,  lam*(beta_coef-1),  lam*k ],
        [ 0.0,      0.0,                0.0   ],
    ], dtype=float)
    Phi = np.eye(3) + A * dt
    u = np.array([0.0, 0.0, b * dt], dtype=float)  # deterministic drift for v
    return Phi, u

# =========================================================
# Systematic resampling with CRN
# =========================================================
def systematic_resample(weights, u01):
    N = len(weights)
    positions = (u01 + np.arange(N)) / N
    cumulative_sum = np.cumsum(weights)
    idx = np.zeros(N, dtype=int)
    i = j = 0
    while i < N:
        if positions[i] < cumulative_sum[j]:
            idx[i] = j
            i += 1
        else:
            j += 1
    return idx

# =========================================================
# Bootstrap Particle Filter with stable process noise + CRN
# Returns:
#   if return_bands=False: (loglik, means)
#   if return_bands=True : (loglik, means, (v_qlo, v_qhi))
# =========================================================
def particle_filter(params, N=1500, ess_threshold=0.5, crn=None,
                    return_means=True, return_bands=False):
    k, beta_coef, a, b, lam, alpha_p, c_p, alpha_m, c_m = params

    # Parameter checks
    if not (0.0 < k and 0.0 < lam and 0.5 < alpha_p <= 2.0 and 0.5 < alpha_m <= 2.0 and c_p > 0.0 and c_m > 0.0):
        return -np.inf, None if not return_bands else (-np.inf, None, (None, None))

    # Ensure CRN sized appropriately
    if crn is None or crn.U_p.shape != (n_steps, N):
        crn = CRN(N, n_steps, seed=SEED_CRN)

    Phi, u = build_phi(params, dt)

    # Init particles at t0
    X = np.zeros((N, 3), dtype=float)
    X[:, 0] = float(y_data[0])
    X[:, 1] = 0.0
    X[:, 2] = a

    loglik = 0.0

    # Means container
    if return_means:
        means = np.zeros((n_steps, 3), dtype=float)
        means[0] = X.mean(axis=0)
    else:
        means = None

    # 95% band containers
    if return_bands:
        v_qlo = np.full(n_steps, np.nan)
        v_qhi = np.full(n_steps, np.nan)
        v0 = X[:, 2]
        w0 = np.full(N, 1.0 / N)
        v_qlo[0] = weighted_quantile(v0, w0, 0.025)
        v_qhi[0] = weighted_quantile(v0, w0, 0.975)
    else:
        v_qlo = v_qhi = None

    # dt-scaled stable increments
    scale_p_dt = c_p * (dt ** (1.0 / alpha_p))
    scale_m_dt = c_m * (dt ** (1.0 / alpha_m))
    scale_v_dt = V_NOISE_SCALE * (dt ** 0.5)  # alpha=2 scaling

    for t in range(1, n_steps):
        # Process noise via CRN
        eps_p = stable_from_UW(alpha_p, scale_p_dt, crn.U_p[t], crn.W_p[t])
        eps_m = stable_from_UW(alpha_m, scale_m_dt, crn.U_m[t], crn.W_m[t])
        eps_v = stable_from_UW(2.0,      scale_v_dt, crn.U_v[t], crn.W_v[t])

        # Propagate
        X = (X @ Phi.T) + u
        X[:, 0] += eps_p
        X[:, 1] += eps_m
        X[:, 2] += eps_v

        # Weights from Gaussian observation on price
        y = y_data[t]
        y_pred = X[:, 0]
        innov = y - y_pred
        logw = LOG_NORM_CONST - 0.5 * (innov * innov) / C_zeta

        # log-sum-exp
        m = np.max(logw)
        w = np.exp(logw - m)
        w_sum = np.sum(w)
        loglik += m + np.log(w_sum) - np.log(N)

        # Normalize
        w_norm = w / (w_sum + 1e-300)

        # Moments before resampling
        if return_means:
            means[t] = (w_norm[:, None] * X).sum(axis=0)
        if return_bands:
            v_t = X[:, 2]
            v_qlo[t] = weighted_quantile(v_t, w_norm, 0.025)
            v_qhi[t] = weighted_quantile(v_t, w_norm, 0.975)

        # Resample if ESS low
        ess = 1.0 / np.sum(w_norm * w_norm)
        if ess < ess_threshold * N:
            idx = systematic_resample(w_norm, crn.u_sys[t])
            X = X[idx]

    if return_bands:
        return loglik, means, (v_qlo, v_qhi)
    else:
        return loglik, means

# =========================================================
# Objective for optimizer: minimize negative log-likelihood from PF (with CRN)
# =========================================================
def neg_pf_loglik(params, N_particles=N_PARTICLES_OBJ, crn=None):
    k, beta_coef, a, b, lam, alpha_p, c_p, alpha_m, c_m = params

    # Cheap sanity checks
    if any(np.isnan(params)) or any(np.isinf(params)):
        return 1e6

    # Soft constraints (identifiability early on)
    if not (0.0 < k < 0.5 and 0.0 < lam < 2.0 and -1.0 < b < 1.0
            and 0.5 < alpha_p <= 2.0 and 0.5 < alpha_m <= 2.0
            and 0.0 < c_p < 1.0 and 0.0 < c_m < 1.0):
        return 1e6

    ll, _ = particle_filter(params, N=N_particles, ess_threshold=0.5, crn=crn, return_means=False)
    if not np.isfinite(ll):
        return 1e6
    return -float(ll)

# =========================================================
# Initial guess and bounds (adjusted)
# =========================================================
a0 = float(y_data[0])
initial_guess = np.array([
    0.05,     # k  (start higher so v matters)
    0.10,     # beta (coefficient in state matrix)
    a0,       # a (initial value level)
    0.0,      # b (value drift)
    0.10,     # lambda
    1.95,     # alpha_p  (start near Gaussian for identifiability)
    0.01,     # c_p
    1.95,     # alpha_m
    0.01,     # c_m
], dtype=float)

bounds = [
    (1e-4, 0.5),                         # k
    (1e-8, 1.0),                         # beta
    (float(np.min(y_data)), float(np.max(y_data))),  # a
    (-0.05, 0.05),                       # b
    (1e-3, 1.0),                         # lambda
    (1.8, 2.0),                          # alpha_p (temporarily near Gaussian)
    (1e-6, 0.05),                        # c_p
    (1.8, 2.0),                          # alpha_m
    (1e-6, 0.05),                        # c_m
]

param_names = ['k', 'beta', 'a', 'b', 'lambda', 'alpha_p', 'c_p', 'alpha_m', 'c_m']

# =========================================================
# Optimization with CRN (two-stage optional)
# =========================================================
crn_obj = CRN(N_PARTICLES_OBJ, n_steps, SEED_CRN)

if USE_TWO_STAGE_OPT:
    res_warm = minimize(
        lambda th: neg_pf_loglik(th, N_particles=N_PARTICLES_OBJ, crn=crn_obj),
        x0=initial_guess,
        method="Nelder-Mead",
        options=dict(maxiter=MAXITER_WARM, xatol=1e-3, fatol=1e-3)
    )
    x0_polish = res_warm.x
else:
    x0_polish = initial_guess

res = minimize(
    lambda th: neg_pf_loglik(th, N_particles=N_PARTICLES_OBJ, crn=crn_obj),
    x0=x0_polish,
    method="L-BFGS-B",
    bounds=bounds,
    options=dict(maxiter=MAXITER_POLISH, ftol=1e-3)
)

params_est = res.x
print("\n=== SPY (5y) parameter estimates ===")
for name, val in zip(param_names, params_est):
    print(f"{name:>8s} = {val:.8f}")

# =========================================================
# Filtering pass for plotting (95% grey band, lines on top)
# =========================================================
crn_filt = CRN(N_PARTICLES_FILTER, n_steps, SEED_CRN)
out = particle_filter(params_est, N=N_PARTICLES_FILTER, ess_threshold=0.5,
                      crn=crn_filt, return_means=True, return_bands=True)
_, filt_means, (v_qlo, v_qhi) = out
time = np.arange(n_steps) * dt

plt.figure(figsize=(10, 6))
# Draw band first (grey), then lines on top
plt.fill_between(time, v_qlo, v_qhi, color='0.8', alpha=0.6,
                 label='v(t) 95% band', zorder=1)
plt.plot(time, y_data, label='Observed log-price', linewidth=1.5, zorder=3)
plt.plot(time, filt_means[:, 2], linestyle=':', linewidth=2.0,
         label='Estimated v(t) (PF mean)', zorder=4)
plt.xlabel('Time (days)')
plt.ylabel('Log-price / Value')
plt.title('Particle Filter with α-stable Process Noise (95% band for v)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# Re-use on another asset (prints params, shows plot; no saving)
# =========================================================
def run_asset(ticker, period):
    global y_data, n_steps, LOG_NORM_CONST
    data = yf.download(ticker, period=period)
    y_series = np.log(data['Close'].dropna().values).astype(float)
    y_data = y_series
    n_steps = len(y_data)
    LOG_NORM_CONST = -0.5 * np.log(2.0 * np.pi * C_zeta)

    a0 = float(y_data[0])
    initial_guess = np.array([
        0.05,  # k  (start higher so v matters)
        0.10,  # beta (coefficient in state matrix)
        a0,  # a (initial value level)
        0.0,  # b (value drift)
        0.10,  # lambda
        1.95,  # alpha_p  (start near Gaussian for identifiability)
        0.01,  # c_p
        1.95,  # alpha_m
        0.01,  # c_m
    ], dtype=float)

    bounds = [
        (1e-4, 0.5),  # k
        (1e-8, 1.0),  # beta
        (float(np.min(y_data)), float(np.max(y_data))),  # a
        (-0.05, 0.05),  # b
        (1e-3, 1.0),  # lambda
        (1.5, 2.0),  # alpha_p (temporarily near Gaussian)
        (1e-6, 0.05),  # c_p
        (1.2, 2.0),  # alpha_m
        (1e-6, 0.05),  # c_m
    ]

    # CRNs sized to new length
    crn_obj_local = CRN(N_PARTICLES_OBJ, n_steps, SEED_CRN)
    crn_filt_local = CRN(N_PARTICLES_FILTER, n_steps, SEED_CRN)

    # Optimize
    if USE_TWO_STAGE_OPT:
        res_warm = minimize(
            lambda th: neg_pf_loglik(th, N_particles=N_PARTICLES_OBJ, crn=crn_obj_local),
            x0=initial_guess, method="Nelder-Mead",
            options=dict(maxiter=MAXITER_WARM, xatol=1e-3, fatol=1e-3)
        )
        x0_polish = res_warm.x
    else:
        x0_polish = initial_guess

    res_local = minimize(
        lambda th: neg_pf_loglik(th, N_particles=N_PARTICLES_OBJ, crn=crn_obj_local),
        x0=x0_polish, method="L-BFGS-B", bounds=bounds,
        options=dict(maxiter=MAXITER_POLISH, ftol=1e-3)
    )
    params_local = res_local.x

    print(f"\n=== {ticker} ({period}) parameter estimates ===")
    for name, val in zip(param_names, params_local):
        print(f"{name:>8s} = {val:.8f}")

    # Filter with 95% bands
    out = particle_filter(params_local, N=N_PARTICLES_FILTER, ess_threshold=0.5,
                          crn=crn_filt_local, return_means=True, return_bands=True)
    _, means_local, (v_lo, v_hi) = out
    t_local = np.arange(n_steps) * dt

    # Plot (no save)
    plt.figure(figsize=(10, 6))
    plt.fill_between(t_local, v_lo, v_hi, color='0.8', alpha=0.6,
                     label='v(t) 95% band', zorder=1)
    plt.plot(t_local, y_data, label=f'{ticker} log-price', linewidth=1.5, zorder=3)
    plt.plot(t_local, means_local[:, 2], linestyle=':', linewidth=2.0,
             label='Estimated v(t) (PF mean)', zorder=4)
    plt.xlabel('Time (days)')
    plt.ylabel('Log-price / Value')
    plt.title(f'{ticker} – PF with α-stable Noise (95% band for v)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Example usage (uncomment to test another asset):
run_asset("EUR=X", "5y")
# run_asset("TLT", "5y")
# run_asset("^GSPC", "10y")
# run_asset("QQQ", "5y")


