import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

# ---------------------------------------
# Shared model settings
# ---------------------------------------
dt = 1.0                                 # daily spacing
Z = np.array([[1.0, 0.0, 0.0]])          # observe price only
C_zeta = 1e-4                            # observation noise variance

# ---------------------------------------
# State-space model utilities
# ---------------------------------------
def build_mats(params, dt):
    """
    params = [k, beta, v_param, lam, sigma1, sigma2]
    State x = [price, momentum, value]; value has near-constant dynamics.
    """
    k, beta, v_param, lam, sigma1, sigma2 = params

    A = np.array([
        [-k,        beta,          k     ],
        [-lam * k,  lam*(beta-1),  lam*k ],
        [ 0.0,      0.0,           0.0   ],
    ], dtype=float)

    Phi = np.eye(3) + A * dt

    # Process noise for [price, momentum]
    Q_2x2 = np.array([
        [sigma1**2,              lam * sigma1**2],
        [lam * sigma1**2, lam**2 * sigma1**2 + sigma2**2]
    ], dtype=float)

    Q = np.zeros((3, 3), dtype=float)
    Q[:2, :2] = Q_2x2 * dt
    Q[2, 2] = 1e-8 * dt  # small process noise for v; increase if you want wider CIs

    return Phi, Q

def kalman_log_likelihood(params, y, dt, Z, C_zeta):
    k, beta, v_param, lam, sigma1, sigma2 = params
    if any(p <= 0 for p in [k, lam, sigma1, sigma2]):  # basic sanity
        return 1e6

    Phi, Q = build_mats(params, dt)

    # state: [price, momentum, value]
    x = np.array([float(y[0]), 0.0, v_param], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])

    logL = 0.0
    n_steps = len(y)
    for i in range(1, n_steps):
        # Predict
        x_pred = Phi @ x
        P_pred = Phi @ P @ Phi.T + Q

        # Update
        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + C_zeta
        if S <= 0 or not np.isfinite(S):
            return 1e6

        innov = y[i] - y_pred
        K = (P_pred @ Z.T / S).flatten()

        x = x_pred + K * innov
        P = (np.eye(3) - K[:, None] @ Z) @ P_pred

        logL += -0.5 * (np.log(S) + (innov**2) / S + np.log(2 * np.pi))

    return -float(logL)

def run_kalman(params, y, dt, Z, C_zeta):
    """Run the Kalman filter and return (x_filt, P_filt) over time."""
    Phi, Q = build_mats(params, dt)
    k, beta, v_param, lam, sigma1, sigma2 = params

    n_steps = len(y)
    x = np.array([float(y[0]), 0.0, v_param], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])

    x_filt = np.zeros((n_steps, 3), dtype=float)
    P_filt = np.zeros((n_steps, 3, 3), dtype=float)

    x_filt[0] = x
    P_filt[0] = P

    for i in range(1, n_steps):
        # Predict
        x_pred = Phi @ x
        P_pred = Phi @ P @ Phi.T + Q

        # Update
        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + C_zeta
        innov = y[i] - y_pred
        K = (P_pred @ Z.T / S).flatten()

        x = x_pred + K * innov
        P = (np.eye(3) - K[:, None] @ Z) @ P_pred

        x_filt[i] = x
        P_filt[i] = P

    return x_filt, P_filt

def plot_with_final_ci(time, y, x_filt, P_filt, title_prefix=""):
    """
    Price plot: only the FINAL v (horizontal line) and a SINGLE 95% CI band
    computed from the final covariance. No time-varying v(t) plot.
    """
    v_final = x_filt[-1, 2]
    v_std_final = float(np.sqrt(max(P_filt[-1, 2, 2], 0.0)))
    ci_low = v_final - 1.96 * v_std_final
    ci_high = v_final + 1.96 * v_std_final

    # Price + final v and final CI only
    plt.figure(figsize=(10, 6))
    plt.plot(time, y, label='Observed log-price', color='black')
    plt.axhline(v_final, linestyle=':', color='red', label='Final inferred v')
    plt.fill_between(time, ci_low, ci_high, alpha=0.2, label='95% CI (final v)')
    plt.xlabel('Time')
    plt.ylabel('Log-price')
    plt.title(f'{title_prefix}Latent Value — Final Estimate and 95% CI')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Momentum over time (unchanged)
    plt.figure(figsize=(10, 4))
    plt.plot(time, x_filt[:, 1], label='Filtered Momentum', color='blue')
    plt.axhline(0.0, color='gray', linewidth=0.8)
    plt.xlabel('Time')
    plt.ylabel('Momentum')
    plt.title(f'{title_prefix}Filtered Momentum Estimate over Time')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Print the numeric summary
    print(f"{title_prefix}Final v = {v_final:.6f}; 95% CI = [{ci_low:.6f}, {ci_high:.6f}] (± {1.96*v_std_final:.6f})")

def fit_and_plot(ticker, period, initial_guess, bounds, title_prefix=""):
    # Download data
    data = yf.download(ticker, period=period)
    y = np.log(data['Close'].dropna().values)
    n_steps = len(y)
    time = np.arange(n_steps) * dt

    # Fit
    obj = lambda p: kalman_log_likelihood(p, y, dt, Z, C_zeta)
    res = minimize(obj, initial_guess, bounds=bounds, method='L-BFGS-B')
    params_est = res.x
    param_names = ['k', 'beta', 'v', 'lambda', 'sigma1', 'sigma2']
    print(f"\n=== {ticker} ({period}) ===")
    for name, val in zip(param_names, params_est):
        print(f"{name} = {val:.10f}")

    # Filter + plot (final v + final CI)
    x_filt, P_filt = run_kalman(params_est, y, dt, Z, C_zeta)
    plot_with_final_ci(time, y, x_filt, P_filt, title_prefix=title_prefix)

# ---------------------------------------
# Run for all requested assets (all active)
# ---------------------------------------

# SPY (5y)
fit_and_plot(
    ticker="SPY",
    period="5y",
    initial_guess=[0.05, 0.1, 6.4, 0.1, 0.005, 0.005],
    bounds=[
        (0.0005, 0.9),  # k
        (1e-8, 1.0),   # beta
        (6.2, 6.8),        # v_param
        (0.02, 0.9),   # lam
        (1e-8, 0.1),  # sigma1
        (1e-8, 0.1),  # sigma2
    ],
    title_prefix="SPY — "
)

'''
# GLD (5y)
fit_and_plot(
    ticker="GLD",
    period="5y",
    initial_guess=[0.005, 0.1, 5.0, 0.05, 0.001, 0.001],
    bounds=[
        (0.0005, 1),   # k
        (1e-8, 1.0),   # beta
        (4, 8),        # v_param
        (0.05, 1),     # lam
        (1e-8, 1),     # sigma1
        (1e-8, 1),     # sigma2
    ],
    title_prefix="GLD — "
)
'''
'''
# BTC-USD (5y)
fit_and_plot(
    ticker="BTC-USD",
    period="5y",
    initial_guess=[0.005, 0.1, 10.0, 0.05, 0.001, 0.001],
    bounds=[
        (0.0009, 1),   # k
        (1e-8, 1.0),   # beta
        (9, 12),       # v_param
        (0.05, 1),     # lam
        (1e-8, 1),     # sigma1
        (1e-8, 1),     # sigma2
    ],
    title_prefix="BTC — "
)
'''
'''
# Crude Oil front (CL=F) (5y)
fit_and_plot(
    ticker="CL=F",
    period="5y",
    initial_guess=[0.005, 0.1, 4.2, 0.05, 0.001, 0.001],
    bounds=[
        (0.0009, 1),   # k
        (1e-8, 1.0),   # beta
        (4, 5),        # v_param
        (0.05, 5),     # lam
        (1e-8, 1),     # sigma1
        (1e-8, 1),     # sigma2
    ],
    title_prefix="OIL — "
)
'''
'''
# AAPL (5y)
fit_and_plot(
    ticker="AAPL",
    period="5y",
    initial_guess=[0.005, 0.1, 6.0, 0.05, 0.001, 0.001],
    bounds=[
        (0.0009, 1),   # k
        (1e-8, 1.0),   # beta
        (4.6, 8),      # v_param
        (0.05, 5),     # lam
        (1e-8, 1),     # sigma1
        (1e-8, 1),     # sigma2
    ],
    title_prefix="AAPL — "
)
'''
'''
# EURUSD (EUR=X) (5y)
fit_and_plot(
    ticker="EUR=X",
    period="5y",
    initial_guess=[0.005, 0.1, 0.0, 0.05, 0.001, 0.001],
    bounds=[
        (0.0005, 1),   # k
        (1e-8, 1.0),   # beta
        (-0.5, 0.5),   # v_param
        (0.05, 5),     # lam
        (1e-8, 1),        # sigma1
        (1e-8, 1),     # sigma2
    ],
    title_prefix="EURUSD — "
)
'''