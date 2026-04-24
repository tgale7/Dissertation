import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

# -----------------------------
# Shared model + utilities
# -----------------------------

Z = np.array([[1.0, 0.0, 0.0]])  # observe price only
C_zeta = 1e-4                    # observation noise variance
dt = 1.0                         # daily spacing

def build_mats(params, dt):
    k, beta, a, b, lam, sigma1, sigma2 = params

    A = np.array([
        [-k,        beta,          k     ],
        [-lam * k,  lam*(beta-1),  lam*k ],
        [ 0.0,      0.0,           0.0   ],
    ], dtype=float)

    Phi = np.eye(3) + A * dt

    # process noise for [price, momentum]
    Q_2x2 = np.array([
        [sigma1**2,              lam * sigma1**2],
        [lam * sigma1**2, lam**2 * sigma1**2 + sigma2**2]
    ], dtype=float)

    Q = np.zeros((3, 3), dtype=float)
    Q[:2, :2] = Q_2x2 * dt
    Q[2, 2] = 1e-8 * dt  # small process noise for v, adjust if you want wider CIs

    return Phi, Q

def kalman_log_likelihood(params, y):
    k, beta, a, b, lam, sigma1, sigma2 = params

    # basic parameter validity
    if any(p <= 0 for p in [k, lam, sigma1, sigma2]):
        return 1e6

    Phi, Q = build_mats(params, dt)

    # state = [price, momentum, value]
    x = np.array([float(y[0]), 0.0, a], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])
    logL = 0.0

    for i in range(1, len(y)):
        # Predict
        x_pred = Phi @ x + np.array([0, 0, b * dt])
        P_pred = Phi @ P @ Phi.T + Q

        # Update
        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + C_zeta
        if not np.isfinite(S) or S <= 0:
            return 1e6

        innov = y[i] - y_pred
        K = (P_pred @ Z.T / S).flatten()

        x = x_pred + K * innov
        P = (np.eye(3) - K[:, None] @ Z) @ P_pred

        logL += -0.5 * (np.log(S) + (innov**2) / S + np.log(2 * np.pi))

    return -float(logL)

def run_kalman(params, y):
    """Return filtered means and covariances over time."""
    Phi, Q = build_mats(params, dt)
    k, beta, a, b, lam, sigma1, sigma2 = params

    n_steps = len(y)
    x = np.array([float(y[0]), 0.0, a], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])

    x_filt = np.zeros((n_steps, 3), dtype=float)
    P_filt = np.zeros((n_steps, 3, 3), dtype=float)
    x_filt[0] = x
    P_filt[0] = P

    for i in range(1, n_steps):
        # Predict
        x_pred = Phi @ x + np.array([0, 0, b * dt])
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

def plot_results(time, y, x_filt, P_filt, title_prefix=""):
    v_mean = x_filt[:, 2]
    v_std = np.sqrt(np.maximum(P_filt[:, 2, 2], 0.0))
    ci_low = v_mean - 1.96 * v_std
    ci_high = v_mean + 1.96 * v_std

    plt.figure(figsize=(10, 6))
    plt.plot(time, y, label='Observed log-price', color='black')
    plt.plot(time, v_mean, label='Estimated v(t) = a + b t', linestyle=':', color='red')
    plt.fill_between(time, ci_low, ci_high, alpha=0.2, label='95% CI for v(t)')
    plt.xlabel('Time')
    plt.ylabel('Log-price / Value')
    plt.title(f'{title_prefix}Kalman Filter with Linear Value v(t) + 95% CI')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(time, x_filt[:, 1], label='Estimated Momentum m(t)', color='blue')
    plt.axhline(0.0, color='gray', linewidth=0.8)
    plt.xlabel('Time')
    plt.ylabel('Momentum')
    plt.title(f'{title_prefix}Estimated Momentum Over Time')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def fit_and_plot_for_ticker(ticker, initial_guess, bounds, title_prefix=""):
    # Download + prep data
    data = yf.download(ticker, period="5y")
    y = np.log(data['Close'].dropna().values)
    n_steps = len(y)
    time = np.arange(n_steps) * dt

    # Fit
    obj = lambda p: kalman_log_likelihood(p, y)
    res = minimize(obj, initial_guess, bounds=bounds, method='L-BFGS-B')
    params_est = res.x
    for name, val in zip(['k','beta','a','b','lambda','sigma1','sigma2'], params_est):
        print(f"{ticker} — {name} = {val:.10f}")

    # Filter + plot (with CI)
    x_filt, P_filt = run_kalman(params_est, y)
    plot_results(time, y, x_filt, P_filt, title_prefix=title_prefix)
'''
# -----------------------------
# SPY
# -----------------------------
fit_and_plot_for_ticker(
    "SPY",
    initial_guess=[0.005, 0.1, 0.0, 0.0, 0.05, 0.001, 0.001],  # a is reset in bounds below anyway
    bounds=[
        (0.001, 0.015),    # k
        (1e-8, 1.0),       # beta
        (-50, 50),         # a (will be clamped effectively by log-price range)
        (-0.01, 0.01),     # b
        (0.01, 0.9),       # lambda
        (1e-8, 0.9),       # sigma1
        (1e-10, 0.9),      # sigma2
    ],
    title_prefix="SPY — "
)
'''

'''
# -----------------------------
# BTC
# -----------------------------
fit_and_plot_for_ticker(
    "BTC-USD",
    initial_guess=[0.005, 0.1, 0.0, 0.0, 0.05, 0.001, 0.001],
    bounds=[
        (0.001, 0.009),   # k
        (1e-8, 1.0),      # beta
        (-50, 50),        # a
        (-0.01, 0.01),    # b
        (0.01, 0.9),      # lambda
        (1e-8, 0.05),     # sigma1
        (1e-8, 1.0),      # sigma2
    ],
    title_prefix="BTC — "
)
'''
# -----------------------------
# (Optional) Uncomment any of the below to run those too, now with CIs
# -----------------------------
'''
# # GLD
fit_and_plot_for_ticker(
     "GLD",
     initial_guess=[0.05, 0.1, 5.25, 0.0, 0.05, 0.001, 0.001],
     bounds=[
         (0.005, 0.1),  # k
         (1e-8, 1.0),     # beta
         (-50, 50),       # a
         (-0.01, 0.01),   # b
         (0.01, 0.9),    # lambda
         (1e-8, 0.05),    # sigma1
         (1e-8, 0.9),    # sigma2
     ],
     title_prefix="GLD — "
 )
'''
'''
 # OIL (Crude futures front)
fit_and_plot_for_ticker(
     "CL=F",
     initial_guess=[0.005, 0.1, 3.6, 0.0, 0.05, 0.001, 0.001],
     bounds=[
         (0.001, 0.05),   # k
         (1e-8, 1.0),     # beta
         (-50, 50),       # a
         (-0.01, 0.01),   # b
         (0.001, 0.5),     # lambda
         (1e-8, 0.05),    # sigma1
         (1e-8, 0.05),    # sigma2
     ],
     title_prefix="OIL — "
)
'''

 # FX (EURUSD)
fit_and_plot_for_ticker(
     "EUR=X",
     initial_guess=[0.06, 0.1, -0.2, 0.0, 0.05, 0.01, 0.01],
     bounds=[
         (0.005, 0.2),  # k
         (1e-8, 1.0),     # beta
         (-50, 50),       # a
         (-0.01, 0.01),   # b
         (0.001, 1.0),     # lambda
         (1e-8, 0.9),     # sigma1
         (1e-8, 0.9),     # sigma2
     ],
     title_prefix="EURUSD — "
 )
'''
# # AAPL
fit_and_plot_for_ticker(
    "AAPL",
    initial_guess=[0.005, 0.1, 0.0, 0.0, 0.05, 0.001, 0.001],
     bounds=[
         (0.0001, 1.0),   # k
         (1e-8, 1.0),     # beta
         (-50, 50),       # a
         (-0.01, 0.01),   # b
         (0.01, 1.0),     # lambda
         (1e-8, 0.05),    # sigma1
         (1e-8, 0.09),    # sigma2
     ],
     title_prefix="AAPL — "
 )
'''