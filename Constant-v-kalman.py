import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize


######### SPY ##################

# Data
SPY = yf.download("SPY", period="10y")
y_data = np.log(SPY['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Observation model: observe price only
Z = np.array([[1.0, 0.0, 0.0]])
C_zeta = 1e-4  # obs noise variance


# Build system matrices
def build_mats(params, dt):
    k, beta, v_param, lam, sigma1, sigma2 = params

    A = np.array([
        [-k,        beta,          k     ],
        [-lam * k,  lam*(beta-1),  lam*k ],
        [ 0.0,      0.0,           0.0   ],
    ], dtype=float)

    Phi = np.eye(3) + A * dt

    Q_2x2 = np.array([
        [sigma1**2,              lam * sigma1**2],
        [lam * sigma1**2, lam**2 * sigma1**2 + sigma2**2]
    ], dtype=float)

    Q = np.zeros((3, 3), dtype=float)
    Q[:2, :2] = Q_2x2 * dt
    Q[2, 2] = 1e-8 * dt  # small noise trick for v

    return Phi, Q


# Kalman log-likelihood
def kalman_log_likelihood(params):
    k, beta, v_param, lam, sigma1, sigma2 = params

    # Basic parameter sanity
    if any(p <= 0 for p in [k, lam, sigma1, sigma2]):
        return 1e6

    Phi, Q = build_mats(params, dt)

    x = np.array([float(y_data[0]), 0.0, v_param], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])  # uncertainty

    logL = 0.0

    for i in range(1, n_steps):
        # Predict
        x_pred = Phi @ x
        P_pred = Phi @ P @ Phi.T + Q

        # Update
        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + C_zeta
        if S <= 0 or np.isnan(S):
            return 1e6

        innov = y_data[i] - y_pred
        K = (P_pred @ Z.T / S).flatten()  # shape (3,)

        x = x_pred + K * innov
        P = (np.eye(3) - K[:, None] @ Z) @ P_pred

        # Log-likelihood increment
        logL += -0.5 * (np.log(S) + (innov**2) / S + np.log(2 * np.pi))

    return -float(logL)

# Optimization
initial_guess = [0.005, 0.1, 6.3, 0.05, 0.0001, 0.0001]
bounds = [
    (1e-8, 0.02),  # k
    (1e-8, 1.0),      # beta
    (5, 8),       # v_param
    (0.02, 0.8),     # lam
    (1e-8, 0.01),     # sigma1
    (1e-8, 0.01),     # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')

params_est = res.x
param_names = ['k', 'beta', 'v', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.8f}")



# Filtering pass for plotting
def run_kalman(params):
    Phi, Q = build_mats(params, dt)
    k, beta, v_param, lam, sigma1, sigma2 = params

    x = np.array([float(y_data[0]), 0.0, v_param], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])

    x_filt = np.zeros((n_steps, 3), dtype=float)
    x_filt[0] = x

    for i in range(1, n_steps):
        # Predict
        x_pred = Phi @ x
        P_pred = Phi @ P @ Phi.T + Q

        # Update
        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + C_zeta
        innov = y_data[i] - y_pred
        K = (P_pred @ Z.T / S).flatten()

        x = x_pred + K * innov
        P = (np.eye(3) - K[:, None] @ Z) @ P_pred
        x_filt[i] = x

    # Return momentum & v track
    momentum_series = x_filt[:, 1]
    value_series = x_filt[:, 2]
    return momentum_series, value_series, x_filt


filtered_momentum, filtered_v_series, xs = run_kalman(params_est)
inferred_v = params_est[2]  # constant param value (also see filtered_v_series)

print("Estimated parameters (S&P500):", dict(zip(param_names, np.round(params_est, 4))))


# -------------------------------------------------------
# Plots
# -------------------------------------------------------
time = np.arange(n_steps) * dt

# Price + constant value
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.axhline(inferred_v, color='red', linestyle=':', label='Inferred value v')
plt.xlabel('Time')
plt.ylabel('Log-price')
plt.title('Kalman Filter Inference of Latent Value (S&P500)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Momentum
plt.figure(figsize=(10, 4))
plt.plot(time, filtered_momentum, label='Filtered Momentum (S&P500)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Filtered Momentum Estimate over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


'''

############ GLD #######################

# Data
GLD = yf.download("GLD", period="5y")
y_data = np.log(GLD['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, 5, 0.05, 0.001, 0.001]
bounds = [
    (0.0009, 1),  # k
    (1e-8, 1.0),      # beta
    (4, 8),       # v_param
    (0.05, 1),     # lam
    (1e-8, 1),     # sigma1
    (1e-8, 1),     # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')

params_est = res.x
param_names = ['k', 'beta', 'v', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

filtered_momentum, filtered_v_series, xs = run_kalman(params_est)
inferred_v = params_est[2]  # constant param value (also see filtered_v_series)

print("Estimated parameters (GLD):", dict(zip(param_names, np.round(params_est, 4))))


# -------------------------------------------------------
# Plots
# -------------------------------------------------------
time = np.arange(n_steps) * dt

# Price + constant value
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.axhline(inferred_v, color='red', linestyle=':', label='Inferred value v')
plt.xlabel('Time')
plt.ylabel('Log-price')
plt.title('Kalman Filter Inference of Latent Value (GLD)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Momentum
plt.figure(figsize=(10, 4))
plt.plot(time, filtered_momentum, label='Filtered Momentum (GLD)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Filtered Momentum Estimate over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

'''

'''
####### BTC ###############

# Data
BTC = yf.download("BTC-USD", period="5y")
y_data = np.log(BTC['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, 10, 0.05, 0.001, 0.001]
bounds = [
    (0.0009, 1),  # k
    (1e-8, 1.0),      # beta
    (9, 12),       # v_param
    (0.05, 1),     # lam
    (1e-8, 1),     # sigma1
    (1e-8, 1),     # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')

params_est = res.x
param_names = ['k', 'beta', 'v', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

filtered_momentum, filtered_v_series, xs = run_kalman(params_est)
inferred_v = params_est[2]  # constant param value (also see filtered_v_series)

print("Estimated parameters (GLD):", dict(zip(param_names, np.round(params_est, 4))))


# -------------------------------------------------------
# Plots
# -------------------------------------------------------
time = np.arange(n_steps) * dt

# Price + constant value
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.axhline(inferred_v, color='red', linestyle=':', label='Inferred value v')
plt.xlabel('Time')
plt.ylabel('Log-price')
plt.title('Kalman Filter Inference of Latent Value (GLD)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Momentum
plt.figure(figsize=(10, 4))
plt.plot(time, filtered_momentum, label='Filtered Momentum (GLD)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Filtered Momentum Estimate over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''

'''
######### OIL ###########

OIL = yf.download("CL=F", period="5y")
y_data = np.log(OIL['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, 4.2, 0.05, 0.001, 0.001]
bounds = [
    (0.0009, 1),  # k
    (1e-8, 1.0),      # beta
    (4, 5),       # v_param
    (0.05, 5),     # lam
    (1e-8, 1),     # sigma1
    (1e-8, 1),     # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')

params_est = res.x
param_names = ['k', 'beta', 'v', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

filtered_momentum, filtered_v_series, xs = run_kalman(params_est)
inferred_v = params_est[2]  # constant param value (also see filtered_v_series)

print("Estimated parameters (GLD):", dict(zip(param_names, np.round(params_est, 4))))


# -------------------------------------------------------
# Plots
# -------------------------------------------------------
time = np.arange(n_steps) * dt

# Price + constant value
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.axhline(inferred_v, color='red', linestyle=':', label='Inferred value v')
plt.xlabel('Time')
plt.ylabel('Log-price')
plt.title('Kalman Filter Inference of Latent Value (GLD)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Momentum
plt.figure(figsize=(10, 4))
plt.plot(time, filtered_momentum, label='Filtered Momentum (GLD)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Filtered Momentum Estimate over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''

'''
####### AAPL ###########

AAPL = yf.download("AAPL", period="5y")
y_data = np.log(AAPL['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, 6, 0.05, 0.001, 0.001]
bounds = [
    (0.0009, 1),  # k
    (1e-8, 1.0),      # beta
    (4.6, 8),       # v_param
    (0.05, 5),     # lam
    (1e-8, 1),     # sigma1
    (1e-8, 1),     # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')

params_est = res.x
param_names = ['k', 'beta', 'v', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

filtered_momentum, filtered_v_series, xs = run_kalman(params_est)
inferred_v = params_est[2]  # constant param value (also see filtered_v_series)

print("Estimated parameters (GLD):", dict(zip(param_names, np.round(params_est, 4))))


# -------------------------------------------------------
# Plots
# -------------------------------------------------------
time = np.arange(n_steps) * dt

# Price + constant value
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.axhline(inferred_v, color='red', linestyle=':', label='Inferred value v')
plt.xlabel('Time')
plt.ylabel('Log-price')
plt.title('Kalman Filter Inference of Latent Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Momentum
plt.figure(figsize=(10, 4))
plt.plot(time, filtered_momentum, label='Filtered Momentum', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Filtered Momentum Estimate over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''


########## FX ##########

FX = yf.download("EUR=X", period="5y")
y_data = np.log(FX['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, 0, 0.05, 0.001, 0.001]
bounds = [
    (0.0009, 1),  # k
    (1e-8, 1.0),      # beta
    (-0.5, 0.5),       # v_param
    (0.05, 5),     # lam
    (0, 1),     # sigma1
    (1e-8, 1),     # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')

params_est = res.x
param_names = ['k', 'beta', 'v', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.20f}")

filtered_momentum, filtered_v_series, xs = run_kalman(params_est)
inferred_v = params_est[2]  # constant param value (also see filtered_v_series)

print("Estimated parameters (GLD):", dict(zip(param_names, np.round(params_est, 4))))


# -------------------------------------------------------
# Plots
# -------------------------------------------------------
time = np.arange(n_steps) * dt

# Price + constant value
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.axhline(inferred_v, color='red', linestyle=':', label='Inferred value v')
plt.xlabel('Time')
plt.ylabel('Log-price')
plt.title('Kalman Filter Inference of Latent Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Momentum
plt.figure(figsize=(10, 4))
plt.plot(time, filtered_momentum, label='Filtered Momentum', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Filtered Momentum Estimate over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()