import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

# Data
SPY = yf.download("SPY", period="5y")
y_data = np.log(SPY['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Observation model: observe price only
Z = np.array([[1.0, 0.0, 0.0]])
C_zeta = 1e-4  # obs noise variance

# Build system matrices
def build_mats(params, dt):
    k, beta, a, b, lam, sigma1, sigma2 = params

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
    k, beta, a, b, lam, sigma1, sigma2 = params

    if any(p <= 0 for p in [k, lam, sigma1, sigma2]):
        return 1e6

    Phi, Q = build_mats(params, dt)

    x = np.array([float(y_data[0]), 0.0, a], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])
    logL = 0.0

    for i in range(1, n_steps):
        # Predict
        x_pred = Phi @ x + np.array([0, 0, b * dt])
        P_pred = Phi @ P @ Phi.T + Q

        # Update
        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + C_zeta
        if S <= 0 or np.isnan(S):
            return 1e6

        innov = y_data[i] - y_pred
        K = (P_pred @ Z.T / S).flatten()

        x = x_pred + K * innov
        P = (np.eye(3) - K[:, None] @ Z) @ P_pred

        logL += -0.5 * (np.log(S) + (innov**2) / S + np.log(2 * np.pi))

    return -float(logL)


# Optimization
initial_guess = [0.005, 0.1, float(y_data[0]), 0, 0.05, 0.001, 0.001]
bounds = [
    (0.001, 0.015),      # k
    (1e-8, 1.0),         # beta
    (float(np.min(y_data)), float(np.max(y_data))),  # a
    (-0.01, 0.01),       # b
    (0.01, 0.9),         # lambda
    (1e-8, 0.9),        # sigma1
    (1e-10, 0.9),        # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.15f}")


# Filtering pass for plotting
def run_kalman(params):
    Phi, Q = build_mats(params, dt)
    k, beta, a, b, lam, sigma1, sigma2 = params

    x = np.array([float(y_data[0]), 0.0, a], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])

    x_filt = np.zeros((n_steps, 3), dtype=float)
    x_filt[0] = x

    for i in range(1, n_steps):
        x_pred = Phi @ x + np.array([0, 0, b * dt])
        P_pred = Phi @ P @ Phi.T + Q

        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + C_zeta
        innov = y_data[i] - y_pred
        K = (P_pred @ Z.T / S).flatten()

        x = x_pred + K * innov
        P = (np.eye(3) - K[:, None] @ Z) @ P_pred
        x_filt[i] = x

    return x_filt


x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# Plots
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated v(t) = a + b t', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Linear Value v(t)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

'''
######### GLD ##############

# Data
GLD = yf.download("GLD", period="5y")
y_data = np.log(GLD['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, float(y_data[0]), 0, 0.05, 0.001, 0.001]
bounds = [
    (0.001, 0.009),      # k
    (1e-8, 1.0),         # beta
    (float(np.min(y_data)), float(np.max(y_data))),  # a
    (-0.01, 0.01),       # b
    (0.01, 0.08),         # lambda
    (1e-8, 0.05),        # sigma1
    (1e-8, 0.05),        # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.8f}")

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# Plots
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated v(t) = a + b t', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Linear Value v(t)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

'''


############# BTC ################

# Data
BTC = yf.download("BTC-USD", period="5y")
y_data = np.log(BTC['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, float(y_data[0]), 0, 0.05, 0.001, 0.001]
bounds = [
    (0.001, 0.009),      # k
    (1e-8, 1.0),         # beta
    (float(np.min(y_data)), float(np.max(y_data))),  # a
    (-0.01, 0.01),       # b
    (0.01, 0.9),         # lambda
    (1e-8, 0.05),        # sigma1
    (1e-8, 1),        # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.8f}")

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# Plots
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated v(t) = a + b t', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Linear Value v(t)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



'''
######## OIL #################

# Data
Oil = yf.download("CL=F", period="5y")
y_data = np.log(Oil['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, float(y_data[0]), 0, 0.05, 0.001, 0.001]
bounds = [
    (0.001, 0.01),      # k
    (1e-8, 1.0),         # beta
    (float(np.min(y_data)), float(np.max(y_data))),  # a
    (-0.01, 0.01),       # b
    (0.01, 0.5),         # lambda
    (1e-8, 0.05),        # sigma1
    (1e-8, 0.05),        # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.8f}")

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# Plots
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated v(t) = a + b t', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Linear Value v(t)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''

'''
##### FX ######

FX = yf.download("EUR=X", period="5y")
y_data = np.log(FX['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, float(y_data[0]), 0, 0, 0.01, 0.01]
bounds = [
    (0.0001, 0.01),      # k
    (1e-8, 1.0),         # beta
    (float(np.min(y_data)), float(np.max(y_data))),  # a
    (-0.01, 0.01),       # b
    (0.01, 1),         # lambda
    (1e-8, 0.1),        # sigma1
    (1e-8, 0.1),        # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.8f}")

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# Plots
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated v(t) = a + b t', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Linear Value v(t)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


'''
'''
##### AAPL ######

AAPL = yf.download("AAPL", period="5y")
y_data = np.log(AAPL['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing


# Optimization
initial_guess = [0.005, 0.1, 6, 0, 0.05, 0.001, 0.001]
bounds = [
    (0.0001, 1),      # k
    (1e-8, 1.0),         # beta
    (float(np.min(y_data)), float(np.max(y_data))),  # a
    (-0.01, 0.01),       # b
    (0.01, 1),         # lambda
    (1e-8, 0.05),        # sigma1
    (1e-8, 0.09),        # sigma2
]

res = minimize(kalman_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.8f}")

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# Plots
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated v(t) = a + b t', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Linear Value v(t)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''












