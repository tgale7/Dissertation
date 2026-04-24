import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from filterpy.kalman import UnscentedKalmanFilter as UKF
from filterpy.kalman import MerweScaledSigmaPoints
from scipy.optimize import minimize

# Load log-price data
SPY = yf.download("SPY", period="5y")
y_data = np.log(SPY['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Observation noise variance
C_zeta = 1e-4


# State transition function
def fx(x, dt, params):
    k, g, beta, a, b, lam = params
    p, m, v = x
    v_new = v + b * dt
    dpdt = -k * (p - v) - g * (p - v) ** 3 + beta * m
    dmdt = lam * (dpdt - m)
    p_new = p + dpdt * dt
    m_new = m + dmdt * dt
    return np.array([p_new, m_new, v_new])


# Observation function
def hx(x):
    return np.array([x[0]])


# UKF log-likelihood function
def ukf_log_likelihood(theta):
    k, g, beta, a, b, lam, sigma1, sigma2 = theta
    if any(p <= 0 for p in [k, g, lam, sigma1, sigma2]):
        return 1e6

    def fx_wrap(x, dt):
        return fx(x, dt, [k, g, beta, a, b, lam])

    points = MerweScaledSigmaPoints(n=3, alpha=1e-3, beta=2., kappa=0.)
    ukf = UKF(dim_x=3, dim_z=1, dt=dt, fx=fx_wrap, hx=hx, points=points)

    ukf.x = np.array([float(y_data[0]), 0.0, a])
    ukf.P *= 0.1
    ukf.R *= C_zeta
    ukf.Q = np.diag([sigma1 ** 2, sigma2 ** 2, 1e-8])

    logL = 0.0
    for i in range(1, n_steps):
        ukf.predict()
        ukf.update(np.array([float(y_data[i])]))
        S = ukf.S[0, 0]
        if S <= 0 or np.isnan(S):
            return 1e6
        y_pred = hx(ukf.x.flatten())[0]
        innov = float(y_data[i]) - float(y_pred)
        logL += -0.5 * (np.log(S) + (innov ** 2) / S + np.log(2 * np.pi))

    return -float(logL)


# Optimization setup
initial_guess = [0.02, 0.019, 0.09, float(y_data[0]), 0.0, 0.05, 0.001, 0.01]
bounds = [
    (1e-5, 0.1),  # k
    (1e-6, 1.0),  # g
    (1e-6, 1.0),  # beta
    (float(min(y_data)), float(max(y_data))),  # a
    (-0.01, 0.01),  # b
    (0.001, 1.0),  # lambda
    (1e-6, 1.0),  # sigma1
    (1e-6, 1.0)  # sigma2
]

res = minimize(ukf_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'g', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")


# Filtering for plotting
def run_ukf(params):
    k, g, beta, a, b, lam, sigma1, sigma2 = params

    def fx_wrap(x, dt):
        return fx(x, dt, [k, g, beta, a, b, lam])

    points = MerweScaledSigmaPoints(n=3, alpha=1e-3, beta=2., kappa=0.)
    ukf = UKF(dim_x=3, dim_z=1, dt=dt, fx=fx_wrap, hx=hx, points=points)

    ukf.x = np.array([float(y_data[0]), 0.0, a])
    ukf.P *= 0.1
    ukf.R *= C_zeta
    ukf.Q = np.diag([sigma1 ** 2, sigma2 ** 2, 1e-8])

    x_filt = np.zeros((n_steps, 3))
    x_filt[0] = ukf.x

    for i in range(1, n_steps):
        ukf.predict()
        ukf.update(np.array([float(y_data[i])]))
        x_filt[i] = ukf.x

    return x_filt


x_filtered = run_ukf(params_est)
time = np.arange(n_steps) * dt


# Plots
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated v(t)', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('UKF: Log-price and Estimated Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)', color='blue')
plt.axhline(0.0, color='gray', linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time (UKF)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

'''
############ GLD ##############

# Data
GLD = yf.download("GLD", period="5y")
y_data = np.log(GLD['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Optimization setup
initial_guess = [0.005, 0.001, 0.1, float(y_data[0]), 0.0, 0.05, 0.001, 0.001]
bounds = [
    (1e-5, 0.1),  # k
    (1e-6, 1.0),  # g
    (1e-6, 1.0),  # beta
    (float(min(y_data)), float(max(y_data))),  # a
    (-0.01, 0.01),  # b
    (0.001, 1.0),  # lambda
    (1e-6, 1.0),  # sigma1
    (1e-6, 1.0)  # sigma2
]

res = minimize(ukf_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'g', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

x_filtered = run_ukf(params_est)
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



######### AAPL ############

# Data
AAPL = yf.download("AAPL", period="5y")
y_data = np.log(AAPL['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Optimization setup
initial_guess = [0.005, 0.001, 0.1, float(y_data[0]), 0.0, 0.05, 0.001, 0.001]
bounds = [
    (1e-5, 0.1),  # k
    (1e-6, 1.0),  # g
    (1e-6, 1.0),  # beta
    (float(min(y_data)), float(max(y_data))),  # a
    (-0.01, 0.01),  # b
    (0.001, 1.0),  # lambda
    (1e-6, 1.0),  # sigma1
    (1e-6, 1.0)  # sigma2
]

res = minimize(ukf_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'g', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

x_filtered = run_ukf(params_est)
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



########### OIL ##########

# Data
OIL = yf.download("CL=F", period="5y")
y_data = np.log(OIL['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Optimization setup
initial_guess = [0.005, 0.001, 0.1, float(y_data[0]), 0.0, 0.05, 0.001, 0.001]
bounds = [
    (1e-5, 0.1),  # k
    (1e-6, 1.0),  # g
    (1e-6, 1.0),  # beta
    (float(min(y_data)), float(max(y_data))),  # a
    (-0.01, 0.01),  # b
    (0.001, 1.0),  # lambda
    (1e-6, 1.0),  # sigma1
    (1e-6, 1.0)  # sigma2
]

res = minimize(ukf_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'g', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

x_filtered = run_ukf(params_est)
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



########## BTC ################

# Data
BTC = yf.download("BTC-USD", period="5y")
y_data = np.log(BTC['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Optimization setup
initial_guess = [0.005, 0.001, 0.1, float(y_data[0]), 0.0, 0.05, 0.001, 0.001]
bounds = [
    (1e-5, 0.1),  # k
    (1e-6, 1.0),  # g
    (1e-6, 1.0),  # beta
    (float(min(y_data)), float(max(y_data))),  # a
    (-0.01, 0.01),  # b
    (0.001, 1.0),  # lambda
    (1e-6, 1.0),  # sigma1
    (1e-6, 1.0)  # sigma2
]

res = minimize(ukf_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'g', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

x_filtered = run_ukf(params_est)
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
############### FX #################

# Data
FX = yf.download("EUR=X", period="5y")
y_data = np.log(FX['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Optimization setup
initial_guess = [0.005, 0.001, 0.1, float(y_data[0]), 0.0, 0.05, 0.001, 0.001]
bounds = [
    (1e-8, 0.1),  # k
    (1e-8, 1.0),  # g
    (1e-6, 1.0),  # beta
    (float(min(y_data)), float(max(y_data))),  # a
    (-0.01, 0.01),  # b
    (0.001, 1.0),  # lambda
    (1e-6, 1.0),  # sigma1
    (1e-6, 1.0)  # sigma2
]

res = minimize(ukf_log_likelihood, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
param_names = ['k', 'g', 'beta', 'a', 'b', 'lambda', 'sigma1', 'sigma2']
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.10f}")

x_filtered = run_ukf(params_est)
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