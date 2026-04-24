import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize
from math import erf

# ============================
# Config: how to parameterize jump probability p
#   'rate'  : p = 1 - exp(-lambdaJ * dt), infer lambdaJ > 0  (DEFAULT)
#   'probit': p = Phi(gammaJ) = 0.5 * (1 + erf(gammaJ / sqrt(2))), infer gammaJ in R
# ============================
JUMP_PROB_MODE = 'rate'  # change to 'probit' if you prefer

# ----------------------------
# Data
# ----------------------------
SPY = yf.download("SPY", period="5y")
y_data = np.log(SPY['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

# Observation model: observe price only
Z = np.array([[1.0, 0.0, 0.0]])
R = float(1e-4)  # observation noise variance

# ----------------------------
# Helpers
# ----------------------------
def phi_from_params(params, dt):
    """
    Return jump probability p in (0,1) per step from params and dt,
    based on the chosen JUMP_PROB_MODE.
    """
    if JUMP_PROB_MODE == 'rate':
        # params[-1] is lambdaJ (jump rate per unit time)
        lambdaJ = params[-1]
        # numerically stable 1 - exp(-x)
        x = max(0.0, float(lambdaJ * dt))
        p = 1.0 - np.exp(-x) if x < 50.0 else 1.0  # avoid under/overflow
        return float(np.clip(p, 1e-12, 1.0 - 1e-12))
    elif JUMP_PROB_MODE == 'probit':
        # params[-1] is gammaJ (threshold)
        gammaJ = params[-1]
        p = 0.5 * (1.0 + erf(gammaJ / np.sqrt(2.0)))
        return float(np.clip(p, 1e-12, 1.0 - 1e-12))
    else:
        raise ValueError("JUMP_PROB_MODE must be 'rate' or 'probit'.")

def build_mats(params, dt):
    """
    Build the discrete transition Phi and process covariance Q,
    including the collapsed jump moments only on the v component.
    """
    # Unpack common params
    k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ = params[:9]

    # Continuous-time linearization (your original A)
    A = np.array([
        [-k,         beta,            k     ],
        [-lam * k,   lam*(beta - 1),  lam*k ],
        [ 0.0,       0.0,             0.0   ],
    ], dtype=float)

    # Discretized transition (Euler)
    Phi = np.eye(3) + A * dt

    # Base process noise (p, m)
    Q_2x2 = np.array([
        [sigma1**2,               lam * sigma1**2],
        [lam * sigma1**2,  lam**2 * sigma1**2 + sigma2**2]
    ], dtype=float)

    Q = np.zeros((3, 3), dtype=float)
    Q[:2, :2] = Q_2x2 * dt

    # Collapsed jump contribution on v:
    # Var bump = p * (sigmaJ^2 + muJ^2)
    p_jump = phi_from_params(params, dt)
    var_bump_v = p_jump * (sigmaJ**2 + muJ**2)

    # You can keep a tiny baseline for v to avoid degeneracy
    Q[2, 2] = (1e-10 * dt) + var_bump_v

    # Drift increment for v each step will include + p * muJ (handled outside when forming control)
    return Phi, Q, p_jump

# ----------------------------
# Kalman log-likelihood (to minimize negative logL)
# ----------------------------
def kalman_neg_loglike(params):
    # Unpack for checks
    k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ = params[:9]

    # Basic constraints to keep model stable/valid
    if any(p <= 0 for p in [k, lam, sigma1, sigma2, sigmaJ]):
        return 1e6
    # keep |beta| not crazy (bounds will also handle this)
    if np.isnan(params).any() or np.isinf(params).any():
        return 1e6

    Phi, Q, p_jump = build_mats(params, dt)

    # Initial state: v0 = a; add momentum 0 and price ~ observed
    x = np.array([float(y_data[0]), 0.0, float(a)], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])

    neg_logL = 0.0
    I = np.eye(3)

    # Control increment each step (only v component):
    # original +b*dt, now +(b + p*muJ)*dt
    muJ = params[7]
    v_increment = (b + p_jump * muJ) * dt
    u = np.array([0.0, 0.0, v_increment], dtype=float)

    for t in range(1, n_steps):
        # Predict
        x_pred = Phi @ x + u
        P_pred = Phi @ P @ Phi.T + Q

        # Innovation
        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + R
        if not np.isfinite(S) or S <= 0.0:
            return 1e6

        innov = float(y_data[t] - y_pred)

        # Kalman gain
        K = (P_pred @ Z.T / S).reshape(3)

        # Update state
        x = x_pred + K * innov

        # Joseph-form covariance update for numerical stability:
        # P = (I - KZ) P_pred (I - KZ)^T + K R K^T
        I_KZ = I - np.outer(K, Z)
        P = I_KZ @ P_pred @ I_KZ.T + (K.reshape(3,1) @ np.array([[R]]) @ K.reshape(1,3))

        # Accumulate log-likelihood (Gaussian)
        neg_logL += 0.5 * (np.log(2.0 * np.pi * S) + (innov**2) / S)

    return float(neg_logL)

# ----------------------------
# Optimization setup
# ----------------------------
if JUMP_PROB_MODE == 'rate':
    # params = [k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ, lambdaJ]
    initial_guess = [0.005, 0.10, float(y_data[0]), 0.0, 0.05, 0.001, 0.001, 0.0, 0.03, 0.05]
    bounds = [
        (0.001, 1),                                      # k
        (1e-8, 1.0),                                        # beta
        (float(np.min(y_data)), float(np.max(y_data))),     # a (intercept for v)
        (-0.01, 0.01),                                      # b (slope for v per step)
        (0.005, 0.8),                                       # lam (momentum lambda)
        (1e-8, 1.0),                                        # sigma1
        (1e-10, 1.0),                                       # sigma2
        (-0.05, 0.05),                                      # muJ (mean jump size in v)
        (1e-8, 10),                                        # sigmaJ
        (1e-8, 0.05),                                        # lambdaJ (jump rate per day)
    ]
    param_names = ['k', 'beta', 'a', 'b', 'lambda_m', 'sigma1', 'sigma2', 'muJ', 'sigmaJ', 'lambdaJ']
elif JUMP_PROB_MODE == 'probit':
    # params = [k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ, gammaJ]
    initial_guess = [0.005, 0.10, float(y_data[0]), 0.0, 0.05, 0.001, 0.001, 0.0, 0.03, 0.0]
    bounds = [
        (0.001, 0.05),                                      # k
        (1e-8, 1.0),                                        # beta
        (float(np.min(y_data)), float(np.max(y_data))),     # a
        (-0.01, 0.01),                                      # b
        (0.005, 0.8),                                       # lam
        (1e-8, 1.0),                                        # sigma1
        (1e-10, 1.0),                                       # sigma2
        (-0.05, 0.05),                                      # muJ
        (1e-8, 10),                                        # sigmaJ
        (-6.0, 6.0),                                        # gammaJ (probit threshold)
    ]
    param_names = ['k', 'beta', 'a', 'b', 'lambda_m', 'sigma1', 'sigma2', 'muJ', 'sigmaJ', 'gammaJ']
else:
    raise ValueError("Invalid JUMP_PROB_MODE.")

# Optimize
res = minimize(kalman_neg_loglike, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.12g}")
print("Success:", res.success, "| Final neg log-like:", float(res.fun))

# ----------------------------
# Filtering pass for plotting
# ----------------------------
def run_kalman(params):
    Phi, Q, p_jump = build_mats(params, dt)
    k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ = params[:9]

    # Initial state
    x = np.array([float(y_data[0]), 0.0, float(a)], dtype=float)
    P = np.diag([0.1, 0.1, 0.01])
    I = np.eye(3)

    # Control increment (v): (b + p*muJ)*dt
    v_increment = (b + p_jump * muJ) * dt
    u = np.array([0.0, 0.0, v_increment], dtype=float)

    x_filt = np.zeros((n_steps, 3), dtype=float)
    x_filt[0] = x

    for t in range(1, n_steps):
        x_pred = Phi @ x + u
        P_pred = Phi @ P @ Phi.T + Q

        y_pred = (Z @ x_pred).item()
        S = (Z @ P_pred @ Z.T).item() + R
        innov = float(y_data[t] - y_pred)
        K = (P_pred @ Z.T / S).reshape(3)

        # Update
        x = x_pred + K * innov
        I_KZ = I - np.outer(K, Z)
        P = I_KZ @ P_pred @ I_KZ.T + (K.reshape(3,1) @ np.array([[R]]) @ K.reshape(1,3))

        x_filt[t] = x

    return x_filt

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt


# ----------------------------
# Plots
# ----------------------------
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated value v(t)', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Collapsed Jump Process in v')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)')
plt.axhline(0.0, linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


############ AAPL ##############


AAPL = yf.download("AAPL", period="5y")
y_data = np.log(AAPL['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

if JUMP_PROB_MODE == 'rate':
    # params = [k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ, lambdaJ]
    initial_guess = [0.005, 0.10, float(y_data[0]), 0.0, 0.05, 0.001, 0.001, 0.0, 0.03, 0.05]
    bounds = [
        (0.001, 0.05),                                      # k
        (1e-8, 1.0),                                        # beta
        (float(np.min(y_data)), float(np.max(y_data))),     # a (intercept for v)
        (-0.01, 0.01),                                      # b (slope for v per step)
        (0.005, 0.8),                                       # lam (momentum lambda)
        (1e-8, 1.0),                                        # sigma1
        (1e-10, 1.0),                                       # sigma2
        (-0.05, 0.05),                                      # muJ (mean jump size in v)
        (1e-8, 10),                                        # sigmaJ
        (1e-8, 0.05),                                        # lambdaJ (jump rate per day)
    ]
    param_names = ['k', 'beta', 'a', 'b', 'lambda_m', 'sigma1', 'sigma2', 'muJ', 'sigmaJ', 'lambdaJ']
elif JUMP_PROB_MODE == 'probit':
    # params = [k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ, gammaJ]
    initial_guess = [0.005, 0.10, float(y_data[0]), 0.0, 0.05, 0.001, 0.001, 0.0, 0.03, 0.0]
    bounds = [
        (0.001, 0.05),                                      # k
        (1e-8, 1.0),                                        # beta
        (float(np.min(y_data)), float(np.max(y_data))),     # a
        (-0.01, 0.01),                                      # b
        (0.005, 0.8),                                       # lam
        (1e-8, 1.0),                                        # sigma1
        (1e-10, 1.0),                                       # sigma2
        (-0.05, 0.05),                                      # muJ
        (1e-8, 10),                                        # sigmaJ
        (-6.0, 6.0),                                        # gammaJ (probit threshold)
    ]
    param_names = ['k', 'beta', 'a', 'b', 'lambda_m', 'sigma1', 'sigma2', 'muJ', 'sigmaJ', 'gammaJ']
else:
    raise ValueError("Invalid JUMP_PROB_MODE.")

# Optimize
res = minimize(kalman_neg_loglike, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.12g}")
print("Success:", res.success, "| Final neg log-like:", float(res.fun))

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# ----------------------------
# Plots
# ----------------------------
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated value v(t)', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Collapsed Jump Process in v')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)')
plt.axhline(0.0, linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

############# BTC ################

BTC = yf.download("BTC-USD", period="5y")
y_data = np.log(BTC['Close'].dropna().values)
n_steps = len(y_data)
dt = 1.0  # daily spacing

if JUMP_PROB_MODE == 'rate':
    # params = [k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ, lambdaJ]
    initial_guess = [0.005, 0.10, float(y_data[0]), 0.0, 0.05, 0.001, 0.001, 0.0, 0.03, 0.05]
    bounds = [
        (0.001, 0.05),                                      # k
        (1e-8, 1.0),                                        # beta
        (float(np.min(y_data)), float(np.max(y_data))),     # a (intercept for v)
        (-0.01, 0.01),                                      # b (slope for v per step)
        (0.005, 0.8),                                       # lam (momentum lambda)
        (1e-8, 1.0),                                        # sigma1
        (1e-10, 1.0),                                       # sigma2
        (-0.05, 0.05),                                      # muJ (mean jump size in v)
        (1e-8, 10),                                        # sigmaJ
        (1e-8, 0.05),                                        # lambdaJ (jump rate per day)
    ]
    param_names = ['k', 'beta', 'a', 'b', 'lambda_m', 'sigma1', 'sigma2', 'muJ', 'sigmaJ', 'lambdaJ']
elif JUMP_PROB_MODE == 'probit':
    # params = [k, beta, a, b, lam, sigma1, sigma2, muJ, sigmaJ, gammaJ]
    initial_guess = [0.005, 0.10, float(y_data[0]), 0.0, 0.05, 0.001, 0.001, 0.0, 0.03, 0.0]
    bounds = [
        (0.001, 0.05),                                      # k
        (1e-8, 1.0),                                        # beta
        (float(np.min(y_data)), float(np.max(y_data))),     # a
        (-0.01, 0.01),                                      # b
        (0.005, 0.8),                                       # lam
        (1e-8, 1.0),                                        # sigma1
        (1e-10, 1.0),                                       # sigma2
        (-0.05, 0.05),                                      # muJ
        (1e-8, 10),                                        # sigmaJ
        (-6.0, 6.0),                                        # gammaJ (probit threshold)
    ]
    param_names = ['k', 'beta', 'a', 'b', 'lambda_m', 'sigma1', 'sigma2', 'muJ', 'sigmaJ', 'gammaJ']
else:
    raise ValueError("Invalid JUMP_PROB_MODE.")

# Optimize
res = minimize(kalman_neg_loglike, initial_guess, bounds=bounds, method='L-BFGS-B')
params_est = res.x
for name, val in zip(param_names, params_est):
    print(f"{name} = {val:.12g}")
print("Success:", res.success, "| Final neg log-like:", float(res.fun))

x_filtered = run_kalman(params_est)
time = np.arange(n_steps) * dt

# ----------------------------
# Plots
# ----------------------------
plt.figure(figsize=(10, 6))
plt.plot(time, y_data, label='Observed log-price', color='black')
plt.plot(time, x_filtered[:, 2], label='Estimated value v(t)', linestyle=':', color='red')
plt.xlabel('Time')
plt.ylabel('Log-price / Value')
plt.title('Kalman Filter with Collapsed Jump Process in v')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, x_filtered[:, 1], label='Estimated Momentum m(t)')
plt.axhline(0.0, linewidth=0.8)
plt.xlabel('Time')
plt.ylabel('Momentum')
plt.title('Estimated Momentum Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
