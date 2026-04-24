# Fast Roth-style KL-projected Student-t filter with sigma-point quadrature (no MC)
# - Linear dynamics, Student-t process noise, Gaussian observation
# - Prediction: t-Unscented Transform (deterministic 2d+1 sigma points) for prior and noise,
#               cartesian product to approximate the predictive density,
#               then KL-projection fixed-point for the t-scale Sigma*
# - Update: t-analogue with shrinkage (nu + d) / (nu + delta)
# - Optimizes parameters by L-BFGS-B

import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from numpy.linalg import inv, cholesky, eigvalsh, slogdet, norm
from scipy.optimize import minimize
from scipy.special import gamma

# ---------------------------
# Data (change to "SPY" if you prefer the ETF)
# ---------------------------
PX = yf.download("SPY", period="1y", progress=False)
y_data = np.log(PX["Close"].dropna().values)
n_steps = len(y_data)
dt = 1.0

# ---------------------------
# Observation (Gaussian)
# ---------------------------
Z = np.array([[1.0, 0.0, 0.0]])
C_zeta = 1e-4  # variance

# ---------------------------
# Utilities
# ---------------------------
def ensure_pd(M, eps=1e-10):
    M = 0.5 * (M + M.T)
    ev = eigvalsh(M)
    m = ev.min()
    if not np.isfinite(m) or m <= eps:
        M = M + (eps - m + 1e-12) * np.eye(M.shape[0])
    return M

def log_t_pdf(y, mu, Sigma, nu):
    y = np.atleast_1d(y); mu = np.atleast_1d(mu); Sigma = np.atleast_2d(Sigma)
    d = Sigma.shape[0]
    S_inv = inv(Sigma)
    diff = y - mu
    quad = float(diff.T @ S_inv @ diff)
    sign, logdet = slogdet(Sigma)
    if sign <= 0:
        return -1e12
    c = (np.log(gamma((nu + d)/2))
         - np.log(gamma(nu/2))
         - (d/2)*np.log(nu*np.pi)
         - 0.5*logdet)
    return c - 0.5*(nu + d)*np.log(1.0 + quad/nu)

# ---------------------------
# Student-t Unscented Transform (moment-matching)
# ---------------------------
def t_sigma_points(mu, Sigma, nu, alpha=1e-3, kappa=0.0, beta=2.0):
    """
    Generate 2d+1 sigma points that match the first two moments of t(mu, Sigma, nu).
    For t, Cov = (nu/(nu-2)) * Sigma. We use that covariance in a standard UT.
    """
    d = Sigma.shape[0]
    cov = (nu / (nu - 2.0)) * Sigma  # actual covariance of the t
    cov = ensure_pd(cov, 1e-12)
    lam = alpha**2 * (d + kappa) - d
    c = d + lam
    L = cholesky(cov)
    pts = [mu]
    for j in range(d):
        col = L[:, j] * np.sqrt(c)
        pts.append(mu + col)
        pts.append(mu - col)
    pts = np.stack(pts, axis=0)  # (2d+1, d)

    Wm = np.full(2*d + 1, 1.0/(2*c))
    Wc = np.full(2*d + 1, 1.0/(2*c))
    Wm[0] = lam / c
    Wc[0] = lam / c + (1 - alpha**2 + beta)
    return pts, Wm, Wc  # weights sum to 1 for mean; cov weights as above

# ---------------------------
# Model matrices
# ---------------------------
def build_mats(params):
    # params = [k, beta, a, b, lam, sigma1, sigma2, nu]
    k, beta, a, b, lam, sigma1, sigma2, nu = params
    A = np.array([
        [-k,        beta,          k     ],
        [-lam * k,  lam*(beta-1),  lam*k ],
        [ 0.0,      0.0,           0.0   ],
    ], dtype=float)
    Phi = np.eye(3) + A * dt
    # t process "scale" (not covariance)
    Q_2x2 = np.array([
        [sigma1**2,              lam * sigma1**2],
        [lam * sigma1**2, lam**2 * sigma1**2 + sigma2**2]
    ], dtype=float)
    Sigma_w = np.zeros((3,3))
    Sigma_w[:2,:2] = Q_2x2 * dt
    Sigma_w[2,2]   = 1e-10 * dt  # tiny jitter for v
    # dv/dt = a -> deterministic increment on v
    u = np.array([0.0, 0.0, a * dt])
    return Phi, u, Sigma_w

# ---------------------------
# Roth KL-projected prediction via sigma points (fast)
# ---------------------------
def roth_predict(mu_prev, Sigma_prev, params):
    """
    Prior: x_{i-1} ~ t(mu_prev, Sigma_prev, nu)
    Noise: w_i     ~ t(0, Sigma_w, nu)
    Dynamics: x_i = Phi x_{i-1} + u + w_i
    Approximate p_pred by cartesian product of UT sigma points -> {X_k} with weights {w_k},
    then compute:
      mu_bar = sum w_k X_k
      S_emp  = sum w_k (X_k - mu_bar)(X_k - mu_bar)^T
    Then KL-project to t-scale by fixed-point:
      Sigma* = argmax E[log t(x; mu_bar, Sigma, nu)]
             -> iterate with weights w^(j)(x) = (nu+d)/(nu + (x-mu)^T Sigma^{-1} (x-mu))
    """
    k, beta, a, b, lam, sigma1, sigma2, nu = params
    Phi, u, Sigma_w = build_mats(params)

    # sigma points for prior and process noise (both t with same dof nu)
    Xp, Wm_p, Wc_p = t_sigma_points(mu_prev, Sigma_prev, nu)
    Wp = Wm_p  # use mean weights for mixture
    Wp_c = Wc_p
    Wp = Wp / Wp.sum()

    W0, Wm_w, Wc_w = t_sigma_points(np.zeros(3), Sigma_w, nu)
    Ww = Wm_w / Wm_w.sum()

    # Cartesian product (2d+1)^2 = 49 points for d=3
    Kp, Kw = Xp.shape[0], W0.shape[0]
    X_prop = np.empty((Kp*Kw, 3))
    w_prop = np.empty(Kp*Kw)

    idx = 0
    for i in range(Kp):
        for j in range(Kw):
            x = Phi @ Xp[i] + u + W0[j]
            X_prop[idx] = x
            w_prop[idx] = Wp[i] * Ww[j]
            idx += 1

    # Normalize weights
    w_prop = w_prop / w_prop.sum()

    # Predictive mean and covariance (empirical under quadrature)
    mu_bar = np.sum(w_prop[:, None] * X_prop, axis=0)
    dev = X_prop - mu_bar
    S_emp = np.zeros((3,3))
    for k_idx in range(X_prop.shape[0]):
        S_emp += w_prop[k_idx] * np.outer(dev[k_idx], dev[k_idx])
    S_emp = ensure_pd(S_emp, 1e-12)

    # Fixed-point for KL-projected t scale
    Sigma = S_emp.copy()
    I = np.eye(3)
    d = 3
    tol = 1e-6
    for _ in range(50):
        Sig = ensure_pd(Sigma, 1e-12)
        Sig_inv = inv(Sig)
        # Mahalanobis for all points
        quad = np.einsum('ni,ij,nj->n', dev, Sig_inv, dev)  # (N,)
        wj = (nu + d) / (nu + quad)                         # (N,)
        # Use quadrature weights
        wj_w = wj * w_prop
        denom = np.sum(wj_w)
        Ew_outer = np.zeros((3,3))
        for k_idx in range(X_prop.shape[0]):
            Ew_outer += wj_w[k_idx] * np.outer(dev[k_idx], dev[k_idx])
        Sigma_next = ensure_pd(Ew_outer / (denom + 1e-16), 1e-12)

        if norm(Sigma_next - Sigma, 'fro') <= tol * (norm(Sigma, 'fro') + 1e-12):
            Sigma = Sigma_next
            break
        Sigma = Sigma_next

    return mu_bar, Sigma

# ---------------------------
# Negative log-likelihood (Roth + t-update)
# ---------------------------
def roth_negloglik(params):
    k, beta, a, b, lam, sigma1, sigma2, nu = params
    # sanity
    if any(p <= 0 for p in [k, lam, sigma1, sigma2]): return 1e6
    if nu <= 2.0 or not np.isfinite(nu): return 1e6

    # initial posterior t for x0: v0 = b
    mu = np.array([float(y_data[0]), 0.0, b], dtype=float)
    Sigma = np.diag([0.1, 0.1, 0.01]).astype(float)
    Sigma = ensure_pd(Sigma, 1e-12)

    logL = 0.0
    d_state = 3
    for t in range(1, n_steps):
        # Predict (Roth KL projection via sigma points)
        mu_pred, Sigma_pred = roth_predict(mu, Sigma, params)

        # Observation prediction
        z_hat = (Z @ mu_pred).reshape(1)
        F = (Z @ Sigma_pred @ Z.T).reshape(1,1)
        F_obs = F + np.array([[C_zeta]])

        # Cross (x,z)
        Cxz = Sigma_pred @ Z.T  # (3,1)
        Finv = 1.0 / float(F_obs[0,0])
        K = Cxz * Finv

        # Innovation and shrinkage
        y_i = np.array([y_data[t]])
        e = y_i - z_hat
        delta = float(Finv * (e*e))

        mu = mu_pred + (K @ e).reshape(-1)
        shrink = (nu + d_state) / (nu + delta)
        Sigma = shrink * (Sigma_pred - (K @ F_obs @ K.T))
        Sigma = ensure_pd(Sigma, 1e-12)

        # t log-likelihood for observation
        logL += log_t_pdf(y_i, z_hat, F_obs, nu)
        if not np.isfinite(logL): return 1e6

    return -float(logL)

# ---------------------------
# Optimization
# ---------------------------
# params: [k, beta, a, b, lambda, sigma1, sigma2, nu]
initial_guess = [0.005, 0.10, 0.0000, float(y_data[0]), 0.05, 0.001, 0.001, 7.0]
bounds = [
    (0.001, 0.05),      # k
    (1e-8, 1.0),        # beta
    (-0.02, 0.02),      # a  (dv/dt)
    (float(np.min(y_data)), float(np.max(y_data))),  # b (v0)
    (0.01, 0.9),        # lambda
    (1e-8, 1.0),        # sigma1
    (1e-10, 1.0),       # sigma2
    (3.0, 50.0),        # nu
]

res = minimize(roth_negloglik, initial_guess, method="L-BFGS-B", bounds=bounds,
               options={"maxiter": 200})
print("Success:", res.success, "| status:", res.status, "| message:", res.message)
names = ['k','beta','a','b','lambda','sigma1','sigma2','nu']
for n, v in zip(names, res.x):
    print(f"{n:>7s} = {v:.12f}")

# ---------------------------
# Filtering pass (with estimated params)
# ---------------------------
def run_roth_filter(params):
    k, beta, a, b, lam, s1, s2, nu = params
    mu = np.array([float(y_data[0]), 0.0, b], dtype=float)
    Sigma = np.diag([0.1, 0.1, 0.01]).astype(float)
    Sigma = ensure_pd(Sigma, 1e-12)

    out = np.zeros((n_steps, 3))
    out[0] = mu
    for t in range(1, n_steps):
        mu_pred, Sigma_pred = roth_predict(mu, Sigma, params)

        z_hat = (Z @ mu_pred).reshape(1)
        F = (Z @ Sigma_pred @ Z.T).reshape(1,1)
        F_obs = F + np.array([[C_zeta]])
        Cxz = Sigma_pred @ Z.T
        Finv = 1.0 / float(F_obs[0,0])
        K = Cxz * Finv

        y_i = np.array([y_data[t]])
        e = y_i - z_hat
        delta = float(Finv * (e*e))

        mu = mu_pred + (K @ e).reshape(-1)
        shrink = (nu + 3) / (nu + delta)
        Sigma = shrink * (Sigma_pred - (K @ F_obs @ K.T))
        Sigma = ensure_pd(Sigma, 1e-12)

        out[t] = mu
    return out

x_filt = run_roth_filter(res.x)
time = np.arange(n_steps) * dt

# ---------------------------
# Plots
# ---------------------------
plt.figure(figsize=(10,6))
plt.plot(time, y_data, label="Observed log-price")
plt.plot(time, x_filt[:,2], ":", label="Estimated v(t) = a + b t")
plt.xlabel("Time"); plt.ylabel("Log-price / Value")
plt.title("Roth KL-projected Student-t process + Gaussian observation (sigma-point)")
plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

plt.figure(figsize=(10,4))
plt.plot(time, x_filt[:,1], label="Estimated momentum m(t)")
plt.axhline(0.0, linewidth=0.8)
plt.xlabel("Time"); plt.ylabel("Momentum")
plt.title("Estimated Momentum Over Time (Roth t-filter, fast)")
plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()
