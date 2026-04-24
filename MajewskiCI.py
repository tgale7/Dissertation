import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from filterpy.kalman import UnscentedKalmanFilter as UKF
from filterpy.kalman import MerweScaledSigmaPoints
from scipy.optimize import minimize

dt = 1.0
C_zeta = 1e-4

def fx(x, dt, params):
    k, g, beta, a, b, lam = params
    p, m, v = x
    v_new = v + b * dt
    dpdt = -k * (p - v) - g * (p - v)**3 + beta * m
    dmdt = lam * (dpdt - m)
    p_new = p + dpdt * dt
    m_new = m + dmdt * dt
    return np.array([p_new, m_new, v_new])

def hx(x):
    return np.array([x[0]])

def ukf_log_likelihood(theta, y):
    k, g, beta, a, b, lam, sigma1, sigma2 = theta
    if any(p <= 0 for p in [k, g, lam, sigma1, sigma2]):
        return 1e6
    def fx_wrap(x, dtt): return fx(x, dtt, [k, g, beta, a, b, lam])
    pts = MerweScaledSigmaPoints(n=3, alpha=1e-3, beta=2., kappa=0.)
    ukf = UKF(dim_x=3, dim_z=1, dt=dt, fx=fx_wrap, hx=hx, points=pts)
    ukf.x = np.array([float(y[0]), 0.0, a])
    ukf.P *= 0.1
    ukf.R *= C_zeta
    ukf.Q = np.diag([sigma1**2, sigma2**2, 1e-8])
    logL = 0.0
    for i in range(1, len(y)):
        ukf.predict()
        ukf.update(np.array([float(y[i])]))
        S = ukf.S[0, 0]
        if S <= 0 or not np.isfinite(S):
            return 1e6
        y_pred = hx(ukf.x)[0]
        innov = float(y[i]) - float(y_pred)
        logL += -0.5 * (np.log(S) + (innov**2)/S + np.log(2*np.pi))
    return -float(logL)

def run_ukf(params, y):
    k, g, beta, a, b, lam, sigma1, sigma2 = params
    def fx_wrap(x, dtt): return fx(x, dtt, [k, g, beta, a, b, lam])
    pts = MerweScaledSigmaPoints(n=3, alpha=1e-3, beta=2., kappa=0.)
    ukf = UKF(dim_x=3, dim_z=1, dt=dt, fx=fx_wrap, hx=hx, points=pts)
    ukf.x = np.array([float(y[0]), 0.0, a])
    ukf.P *= 0.1
    ukf.R *= C_zeta
    ukf.Q = np.diag([sigma1**2, sigma2**2, 1e-8])
    n = len(y)
    X = np.zeros((n, 3))
    P = np.zeros((n, 3, 3))
    X[0] = ukf.x
    P[0] = ukf.P
    for i in range(1, n):
        ukf.predict()
        ukf.update(np.array([float(y[i])]))
        X[i] = ukf.x
        P[i] = ukf.P
    return X, P

def apply_auto(y, ig, bounds):
    ig = list(ig)
    bounds = list(bounds)
    if len(ig) != 8 or len(bounds) != 8:
        raise ValueError("initial_guess and bounds must have 8 elements each: [k,g,beta,a,b,lambda,sigma1,sigma2]")
    if ig[3] is None:
        ig[3] = float(y[0])
    b_a = bounds[3]
    if b_a is None or (b_a[0] is None and b_a[1] is None):
        bounds[3] = (float(np.min(y)), float(np.max(y)))
    return ig, bounds

def fit_and_plot(ticker, period, initial_guess, bounds):
    data = yf.download(ticker, period=period)
    y = np.log(data['Close'].dropna().values)
    ig, bnds = apply_auto(y, initial_guess, bounds)
    res = minimize(lambda th: ukf_log_likelihood(th, y), ig, bounds=bnds, method='L-BFGS-B')
    params = res.x
    print(f"\n{ticker} params:")
    for n,v in zip(['k','g','beta','a','b','lambda','sigma1','sigma2'], params):
        print(f"{n} = {v:.8f}")
    X, P = run_ukf(params, y)
    t = np.arange(len(y)) * dt
    v = X[:, 2]
    vstd = np.sqrt(np.maximum(P[:, 2, 2], 0.0))
    vlo, vhi = v - 1.96*vstd, v + 1.96*vstd
    m = X[:, 1]
    mstd = np.sqrt(np.maximum(P[:, 1, 1], 0.0))
    mlo, mhi = m - 1.96*mstd, m + 1.96*mstd
    plt.figure(figsize=(10,6))
    plt.plot(t, y, label=f'{ticker} log-price', color='black')
    plt.plot(t, v, linestyle=':', label='Estimated v(t)', color='red')
    plt.fill_between(t, vlo, vhi, alpha=0.2, label='95% CI v(t)')
    plt.xlabel('Time'); plt.ylabel('Log-price / Value'); plt.title(f'{ticker} — UKF value with 95% CI')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()
    plt.figure(figsize=(10,4))
    plt.plot(t, m, label='Estimated momentum m(t)')
    plt.fill_between(t, mlo, mhi, alpha=0.2, label='95% CI m(t)')
    plt.axhline(0.0, linewidth=0.8)
    plt.xlabel('Time'); plt.ylabel('Momentum'); plt.title(f'{ticker} — UKF momentum with 95% CI')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

ASSET_CONFIG = {
    "SPY": {
        "period": "5y",
        "initial_guess": [0.02, 0.019, 0.09, 5.7, 0.0000, 0.05, 0.004, 0.012],
        "bounds": [
            (1e-5, 0.1),
            (1e-6, 1.0),
            (1e-6, 1.0),
            (5, 7),
            (-0.02, 0.02),
            (0.001, 1.0),
            (1e-6, 1.0),
            (1e-6, 1.0),
        ],
    },
    "GLD": {
        "period": "5y",
        "initial_guess": [0.005, 0.001, 0.10, 5.25, 0.0000, 0.05, 0.008, 0.03],
        "bounds": [
            (1e-5, 0.1),
            (1e-6, 1.0),
            (1e-6, 1.0),
            (4, 6),
            (-0.02, 0.02),
            (0.001, 1.0),
            (1e-6, 1.0),
            (1e-6, 1.0),
        ],
    },
    "AAPL": {
        "period": "5y",
        "initial_guess": [0.07, 0.0001, 0.047, 4.66, 0.0000, 0.03, 0.008, 0.03],
        "bounds": [
            (1e-5, 0.2),
            (1e-6, 1.0),
            (1e-6, 1.0),
            (4, 7),
            (-0.02, 0.02),
            (0.001, 1.0),
            (1e-6, 1.0),
            (1e-6, 1.0),
        ],
    },
    "CL=F": {
        "period": "5y",
        "initial_guess": [0.08, 0.26, 0.11, 3.7, 0.0000, 0.24, 0.005, 0.005],
        "bounds": [
            (1e-5, 0.5),
            (1e-6, 1.0),
            (1e-6, 1.0),
            (3, 5),
            (-0.05, 0.05),
            (0.001, 5.0),
            (1e-6, 1.0),
            (1e-6, 1.0),
        ],
    },
    "BTC-USD": {
        "period": "5y",
        "initial_guess": [0.04, 0.057, 0.07, 9.65, 0.0000, 0.12, 0.004, 0.08],
        "bounds": [
            (1e-5, 1.0),
            (1e-6, 5.0),
            (1e-6, 2.0),
            (None, None),
            (-0.1, 0.1),
            (0.001, 2.0),
            (1e-6, 2.0),
            (1e-6, 2.0),
        ],
    },
    "EUR=X": {
        "period": "5y",
        "initial_guess": [0.00001, 0.006, 0.009, -0.09, 0.0000, 0.19, 0.00001, 0.08],
        "bounds": [
            (1e-8, 0.1),
            (1e-8, 1.0),
            (1e-6, 1.0),
            (-2, 2),
            (-0.02, 0.02),
            (0.001, 1.0),
            (1e-6, 1.0),
            (1e-6, 1.0),
        ],
    },
}

for ticker, cfg in ASSET_CONFIG.items():
    fit_and_plot(
        ticker=ticker,
        period=cfg["period"],
        initial_guess=cfg["initial_guess"],
        bounds=cfg["bounds"],
    )

