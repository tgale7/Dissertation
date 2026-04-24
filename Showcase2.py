# pip install yfinance scipy matplotlib pandas numpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import yfinance as yf
from datetime import datetime, timedelta

# -----------------------
# 1) Download last 5 years of AAPL
# -----------------------
end = datetime.today().date()
start = end - timedelta(days=5*365)
data = yf.download("AAPL", start=start.isoformat(), end=end.isoformat(), progress=False)
px = data["Close"].dropna()
if px.empty:
    raise RuntimeError("No AAPL data downloaded. Check connection/ticker.")

# Daily log returns
ret = np.log(px / px.shift(1)).dropna()
if ret.empty:
    raise RuntimeError("Not enough returns to estimate parameters.")

# -----------------------
# 2) Estimate parameters from last 5 years
# -----------------------
mu_d = float(ret.mean())            # daily drift (log returns)
sigma_d = float(ret.std(ddof=1))    # daily vol

# Annualized
mu_ann = float(mu_d * 252.0)
sigma_ann = float(sigma_d * np.sqrt(252.0))

# Fit Student's t to daily returns
df_t, loc_t, scale_t = stats.t.fit(ret.values)
if df_t <= 2:
    print(f"Warning: fitted df={df_t:.2f} <= 2 (infinite variance). Forcing df=2.1.")
    df_t = 2.1

# -----------------------
# 3) Build simulations over SAME index as last 5 years
# -----------------------
n_steps = len(px) - 1
dt = 1.0 / 252.0
S0 = float(px.iloc[0])  # start simulations at the first price in 5-year window

np.random.seed(42)  # reproducibility

# Gaussian path
Z_norm = np.random.normal(size=n_steps)
drift_term = float((mu_ann - 0.5 * sigma_ann**2) * dt)
diffusion_scale = float(sigma_ann * np.sqrt(dt))
log_increments_gauss = drift_term + diffusion_scale * Z_norm
S_gauss = S0 * np.exp(np.cumsum(log_increments_gauss))
S_gauss = np.insert(S_gauss, 0, S0)
S_gauss = pd.Series(S_gauss, index=px.index)

# t-noise path (standardize to unit variance)
Z_t_raw = stats.t.rvs(df=df_t, size=n_steps, random_state=43)
std_t_unit = float(np.sqrt(df_t / (df_t - 2)))
Z_t_std = Z_t_raw / std_t_unit
log_increments_t = drift_term + diffusion_scale * Z_t_std
S_t = S0 * np.exp(np.cumsum(log_increments_t))
S_t = np.insert(S_t, 0, S0)
S_t = pd.Series(S_t, index=px.index)

# -----------------------
# 4) Three separate plots
# -----------------------
plt.figure(figsize=(11, 5))
plt.plot(px.index, px.values, label="AAPL (last 5 years)")
plt.title("AAPL — Last 5 Years (Adj Close)")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(11, 5))
plt.plot(S_gauss.index, S_gauss.values, label="Simulated GBM (Gaussian noise)")
plt.title(
    "Simulated GBM — Gaussian Noise\n"
    f"Params from AAPL last 5 years: μ≈{mu_ann:.2%}, σ≈{sigma_ann:.2%} (annualized)"
)
plt.xlabel("Date (aligned with last 5y index)")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(11, 5))
plt.plot(S_t.index, S_t.values, label=f"Simulated GBM (t-noise, ν≈{df_t:.1f})")
plt.title(
    "Simulated GBM — Student’s t Noise (fat tails)\n"
    f"Params from AAPL last 5 years: μ≈{mu_ann:.2%}, σ≈{sigma_ann:.2%} (annualized)"
)
plt.xlabel("Date (aligned with last 5y index)")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------
# 5) Print summary
# -----------------------
print("===== Parameter Estimates from AAPL (last 5 years) =====")
print(f"Annualized drift (μ): {mu_ann:.6f}  ({mu_ann:.2%})")
print(f"Annualized vol   (σ): {sigma_ann:.6f}  ({sigma_ann:.2%})")
print(f"Fitted t df: {df_t:.3f}, loc: {loc_t:.6f}, scale: {scale_t:.6f}")

