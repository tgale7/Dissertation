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
sigma_d = float(ret.std(ddof=1))    # daily vol (for reference; may be infinite under α-stable, but sample std exists)

# Annualized (252 trading days)
mu_ann = float(mu_d * 252.0)
sigma_ann = float(sigma_d * np.sqrt(252.0))

# Fit α-stable (Lévy-stable) distribution to daily returns
# We fit on mean-centered returns and fix loc=0 so that drift is handled separately.
# Parameters: alpha in (0,2], beta in [-1,1], loc, scale>0
ret_centered = (ret - ret.mean()).values
try:
    alpha, beta, loc_s, scale_s = stats.levy_stable.fit(ret_centered, floc=0.0)  # loc fixed at 0
except Exception as e:
    print(f"Warning: levy_stable.fit failed ({e}). Falling back to rough initialization.")
    # Rough fallback: symmetric stable with alpha=1.7 and MAD-based scale
    alpha, beta, loc_s = 1.7, 0.0, 0.0
    mad = np.median(np.abs(ret_centered - np.median(ret_centered)))
    scale_s = float(mad / 0.67448975) if mad > 0 else float(np.std(ret_centered, ddof=1))

if not (0 < alpha <= 2):
    print(f"Warning: fitted alpha={alpha:.3f} out of (0,2]; clipping to valid range.")
    alpha = min(2.0, max(0.1, alpha))

if alpha <= 1.0:
    print(f"Note: fitted alpha={alpha:.3f} ≤ 1 implies infinite mean for the pure stable law; "
          "we apply drift separately via sample mean of returns.")

# -----------------------
# 3) Build simulations over SAME index as last 5 years
# -----------------------
n_steps = len(px) - 1
dt = 1.0 / 252.0
S0 = float(px.iloc[0])  # start simulations at the first price in 5-year window

np.random.seed(50)  # reproducibility

# --- Gaussian path (GBM with Brownian noise) ---
Z_norm = np.random.normal(size=n_steps)
drift_term = float((mu_ann - 0.5 * sigma_ann**2) * dt)
diffusion_scale = float(sigma_ann * np.sqrt(dt))
log_increments_gauss = drift_term + diffusion_scale * Z_norm
S_gauss = S0 * np.exp(np.cumsum(log_increments_gauss))
S_gauss = np.insert(S_gauss, 0, S0)
S_gauss = pd.Series(S_gauss, index=px.index)

# --- α-stable noise path (exponential Lévy with stable increments) ---
# For an α-stable Lévy motion, increments scale like dt^(1/α).
# We use the fitted daily scale `scale_s` and generalize to arbitrary dt:
base_dt = 1.0 / 252.0
scale_dt = float(scale_s * (dt / base_dt) ** (1.0 / alpha))

# Generate stable noise with loc=0 (drift handled separately)
rng = np.random.RandomState(44)
Z_stable = stats.levy_stable.rvs(alpha, beta, loc=0.0, scale=scale_dt, size=n_steps, random_state=rng)

# Drift for stable-driven model: we use μ_ann * dt (no -0.5 σ^2 correction, which is Brownian-specific)
drift_term_stable = float(mu_ann * dt)
log_increments_stable = drift_term_stable + Z_stable

S_stable = S0 * np.exp(np.cumsum(log_increments_stable))
S_stable = np.insert(S_stable, 0, S0)
S_stable = pd.Series(S_stable, index=px.index)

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
plt.plot(S_stable.index, S_stable.values, label=f"Simulated Exponential Lévy (α-stable, α≈{alpha:.2f}, β≈{beta:.2f})")
plt.title(
    "Simulated Exponential Lévy — α-Stable Noise (fat tails & skewness)\n"
    f"Drift from AAPL last 5 years: μ≈{mu_ann:.2%} (annualized)"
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
print(f"Annualized vol   (σ): {sigma_ann:.6f}  ({sigma_ann:.2%})  [sample, Brownian reference]")
print("----- α-stable fit on daily log-returns (mean-centered, loc fixed at 0) -----")
print(f"alpha: {alpha:.6f}   beta: {beta:.6f}   loc: {0.0:.6f}   scale (daily): {scale_s:.8f}")
print("Notes: α<2 implies infinite variance; α≤1 implies infinite mean for the pure stable law.")
print("We handle drift via μ and scale stable increments with dt^(1/α).")
