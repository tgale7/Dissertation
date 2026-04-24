import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, t

# Parameters
mu = 0
sigma = 1
df = 3   # degrees of freedom for Student's t (lower = heavier tails)
n_realizations = 50
n_points = 1000

# x-grid for densities
x = np.linspace(-8, 8, 500)

# PDFs
pdf_norm = norm.pdf(x, mu, sigma)
pdf_t = t.pdf(x, df, mu, sigma)   # no rescaling, so heavier tails are visible

# Plot PDFs
plt.figure(figsize=(10,6))
plt.plot(x, pdf_norm, label="Normal(0,1)", lw=2)
plt.plot(x, pdf_t, label=f"t(df={df})", lw=2, linestyle="--")
plt.title("Gaussian vs Student's t-distribution (heavier tails for t)")
plt.xlabel("x")
plt.ylabel("Density")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Generate 50 realizations
rng = np.random.default_rng(42)
samples_norm = rng.normal(mu, sigma, (n_realizations, n_points))
samples_t = t.rvs(df, mu, sigma, size=(n_realizations, n_points), random_state=rng)

# Plot histograms of realizations
plt.figure(figsize=(10,6))
for i in range(n_realizations):
    plt.hist(samples_norm[i], bins=50, density=True, alpha=0.12, color="blue")
plt.title(f"50 Realisations: Normal")
plt.xlabel("x")
plt.ylabel("Density")
plt.xlim(-10, 10)
plt.grid(True, alpha=0.3)
plt.show()

plt.figure(figsize=(10,6))
for i in range(n_realizations):
    plt.hist(samples_t[i], bins=50, density=True, alpha=0.12, color="red")
plt.title(f"50 Realisations: Student's t")
plt.xlabel("x")
plt.ylabel("Density")
plt.xlim(-10, 10)
plt.grid(True, alpha=0.3)
plt.show()
