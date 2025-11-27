#Welcome in this code, we will here build a Credit Risk simulator
#It will contain:
# 1. a monte carlo simulator for portfolio losses using a one factor Vasiceck model
# 2. Functions to compute EL, Loss distrib, VaR, UL
# 3. An analytical vasicek formula to compare to the simulations
# 4. Plots and sensitivity analysises of PD, p, LGD and N

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd


# Parameters
N = 1000 # Number of loans in portfolio
PD = 0.025 # Probability of default
LGD = 0.45 # Loss given default
rho = 0.15 # Correlation
simulations = 10000 # Number of MC simu
EL = PD*LGD
alpha = 0.99 # Confidence level

def default_threshold(PD):
    """
    Input: pd (float scalar in (0,1) or numpy array of same)
    Output: threshold(s) = norm.ppf(pd)
    """
    T= norm.ppf(PD)
    return T

def vasicek_credit_VaR(PD,LGD,rho,alpha):
    """
    Returns the analytic credit loss at level alpha for homogeneous infinite portfolio
    """
    T = default_threshold(PD)
    Y = norm.ppf(alpha)
    VaR = LGD * norm.cdf((T + rho ** (1 / 2) * Y) / (1 - rho) ** (1 / 2))
    return VaR

# In this MC simulations, we will vectorize it so it by generating all Z and e (idiosyncratic risk) at once.
def simulate_portfolio_losses(N,PD,LGD,rho,simulations):
    """
    Simulate total portfolio losses using the one-factor Vasicek model.
    Returns: numpy array of length = simulations containing loss fractions.
    """
    T= default_threshold(PD)

    Z = np.random.randn(simulations,1) # represent the different possible scenarios
    e = np.random.randn(simulations,N) # Associates for each of the scenarios an idiosyncratic risk

    x = (rho**(1/2))*Z + ((1-rho)**(1/2))*e # Asset value with Z systematic risk and e individual risk
    defaults = x<T # default if the asset value is lower than the default threshold

    L = LGD*defaults.mean(axis=1) # Averages the number of losses per simulation
    return L

def risk_metrics(L,alpha):
    EL_sim = L.mean()
    VaR_sim = np.quantile(L,alpha)
    UL_sim = VaR_sim - EL_sim

    print("Simulated Expected Losses:", EL_sim)
    print("Simulated VaR(",alpha,"):", VaR_sim)
    print("Simulated Unexpected Losses:", UL_sim)
    print("Analytical VaR(",alpha,"):", vasicek_credit_VaR(PD, LGD, rho, alpha))
    return EL_sim, VaR_sim, UL_sim

# Unpacking variables for plotting
L= simulate_portfolio_losses(N,PD,LGD,rho,simulations)
EL_sim, VaR_sim, UL_sim = risk_metrics(L, alpha)


# VaR, UL, EL Plot
plt.hist(L, bins=50, color='lightblue', edgecolor='k')

# Simulated VaR
plt.axvline(VaR_sim, color='r', linestyle='--', linewidth=2, label=f'VaR (sim) = {VaR_sim:.4f}')

# Analytical VaR
VaR_analytic = vasicek_credit_VaR(PD, LGD, rho, alpha)
plt.axvline(VaR_analytic, color='g', linestyle='--', linewidth=2, label=f'VaR (analytic) = {VaR_analytic:.4f}')

# Expected Loss (EL)
plt.axvline(EL_sim, color='orange', linestyle='-', linewidth=2, label=f'EL = {EL_sim:.4f}')

# Unexpected Loss (UL = VaR - EL)
plt.axvline(VaR_sim - EL_sim, color='purple', linestyle=':', linewidth=2, label=f'UL = {UL_sim:.4f}')

# Optional annotations to make it clear
plt.text(EL_sim, plt.ylim()[1]*0.8, 'EL', color='orange', rotation=90, ha='right')
plt.text(VaR_sim, plt.ylim()[1]*0.8, 'VaR', color='r', rotation=90, ha='left')
plt.text(VaR_analytic, plt.ylim()[1]*0.7, 'VaR (analytic)', color='g', rotation=90, ha='left')

plt.title("Portfolio Loss Distribution")
plt.xlabel("Loss fraction")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# VaR/alphas relation plot
# choose alphas to compare
alphas = np.array([0.80,0.85,0.90, 0.95, 0.99, 0.995, 0.999])

# compute simulated quantiles and analytic values
sim_quantiles = np.array([np.quantile(L, a) for a in alphas])
analytic_quantiles = np.array([vasicek_credit_VaR(PD, LGD, rho, a) for a in alphas])

# table for comparison
df = pd.DataFrame({
    "alpha": alphas,
    "VaR_sim": sim_quantiles,
    "VaR_analytic": analytic_quantiles,
})
df["abs_diff"] = df["VaR_sim"] - df["VaR_analytic"]
df["rel_error_%"] = 100.0 * df["abs_diff"] / df["VaR_analytic"]

print(df.to_string(index=False, float_format="{:0.6f}".format))

# Plotting
plt.figure(figsize=(8,5))
plt.plot(alphas, sim_quantiles, marker='o', linestyle='-', label='VaR (simulated)')
plt.plot(alphas, analytic_quantiles, marker='s', linestyle='--', label='VaR (analytic)')
plt.xlabel('Confidence level, alpha')
plt.ylabel('Loss fraction (VaR)')
plt.title('Analytical vs Simulated VaR across confidence levels')
plt.grid(alpha=0.25)
plt.legend()
plt.show()

# relative error
plt.figure(figsize=(8,3.5))
plt.bar(df['alpha'].astype(str), df['rel_error_%'])
plt.xlabel('alpha')
plt.ylabel('Relative error % (sim - analytic)')
plt.title('Relative error between simulated and analytic VaR')
plt.grid(axis='y', alpha=0.2)
plt.show()

# VaR/PD relation plot
# choose PD's to compare
PDs = np.array([0.002,0.005,0.01, 0.02, 0.05, 0.07, 0.1])

alpha = 0.95
sim_quantiles = np.array([np.quantile(simulate_portfolio_losses(N, pd, LGD, rho, simulations), alpha) for pd in PDs])
analytic_quantiles = np.array([vasicek_credit_VaR(pd, LGD, rho, alpha) for pd in PDs])

# table for comparison
df = pd.DataFrame({
    "PDs": PDs,
    "VaR_sim": sim_quantiles,
    "VaR_analytic": analytic_quantiles,
})
df["abs_diff"] = df["VaR_sim"] - df["VaR_analytic"]
df["rel_error_%"] = 100.0 * df["abs_diff"] / df["VaR_analytic"]

print(df.to_string(index=False, float_format="{:0.6f}".format))

# Plotting
plt.figure(figsize=(8,5))
plt.plot(PDs, sim_quantiles, marker='o', linestyle='-', label='VaR (simulated)')
plt.plot(PDs, analytic_quantiles, marker='s', linestyle='--', label='VaR (analytic)')
plt.xlabel('Probability of default, PDs')
plt.ylabel('Loss fraction (VaR)')
plt.title('Analytical vs Simulated VaR across PDs')
plt.grid(alpha=0.25)
plt.legend()
plt.show()

# relative error
plt.figure(figsize=(8,3.5))
plt.bar(df['PDs'].astype(str), df['rel_error_%'])
plt.xlabel('PD')
plt.ylabel('Relative error % (sim - analytic)')
plt.title('Relative error between simulated and analytic VaR')
plt.grid(axis='y', alpha=0.25)
plt.show()

# VaR/rho relation plot
# choose rho's to compare
rhos = np.array([0.01,0.05,0.1, 0.15, 0.25, 0.3, 0.4, 0.45, 0.5,0.6,0.65,0.7])

alpha = 0.95
sim_quantiles = np.array([np.quantile(simulate_portfolio_losses(N, PD, LGD, r, simulations), alpha) for r in rhos])
analytic_quantiles = np.array([vasicek_credit_VaR(PD, LGD, r, alpha) for r in rhos])

# table for comparison
df = pd.DataFrame({
    "Rhos": rhos,
    "VaR_sim": sim_quantiles,
    "VaR_analytic": analytic_quantiles,
})
df["abs_diff"] = df["VaR_sim"] - df["VaR_analytic"]
df["rel_error_%"] = 100.0 * df["abs_diff"] / df["VaR_analytic"]

print(df.to_string(index=False, float_format="{:0.6f}".format))

# Plotting
plt.figure(figsize=(8,5))
plt.plot(rhos, sim_quantiles, marker='o', linestyle='-', label='VaR (simulated)')
plt.plot(rhos, analytic_quantiles, marker='s', linestyle='--', label='VaR (analytic)')
plt.xlabel('Asset correlation, Rhos')
plt.ylabel('Loss fraction (VaR)')
plt.title('Analytical vs Simulated VaR across Rhos')
plt.grid(alpha=0.25)
plt.legend()
plt.show()

# relative error
plt.figure(figsize=(8,3.5))
plt.bar(df['Rhos'].astype(str), df['rel_error_%'])
plt.xlabel('Rho')
plt.ylabel('Relative error % (sim - analytic)')
plt.title('Relative error between simulated and analytic VaR')
plt.grid(axis='y', alpha=0.25)
plt.show()
