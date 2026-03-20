import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# ==================== 1. Data Preparation and Basic Calculation ====================
print("=" * 70)
print("1. Data Preparation and Basic Calculation")
print("=" * 70)

# Pendulum length data (cm) and period data (seconds)
L_cm = np.array([20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])  # Unit: cm
T = np.array([0.89, 1.10, 1.27, 1.42, 1.55, 1.68, 1.80, 1.91, 2.01, 2.11, 2.20])  # Unit: s

# Unit conversion: cm to meters
L = L_cm / 100.0  # Unit: m

# Calculate period squared T^2
T_squared = T ** 2

# Output first 5 rows of data
print("\nFirst 5 rows of data:")
print("-" * 60)
print(f"{'Index':<8}{'Length L (m)':<18}{'Period T (s)':<18}{'T^2 (s^2)':<18}")
print("-" * 60)
for i in range(5):
    print(f"{i+1:<8}{L[i]:<18.4f}{T[i]:<18.4f}{T_squared[i]:<18.4f}")
print("-" * 60)

# ==================== 2. Linear Regression Analysis ====================
print("\n" + "=" * 70)
print("2. Linear Regression Analysis")
print("=" * 70)

# According to formula T^2 = (4*pi^2/g) * L, perform linear regression on L and T^2
# L is independent variable, T^2 is dependent variable
slope, intercept, r_value, p_value, std_err = stats.linregress(L, T_squared)

# Calculate R^2
r_squared = r_value ** 2

print(f"\nLinear Regression Results:")
print(f"  Slope (k):        {slope:.6f}")
print(f"  Intercept (b):    {intercept:.6f}")
print(f"  R-squared:        {r_squared:.6f}")
print(f"  p-value:          {p_value:.2e}")
print(f"  Standard Error:   {std_err:.6f}")

# Calculate gravitational acceleration g = 4*pi^2 / k
g_linear = (4 * np.pi ** 2) / slope
print(f"\nGravitational acceleration from linear regression:")
print(f"  g = 4*pi^2/k = {g_linear:.2f} m/s^2")

# ==================== 3. Nonlinear Curve Fitting ====================
print("\n" + "=" * 70)
print("3. Nonlinear Curve Fitting")
print("=" * 70)

# Define fitting function T = 2*pi * sqrt(L/g)
def model(L, g):
    return 2 * np.pi * np.sqrt(L / g)

# Use curve_fit for nonlinear fitting
popt, pcov = curve_fit(model, L, T)
g_nonlinear = popt[0]

print(f"\nNonlinear Fitting Results:")
print(f"  Fitted g = {g_nonlinear:.2f} m/s^2")

# Compare results from both methods
print(f"\nComparison:")
print(f"  Linear regression g:    {g_linear:.2f} m/s^2")
print(f"  Nonlinear fitting g:    {g_nonlinear:.2f} m/s^2")
print(f"  Relative difference:    {abs(g_linear - g_nonlinear) / g_linear * 100:.4f}%")

# ==================== 4. Data Visualization ====================
print("\n" + "=" * 70)
print("4. Data Visualization")
print("=" * 70)

# Create figure with 1 row, 2 columns subplot layout
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# (1) Subplot 1: Linear Fit - L vs T^2
ax1.scatter(L, T_squared, color='blue', s=50, label='Experimental Data', zorder=3)

# Plot linear regression line
L_fit = np.linspace(L.min(), L.max(), 100)
T_squared_fit = slope * L_fit + intercept
ax1.plot(L_fit, T_squared_fit, 'r-', linewidth=2, label='Linear Fit', zorder=2)

# Set title and labels
ax1.set_title('Linear Fit: T^2 vs L', fontsize=14, fontweight='bold')
ax1.set_xlabel('Pendulum Length L (m)', fontsize=12)
ax1.set_ylabel('Period Squared T^2 (s^2)', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend(loc='upper left', fontsize=10)

# Add regression equation and R^2 to the plot
equation_text = f'$T^2$ = {slope:.4f}L + {intercept:.6f}\n$R^2$ = {r_squared:.6f}'
ax1.text(0.05, 0.95, equation_text, transform=ax1.transAxes, 
         fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# (2) Subplot 2: Nonlinear Fit - T vs L
ax2.scatter(L, T, color='blue', s=50, label='Experimental Data', zorder=3)

# Plot nonlinear fitting curve
L_curve = np.linspace(L.min(), L.max(), 100)
T_curve = model(L_curve, g_nonlinear)
ax2.plot(L_curve, T_curve, 'g-', linewidth=2, label='Nonlinear Fit', zorder=2)

# Set title and labels
ax2.set_title('Nonlinear Fit: T vs L', fontsize=14, fontweight='bold')
ax2.set_xlabel('Pendulum Length L (m)', fontsize=12)
ax2.set_ylabel('Period T (s)', fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend(loc='upper left', fontsize=10)

# Annotate fitted g value on the plot
g_text = f'Fitted Result:\n$g$ = {g_nonlinear:.2f} m/s$^2$'
ax2.text(0.05, 0.95, g_text, transform=ax2.transAxes,
         fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
plt.savefig('pendulum_fit.png', dpi=150, bbox_inches='tight')
print("\nFigure saved as: pendulum_fit.png")

plt.show()

print("\n" + "=" * 70)
print("Program execution completed!")
print("=" * 70)
