import numpy as np
from scipy.stats import linregress
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

L_cm = np.array([50, 60, 70, 80, 90, 100, 110, 120, 130, 140])
T_data = np.array([1.42, 1.55, 1.68, 1.79, 1.90, 2.01, 2.10, 2.19, 2.29, 2.37])

L = L_cm / 100.0

T2 = T_data ** 2

print("=" * 50)
print("1. 数据准备与基础计算")
print("=" * 50)
print("\n前5行数据：")
print(f"{'摆长 L (m)':<12} {'周期 T (s)':<12} {'周期平方 T2 (s2)':<15}")
print("-" * 40)
for i in range(5):
    print(f"{L[i]:<12.2f} {T_data[i]:<12.2f} {T2[i]:<15.4f}")

print("\n" + "=" * 50)
print("2. 线性回归分析")
print("=" * 50)

slope, intercept, r_value, p_value, std_err = linregress(L, T2)

r_squared = r_value ** 2

print(f"\n回归结果：")
print(f"斜率 k = {slope:.6f}")
print(f"截距 b = {intercept:.6f}")
print(f"相关系数 R2 = {r_squared:.6f}")
print(f"p值 = {p_value:.6e}")

g_linear = (4 * np.pi ** 2) / slope
print(f"\n根据斜率计算的重力加速度 g = {g_linear:.2f} m/s2")

print("\n" + "=" * 50)
print("3. 非线性曲线拟合")
print("=" * 50)

def model(L, g):
    return 2 * np.pi * np.sqrt(L / g)

popt, pcov = curve_fit(model, L, T_data, p0=[9.8])
g_nonlinear = popt[0]

print(f"\n非线性拟合得到的重力加速度 g = {g_nonlinear:.2f} m/s2")
print(f"\n两种方法结果对比：")
print(f"线性回归法：g = {g_linear:.2f} m/s2")
print(f"非线性拟合法：g = {g_nonlinear:.2f} m/s2")
print(f"差值：{abs(g_linear - g_nonlinear):.2f} m/s2")

print("\n" + "=" * 50)
print("4. 数据可视化")
print("=" * 50)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.scatter(L, T2, color='blue', marker='o', label='实验数据', s=60)
L_fit = np.linspace(0, max(L) * 1.1, 100)
T2_fit = slope * L_fit + intercept
ax1.plot(L_fit, T2_fit, 'r-', linewidth=2, label='线性拟合')
ax1.set_xlabel('摆长 L (m)', fontsize=12)
ax1.set_ylabel('周期平方 T2 (s2)', fontsize=12)
ax1.set_title('线性拟合：T2 与 L 的关系', fontsize=14)
equation_text = f'T2 = {slope:.4f}L + {intercept:.4f}\nR2 = {r_squared:.4f}'
ax1.text(0.05, 0.95, equation_text, transform=ax1.transAxes, fontsize=11,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)

ax2.scatter(L, T_data, color='blue', marker='o', label='实验数据', s=60)
L_smooth = np.linspace(min(L), max(L), 100)
T_fit = model(L_smooth, g_nonlinear)
ax2.plot(L_smooth, T_fit, 'g-', linewidth=2, label='非线性拟合')
ax2.set_xlabel('摆长 L (m)', fontsize=12)
ax2.set_ylabel('周期 T (s)', fontsize=12)
ax2.set_title('非线性拟合：T 与 L 的关系', fontsize=14)
g_text = f'g = {g_nonlinear:.2f} m/s2'
ax2.text(0.05, 0.95, g_text, transform=ax2.transAxes, fontsize=11,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('pendulum_fit.png', dpi=150, bbox_inches='tight')
print("\n图表已保存为 pendulum_fit.png")
