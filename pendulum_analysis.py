import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 解决中文字体显示问题 - 更彻底的配置
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# --------------------------
# 1. 数据准备与基础计算
# --------------------------
# 创建模拟数据：摆长L（厘米）和周期T（秒）
# 注意：将厘米转换为米（1米 = 100厘米）
L_cm = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150])
L = L_cm / 100  # 转换为米

# 根据物理公式生成模拟周期数据（添加少量噪声）
np.random.seed(42)
true_g = 9.81
T = 2 * np.pi * np.sqrt(L / true_g) + np.random.normal(0, 0.02, size=len(L))

# 计算周期平方
T_squared = T ** 2

# 输出前5行数据
print("=" * 60)
print("1. 数据准备与基础计算")
print("=" * 60)
print(f"{'摆长L (m)':<12} {'周期T (s)':<12} {'周期平方T² (s²)':<16}")
print("-" * 40)
for i in range(5):
    print(f"{L[i]:<12.4f} {T[i]:<12.4f} {T_squared[i]:<16.4f}")
print()

# --------------------------
# 2. 线性回归分析
# --------------------------
print("=" * 60)
print("2. 线性回归分析")
print("=" * 60)

# 线性回归：L作为自变量，T²作为因变量
slope, intercept, r_value, p_value, std_err = stats.linregress(L, T_squared)

# 计算R²值
r_squared = r_value ** 2

# 输出回归结果
print(f"斜率 k: {slope:.4f} s²/m")
print(f"截距: {intercept:.4f} s²")
print(f"相关系数 R²: {r_squared:.4f}")
print(f"p值: {p_value:.6f}")

# 根据斜率计算重力加速度g
g_linear = (4 * np.pi ** 2) / slope
print(f"\n线性回归计算得到的重力加速度 g: {g_linear:.2f} m/s²")
print()

# --------------------------
# 3. 非线性曲线拟合
# --------------------------
print("=" * 60)
print("3. 非线性曲线拟合")
print("=" * 60)

# 定义拟合函数
def model(L, g):
    return 2 * np.pi * np.sqrt(L / g)

# 初始猜测g值
initial_guess = [9.8]

# 进行非线性拟合
popt, pcov = curve_fit(model, L, T, p0=initial_guess)
g_nonlinear = popt[0]

# 输出拟合结果
print(f"非线性拟合得到的重力加速度 g: {g_nonlinear:.2f} m/s²")
print(f"线性回归结果 g: {g_linear:.2f} m/s²")
print(f"真实值 g: {true_g:.2f} m/s²")
print()

# --------------------------
# 4. 数据可视化
# --------------------------
print("=" * 60)
print("4. 数据可视化")
print("=" * 60)

# 创建画布和子图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 子图1：线性拟合
ax1.scatter(L, T_squared, color='blue', marker='o', label='实验数据')
L_fit = np.linspace(min(L), max(L), 100)
T_squared_fit = slope * L_fit + intercept
ax1.plot(L_fit, T_squared_fit, color='red', linestyle='-', label='拟合直线')

# 添加回归方程和R²值（使用LaTeX格式显示上标）
equation = r'$T^2 = {:.4f}L + {:.4f}$'.format(slope, intercept)
r2_text = r'$R^2 = {:.4f}$'.format(r_squared)
ax1.text(0.05, 0.95, equation + '\n' + r2_text, transform=ax1.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax1.set_title(r'线性拟合：$T^2$ 与 $L$ 的关系', fontsize=12)
ax1.set_xlabel('摆长 $L$ (m)', fontsize=10)
ax1.set_ylabel(r'周期平方 $T^2$ ($s^2$)', fontsize=10)
ax1.legend()
ax1.grid(True, alpha=0.3)

# 子图2：非线性拟合
ax2.scatter(L, T, color='blue', marker='o', label='实验数据')
T_fit = model(L_fit, g_nonlinear)
ax2.plot(L_fit, T_fit, color='green', linestyle='-', label='拟合曲线')

# 添加拟合得到的g值
g_text = r'$g = {:.2f}\ \mathrm{{m/s^2}}$'.format(g_nonlinear)
ax2.text(0.05, 0.95, g_text, transform=ax2.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax2.set_title(r'非线性拟合：$T$ 与 $L$ 的关系', fontsize=12)
ax2.set_xlabel('摆长 $L$ (m)', fontsize=10)
ax2.set_ylabel('周期 $T$ (s)', fontsize=10)
ax2.legend()
ax2.grid(True, alpha=0.3)

# 调整布局并保存图片
plt.tight_layout()
plt.savefig('pendulum_fit.png', dpi=300, bbox_inches='tight')
print("图表已保存为 pendulum_fit.png")

# 显示图表（可选）
# plt.show()

print("\n" + "=" * 60)
print("分析完成！")
print("=" * 60)
