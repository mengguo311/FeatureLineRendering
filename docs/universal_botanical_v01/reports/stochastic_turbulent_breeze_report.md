# 多尺度随机湍流微风与气动弹性叶尖扑振模拟报告

传统的微风摆动（单频正弦摆 `sin(phase)`）往往像“节拍器”一样机械：全株叶片沿同一条一维直线同起同落，既没有**迎风侧先弯、背风侧滞后**的阵风波前推进感，也没有真实自然微风中**忽强忽弱的喘息感、风向游走、局部三维涡旋**以及**强阵风掠过叶缘时触发的高频扑振（Flutter）**。

为此，我们在零场景硬编码框架下新增了物理驱动的四尺度随机湍流风场引擎 [stochastic_wind.py](../../../experiments/universal_botanical_v01/universal_botanical/stochastic_wind.py) 与自动化评测管线 [run_stochastic_breeze_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_stochastic_breeze_showcase.py)，在保持花盆、托盘、木架与地面花坛 **绝对零位移（`0.000000` $p_{\text{med}}$）** 的同时，让真实扫描植物、跨株异种嫁接植物与几何重构植物呈现出鲜活、有呼吸感的自然微风动态。

> [!IMPORTANT]
> **核心突破一览（全部 7 个核心模块通过 AST 零场景名硬编码审计，单帧变形耗时 `< 18 ms`）**
> - **打破机械同步锁步（Lockstep Decorrelation）**：叶片间水平运动两两相关系数 $r$ 在 `Ficus` 上从 `0.928` 降至 **`0.520`**，`Brassica` 从 `0.776` 降至 **`0.326`**，`Bonsai` 从 `0.848` 降至 **`0.266`**，`Flowers` 从 `0.258` 降至 **`0.039`**。
> - **从一维往复直线升级为三维 Lissajous 涡旋环**：叶尖三维轨迹次主轴比 $\sigma_2 / \sigma_1$ 提升 **`1.56x–2.86x`**，时域傅里叶频谱熵（Spectral Entropy）从单频的 `0.27–0.37 bits` 跃升至 **`1.89–2.08 bits`（提升 5.2x–7.1x）**。
> - **双模式兼容**：既支持 $C^\infty$ 严格无缝循环动画（`periodic_loop=True`），也支持无理数频率比（$1:\sqrt{2}:\varphi:\pi:\sqrt{19}$）永不重复的交互式实时长时模拟（`periodic_loop=False`）。

---

## 1. 四尺度随机风场物理建模架构

```mermaid
flowchart LR
    S1["尺度 1：宏观阵风喘息与风向游走<br/>Kolmogorov k^(-5/6) 多谐波包络 + 方位角随机漫步"] --> S2["尺度 2：阵风波前平流与三维无散涡流<br/>有限风速冠层延迟 + 8 模态 Kraichnan 旋度场 (k·d = 0)"]
    S2 --> S3["尺度 3：器官异质气动弹性耦合<br/>对数正态叶柄柔度 + 迎风截面积 |e3·w| + 卸力扭转"]
    S3 --> S4["尺度 4：间歇性卡门涡街叶尖扑振<br/>局部风速超阈值时动态激发 s^1.55 行波叶缘颤动"]
```

1. **尺度 1 —— Kolmogorov 多谐波阵风涨落与风向随机游走**：
   采用大气边界层 Kolmogorov 湍流谱幂律权重 $A_m \propto k_m^{-5/6}$ 叠加多阶随机初相谐波，并引入非对称阵风突增包络 $g(\tau) = 0.32 + 0.78\,\xi(\tau) + 0.24\,\max(\xi(\tau), 0)^{1.5}$，自然形成“平静间歇期 $\leftrightarrow$ 阵风涌浪”；同时令瞬时风向角 $\theta_w(\tau) = \theta_0 + \Delta\theta_{\text{wander}}\sum_m B_m \sin(\omega_m \tau + \psi_m)$ 在 $\pm 26^\circ\text{–}52^\circ$ 内平滑游走，彻底消除一维单摆轨迹。
2. **尺度 2 —— 有限风速波前平流（Advection）与三维无散 Kraichnan 涡流**：
   阵风以有限相速度掠过树冠，空间位置 $\mathbf{x}$ 处的局部相位滞后为 $\tau(\mathbf{x}, t) = \phi(t) - \mathbf{k}_{\text{adv}}\cdot(\mathbf{x} - \mathbf{c}_{\text{crown}})$，并且**木质主干核与各叶片基部铰链 $\mathbf{p}_{\text{base}}$ 共享同一空间平流旋转矩阵 $\mathbf{R}_{\text{macro}}(\mathbf{p}_{\text{base}}, t)$**，保证迎风枝条先弯、背风枝条后动且叶柄与枝干零脱节；在此之上叠加 8 组满足严格不可压缩条件 $\mathbf{k}_m \cdot \mathbf{d}_m = 0$ 的三维 Kraichnan 随机傅里叶涡旋速度场 $\mathbf{u}_{\text{eddy}}(\mathbf{x}, t)$。
3. **尺度 3 —— 叶片个体异质柔度、迎风面气动耦合与卸力扭转**：
   按固定随机种子为每片器官赋予对数正态分布柔度系数 $\kappa_\ell \sim \operatorname{LogNormal}(0, \sigma_\kappa^2)$（结合冠层高度、内外层遮挡与横截面扁平度自适应阻尼），并根据叶面法向 $\mathbf{e}_{3,\ell}$ 与瞬时局部风向 $\hat{\mathbf{w}}_\ell$ 的夹角计算迎风气动载荷 $C_{D,\ell} = 0.42 + 0.88\,|\mathbf{e}_{3,\ell}\cdot\hat{\mathbf{w}}_\ell|$，同步驱动叶身渐进悬臂弯曲与绕主脉轴 $\mathbf{e}_{1,\ell}$ 的气动卸力扭转（Wind-spilling Torsion）。
4. **尺度 4 —— 间歇性卡门涡街（Kármán Vortex Shedding）叶尖高频扑振**：
   当局部阵风与涡流合速度掠过宽大迎风叶片并超过临界阈值时，动态激发间歇性扑振包络 $E_{\text{burst},\ell}(t) = \operatorname{clip}((\|\mathbf{v}_{\text{loc}}\|\,C_{D,\ell} - 0.38)/0.68,\,0,\,1.45)^{1.45}$，沿叶长归一化坐标 $s \in [0, 1]$ 施加行波扰动 $\delta\theta_{\text{flut}}(s, t) \propto s^{1.55}\sin(6.2 s - \omega_f t + \varphi_\ell + \eta_{\text{lobe}})$——叶柄基部（$s=0$）严格锚定不动，叶尖与复叶裂片边缘（$s\to 1$）随阵风涌浪呈现清脆鲜活的微颤。

---

## 2. 同屏消融动态对比：传统单频正弦摆 vs 多尺度随机湍流微风

下图直接对比了 `Ficus`（乔木）与 `Brassica`（草本宽叶）在**传统单频均匀正弦摆动**与**本文四尺度随机湍流+扑振模拟**下的同屏动画表现：

![传统单频正弦摆 vs 多尺度随机湍流微风同屏对比](../figures/anim_ablation_uniform_vs_stochastic_wind.gif)

---

## 3. 叶尖三维轨迹（Lissajous Loops）与阵风平流波前诊断

下图展示了将叶尖三维运动振幅围绕平衡位置放大 $2.4\times$ 后的投影闭合轨迹（颜色表示一个完整周期内的时间相位推进），以及两个不同时刻（$t = T/4$ 与 $t = 5T/8$）树冠各器官所受瞬时平流阵风+涡流强度的三维热力分布（暖橙红 = 阵风波峰掠过，青蓝 = 阵风间歇平静区）：

![叶尖三维轨迹与阵风波前推进诊断图](../figures/stochastic_wind_trajectories_and_spectrum.png)

### 四场景定量鲜活度与基底零泄漏评测（源自 [STOCHASTIC_WIND_REPORT.json](../results/STOCHASTIC_WIND_REPORT.json)）

| 植物场景 | 叶片间同步锁步相关 $r$（旧 $\to$ **新**，$\downarrow$ 越异步自然） | 异步解耦增益 $1 - r$（旧 $\to$ **新**，$\uparrow$） | 三维轨迹环宽比 $\sigma_2/\sigma_1$（旧 $\to$ **新**，$\uparrow$） | 时域频谱熵（bits，旧 $\to$ **新**，$\uparrow$） | 容器/底座最大漂移（$p_{\text{med}}$） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ficus**（212 器官） | `0.9278` $\to$ **`0.5196`** | `0.0722` $\to$ **`0.4804`（6.65x）** | `0.1333` $\to$ **`0.3229`（2.42x）** | `0.2700` $\to$ **`1.9259`（7.13x）** | **`0.000000`** |
| **Brassica**（477 器官） | `0.7759` $\to$ **`0.3259`** | `0.2241` $\to$ **`0.6741`（3.01x）** | `0.1165` $\to$ **`0.3334`（2.86x）** | `0.3204` $\to$ **`1.8910`（5.90x）** | **`0.000000`** |
| **Bonsai**（162 器官） | `0.8475` $\to$ **`0.2664`** | `0.1525` $\to$ **`0.7336`（4.81x）** | `0.1575` $\to$ **`0.2464`（1.56x）** | `0.3671` $\to$ **`1.9149`（5.22x）** | **`0.000000`** |
| **Flowers**（154 器官） | `0.2579` $\to$ **`0.0392`** | `0.7421` $\to$ **`0.9608`（1.29x）** | `0.0923` $\to$ **`0.2401`（2.60x）** | `0.3395` $\to$ **`2.0837`（6.14x）** | **`0.000000`** |

---

## 4. 三档随机风况树冠 2.6x 微距特写 & 跨物种/嫁接重构微风展示

我们在 [stochastic_wind.py](../../../experiments/universal_botanical_v01/universal_botanical/stochastic_wind.py) 中预置了三档可直接调用的物理随机风况（`gentle_zephyr` 晨间微风、`lively_gusty_breeze` 鲜活阵风、`swirling_squall` 旋风急阵），并验证了其与此前开发的**跨物种真实器官异种嫁接、三维叶形拓扑重构、任意 2D `.png` 剪影立体重构**的无缝耦合：

````carousel
![2.6x 树冠微距特写：晨间微风 vs 鲜活阵风 vs 旋风急阵](../figures/anim_stochastic_3regimes_crown_zoom.gif)
<!-- slide -->
![四类天然植物在随机湍流微风下的动态表现](../figures/anim_stochastic_breeze_4species_natural.gif)
<!-- slide -->
![异种樱花嫁接、五裂枫叶、2D 蝴蝶剪影树冠与三维穿孔龟背竹在随机阵风中的表现](../figures/anim_stochastic_breeze_grafted_and_maple.gif)
````

---

## 5. 安全、路径边界与隔离验证（Security & Isolation Verification）

- **零不可信反序列化与纯数值计算**：随机风场预计算结构 `StochasticWindRig` 与配置 `StochasticWindConfig` 全部采用纯内存强类型 `numpy` 数组与冻结 `@dataclass(frozen=True)`，所有 `.npz` 模型缓存读取强制声明 `allow_pickle=False`。
- **严格目录边界白名单与原子写入**：[run_stochastic_breeze_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_stochastic_breeze_showcase.py) 中所有输出图像与 JSON 报告均经由 [schema_and_io.py](../../../experiments/universal_botanical_v01/universal_botanical/schema_and_io.py) 的 `resolve_write_path` 沙箱前缀校验与 `atomic_write_text` 原子替换落盘；用户原始目录 `/home/u00134/Documents/Codex/2026-11-26/ficus-leaf-kernels-v04-hybrid-botanical/` 全程保持严格只读。
- **自动化回归测试**：[test_universal_botanical.py](../../../experiments/universal_botanical_v01/tests/test_universal_botanical.py) 中的 `test_stochastic_turbulent_wind_decorrelation_loop_continuity_and_zero_support_leak` 等 **7 项单元测试全部通过（0.59s）**，同时验证了 $C^\infty$ 周期闭合误差 `< 1e-6`、无理数连续时间非周期性、叶片间异步解耦以及容器/底座零位移不变量。
