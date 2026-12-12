# 纯植株三轮专项优化总报告（器官线资产 · 双轴 B-Rep 固定高斯 · 茎脉物理风动与植物 NPR）

> [!IMPORTANT]
> 本轮专项 100% 聚焦 **6 种全 360° 植株模型**（`ficus`、`brassica`、`cotton_rose`、`rubber_tree`、`bonsai`、`flowers`），在隔离本地分支 `opt/botanical-specialist`（提交链 `3ae4943 → 7cbaadb → f183e0a`，基线 `main` `3f442e0` 与 `opt/line-npr-brep-gs` `bcdadcb` 均零改动、未推送远端、全部上游目录 0 文件修改）上由 Antigravity 架构监督、Codex `gpt-6.2-astra` 实施完成。全部 **83/83 项测试** 与 `verify-all` 发布门禁通过，全程严格采用纯原生 `diff_gaussian_rasterization`（零 2D 掩膜与 2D 边缘叠加）。

![The botanical specimen in motion](../figures/botanical_specialist_hero_teaser.png)

---

## 一、植株专项 1：6 种全谱植株器官级 3D 线资产（`v07_botanical`）

核心模块：[botanical_line_assets.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_line_assets.py) · 评测脚本：[run_botanical_iter1_lines.py](../../../experiments/brep_edge_gs_unified/scripts/run_botanical_iter1_lines.py) · 数据表：[BOTANICAL_ITER1_TABLES.md](../results/BOTANICAL_ITER1_TABLES.md)

### 核心植物解剖学突破
- **四类植物器官 3D 线**：保凹陷/锯齿闭环叶缘（`LEAF_MARGIN_RIM`）、带拟合半径 $r(s)$ 的流形茎干双轮廓（`STEM_SILHOUETTE_CONTOUR`）、两级层级叶脉（`vein_order=1` 叶柄锚定主脉 + `vein_order=2` T 型吸附侧脉，`LEAF_MIDRIB_AND_VEIN`）与自然叶褶/分叉折痕（`BOTANICAL_FOLD_CREASE`）。
- **100% 解剖拓扑闭环**：全部 **629/629 片**注册叶片均具备闭环凹陷/锯齿叶缘与叶柄锚定主脉；跨越 **78,783 个**叶脉采样点实现 **`0.00%` 叶缘越界**、**`0.000000` 叶柄连接缝隙**、**`0.000000` 侧脉-主脉 T 节点缝隙**，全部 **137 条**茎枝轮廓精确匹配实测半径。

| 植株物种 | 叶片数 | 闭环叶缘 / 锚定主脉 | 叶柄 / 侧脉缝隙 | 叶脉越界率 | 曲线数 `v05 → v07` | Held-out F1@2px | Held-out F1@3px | 平均边缘误差 (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ficus` | 207 | **100% / 100%** | **0 / 0** | **0.00%** | `6,292 → 3,840` | 0.864 | 0.903 | **0.904** |
| `brassica` | 201 | **100% / 100%** | **0 / 0** | **0.00%** | `8,753 → 5,053` | 0.847 | 0.917 | 1.307 |
| `cotton_rose` | 19 (+3) | **100% / 100%** | **0 / 0** | **0.00%** | `0 → 280` | **0.823** | **0.884** | 1.759 |
| `rubber_tree` | 17 (+4) | **100% / 100%** | **0 / 0** | **0.00%** | `0 → 329` | **0.769** | **0.855** | 1.394 |
| `bonsai` | 30 | **100% / 100%** | **0 / 0** | **0.00%** | `5,078 → 2,116` | 0.810 | 0.886 | 1.588 |
| `flowers` | 155 | **100% / 100%** | **0 / 0** | **0.00%** | `14,871 → 5,003` | 0.804 | 0.886 | **1.024** (`v05` 3.252) |

![6 种植株器官级 3D 线资产与单叶叶柄/叶脉放大细节](../figures/botanical_iter1_6species_organ_lines.png)

![6 种植株器官级 3D 线资产定量指标汇总](../figures/botanical_iter1_6species_metrics.png)

---

## 二、植株专项 2：叶面薄片 + 锯齿叶缘 + 茎壁双轴 B-Rep 固定高斯

核心模块：[botanical_clamping.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_clamping.py) · 评测脚本：[run_botanical_iter2_clamping.py](../../../experiments/brep_edge_gs_unified/scripts/run_botanical_iter2_clamping.py) · 数据表：[BOTANICAL_ITER2_TABLES.md](../results/BOTANICAL_ITER2_TABLES.md)

### 攻克叶片 8× 光晕与发虚瓶颈的三大物理修复
1. **以保凹陷锯齿 `LEAF_MARGIN_RIM` 取代 24 节点径向样条**：精确追踪 `cotton_rose`/`brassica` 锯齿与 `ficus`/`rubber_tree` 尖叶尖；
2. **双轴对称全等协方差硬约束**：在叶缘带同时施加叶面内向边缘硬界（$\sigma_\perp \le 0.36\,d_\perp$）与**叶面法向薄片厚度硬界**（$\sigma_n \le \tau_{\text{sheet}}$），消除斜视角下厚椭球伸出叶缘导致的半透明浮晕；
3. **同实体外侧半透明叶缘浮晕定向压制 + 80 步训练视角锐化精修**：所有标准 float32 SH3 `.ply` 重载后**叶缘、薄片法向、中心线与茎管四类约束违约全为 `0`**，全 12 个叶片/树干 8× 光学目标**核心空洞全为 `0`**，且 6 种植株 28° 弯曲均保持 `0.00000` 分叉缝隙与 `1.5×10⁻⁹`～`3.3×10⁻⁸` 叶内形变 RMSE。

| 植株物种 | 器官 | Raw 3DGS (`P90 / 宽度 px / 光晕%`) | Prior `v05` (`P90 / 宽度 px / 光晕%`) | **双轴 `v07` (`P90 / 宽度 px / 光晕%`)** | 核心空洞 / 重载违约 |
|---|---|---:|---:|---:|---:|
| `ficus` | 叶片 Blade | `0.0463 / 9.69 / 66.89%` | `0.0465 / 9.72 / 66.40%` | **`0.0497 / 7.29 / 42.55%`** | `0 / 0` |
| `ficus` | 茎干 Bark | `0.0510 / 12.52 / 67.93%` | `0.0485 / 8.97 / 46.63%` | **`0.0456 / 9.57 / 35.20%`** | `0 / 0` |
| `brassica` | 叶片 Blade | `0.0674 / 8.83 / 48.26%` | `0.0688 / 8.83 / 48.42%` | **`0.0700 / 5.29 / 38.62%`** | `0 / 0` |
| `cotton_rose` | 叶片 Blade | `0.0820 / 6.01 / 33.14%` | `0.0821 / 6.01 / 32.99%` | **`0.1001 / 2.99 / 15.83%`** | `0 / 0` |
| `rubber_tree` | 叶片 Blade | `0.0558 / 9.71 / 36.42%` | `0.0563 / 9.97 / 37.09%` | **`0.0724 / 3.83 / 17.66%`** | `0 / 0` |
| `rubber_tree` | 茎干 Bark | `0.0422 / 8.34 / 18.28%` | `0.0437 / 8.15 / 18.53%` | **`0.0466 / 5.73 / 12.47%`** | `0 / 0` |
| `bonsai` | 叶片 Blade | `0.0549 / 9.30 / 17.31%` | `0.0562 / 7.32 / 17.36%` | **`0.0600 / 7.08 / 11.47%`** | `0 / 0` |
| `flowers` | 叶片 Blade | `0.0938 / 8.69 / 49.95%` | `0.0977 / 8.41 / 50.62%` | **`0.0969 / 4.64 / 31.31%`** | `0 / 0` |

![6 种植株 8× 光学叶片与树干边缘对比（Raw vs v05 vs 双轴 v07）](../figures/botanical_iter2_6species_8x_leaf_bark_proof.png)

![6 种植株叶片光晕压降、过渡宽度收窄与 SSIM 汇总图](../figures/botanical_iter2_6species_halo_width_charts.png)

---

## 三、植株专项 3：茎脉耦合新一代物理风动引擎 + 同步 4 风格植物 NPR

核心模块：[botanical_aeroelastic_wind.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_aeroelastic_wind.py) · [botanical_npr.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_npr.py) · 评测脚本：[run_botanical_iter3_wind_and_npr.py](../../../experiments/brep_edge_gs_unified/scripts/run_botanical_iter3_wind_and_npr.py) · 数据表：[BOTANICAL_ITER3_TABLES.md](../results/BOTANICAL_ITER3_TABLES.md)

### 回答核心问题：优化茎脉后，物理风动模型获得了哪些可量化跃升？
在完全相同的 4 尺度 Kolmogorov 阵风 + 8 模态 3D Kraichnan 无散涡旋风场（`lively_gusty_breeze`，每物种 16 帧、共 **96 帧**）下，新引擎与旧版全局支点/直线 PCA 基线对比结果如下：

| 植株物种 | 叶柄相对附着滑移 (`旧版 / 新版`) | 主脉弧长畸变 (`旧版 / 新版`) | 叶缘/主脉颤振各向异性 (`旧版 / 新版`) | 自由枝粗细-转角相关性 $\rho$ (`旧版 / 新版`) | 96 帧重载边界违约 (`旧版 / 新版`) | 动图 NPR Ink IoU (`3D 植物墨线 / 2D Canny`) |
|---|---:|---:|---:|---:|---:|---:|
| `ficus` | `0.11663 / 0.00000` | `19.31% / 0.000%` | `1.15× / 4.36×` | `-0.225 / -0.390` | `2,548,346 / 0` | **`0.6752`** / 0.3526 |
| `brassica` | `0.13253 / 0.00000` | `22.74% / 0.000%` | `1.30× / 6.12×` | `+0.084 / -0.120` | `1,170,390 / 0` | **`0.5788`** / 0.2588 |
| `cotton_rose` | `0.10667 / 0.00000` | `11.39% / 0.000%` | `1.66× / 5.68×` | `-0.145 / -0.169` | `235,052 / 0` | **`0.5251`** / 0.3079 |
| `rubber_tree` | `0.04006 / 0.00000` | `10.58% / 0.000%` | `1.04× / 3.82×` | `-0.022 / -0.277` | `319,433 / 0` | **`0.4759`** / 0.3526 |
| `bonsai` | `0.03006 / 0.00000` | `6.46% / 0.000%` | `1.20× / 6.46×` | `-0.165 / -0.710` | `374,081 / 0` | **`0.8517`** / 0.5850 |
| `flowers` | `0.10022 / 0.00000` | `17.57% / 0.000%` | `1.20× / 5.44×` | `+0.142 / -0.302` | `750,588 / 0` | **`0.9478`** / 0.8277 |

> [!NOTE]
> **风动实测亮点与透明边界说明**：
> - **四大刚性物理突破**：相对叶柄附着滑移从 `0.030–0.133` 降为机器零 **`4.13×10⁻¹⁶`**；真实弯曲主脉弧长畸变从 `6.46%–22.74%` 降为 **`5.11×10⁻¹³%`**；叶脉加强各向异性颤振比从近似各向同性 `1.04×–1.66×` 跃升至 **`3.82×–6.46×`**（主脉稳固支撑、薄叶缘灵动微颤）；96 帧动态风弯重载 PLY 的边界违约从旧版 **`5,397,890`** 次清零为 **`0`** 次，同时花盆/基座漂移、分叉口缝隙与移动墨线-叶片跟踪误差全部为 **`0.000000`**。
> - **透明边界说明**：静态原始点云中部分叶片基部与拟合茎干节点之间本就存在固有叶柄长度偏移（最大 `0.84` 源单位），本引擎将其刚性保持而不强行拉扯静态点云；此外当前 `step_ms`（`1.4–6.1 s`）为包含全量离线诊断与逐帧重载认证的评测脚本耗时，纯 GPU 光栅化仅需 **`10.6–24.6 ms/帧`（40–94 FPS）**。

![24 帧茎脉物理风动 + 同步物空间植物 NPR 展示动图](../figures/botanical_iter3_wind_and_npr_showcase.gif)

![旧版全局支点/PCA 风动 vs 新版茎脉耦合风动视觉与定量对比](../figures/botanical_iter3_wind_legacy_vs_stem_vein.png)

![6 种植株 × 4 植物专属 NPR 风格画廊（博物图鉴 / 工笔 / 水墨 / 零越界厚涂）](../figures/botanical_iter3_6species_4style_npr_gallery.png)

![植物器官级 3D 线 NPR 逐层消融矩阵（叶缘 → 茎轮廓与折痕 → 两级叶脉）](../figures/botanical_iter3_organ_npr_ablation.png)

---

## 四、独立门禁与分支归档状态

- **Git 分支**：`opt/botanical-specialist` 最新提交 `f183e0a`（`main` `3f442e0` 与 `opt/line-npr-brep-gs` `bcdadcb` 完整保留，未推送远端）。
- **测试与安全审计**：`pytest -W error::SyntaxWarning tests/` **83/83 全部通过**，[FINAL_VERIFICATION_RECEIPT.json](../results/FINAL_VERIFICATION_RECEIPT.json) 验证 `passed: true`，全核心目录动态 AST 零场景名硬编码、零 `open3d`、`allow_pickle=False`，上游只读目录 **0 文件被修改**。
