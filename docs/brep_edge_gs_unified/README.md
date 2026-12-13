# SIGGRAPH / TOG v08｜*Bound to Bloom* × *Veins in the Wind*

**14 种植物 · 48 个风动相位 · [127/127 项测试通过](results/FINAL_VERIFICATION_RECEIPT.json)**

[总报告](reports/siggraph_bound_to_bloom_veins_master_report.md) · [综合评测](results/SIGGRAPH_MASTER_TABLES.md) · [联合评审与路线图](reports/botanical_joint_review_roadmap_v08.md) · [源码](../../experiments/brep_edge_gs_unified/) · [服务器资产与 SHA-256](ASSETS_SERVER_ONLY.json)

![叶缘约束与风中叶脉全景](figures/siggraph_bound_to_bloom_hero_teaser.png)

![叶缘与叶脉联合风动演示，20 FPS](figures/siggraph_unified_showcase_20fps.gif)

## P2 GPU-Resident Real-Time Playback｜GPU 常驻实时回放

在共享的 RTX A6000 上，8 种植物共测量 9,600 帧。M3 风动、曲线传输与整圈叶缘约束均在 GPU 上完成，计时期间未发生主机与设备间的数据传输。以 800×800 分辨率、P95 帧耗时 ≤ 33.3 ms 为标准，**8/8 组写实渲染和 22/32 组风格化渲染达标**。

[P2 技术报告](reports/siggraph_p2_gpu_runtime_report.md) · [分物种与风格的性能表](results/SIGGRAPH_P2_GPU_TABLES.md) · [原始数据与视频索引](ASSETS_SERVER_ONLY.json)

![8 种植物的 GPU 回放延迟、启动时间与误差对比](figures/p2_gpu_realtime_benchmark.png)

![榕树与木芙蓉双株环绕、风动与风格切换预览](figures/p2_realtime_orbit_wind_npr_20fps.gif)

双株环绕演示含风格渐变，实测帧耗时中位数为 87.10 ms（11.48 FPS）。GIF 的 20 FPS 和视频的 60 FPS 均为编码帧率。

复现 P2（源提交 `859f5bc`）需先配置 RaDe-GS 与 CUDA，并备齐 [服务器索引](ASSETS_SERVER_ONLY.json) 中的 Rank 1 和 master 实验输入。在仓库根目录运行以下命令。

```bash
cd experiments/brep_edge_gs_unified
source scripts/environment.sh
"$py" scripts/run_siggraph_p2_gpu_benchmark.py all
```

## Bound to Bloom｜整圈叶缘约束

在 Ficus 的 200 个 Blender 测试视角上，校准后的 V4+Refined 将轮廓外的 alpha 溢出量从 V2 的 745.71 px 降至 **214.59 px**，PSNR 从 29.422 提升至 **29.669 dB**。重新载入 SH3 后，二维、三维和叶片厚度检查均记录到 **0 次越界**。[叶缘实验表](results/SIGGRAPH_RANK1_TABLES.md)

![16 倍放大下的叶缘溢出对比](figures/rank1_bound_to_bloom_16x_killer_figure.png)

## Veins in the Wind｜叶脉力学与局部接触

在双叶独立冲量实验中，两片叶子相距 2 sp 时，全局样条 M1 的冲量泄漏率为 84.5%。局部叶脉模型 M3 在 2 至 48 sp 的所有测试间距下均为 **0%**。叶脉刚度从 0.25 倍提高至 4 倍时，叶尖偏移从 19.04 sp 减至 4.84 sp。[力学消融表](results/SIGGRAPH_RANK2_TABLES.md) · [双叶动画](figures/rank2_two_leaf_impulse_and_vein_20fps.gif) · [碰撞数据](results/collision.csv)

![局部接触与叶脉刚度消融实验](figures/rank2_veins_in_the_wind_ablation_figure.png)

---

# BRepEdgeGS v07｜从植物器官线到风中茎叶连续性

**14 种植物，6 种核心样本 + 8 种未见样本（OOD）**。同一套三维器官线用于约束叶缘与茎表面的高斯分布、定位绘画笔触，并在风动时传递枝条与叶脉的形变。未见组中，7 株从原始 SH3 PLY 估计生长方向，Garden 使用已配准的茎图与相机。

[源码与环境说明](../../experiments/brep_edge_gs_unified/README.md) · [复现命令](#reproduce) · [验证回执](results/FINAL_VERIFICATION_RECEIPT.json) · [服务器资产索引](ASSETS_SERVER_ONLY.json) · [发布清单](PUBLICATION_MANIFEST.json)

## 风中茎叶接点的 8× 对比

在 8 株植物的 48 个风动相位中，对静止距离小于 3.5 sp 的活跃高斯点对，逐对统计距离增量峰值。**增量超过 3 sp 的点对从 138,227 降至 0**，最大增量从 140.77 sp 降至 1.72 sp。1 sp 为活跃高斯中心最近邻距离的中位数。

![茎叶连接处的八倍局部放大](figures/stem_leaf_junction_8x_before_after.png)

![接触耦合前后的动态对比，20 FPS](figures/stem_leaf_before_after_20fps.gif)

## 四个里程碑与实测数据

| 阶段 | 方法与验证 | 定量表 |
|---|---|---|
| 1 · Organ-aware lines | v07 将闭合叶缘、主脉、侧脉与带半径的茎段分别建模，主脉从叶柄起始。 | [器官线](results/BOTANICAL_ITER1_TABLES.md) |
| 2 · Dual-axis B-Rep Gaussian clamping | 双轴约束控制叶缘与茎部的高斯外溢。物空间笔触支持博物图鉴、工笔、水墨与厚涂四种 NPR 风格。 | [双轴约束](results/BOTANICAL_ITER2_TABLES.md) · [风动与 NPR](results/BOTANICAL_ITER3_TABLES.md) · [未见组](results/BOTANICAL_GENERALIZATION_TABLES.md) |
| 3 · Wind v3 | 二阶阻尼气动弹性模型（damped aeroelasticity）让枝条连续弯曲，保留叶尖相位滞后。 | [自然度诊断](results/BOTANICAL_WIND_V3_TABLES.md) |
| 4 · Contact coupling | 茎叶物理接触耦合消除上述阈值内的开裂。原始验证记录显示，624 帧 PLY 重载中越界帧为 **0/624**，pytest **100/100** 通过。 | [接触连续性](results/BOTANICAL_STEM_LEAF_CONTINUITY_TABLES.md) |

### 专题报告

1. [核心六种植物的器官线、双轴约束与 NPR](reports/botanical_specialist_final_report.md)
2. [八种未见植物的零样本泛化与误差分析](reports/botanical_zeroshot_generalization_report.md)
3. [Wind v3 阻尼、惯性与自然度](reports/botanical_wind_v3_report.md)
4. [茎叶接触耦合与逐帧重载验证](reports/botanical_stem_leaf_continuity_report.md)

## Wind v3 与植物绘画

![四种植物的自然微风与同步笔触](figures/wind_v3_natural_showcase_20fps.gif)

![核心组从器官线到风动与风格化的全流程](figures/botanical_specialist_hero_teaser.png)

![未见组的八种植物与四种绘画风格](figures/gen_8unseen_4style_npr_gallery.png)

<a id="reproduce"></a>

## 复现命令

源版本为 `brep_edge_gs_unified` 的 `opt/botanical-specialist` 分支，提交 `5e89243`。在已配置 RADE-GS、CUDA、相邻重建工作区及数据集的主机上运行。先按本机路径配置 [环境脚本](../../experiments/brep_edge_gs_unified/scripts/environment.sh) 并提供本地 `brep_unified/input_roots.json`。大型 PLY、NPZ 与 MP4 保留在服务器，索引路径相对于源项目根目录。

```bash
cd experiments/brep_edge_gs_unified
source scripts/environment.sh
"$py" scripts/run_botanical_iter1_lines.py
"$py" scripts/run_botanical_iter2_clamping.py
"$py" scripts/run_botanical_iter3_wind_and_npr.py
"$py" scripts/run_botanical_zeroshot_generalization.py
"$py" scripts/run_botanical_wind_v3_showcase.py
"$py" scripts/botanical_contact_release.py
"$py" -W error::SyntaxWarning -m pytest tests/
```

在保留完整历史实验输出的主机上，另运行 `"$py" scripts/run_unified_pipeline.py verify-all` 核对全项目产物。各阶段的原始统计见[结果目录](results/)。
