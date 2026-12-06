# `universal_botanical` (`v01` → `v02`)：零标注通用植物 3DGS 解构、跨物种/2D剪影嫁接、随机湍流微风与 `v02` 自然手绘交互工作台

本目录完整收录通用植物三维高斯（3DGS）零人工标注结构解构、`v02` 线资产三角色精修、器官级三维异形叶重构、跨株真实三维器官移植、任意 2D 剪影（蝴蝶/飞鸟/手绘镂空花叶）三维嫁接、四尺度随机大气湍流微风、**`v02` 自然植物手绘（方向 1 联合三维树冠 AO/日照阴影/SSS + 方向 2 保边叶脉三维笔触）**以及**本地安全交互式精修与嫁接 Web 工作台**的全部源码、11 份定量评测 JSON、高分辨率实拍消融展板与微风动态 GIF。

- **完整源码目录**：[`../../experiments/universal_botanical_v01/`](../../experiments/universal_botanical_v01/)（15 个后端与 CUDA 模块 `13,180+` 行 + 3 个安全前端与 WebGL2 文件 `3,030` 行 + 15 个评测/服务脚本 + `13/13` 单元与安全测试）
- **全景架构梳理与分阶段实验报告**：
  0. **[项目全景技术架构、模块职责与实验资产总览](reports/project_comprehensive_overview.md)**
  1. [跨植物 3DGS 泛化根因诊断与五场景零标注重建评测报告](reports/universal_botanical_5scene_report.md)
  2. [跨物种多风格预设、无尺度流形形变、园艺疏叶与顶芽萌发报告](reports/cross_species_stylization_and_editing_report.md)
  3. [同株 12 套前卫 3DGS 原生 NPR 风格探索基线报告](reports/npr_12style_same_plant_anthology_report.md)
  4. [器官级三维叶片形态彻底重构与 0.42×–2.05× 尺度重塑报告](reports/leaf_3d_morphological_resynthesis_report.md)
  5. [跨株真实三维器官异种移植（Xenograft）与任意 2D 剪影转 3D 报告](reports/xenograft_and_2d_silhouette_to_3d_report.md)
  6. [四尺度随机大气湍流、Kraichnan 涡旋与叶尖卡门涡街颤振微风报告](reports/stochastic_turbulent_breeze_report.md)
  7. [`v02` 三角色线资产识别精修模型与交互式三维样条精修 Web 编辑器报告](reports/v02_recognition_and_web_editor_report.md)
  8. [`v02` 自然植物手绘风格化报告（方向 1 三维树冠 AO/日照/SSS + 方向 2 占据门控三维笔触）](reports/natural_npr_v02_dir1_dir2_report.md)
  9. [更新版 `v02` 联合光场与保边笔触在跨物种嫁接与四瑞嵌合体上的应用报告](reports/grafted_npr_v02_report.md)
  10. [任意自定义 2D 剪影嫁接接入 `v02` 系统与交互式嫁接/手绘剪影/画风 Web 工作台报告](reports/silhouette_graft_and_web_studio_v02_report.md)
  11. **[方案 4 全链路 CUDA 体素光场、批量三维笔触、显存常驻微风与 `60 FPS` WebGL2 轨迹球加速报告](reports/speed_optimization_v02_report.md)**
  12. **[项目核心成果旗舰动态展廊（5 组高清循环动图 `.gif` / 海报与视频索引）](reports/project_flagship_showcases_gallery.md)**
  13. **[相关研究进展调研与本项目学术新颖性（Novelty）客观论证报告](reports/related_work_and_novelty_assessment.md)**
  14. **[与 *LeafFit*（Eurographics 2026）深度异同剖析与五场景双向同台实测对比报告](reports/leaffit_vs_ours_comparison_report.md)**
  15. **[植物与树叶三维识别、实例分割与几何重建相关研究清单（2006–2026 精选 50 篇）](reports/plant_leaf_recognition_and_reconstruction_literature_list.md)**
- **全部 14 份定量评测 JSON**：[`results/`](results/)
- **服务器大型三维模型与缓存资产 SHA256 索引（`44` 组 `.ply` + `17` 组 `.npz` + `5` 组 `.obj`）**：[`ASSETS_SERVER_ONLY.json`](ASSETS_SERVER_ONLY.json)

---

## 一、五场景零标注三维解构与 `v02` 线资产识别精修

无需任何人工标注与场景名硬编码，自动适配五类支撑体制（旋转体陶盆 `Ficus`、无盆草本 `Brassica`、矩形盆景盘+木座 `Bonsai`、凸截面异形花器 `Garden`、开放花坛 `Flowers`），并在 `v02` 中融合 `C2L50` / `v05` 三角色线资产（遮挡叶缘、内部主脉、木质茎轴）治愈 V 折叶片过切、晋升次级木质细枝：

![v01 vs v02 线资产三角色融合与识别精修对比](figures/v01_vs_v02_recognition_and_line_roles.png)
![人机协同 Web 编辑器五种三维检视模式图谱](figures/editor_5modes_viewport_gallery.png)

---

## 二、`v02` 自然植物手绘风格化（方向 1 + 方向 2）与跨物种/自定义 2D 剪影嫁接

通过**全株联合三维树冠接触 AO + 太阳锥向互投软阴影 + 逆光次表面透射（方向 1）**与**三路自适应保边三维笔触原语（方向 2）**，彻底消除异源嫁接烘焙光割裂缝与旧版 `v01` 抹除接穗本色的缺陷，支持真实跨株器官、8 类解析三维异形叶（五裂红枫、扇形银杏、穿孔龟背竹等）以及**任意 2D 剪影（凤尾蝶、展翅飞鸟、在线镜像手绘多孔剪影）**同株自然共生：

![原始嫁接 vs 旧版 v01 vs 更新版 v02 联合光场与笔触消融对比](figures/grafted_raw_vs_v01_vs_v02_ablation.png)
![3.0x 微距证明：樱榕交界阴影、五裂红枫与银杏缺刻、龟背竹穿孔](figures/grafted_3x_macro_junction_and_cutout_proof.png)
![任意自定义 2D 剪影（蝴蝶/飞鸟/水青蛾/手绘三孔星莲）v02 四大画风矩阵](figures/silhouette_graft_v02_4specimens_x_4styles.png)
![Web 工作台交互点选/分区框选、2D 剪影嫁接与实时切换 v02 画风流程](figures/studio_interactive_graft_and_npr_workflow.png)

---

## 三、四尺度随机湍流微风动态表现（零“浴帘笔触闪烁” · `0.0000` 盆座漂移）

![4 组跨物种嫁接 v02 手绘植株在四尺度随机湍流微风中的动态表现](figures/anim_grafted_v02_4master_breeze.gif)
![4 组自定义 2D 剪影嫁接 v02 手绘植株在随机湍流微风中的鲜活摇曳](figures/anim_silhouette_graft_v02_breeze.gif)

---

## 四、全链路 CUDA 三维体素光场、显存常驻微风与 `60 FPS` WebGL2 轨迹球加速

将三维树冠 AO/太阳软阴影由 CPU `cKDTree`（`4.78 s`）升级为 **CUDA 三维体素可分离高斯卷积（`52–78 ms`，最高 74.8× 提速）**，完整 `v02` 手绘笔触合成提速 **14.3×–33.4×**（`~150 ms`），显存常驻四尺度湍流微风单帧步进提速最高 **111.3×**（`5.3–9.2 ms/帧`），并在 Web 工作台中集成客户端 **`60 FPS` WebGL2 三维高斯轨迹球自由旋转/滚轮缩放预览**：

![五场景与七阶段延迟加速基准图](figures/speed_v02_cpu_vs_cuda_benchmark_chart.png)
![CPU 参考与 CUDA 加速 3.0x 微距画质一致性对比](figures/speed_v02_cpu_vs_cuda_visual_parity.png)


---

## 四（续）、旗舰全链路展示动图与 *LeafFit*（Eurographics 2026）双向同台实测对比

![展示 1：零标注全链路解构与手绘转化 360° 巡礼](figures/showcase_01_pipeline_anatomy_360.gif)
![展示 3：跨株真实 3D 移植、四瑞异形叶与 2D 凤尾蝶剪影共生](figures/showcase_03_xenograft_chimera_and_2d_silhouette.gif)
![LeafFit (EG 2026) 与本项目四场景同台视觉对比展板](figures/leaffit_vs_ours_head_to_head.png)
![LeafFit 与本项目五场景视觉保真度、存储体积与六维能力对比](figures/leaffit_vs_ours_quantitative_chart.png)

---

## 五、一键复现、测试与启动交互工作台命令

```bash
PY=/mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/env/bin/python
cd experiments/universal_botanical_v01

# 1. 运行全部 13 项单元、CUDA 加速一致性与 Web 安全/隔离测试
CUDA_VISIBLE_DEVICES=1 $PY -W error::SyntaxWarning -m unittest discover -s tests -v

# 2. 五场景零标注重建与 v02 线资产精修基准
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_universal_5scene_benchmark.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_v02_recognition_benchmark.py

# 3. 器官级三维叶形重构、跨株异种移植与四尺度随机湍流微风
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_morphological_transmutation_showcase.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_xenograft_and_silhouette_showcase.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_stochastic_breeze_showcase.py

# 4. v02 自然植物手绘、跨物种嫁接、自定义 2D 剪影嫁接与 CUDA 加速评测
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_natural_npr_v02_showcase.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_grafted_npr_v02_showcase.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_silhouette_v02_and_studio_showcase.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_speed_optimization_v02_benchmark.py

# 5. 渲染 5 组旗舰展示动图/视频 & 运行与 LeafFit (EG 2026) 双向同台对比基准
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_project_flagship_showcases.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_leaffit_vs_ours_benchmark.py --leaffit-repo-dir /path/to/leaf_fit

# 6. 启动 60 FPS WebGL2 轨迹球 + CUDA 显存加速 Web 工作台 (http://127.0.0.1:18790)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_organ_editor_server.py --host 127.0.0.1 --port 18790 --scene ficus
```
