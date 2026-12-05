# 通用三维高斯植物解构、形态嫁接、随机微风与 `v02` 自然手绘工作台 — 项目全景梳理报告

## 1. 项目定位与当前工程规模总览

本项目工作区位于 `/home/u00134/.gemini/antigravity/scratch/universal_botanical_v01`（说明文档见 [README.md](../../../experiments/universal_botanical_v01/README.md)），旨在将原始无语义标签的三维高斯点云（3DGS）自动转化为**可逐叶编辑、可跨物种/跨维度嫁接、可物理微风驱动、可自然手绘风格化、且支持人机交互精修**的结构化三维植物表示（`UniversalBotanicalModel`）。

### 1.1 盘点规模与核心红线核验状态

| 维度 | 统计规模 | 核验状态 |
| :--- | :--- | :--- |
| **核心算法与服务包 (`universal_botanical/`)** | **15 个 Python 模块**（新增 `gpu_accel_v02.py`），共 **`13,180+` 行** | 全部核心模块通过 AST 审计：**0 处硬编码场景名** |
| **Web 交互工作台前端 (`web_static/`)** | **3 个静态文件**（HTML / CSS / Vanilla JS + WebGL2 轨迹球），共 **`2,990+` 行** | 严格动态 Nonce CSP、CSRF 令牌、**0 处 `innerHTML` / 内联脚本** |
| **评测、渲染与服务脚本 (`scripts/`)** | **13 个可执行脚本**，共 **`5,515+` 行** | 覆盖基准重建、形态重构、异种/剪影嫁接、微风、`v02` NPR、CUDA 加速基准与 Web 服务 |
| **自动化单元与安全测试 (`tests/`)** | **13 项端到端测试**（`997` 行） | **`13 / 13` 全部通过**（含写边界隔离、AST 零硬编码、CSRF/CDR 上传拦截、CUDA 风场一致性与零漂移） |
| **沉淀实验资产 (`outputs/`)** | **13 个实验子目录** | 含 **`44` 个标准 SH3 `.ply`**、`17` 个 `.npz` 缓存、`52+` 幅对比展板、`15` 组动态 `.gif` |
| **物理与工作区安全红线** | 盆/座/台编辑与微风漂移 **`0.0000 p_med`** | 上游参考目录保持 100% 只读未触碰；全部 I/O 强制 `allow_pickle=False` |

---

## 2. 全链路五层技术架构拓扑

```mermaid
flowchart TB
    subgraph L1["第一层：零标注三维结构解构与 v02 线资产精修层"]
        M1["schema_and_io.py<br/>统一模型与安全沙箱 I/O"]
        M2["basal_and_domains.py<br/>五体制盆/座/地床与木质主干发现"]
        M3["organ_partitioner.py<br/>抗叶脉 2D->3D 投票与曲面缝合"]
        M4["adaptive_lamina_and_graph.py<br/>24点周期/尖端样条与运动学图"]
        M5["recognition_refiner.py<br/>v02 V折缝合 · 三角色线资产 · 置信度队列"]
    end

    subgraph L2["第二层：器官级几何重塑、跨株移植与 2D 剪影转 3D 层"]
        M6["stylize_and_edit.py<br/>园艺修剪/萌发 · 流形弯曲 · v01 基础风格"]
        M7["morphological_resynthesis.py<br/>0.42x-2.05x 尺度重塑 · 8种解析异形叶重构"]
        M8["organ_xenograft_and_silhouette.py<br/>跨株真实3D供体库 · 2D剪影中轴EDT转3D"]
    end

    subgraph L3["第三层：v02 自然植物手绘与跨物种嫁接融合层"]
        M9["natural_npr_v02.py<br/>方向1：三维树冠AO+日照阴影+逆光SSS<br/>方向2：占据门控叶脉三维笔触+花瓣点彩"]
        M10["grafted_npr_v02.py<br/>全株联合三维重光照 · 保边镂空笔触<br/>内置6类蝶鸟花剪影 + 安全CDR自定义剪影入库"]
    end

    subgraph L4["第四层：多尺度随机大气湍流动力学层"]
        M11["stochastic_wind.py<br/>Kraichnan三维涡旋 + OU阵风 + 卡门涡街叶尖颤振"]
    end

    subgraph L5["第五层：人机协同三维精修与交互嫁接画风工作台"]
        M12["interactive_editor_engine.py<br/>6种视口模式 · 5大三维编辑/嫁接工具 · 25步撤销栈"]
        M13["web_editor_server.py + web_static/*<br/>127.0.0.1:18790 安全服务 + 在线对称手绘剪影板"]
    end

    M1 --> M2 --> M3 --> M4 --> M5
    M5 --> M6 & M7 & M8 & M9 & M11 & M12
    M7 & M8 & M9 --> M10
    M10 & M11 --> M12 --> M13
```

---

## 3. 五大技术板块逐层梳理与核心指标

### 板块一：零人工标注多物种三维解构与 `v02` 线资产精修
1. **五类基底支撑体制自适应发现**（[basal_and_domains.py](../../../experiments/universal_botanical_v01/universal_botanical/basal_and_domains.py)）：无需预设植物种类，基于三维点云几何轮廓与多视角深度跳变自动区分旋转体花盆、无盆裸株、矩形盆景盘+木几、凸截面异形花器与开放花坛地床，并提取三次夹持 B 样条木质茎干骨架。
2. **抗叶脉误切曲面分叶与 `v02` 线资产三角色融合**（[organ_partitioner.py](../../../experiments/universal_botanical_v01/universal_botanical/organ_partitioner.py)、[recognition_refiner.py](../../../experiments/universal_botanical_v01/universal_botanical/recognition_refiner.py)）：将 `C2L50` 二维线条与 `v05` 三维曲线解耦为**遮挡叶缘线（切分信号）**、**叶片内部主脉线（缝合保持信号）**与**茎轴支撑线**，结合接缝邻域（$18\,p_{\text{med}}$）二面角残差缝合大曲率折叠叶片，并将细长棕木色枝条自动晋升为次级茎干链。

| 规范场景 | 自动识别支撑体制 | 总高斯核数 | 器官数 (`v01` → `v02`) | `v02` 薄片叶 / 体积簇 | 木质茎干链 (`v01` → `v02`) | 平均识别置信度 | 留出视角混合轮廓 IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ficus`** | `AXISYMMETRIC_LATHE`（旋转体陶盆） | `284,835` | `212` → **`208`** | `109` / `99` | `5` → **`8`** | `79.9%` | `89.09%` |
| **`brassica`** | `NO_ENCLOSED_SUPPORT`（无盆草本） | `214,598` | `477` → **`469`** | `97` / `372` | `0` → `0` | `77.2%` | `93.23%`（主叶 A/C 达 `100%` 完整） |
| **`bonsai`** | `RECTANGULAR_TRAY_LOFT`（方盘+木座） | `103,634` | `162` → **`160`** | `49` / `111` | `1` → **`2`** | `80.9%` | `95.92%` |
| **`garden`** | `CONVEX_SECTION_LOFT`（凸截面花器+台面） | `83,437` | `101` → **`100`** | `7` / `93` | `1` → **`2`** | `67.6%` | `95.87%` |
| **`flowers`** | `OPEN_GROUND_BED`（开放户外花坛） | `243,189` | `154` → **`153`** | `67` / `86` | `0` → `0` | `81.5%` | `96.23%` |

---

### 板块二：器官级三维形态重塑、真实跨株嫁接与任意 2D 剪影转 3D
1. **解析三维异形叶片重合成**（[morphological_resynthesis.py](../../../experiments/universal_botanical_v01/universal_botanical/morphological_resynthesis.py)）：蒸馏每片真实叶的本征叶绿素与 SH3 光照场 $M_o(\xi,\eta)$，在精确叶柄基部铰链 $\mathbf{p}_{\text{base},o}$ 上重构 **8 种彻底改变拓扑与尺度的三维叶形**（`0.42x` 微缩盆景叶、`2.05x` 巨型阔叶、五裂掌状红枫、二裂扇形银杏、三维内孔穿孔龟背竹、1 裂 9 复合羽状蕨叶、折纸 V 褶莲花叶、320° 螺旋卷叶）。
2. **跨株真实 3D 器官异种移植（Xenograft）与任意 2D 剪影转 3D**（[organ_xenograft_and_silhouette.py](../../../experiments/universal_botanical_v01/universal_botanical/organ_xenograft_and_silhouette.py)）：
   - 从任意供体植株自动挖掘高纯度真实扫描花团/叶片（去浮尘核、叶柄归一化），跨物种移植至宿主叶柄铰链；
   - 支持任意黑白/透明 2D 剪影（含不连通飞岛与多重内孔），通过欧氏距离中轴变换（Medial-Axis EDT）自动生成三维主肋隆起与内外孔保边曲面核。

---

### 板块三：`v02` 自然植物手绘风格化（方向 1 + 方向 2）及全模态嫁接融合
针对早期 `v01` NPR（[stylize_and_edit.py](../../../experiments/universal_botanical_v01/universal_botanical/stylize_and_edit.py)）存在的“无树冠明暗层次、塑料硬色块、抹除嫁接本色、团簇细针伪影”等不自然根源，在 [natural_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/natural_npr_v02.py) 与 [grafted_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/grafted_npr_v02.py) 中实现了两代跃升：
- **方向 1（三维植物光场与本征设色）**：在完整植株（或砧木+异源接穗联合点云）上统一计算多尺度三维树冠接触环境光遮蔽（Canopy AO）、太阳锥向互投软阴影、空间平滑外法向与叶缘逆光次表面透射（Backlit SSS），在消除嫁接烘焙光割裂缝的同时完整保留粉樱、霜枫、金银杏、石青凤尾蝶、青瓷飞鸟与原生翠叶各自的本征色彩与叶脉肌理。
- **方向 2（三路自适应保边三维笔触原语）**：
  1. 原生/供体薄片叶：实体占据门控叶脉流向笔触 + 书法中脉；
  2. 立体花团簇：切向旋涡圆润花瓣点彩块（彻底消除海胆细针）；
  3. 精细镂空与任意 2D 剪影接穗（枫叶裂口、银杏缺刻、龟背竹内孔、蝶翅眼斑、飞鸟羽孔、手绘多孔剪影）：锁定解析/轮廓采样坐标 + 辐射叶脉切向笔触 + 内缩双表皮鬃毛层，实现**手绘笔触感与 100% 锐利镂空边缘兼得**。
- **四大自然艺术流派预设**：`oga_ghibli_gouache`（男鹿和雄·吉卜力自然水粉）、`plein_air_impasto`（外光派厚涂油画）、`song_ink_celadon`（宋画院体没骨水墨矿物设色）、`curtis_botanical_watercolor`（博物志透明水彩），均配专属宣纸/冷压水彩纸肌理底。

---

### 板块四：四尺度随机大气湍流与叶尖卡门涡街颤振模拟
在 [stochastic_wind.py](../../../experiments/universal_botanical_v01/universal_botanical/stochastic_wind.py) 中摒弃了全树同频正弦摇摆，构建四尺度无漂移周期物理风场：
1. 宏观准周期主风向包络 + Ornstein-Uhlenbeck 随机阵风；
2. 树冠行进阵风波前 $\phi_{\text{adv}}(\mathbf{x}, t)$（制造前枝先动、后枝跟进的气浪涟漪）；
3. Kraichnan 三维无散冻结湍流涡旋谱（邻近分枝异步错落，跨器官相位同步率由同频摇摆的 `0.996` 降至自然去相关的 **`0.506`**）；
4. 气动弹性叶尖卡门涡街高频扭转颤振（Strouhal 脱落谐波），且由于三维手绘笔触刚性附着于叶柄铰链，微风动画中**零屏幕空间“浴帘闪烁”**，花盆/底座/花坛漂移严格为 **`0.0000 p_med`**。

---

### 板块五：人机协同三维器官精修、交互嫁接与手绘剪影 Web 工作台
由 [interactive_editor_engine.py](../../../experiments/universal_botanical_v01/universal_botanical/interactive_editor_engine.py)、[web_editor_server.py](../../../experiments/universal_botanical_v01/universal_botanical/web_editor_server.py) 与 [web_static/](../../../experiments/universal_botanical_v01/universal_botanical/web_static/index.html) 构成（默认监听本地回环端口 `127.0.0.1:18790`，规避本机 AnkiConnect `8765` 端口冲突）：
- **6 大视口检视与成图模式**：`1. 真实混合渲染`、`2. 实例分叶 ID`、`3. 置信度热力图`、`4. 三角色线资产`、`5. 随机微风检验`（支持一键自动微风播放）、`6. 🎨 v02 自然手绘成图`。
- **5 大交互编辑与创作工具**：
  1. **深度门控点选 / 多选三维合并（Merge）**（例如一键将 `Brassica` 折痕待核验叶由 `75.76%` 修复至 `99.88%` 完整单叶）；
  2. **2D 折线三维射线平面切分（Split）**（含跨缝高斯核保 SH3 一分为二分裂）；
  3. **首层深度门控 3D 高斯画笔重归属（Brush）**（绝不误伤后方背景叶片）；
  4. **24 控制点周期三次 B 样条极径与叶柄铰链 `p_base` 实时拖拽**；
  5. **🌸 交互点选/扫选/六分区嫁接 & 在线镜像对称 2D 剪影手绘画板**：支持内置 6 款剪影、安全 CDR 本地图片上传、在线镜像打孔手绘剪影、8 类三维异形叶与跨株真实扫描供体自由混搭嫁接，配合 25 步撤销/重做栈与标准 `.npz` / SH3 `.ply` 原子导出。

---

## 4. 全项目代码模块、执行脚本与实验输出目录速查索引

### 4.1 核心代码模块清单（`universal_botanical/`）

| 模块文件 | 行数 | 核心职责 |
| :--- | :---: | :--- |
| [schema_and_io.py](../../../experiments/universal_botanical_v01/universal_botanical/schema_and_io.py) | `717` | 统一数据结构、周期/夹持 B 样条数学库、路径白名单沙箱、原子写入与标准 SH3 PLY 导出 |
| [basal_and_domains.py](../../../experiments/universal_botanical_v01/universal_botanical/basal_and_domains.py) | `628` | 零标注五体制盆/座/地床发现、三族容器曲面拟合与木质主干链提取 |
| [organ_partitioner.py](../../../experiments/universal_botanical_v01/universal_botanical/organ_partitioner.py) | `848` | 无颜色先验多视角 2D 叶片单元提取、三维共识聚类、抗叶脉曲面合并与跨缝 M2 精修 |
| [adaptive_lamina_and_graph.py](../../../experiments/universal_botanical_v01/universal_botanical/adaptive_lamina_and_graph.py) | `512` | 24 控制点周期/叶尖锐度样条拟合、三维运动学树挂载与 CUDA SH3 光栅化混合渲染器 |
| [recognition_refiner.py](../../../experiments/universal_botanical_v01/universal_botanical/recognition_refiner.py) | `1001` | `v02` 三角色线资产分类、V 折二面角接缝缝合、次级木质细枝晋升与 AI 待核验队列评分 |
| [stylize_and_edit.py](../../../experiments/universal_botanical_v01/universal_botanical/stylize_and_edit.py) | `1450` | 园艺修剪与顶端萌发、三维流形雕塑变形（迎风/垂柳/螺旋/盆景曲干）及早期 `v01` 风格基线 |
| [morphological_resynthesis.py](../../../experiments/universal_botanical_v01/universal_botanical/morphological_resynthesis.py) | `714` | 本征叶表观蒸馏、`0.42x–2.05x` 尺度重塑与枫/银杏/龟背竹/九羽蕨等 8 类三维叶形重构 |
| [organ_xenograft_and_silhouette.py](../../../experiments/universal_botanical_v01/universal_botanical/organ_xenograft_and_silhouette.py) | `759` | 跨株真实扫描三维供体器官挖掘移植引擎 + 任意 2D 剪影中轴 EDT 转三维叶片引擎 |
| [stochastic_wind.py](../../../experiments/universal_botanical_v01/universal_botanical/stochastic_wind.py) | `502` | 四尺度随机大气湍流、行进阵风波、Kraichnan 三维涡旋与卡门涡街叶尖高频颤振引擎 |
| [natural_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/natural_npr_v02.py) | `1008` | 自然植物手绘 `v02` 核心：三维树冠 AO/太阳软阴影/SSS（方向 1）与占据门控叶脉三维笔触（方向 2） |
| [grafted_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/grafted_npr_v02.py) | `1109` | 跨物种移植、解析异形叶与任意 2D 剪影（含内置 6 类剪影与安全 CDR 上传）的 `v02` 联合光场笔触引擎 |
| [gpu_accel_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/gpu_accel_v02.py) | `1557` | CUDA 三维体素可分离卷积光场、精确三维欧氏占空批量笔触、100% 显存常驻点云与零拷贝湍流微风引擎 |
| [interactive_editor_engine.py](../../../experiments/universal_botanical_v01/universal_botanical/interactive_editor_engine.py) | `1741` | 有状态交互编辑会话内核：免解压快速相机、显存常驻渲染、点选/扫选/合并/切分/3D画笔/交互嫁接与撤销栈 |
| [web_editor_server.py](../../../experiments/universal_botanical_v01/universal_botanical/web_editor_server.py) | `608` | 本地回环安全 Web 服务端（CSRF、HttpOnly 会话、Nonce CSP、`/api/viewport.jpg` 与 `/api/webgl_cloud`） |
| [index.html](../../../experiments/universal_botanical_v01/universal_botanical/web_static/index.html) / [editor.js](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.js) / [editor.css](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.css) | `3030` | 纯安全 DOM API 三栏交互工作台、`60 FPS` WebGL2 三维点云自由轨迹球、在线对称手绘剪影板与微风播放器 |

### 4.2 可执行脚本与沉淀实验资产对照表（`scripts/` ↔ `outputs/`）

| 阶段 | 执行脚本 | 对应输出目录与定量 JSON | 核心沉淀内容 |
| :--- | :--- | :--- | :--- |
| **1. 五场景零标注重建** | [run_universal_5scene_benchmark.py](../../../experiments/universal_botanical_v01/scripts/run_universal_5scene_benchmark.py) | [UNIVERSAL_5SCENE_BENCHMARK.json](../results/UNIVERSAL_5SCENE_BENCHMARK.json) | 5 场景 `v01` 模型缓存、5 组标准 `.ply`、`8x` 超微距叶缘锐度对比 |
| **2. `v02` 识别精修基准** | [run_v02_recognition_benchmark.py](../../../experiments/universal_botanical_v01/scripts/run_v02_recognition_benchmark.py) | [V02_RECOGNITION_BENCHMARK.json](../results/V02_RECOGNITION_BENCHMARK.json) | 5 场景 `model_v02_cache.npz`、三角色线资产缓存与置信度审计 |
| **3. 园艺编辑与流形雕塑** | [run_cross_species_editing_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_cross_species_editing_showcase.py) | [CROSS_SPECIES_EDITING_REPORT.json](../results/CROSS_SPECIES_EDITING_REPORT.json) | 树冠修剪、新芽萌发、迎风/垂柳/曲干三维流形变形与 `.ply` |
| **4. 早期 12 风格探索基线** | [run_12style_npr_anthology.py](../../../experiments/universal_botanical_v01/scripts/run_12style_npr_anthology.py) | [NPR_12STYLE_ANTHOLOGY_REPORT.json](../results/NPR_12STYLE_ANTHOLOGY_REPORT.json) | 早期 `v01` 12 预设探索（作为后续 `v02` 自然化研究对照基线） |
| **5. 彻底三维叶形重构** | [run_morphological_transmutation_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_morphological_transmutation_showcase.py) | [MORPHOLOGICAL_RESYNTHESIS_REPORT.json](../results/MORPHOLOGICAL_RESYNTHESIS_REPORT.json) | 8 类解析异形叶、`0.42x–2.05x` 连续生长动画与 6 物种嵌合体 |
| **6. 跨株移植与 2D 剪影** | [run_xenograft_and_silhouette_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_xenograft_and_silhouette_showcase.py) | [XENOGRAFT_AND_SILHOUETTE_REPORT.json](../results/XENOGRAFT_AND_SILHOUETTE_REPORT.json) | 真实跨株 3D 器官移植矩阵与 6 类二值剪影转全树三维叶片 |
| **7. 四尺度随机湍流微风** | [run_stochastic_breeze_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_stochastic_breeze_showcase.py) | [STOCHASTIC_WIND_REPORT.json](../results/STOCHASTIC_WIND_REPORT.json) | 同频 vs 湍流微风对比、三维 Lissajous 叶尖轨迹谱与 4 组 GIF |
| **8. 人机协同修复验证** | [run_editor_workflow_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_editor_workflow_showcase.py) | [EDITOR_WORKFLOW_REPORT.json](../results/EDITOR_WORKFLOW_REPORT.json) | 5 视口模式图谱与一键合并/划线切分/样条精修前后对比 |
| **9. `v02` 自然植物手绘** | [run_natural_npr_v02_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_natural_npr_v02_showcase.py) | [NATURAL_NPR_V02_REPORT.json](../results/NATURAL_NPR_V02_REPORT.json) | `v01` vs `v02` 正面对比、方向 1 vs 方向 1+2 消融及 4 大流派画廊 |
| **10. 跨物种嫁接 `v02` 融合** | [run_grafted_npr_v02_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_grafted_npr_v02_showcase.py) | [GRAFTED_NPR_V02_REPORT.json](../results/GRAFTED_NPR_V02_REPORT.json) | 半冠樱榕共生、四瑞百宝树、古桩秋枫等 8 组 `.ply` 与 `3.0x` 微距图 |
| **11. 自定义剪影嫁接与工作台** | [run_silhouette_v02_and_studio_showcase.py](../../../experiments/universal_botanical_v01/scripts/run_silhouette_v02_and_studio_showcase.py) | [SILHOUETTE_GRAFT_AND_STUDIO_V02_REPORT.json](../results/SILHOUETTE_GRAFT_AND_STUDIO_V02_REPORT.json) | 蝴蝶/飞鸟/手绘三孔星莲 `v02` 矩阵、工作台实机流程与微风 GIF |
| **12. 方案 4 CUDA 加速基准** | [run_speed_optimization_v02_benchmark.py](../../../experiments/universal_botanical_v01/scripts/run_speed_optimization_v02_benchmark.py) | [SPEED_OPTIMIZATION_V02_REPORT.json](../results/SPEED_OPTIMIZATION_V02_REPORT.json) | 5 场景 + 嫁接树 CPU vs CUDA 14×–111× 提速图表与 `3.0×` 微距一致性验证 |
| **13. 启动本地交互工作台** | [run_organ_editor_server.py](../../../experiments/universal_botanical_v01/scripts/run_organ_editor_server.py) | `outputs/editor_silhouettes_v02/` & `outputs/editor_refined_v02/` | 启动 `http://127.0.0.1:18790` 60 FPS WebGL2 轨迹球 + CUDA 显存加速工作台 |

---

## 5. 当前项目健康度与后续自然演进方向

- **健康度总结**：全套代码结构清晰、无历史冗余脚本堆积、无跨目录写污染、12 项单元与 Web 安全测试全绿通过，全部 `.npz` 模型缓存与 `.ply` 标准三维高斯资产均已落盘就绪。
- **后续高价值演进方向备选**：
  1. **NPR `v02` 方向 3（视角自适应水墨飞白轮廓线与背景宣纸留白晕染）**：利用我们在 `recognition_refiner.py` 中已分离好的**三角色线资产（遮挡叶缘 vs 叶内主脉 vs 茎轴）**，在实时相机视角下仅沿外轮廓与主干叠加强弱顿挫的毛笔勾勒或水彩湿边晕染（Wet-on-Wet Edge Darkening）；
  2. **四维生长-落叶-四季物候连续循环（4D Phenology & Leaf-Fall Simulation）**：结合顶端萌发、尺度生长（`0.4x -> 1.2x`）、叶绿素向花青素/类胡萝卜素的物候渐变以及在强阵风下的**叶片脱柄飘落物理模拟**；
  3. **工作区绑定与一键打包论文/演示素材集**：可将 `/home/u00134/.gemini/antigravity/scratch/universal_botanical_v01` 设为当前活跃工作区，或按章节导出高分辨率论文插图与交互演示视频。
