# *LeafFit*（Eurographics 2026）与本项目（`Universal Botanical v02`）深度异同剖析与双向实测对比报告

> [!IMPORTANT]
> **核心对比定论（基于论文全文公式对齐 + 双方官方数据与源码双向同台实测）**
> *LeafFit*（Luo & Umetani, *Computer Graphics Forum / Eurographics 2026*, `arXiv:2602.11577v1`）与本项目处于 **“问题起点相通、核心目标正交、能力边界高度互补”** 的关系：
> - ***LeafFit* 的核心长板（模型轻量化与传统网格管线导出）**：针对**预先人工裁剪去背景、叶片形态高度同质的稀疏阔叶单株（5–27 片叶）**，通过“单一片状模板网格 + $K=32$ 移动最小二乘（MLS）顶点着色器实例化”，将 `12–30 MB` 的 3DGS 压缩至 **`0.22–1.13 MB`**（压缩率达 **`17×–130×`**），并在传统光栅化游戏引擎中实现 **`> 11,980 FPS`** 的网格渲染帧率。
> - **本项目（`Universal Botanical v02`）的核心长板（复杂异构植物结构保真、跨物种镂空嫁接、三维光场手绘与湍流微风）**：不丢弃原生 3DGS 辐射场（100% 保持标准 SH3 `.ply`），通过**零标注五体制盆/座/地床自动隔离 + 三角色特征线抗叶脉过切分割 + 逐叶 24 点周期 B 样条与三维体积花团簇双模态建模**，在 `Ficus`（`208` 重叠轮生器官 + 陶盆）、`Bonsai`（`111` 立体花团 + 矩形盆景盘）及**跨物种多孔 2D 剪影嫁接树**上取得 **`28.18–48.50 dB`** 的视角保真度（较 *LeafFit* 提升 **`+10.9 至 +31.9 dB`**），并独有支持 **多孔拓扑重构、全株三维体素 AO/SSS 保边手绘（`148–265 ms`）与显存常驻四尺度湍流微风（`5.3–9.2 ms/帧`）**。

---

## 一、研究动机与方法论的四大共通点（Similarities）

通过精读 *LeafFit* 论文全文（[leaffit_2602_11577v1.pdf](https://arxiv.org/pdf/2602.11577v1)）与官方仓库源码（[auto_segment.py](https://github.com/chang9luo/leaf_fit/blob/main/core/auto_segment.py)、[mls.py](https://github.com/chang9luo/leaf_fit/blob/main/core/mls.py)、[template_transform.py](https://github.com/chang9luo/leaf_fit/blob/main/core/template_transform.py)），两项工作在底层图形学洞察上存在四点显著共鸣：

1. **共同的痛点诊断**：双方均指出原始无结构 3DGS 虽能高质量捕获薄叶植物外观，但缺乏显式器官级拓扑语义，无法直接执行单叶编辑、跨株重定型与物理受控动画；同时，隐式等值面提取（如 *2DGS* / *GOF* + Marching Cubes）会将薄叶片人工增厚为双壁膨胀网格（顶点数高达 `623k–1.1M`）。
2. **免训练几何先验解构 + 人机交互精修兜底（Human-in-the-Loop）**：双方均摒弃了对大规模标注植物三维数据集的神经网络依赖（如 *Point Transformer v3*），采用“几何算法自动首轮分叶 + 交互式三维点选/画笔兜底精修”的实用创作范式（*LeafFit* 提供基于 BVH 测地半径的 `Drag / Brush` 桌面 GUI；本项目提供支持深度门控合并、射线折线切分、首层 3D 画笔与 `60 FPS` WebGL2 轨迹球的本地安全 Web 工作台 [interactive_editor_engine.py](../../../experiments/universal_botanical_v01/universal_botanical/interactive_editor_engine.py)）。
3. **“叶柄基部 $\mathbf{p}_{\text{base}}$ → 叶尖 $\mathbf{p}_{\text{apex}}$”内蕴局部标架建立**：双方均显式定位每片叶的叶柄连接点与远端叶尖，以此对齐叶片主平面与主脉生长轴，消除三维空间任意姿态带来的参数化歧义。
4. **跨物种形态迁移创作诉求**：双方均探索了将一株植物的叶片替换为另一物种形态的资产创作路径（*LeafFit* 采用二维轮廓均值坐标 MVC 笼式传递；本项目采用叶柄铰链锚定的跨株 3D 器官移植 + 8 类解析异形叶 + 任意多孔 2D 剪影三维化）。

---

## 二、七大核心技术路线与数学机制差异（Fundamental Differences）

```mermaid
flowchart TB
  subgraph LF["LeafFit (Eurographics 2026) — 单模板实例化三角网格压缩管线"]
    LF0["人工 SuperSplat 预裁剪单株 3DGS\n(不含花盆/底座/地床，人工指定根点 r)"]
    LF1["点云热传导测地距离 Dr + FPS(8192)\n局部极大值叶尖 -> LCA 三角不等式聚簇 -> 测地环直径找叶柄"]
    LF2["挑选 1 片代表叶 Lt -> MLS 二次曲面去噪\nBall Pivoting 提取 2048 顶点双面薄网格 + 烘焙单张共享 UV 贴图"]
    LF3["每叶采样 K=32 控制点 + Jonker-Volgenant 匹配\n200 步可微 MLS 变形拟合 + Leonardo 面积法则圆台茎干"]
    LF4["丢弃 3DGS -> 运行时顶点着色器实时变形\n0.22~1.13 MB 极轻量网格资产 · >11,980 FPS"]
    LF0 --> LF1 --> LF2 --> LF3 --> LF4
  end

  subgraph UB["本项目 (Universal Botanical v02) — 双模态原生 3DGS 结构创作与光场手绘管线"]
    UB0["原始未裁剪实拍多视角 3DGS 场景\n(零人工预裁、零场景硬编码)"]
    UB1["五体制基底支撑自动隔离 (陶盆/方盘/木几/花坛 0.0000 漂移)\n+ 三角色线资产分叶 (遮挡叶缘切 · 叶内主脉防过切缝合 · 茎轴晋升)"]
    UB2["逐器官独立参数化 + 100% 保留原生 SH3 3DGS (.ply)\n薄片叶: 24点周期三次B样条 + 三次拱度 w(u,v) | 花团: 3D体积簇"]
    UB3["叶柄铰链 p_base 多模态无接缝嫁接\n跨株真实花簇 · 8种解析拓扑重构 · 多孔2D剪影中轴EDT转3D"]
    UB4["CUDA 全株三维体素 AO/日照锥阴影/逆光 SSS (~64ms)\n+ 欧氏占空/镂空保边三维手绘笔触 + 显存四尺度湍流微风 (<9ms/帧)"]
    UB0 --> UB1 --> UB2 --> UB3 --> UB4
  end
```

### 逐维度深度对比矩阵

| 对比维度 | *LeafFit*（Luo & Umetani, EG 2026） | **本项目（`Universal Botanical v02`）** | 机制本质与边界影响 |
| :--- | :--- | :--- | :--- |
| **1. 输入假设与盆/座处理** | **需预先用 SuperSplat 人工裁掉背景与花盆**，并交互指定根部高斯 $r$；非叶点直接替换为 **Leonardo 面积守恒光滑圆台柱**（论文 Sec. 3.3 明确将真实枝干重建列为未来工作）。 | **零预裁剪全自动五体制基底发现**（[basal_and_domains.py](../../../experiments/universal_botanical_v01/universal_botanical/basal_and_domains.py)），自动分离旋转陶盆、矩形盆景盘+木座、凸截面花器与开放花坛，并保留真实树皮/盆土 SH3 细节。 | 未预裁花盆直接输入 *LeafFit* 会导致盆沿被误判为根点或叶片（实测产生 `1–2` 个盆体伪叶片并拉偏整树测地场）；本项目静态盆座微风漂移严格为 `0.0000`。 |
| **2. 分叶几何机制与抗重叠/抗折痕能力** | 在三维高斯中心点云上求解 **Crane 热传导测地距离** $D_r[\cdot]$，靠极值搜索叶尖并用 LCA 三角不等式 $D_a[a'] < D_a[\text{lca}] + D_{a'}[\text{lca}] - \tau$ 合并多裂叶尖。 | 多视角深度去趋势闭合单元三维共识投票 + **`v02` 三角色三维特征线**（`OCCLUDING_RIM` 切分遮挡重叠叶、`INTERNAL_VEIN` 二面角缝合防主脉误切、`STEM_AXIS` 细枝晋升）。 | 正如 *LeafFit* 论文 Sec. 5（Fig. 13）自述，点云热测地线在**水平/垂直重叠密叶**处极易发生**跨叶测地短路（Geodesic Short-cut）**，在 `208` 器官的 `Ficus` 上自动分割退化为 `1` 个粘连巨团；我们的多视角遮挡边切分成功解耦 `100–469` 个密集器官。 |
| **3. 几何与外观表征假设** | **全株共享唯一薄片网格模板** $M=(V,F)$（约 `2,048` 双面顶点）+ **全株共享单张正反面 UV 贴图**，其余叶片全部由 $K=32$ 控制点的仿射 MLS 场 $\Phi_j(\mathbf{x}) = \mathbf{A}(\mathbf{x})\mathbf{x}+\mathbf{t}(\mathbf{x})$ 变形生成。 | **逐器官独立参数化 + 双模态原生 SH3 3DGS**：每片薄叶独立拟合 24 控制点周期三次 B 样条与 8 项三次起伏曲面 $w(u,v)$，立体花序保留为 `VOLUMETRIC_CLUSTER`，**100% 保留每片叶独有的三阶球谐（SH3）辐射核**。 | *LeafFit* 强依赖**同质单叶假设**——① 全株所有叶片被迫共用同一张纹理（抹除老嫩叶色差、虫斑与局部明暗）；② 无法表征含立体樱花团簇的 `Bonsai` 或 `Flowers` 混合冠层。 |
| **4. 拓扑可变性与跨模态嫁接** | 基于二维轮廓均值坐标（MVC）笼式重定型（Eq. 8）：$x_{\text{tar}} = \frac{\sum_i w_i(x_{\text{src}}) b_i^{\text{tar}}}{\sum_i w_i(x_{\text{src}})}$，将亏格为 0 的单连通模板网格光滑变形至目标轮廓。 | 在精确叶柄铰链 $\mathbf{p}_{\text{base},o}$ 上统一挂载**跨物种真实 3D 供体簇**、**8 种拓扑重构异形叶**（如穿孔龟背竹、9 羽裂蕨）及**任意多孔/多飞岛 2D 二值剪影（中轴 EDT 三维主肋浮雕）**（[organ_xenograft_and_silhouette.py](../../../experiments/universal_botanical_v01/universal_botanical/organ_xenograft_and_silhouette.py)）。 | 光滑 MLS 映射属于**同胚连续变形（Homeomorphism）**，**数学上无法撕开亏格 > 0 的内部孔洞**（如龟背竹窗孔、凤尾蝶双翼眼斑镂空），且无法在同一棵宿主树上混接樱花、红枫与石青蝴蝶而不互相覆盖贴图。 |
| **5. 光照一致性与艺术风格化** | 对单一模板 2D UV 贴图执行外部图像修补（Inpainting）或 AI 贴图替换，并原样复制广播至全株所有叶片（论文 Fig. 9）。 | **方向 1（CUDA 全株三维体素树冠 AO + 太阳锥互投软阴影 + 叶缘逆光 SSS）** + **方向 2（精确三维欧氏占空门控与镂空锁定三维手绘笔触）**（[gpu_accel_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/gpu_accel_v02.py)）。 | 外部 2D 换贴图每片叶花纹完全雷同且无上下层树冠遮蔽关系；本项目的全株三维辐射光场（`~64 ms`）在瞬间消除跨物种接穗光照割裂缝的同时，赋予树冠深邃的外光派/水粉/宋画体积层次。 |
| **6. 物理风场动力学** | 论文与开源代码未内置植物风场物理模型（依赖导出网格后在外部引擎另行编写骨骼或顶点动画）。 | 内置 **100% 显存常驻四尺度随机大气湍流引擎**（准周期主风 + OU 阵风 + 行进风浪 + Kraichnan 无散涡旋 + 卡门涡街叶尖高频颤振，`5.3–9.2 ms/帧`）。 | 三维手绘笔触刚性锁定于各器官叶柄铰链坐标系，在 `36–47 FPS` 实时微风摇曳中彻底消除二维风格化的“浴帘闪烁”伪影。 |
| **7. 存储体积与游戏管线兼容性** | **绝对优势项**：全株仅需 **`0.22–1.13 MB`**，标准 `.obj + .png + MLS 控制点`，原生接入传统三角网格渲染管线，帧率 **`11,980–14,694 FPS`**。 | 标准 SH3 3DGS `.ply` 占 **`24.5–68.7 MB`**（另支持 `0.72 MB` WebGL2 16B/splat 轻量预览包），CUDA 光栅化帧率 **`60–83 FPS`**（微风动态手绘 `36–47 FPS`）。 | 若目标为手机端/传统网格大型森林远景海量实例化，*LeafFit* 的百倍存储压缩极具工程价值；若目标为高保真特写、混合花木、艺术化三维创作与跨模态嫁接，原生 3DGS 双模态表示不可替代。 |

---

## 三、双向同台定量与微距视觉结果对比（Head-to-Head Results）

为了确保对比 **100% 客观公正**，我们不仅在 *LeafFit* 官方发布的实拍智能手机数据集（`plant2_rubber_tree.ply` 橡胶树、`plant3_cotton_rose.ply` 多裂木芙蓉）上双向运行了两种方法，还在本项目的复杂多轮生盆栽 `Ficus`、立体樱花盆景 `Bonsai` 以及多物种多孔剪影嫁接树 `Grafted Chimera` 上进行了受控实验。

> [!NOTE]
> **最大化公平性的双重受控实验设计（Controlled Oracle Ablation）**
> 鉴于 *LeafFit* 要求预先裁除花盆且提供人工交互分叶兜底，我们在 `Ficus`、`Bonsai` 与 `Grafted Chimera` 上不仅测试了 *LeafFit* 的**全自动测地线分叶（`Auto-Geodesic`）**，还额外为其提供了**零误差理想器官分割掩码（`Oracle Manual Seg + K=32 MLS`，模拟人工在 GUI 中完美分好全部 153–201 个器官后再执行单模板 MLS 变形）**，从而彻底剥离分叶误差，纯粹检验“单模板网格 + 共享贴图 + MLS 变形”这一核心表征本身的能力上限。

### 3.1 四大典型场景全貌同台视觉对比

![LeafFit 与本项目四场景四列同台视觉对比展板](../figures/leaffit_vs_ours_head_to_head.png)

### 3.2 `2.5×` 微距拓扑与辐射度机制拆解（为什么单模板 MLS 在复杂场景失效？）

![2.5倍微距诊断对比：单模板纹理同质化、立体花团坍缩与多孔剪影糊孔现象](../figures/leaffit_vs_ours_macro_failure_analysis.png)

从上述微距诊断展板可以直观看到三项与理论推导严丝合缝的实验现象：
1. **单叶共享贴图抹除自然生理色差（图 A · *LeafFit* 官方 `Cotton Rose` 样本）**：实拍木芙蓉（左）包含顶部嫩绿裂叶与底部自然泛黄老叶；*LeafFit*（中）虽以 `0.25 MB` 紧凑还原了 14 片叶的三维轮廓，但因全株共用单张模板贴图，底部黄叶被强行覆盖为与顶叶完全一致的绿斑纹理；本项目（右，`Curtis Botanical Watercolor`）则精准保留了底部黄叶与顶部翠叶各自的叶绿素梯度与叶脉水彩积色。
2. **立体花团簇向二维薄片坍缩与盆座丢失（图 B · `Bonsai` 111 花团盆景）**：即便给定理想单器官掩码，*LeafFit*（中）将 `111` 簇三维蓬松粉樱强行压扁为薄叶网格碎片，且丢失下方矩形紫砂盆、鹅卵石与木几（全图 PSNR 仅 `12.61 dB`，仅评树冠亦止步于 `21.00 dB`）；本项目双模态表示（右）在 `39.30 dB`（全图 IoU `99.62%`）下完整呈现了立体花团厚涂笔触与沉稳盆座。
3. **亏格为 0 的光滑 MLS 填死内部镂空孔并覆盖多物种色彩（图 C · 多模态镂空蝴蝶嫁接树）**：即便给定全部 `200` 个器官的理想掩码，*LeafFit*（中）挑出平面度最高的石青蝶翅作为唯一模板后，不仅因亏格 0 补洞后处理填死了蝶翅内部眼斑镂空孔，更将整株树上的红枫、粉樱与翠绿榕叶全部染成单一蓝色（PSNR `16.59 dB`）；本项目（右）在同一株宿主上实现了**多孔蝴蝶剪影 100% 锐利镂空、五裂霜枫、粉樱花团与原生榕叶的多物种本色共生与全株统一三维光场融合**。

---

### 3.3 五场景完整定量评测总表与权衡曲线

![五场景视觉保真度 PSNR、对数存储体积对比与六维能力雷达图](../figures/leaffit_vs_ours_quantitative_chart.png)

完整实验原始数据落盘于 [LEAFFIT_VS_OURS_BENCHMARK.json](../results/LEAFFIT_VS_OURS_BENCHMARK.json)（评测脚本见 [run_leaffit_vs_ours_benchmark.py](../../../experiments/universal_botanical_v01/scripts/run_leaffit_vs_ours_benchmark.py)），同时汇总 *LeafFit* 论文原始报告基准值对照如下：

| 评测植物场景（高斯核数） | 评测方案 | 分割策略与预裁剪要求 | 视角 PSNR (`dB`) ↑ | SSIM ↑ | 轮廓 IoU (`%`) ↑ | 镂空/冠层缝隙保持率 (`%`) ↑ | 资产体积 (`MB`) ↓ | 核心表现评述 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Rubber Tree**<br>*LeafFit 官方实拍* (`122.5k`, 14叶) | *LeafFit* (`K=32` MLS) | 自动测地线（已预裁无盆） | `17.25` | `0.8312` | `86.07%` | `90.97%` | **`0.22 MB`** | **压缩达 `133×`**，15 片椭圆叶几何干净，但丢失高光与逐叶色差 |
| **Rubber Tree** *(同上)* | **本项目 (`v02`)** | 零裁剪原位构建 + 24点样条 | **`28.18`** | **`0.9814`** | **`95.98%`** | **`100.0%`** | `28.98 MB` | 完整保留橡胶叶革质 SH3 镜面高光，支持零样本水粉风格化 |
| **Cotton Rose**<br>*LeafFit 多裂叶* (`106.3k`, 12叶) | *LeafFit* (`K=32` MLS) | 自动测地线 + LCA 聚簇 | `19.76` | `0.9213` | `74.23%` | `91.56%` | **`0.25 MB`** | 成功聚簇多裂叶（`0.25 MB`），但底部黄叶被单模板绿叶贴图同质化 |
| **Cotton Rose** *(同上)* | **本项目 (`v02`)** | 零裁剪原位构建 + 24点样条 | **`30.94`** | **`0.9869`** | **`90.36%`** | **`100.0%`** | `25.13 MB` | 精准保留黄绿老嫩叶生理渐变，水彩渲染仅需 `173.9 ms` |
| **Ficus**<br>*高密轮生盆栽* (`284.9k`, 208器官) | *LeafFit* (全自动测地) | 预裁去盆后自动测地线 | `18.09` *(仅冠)* | `0.8713` | `60.05%` | `55.82%` | **`0.16 MB`** | 208 片重叠轮生叶触发测地短路，自动分割粘连退化为 `1` 个大块 |
| **Ficus** *(同上)* | *LeafFit* (理想人工分叶) | 给定 201 个理想器官掩码 | `19.14` *(全图 16.1)* | `0.8900` | `66.23%` | `86.43%` | `0.23 MB` | 消除粘连但丢失陶盆、主干树皮肌理及内外冠层阴影差异 |
| **Ficus** *(同上)* | **本项目 (`v02`)** | **零标注自动隔盆 + 三角色线** | **`32.07`** | **`0.9899`** | **`97.92%`** | **`99.85%`** | `67.38 MB` | 自动分离陶盆（`0.0000` 漂移），`8×` 超微距叶缘锐度提升 `1.62×` |
| **Bonsai**<br>*立体花团盆景* (`103.7k`, 160器官) | *LeafFit* (理想人工分叶) | 给定 153 个理想器官掩码 | `21.00` *(全图 12.6)* | `0.9308` | `82.09%` *(全图 41.4%)* | `93.75%` | **`0.21 MB`** | 立体樱花球被迫退化为扁平薄片碎片，矩形紫砂盆与木座缺失 |
| **Bonsai** *(同上)* | **本项目 (`v02`)** | **零标注方盘识别 + 双模态** | **`39.30`** | **`0.9983`** | **`99.62%`** | **`99.99%`** | `24.52 MB` | `49` 薄叶 + `111` 立体花团双模态精准协同，全株手绘耗时 `193.5 ms` |
| **Grafted Chimera**<br>*多物种+多孔蝴蝶* (`290.4k`) | *LeafFit* (理想人工分叶) | 给定 200 个理想器官掩码 | `16.59` *(仅冠)* | `0.8592` | `85.35%` | `86.83%` *(内孔 0%)* | **`0.23 MB`** | 亏格 0 网格填死蝴蝶内孔，单张蓝色蝶翅贴图覆盖全树红枫与粉樱 |
| **Grafted Chimera** *(同上)* | **本项目 (`v02`)** | **叶柄铰链多模态嫁接 + 保边笔触** | **`48.50`** *(NPR 22.8)* | **`0.999+`** *(NPR 0.915)* | **`99.60%`** *(NPR 93.9%)* | **`93.39%` (内孔 100%)** | `68.69 MB` | 石青多孔凤尾蝶、五裂红枫、粉樱与翠榕同株共生，CUDA 合成 `264.6 ms` |

*(补充注：在 LeafFit 论文原表 1–2 中，其在 8 株预裁剪稀疏植物 [5–27 片叶，均值约 12 片] 上报告人工标注对比分割 mIoU 为 `98.20%`、单株平均耗时 `4.46 s`、导出的实例化网格平均体积 `1.13 MB`、纯网格光栅化帧率 `11,980 FPS`；本项目的 CUDA 显存常驻管线在 `100–469` 器官的带盆复杂场景上实现 `138–265 ms` 全株三维光场手绘合成、`5.3–9.2 ms/帧` 四尺度湍流步进及 `60 FPS` WebGL2 轨迹球交互。)*

---

## 四、未来融合与协同演进方向（Synergy & Takeaway for Paper Positioning）

在撰写论文的 `Related Work` 与 `Discussion` 章节时，与 *LeafFit* 的对比非但不构成冲突，反而能清晰勾勒出植物三维高斯图形学的两条互补技术谱系，并引出极具吸引力的融合方向：

1. **精准的学术坐标定位**：
   - 将 *LeafFit*（Luo & Umetani, *Eurographics 2026*）定位为 **“面向同质阔叶单株的 3DGS → 实例化网格资产轻量化转换（ Gaussian-to-Instanced-Mesh Compression ）”** 的代表作；
   - 将本项目定位为 **“面向复杂异构带盆植株的原生 3DGS 双模态解构、跨模态拓扑嫁接、三维树冠辐射手绘与气动弹性湍流创作系统（ Hybrid 3DGS Botanical Authoring, Xenografting & Radiative NPR ）”**。
2. **双向赋能的技术融合展望（Future Synergy）**：
   - **用我们的前端解构赋能网格导出**：可将本项目的“零标注五体制盆座隔离 + 三角色特征线抗重叠/抗叶脉误切分割”作为无需 SuperSplat 预裁剪的全自动前端，替代 *LeafFit* 在密集重叠树冠中易短路的纯点云热测地线；
   - **多模板分簇实例化导出（Multi-Archetype Mesh Baking）**：针对需要导出至传统手机端网格引擎的场景，可将本项目中嫁接与手绘重着色后的多物种器官按形态类别（如“原生榕叶模板 + 五裂红枫模板 + 带 Alpha 镂空通道的凤尾蝶双面网格 + 花团 Billboard 簇 + 自动拟合的花盆网格”）分组烘焙，从而兼具 *LeafFit* 的百倍存储压缩与本项目的多物种/多孔镂空/三维手绘表现力。

---

## 五、文献检索工具与论文来源声明（Attribution & URLs）

本报告在文献调研与全文获取阶段使用了 `literature-search-arxiv` 技能（严格遵守 arXiv API 速率限制与使用条款），分析与对比中直接使用的 arXiv 论文链接如下：
- **LeafFit 主对比论文**：Chang Luo, Nobuyuki Umetani. *LeafFit: Plant Assets Creation from 3D Gaussian Splatting*（Eurographics 2026 / *Computer Graphics Forum*, Vol. 45, No. 2）：
  - Abstract URL: https://arxiv.org/abs/2602.11577v1
  - PDF URL: https://arxiv.org/pdf/2602.11577v1
  - HTML URL: https://arxiv.org/html/2602.11577v1
  - 官方开源代码与数据集仓库：https://github.com/chang9luo/leaf_fit
- **同课题组（Umetani Lab）同期相关三维高斯几何与简化工作（检索自 `leaffit_arxiv.json` 供扩展参考）**：
  - Haato Watanabe, Nobuyuki Umetani. *SketchRodGS: Sketch-based Extraction of Slender Geometries for Animating Gaussian Splatting Scenes*（SIGGRAPH Asia 2025 Technical Communications, Best Technical Communications Award）：https://arxiv.org/abs/2601.02072v1
  - Kenji Tojo, Bernd Bickel, Nobuyuki Umetani. *DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification*（2026）：https://arxiv.org/abs/2603.27151v2
