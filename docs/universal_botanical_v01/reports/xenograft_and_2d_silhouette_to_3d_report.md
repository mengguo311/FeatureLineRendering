# 跨株真实三维器官移植（Xenografting）与任意 2D 剪影图转全树 3D 叶片报告

> [!IMPORTANT]
> 本阶段在 [organ_xenograft_and_silhouette.py](../../../experiments/universal_botanical_v01/universal_botanical/organ_xenograft_and_silhouette.py) 中打通了两项高实用价值的跨资产三维植物重混与生成能力：
> 1. **跨株真实三维器官解剖嫁接（Cross-Plant Real 3D Organ Xenografting）**：直接从任意已扫描供体植物（如 `Brassica` 真实皱褶宽叶、`Bonsai` 真实三维绯樱花团、`Flowers` 紫铜剑叶、`Ficus` 翠绿小叶）中自动提纯真实三维高斯器官库，经叶柄铰接对齐与 $SO(3)$ 协方差旋转缩放直接嫁接至另一宿主植物的枝头；
> 2. **任意二维黑白 `.png` 剪影自动转全树三维叶片（Arbitrary 2D Binary Silhouette $\to$ Full-Tree 3D Foliage）**：输入任意一张 `512×512` 二维黑白剪影图（不限凸性、支持任意内部镂空孔洞、尖刺锯齿乃至蝴蝶/和平鸽等非植物创意图形），利用欧氏距离变换（`EDT`）中轴脊线自动雕刻三维主侧脉隆起，并结合宿主原生叶绿素与 `SH3` 材质蒸馏转化为水密真实感全树三维叶片。

---

## 1. 动态三维实拍演示（跨株实叶/樱花互植微风 & 外部 2D `.png` 剪影树微风）

````carousel
![跨株真实扫描器官嫁接同步三维微风摆动（榕树嫁接真实盆景樱花 / 榕树嫁接真实油菜宽叶 / 盆景嫁接真实榕树绿叶 / 四物种真器官奇美拉）](../figures/anim_cross_plant_xenograft_breeze.gif)
<!-- slide -->
![外部二维黑白 PNG 剪影自动转全树三维叶片同步微风摆动（剪纸镂空叶 / 燕尾凤蝶仿生叶 / 和平鸽园艺叶 / 六图混植树）](../figures/anim_2d_png_silhouette_tree_breeze.gif)
````

---

## 2. 能力一：跨株真实三维器官移植（Xenograft & Allograft）

### 2.1 技术原理
1. **高纯度真实供体三维器官库自动提纯**：从每个源植物中筛选外层高可见度真实器官（每个物种自动提取 `14` 枚代表性三维器官，剔除 `< 0.055` 半透明背景浮游核），将其三维中心、椭球姿态矩阵与法向归一化至以叶柄起点 $\mathbf{p}_{\text{base}}$ 为原点的标准解剖标架 $(\tilde{u}, \tilde{v}, \tilde{w})$。
2. **$SO(3)$ 刚柔协方差传输与双模态外观融合**：
   - 将供体器官按 $\mathbf{R}_{d \to h} = [\mathbf{e}_{1,h}, \mathbf{e}_{2,h}, \mathbf{e}_{3,h}][\mathbf{e}_{1,d}, \mathbf{e}_{2,d}, \mathbf{e}_{3,d}]^\top$ 刚体旋转并按 $\lambda = L_{\text{target}} / L_{\text{donor}}$ 映射协方差 $\boldsymbol{\Sigma}' = \lambda^2 \mathbf{R}_{d \to h}\boldsymbol{\Sigma}\mathbf{R}_{d \to h}^\top$；
   - **异体几何移植（`Host-Color Allograft`，第 2 列）**：保留供体真实的**三维波浪褶皱与相对叶脉反差 $\delta I_{\text{donor}} = I_{\text{donor}} / \bar{I}_{\text{donor}}$**，但重映射至宿主的原生叶绿素色板；
   - **曝光和谐实叶/实花嫁接（`Donor-Harmonized Xenograft`，第 3–6 列）**：保留供体器官真实材质（如粉色樱花团、深绿油菜叶、紫铜美人蕉叶），同时匹配宿主场景全局亮度与冠层阴影，使异株器官在宿主枝干上浑然天成。

### 2.2 四宿主 × 四供体跨物种实叶/樱花互植全景与 `3.8×` 微距验证

- **`HOST: FICUS`（第 1 行）**：同一棵五干木本榕树分别长出 `Brassica` 的真实波纹宽叶（第 2–3 列）、开满 `Bonsai` 的真实粉色三维樱花团（第 4 列，瞬间化作盛放樱花树！）、长出 `Flowers` 的紫铜美人蕉叶（第 5 列），以及**四株真实扫描植物器官共存一树**（第 6 列）。
- **`HOST: BONSAI`（第 2 行）**：原本粉色的观花盆景在嫁接 `Ficus` 的真实翠绿披针小叶后（第 5 列及下方微距图第 2 列），自然蜕变为一盆经典的常绿细叶榕盆景，而黑色矩形浅盆、镂空木托架与扭曲老干保持 **`0.0000 p_med` 零改动**！

````carousel
![四宿主跨物种真实三维器官移植全景矩阵](../figures/xenograft_cross_species_matrix.png)
<!-- slide -->
![3.8 倍光学微距检视嫁接在宿主木质细枝上的真实跨株扫描器官纹理与叶脉](../figures/xenograft_macro_real_organ_proof.png)
````

---

## 3. 能力二：输入任意二维黑白 `.png` 剪影自动生成全树三维叶片

### 3.1 技术原理（零星形假设 · 支持任意孔洞与创意图形）
1. **任意拓扑内外轮廓提取 + 欧氏距离变换（`EDT`）中轴三维浮雕**：
   - 对输入的二维黑白掩码图像 $M(y, x)$ 计算归一化内部欧氏距离场 $d_{\text{edt}}(s, \tau) \in [0, 1]$。任何形状的中轴脊线（Medial Axis）天然对应其结构支撑骨架，由此驱动三维曲面方程：
     $$w(s, \tau) = 0.13 L_t \,\text{sgn}_{\text{down}}\, s^{1.80} + 0.045 W_t \tau^2 + 0.032 L_t \,d_{\text{edt}}(s, \tau)^{0.80}$$
     使每一片裂叶、蝶翼或羽毛内部自动鼓起立体脊脉并在边缘平滑收薄，绝非生硬的二维纸片。
2. **内外边界加密（`RETR_CCOMP`）与宿主真实材质继承**：
   - 同时提取外轮廓与所有内部镂空孔洞边界补充边缘切向薄片高斯，并从宿主原叶片蒸馏 `SH3` 与叶绿素分布。

### 3.2 六张外部 `512×512` 二维黑白 `.png` 剪影转全树三维结果与 `4.2×` 微距对照

输入文件位于 `input_silhouettes/`（第 1 行直接展示磁盘读取的原始黑白 `.png` 剪影：北美白橡叶、刺齿冬青叶、8 孔几何剪纸叶、长滴水尖菩提心叶、双尾凤蝶仿生叶、展翅和平鸽园艺剪影）：

````carousel
![第 1 行为输入的 6 张 512x512 黑白 PNG 剪影，第 2-4 行为自动转化的 Ficus / Brassica / Bonsai 全树三维模型](../figures/silhouette_png_to_3d_foliage_gallery.png)
<!-- slide -->
![4.2 倍光学微距对照（左上角小框为输入的 2D 黑白 PNG，主画面为自动合成的三维曲面叶片、镂空窗格与蝶翼/鸽翼）](../figures/silhouette_png_4x_macro_inset_proof.png)
````

---

## 4. 定量统计、导出 `.ply` 三维资产与安全隔离核验

完整数据记录于 [XENOGRAFT_AND_SILHOUETTE_REPORT.json](../results/XENOGRAFT_AND_SILHOUETTE_REPORT.json)：

| 实验类别 | 宿主场景 | 转换/嫁接器官槽位数 | 刚性保护宿主盆/干核数 | 宿主底座漂移 | 导出标准 3DGS `.ply` 模型（可直接外部漫游检视） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **跨株真实樱花嫁接** | `Ficus` $\leftarrow$ `Bonsai` | `171` 处 | `46,864` | **`0.0000 p_med`** | [ficus_grafted_with_real_bonsai_sakura.ply](../ASSETS_SERVER_ONLY.json) |
| **跨株真实宽叶嫁接** | `Ficus` $\leftarrow$ `Brassica` | `171` 处 | `46,864` | **`0.0000 p_med`** | [ficus_grafted_with_real_brassica_leaves.ply](../ASSETS_SERVER_ONLY.json) |
| **跨株常绿小叶嫁接** | `Bonsai` $\leftarrow$ `Ficus` | `142` 处 | `23,843` | **`0.0000 p_med`** | [bonsai_grafted_with_real_ficus_leaves.ply](../ASSETS_SERVER_ONLY.json) |
| **2D `.png` 剪纸镂空叶转 3D** | `Ficus` $\leftarrow$ `03_kirigami.png` | `171` 处 | `46,864` | **`0.0000 p_med`** | [ficus_from_kirigami_lace_png.ply](../ASSETS_SERVER_ONLY.json) |
| **2D `.png` 燕尾凤蝶叶转 3D** | `Ficus` $\leftarrow$ `05_butterfly.png` | `171` 处 | `46,864` | **`0.0000 p_med`** | [ficus_from_butterfly_png.ply](../ASSETS_SERVER_ONLY.json) |

- **安全编码与输入校验**：`load_binary_silhouette_png` 对外部图像路径执行严格目录边界白名单校验（`resolve_read_path`）、扩展名白名单（`.png/.bmp/.jpg/.jpeg`）、文件大小上限（`<= 20 MB`）与分辨率边界检查（`16 <= W, H <= 4096`）；全库 `6` 个核心模块通过 Python AST 零场景硬编码扫描与 `6/6` 自动化单元测试（[test_universal_botanical.py](../../../experiments/universal_botanical_v01/tests/test_universal_botanical.py)）。
