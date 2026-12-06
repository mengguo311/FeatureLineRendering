# 项目核心成果旗舰动态展廊（5 组高清循环视频 `.webm` / `.mp4` 与内嵌动图 `.gif`）

> [!TIP]
> **多场景适配交付规格（汇报 PPT / 论文补充材料 / 项目主页 / GitHub README 直接可用）**
> 以下 5 组展示动画均由 [run_project_flagship_showcases.py](../../../experiments/universal_botanical_v01/scripts/run_project_flagship_showcases.py) 基于 CUDA 三维体素光场与显存常驻湍流微风引擎实测渲染，每组均同步输出三种格式（完整元数据见 [PROJECT_FLAGSHIP_SHOWCASES_MANIFEST.json](../results/PROJECT_FLAGSHIP_SHOWCASES_MANIFEST.json)）：
> - **`.gif`**（`18 FPS` 无缝循环、全局稳态自适应 256 色 + Floyd-Steinberg 抖动）：可直接嵌入 Markdown、GitHub README、飞书/微信与幻灯片；
> - **`.webm`**（`24 FPS` 高清 `VP9` 编码）：Chrome / Edge / HTML5 `<video>` 网页端高码率原生直播；
> - **`.mp4`**（`24 FPS` 高清 `MPEG-4` 编码）：本地播放器与剪辑软件时间线直接导入。

---

## 快速轮播总览（点击左右箭头切换 5 大核心成果）

![展示 1：零标注全链路解构与手绘转化 360° 巡礼](../figures/showcase_01_pipeline_anatomy_360.gif)

![展示 2：跨五物种与五类容器动态分屏泛化巡礼](../figures/showcase_02_5species_universal_generalization.gif)

![展示 3：跨株真实 3D 移植、四瑞异形叶与 2D 凤尾蝶剪影共生](../figures/showcase_03_xenograft_chimera_and_2d_silhouette.gif)

![展示 4：同株四大自然艺术流派 360° 环绕与微风对比](../figures/showcase_04_4master_npr_styles_turntable.gif)

![展示 5：四维植物春芽萌发、金秋转色与化蝶延时演化](../figures/showcase_05_4d_growth_and_metamorphosis.gif)


---

## 1. 全链路解构与自然手绘转化（`360°` 环绕 + 四尺度湍流微风）

- **展示重点**：在同一株 `285k` 高斯核榕树上四宫格同步 `360°` 环绕，直观呈现从 **`1. 原始无标签 3DGS`** → **`2. 零人工标注器官实例分叶 + 24 控制点三维样条与木质茎干提取`** → **`3. 四尺度随机大气湍流微风（花盆保持 0.0000 零漂移）`** → **`4. v02 吉卜力自然手绘（三维树冠 AO + 太阳软阴影 + 随风摇曳三维笔触）`** 的完整方法链条。
- **文件下载**：[showcase_01_pipeline_anatomy_360.webm](../ASSETS_SERVER_ONLY.json)（`1280×782`, `4.39 MB`） · [showcase_01_pipeline_anatomy_360.mp4](../ASSETS_SERVER_ONLY.json)（`4.28 MB`） · [showcase_01_pipeline_anatomy_360.gif](../figures/showcase_01_pipeline_anatomy_360.gif)（`4.79 MB`）

![零标注全链路解构与手绘转化](../figures/showcase_01_pipeline_anatomy_360.gif)

---

## 2. 零人工标注跨五物种与五类容器泛化（动态金色分屏：真实 `SH3` ↔ `v02` 自然手绘）

- **展示重点**：同一套超参数横跨 **旋转体陶盆（`Ficus`）**、**无盆草本（`Brassica`）**、**木座矩形盆景盘（`Bonsai`）**、**凸截面异形花器（`Garden`）** 与 **开放户外花坛（`Flowers`）** 五类截然不同的支撑体制，在三维视差与湍流微风中由动态金色分界线实时扫过对比真实 3DGS 与 `v02` 自然手绘效果。
- **文件下载**：[showcase_02_5species_universal_generalization.webm](../ASSETS_SERVER_ONLY.json)（`1552×606`, `5.37 MB`） · [showcase_02_5species_universal_generalization.mp4](../ASSETS_SERVER_ONLY.json)（`4.58 MB`） · [showcase_02_5species_universal_generalization.gif](../figures/showcase_02_5species_universal_generalization.gif)（`8.18 MB`）

![五物种通用泛化动态分屏](../figures/showcase_02_5species_universal_generalization.gif)

---

## 3. 跨株真实 3D 移植 · 解析异形叶 · 任意 2D 剪影转 3D 镂空共生（含 `2.4×` 实时微距窗）

- **展示重点**：同台对比三大创造性编辑能力，并配右下角 `2.4×` 实时跟随放大镜检视交界阴影与镂空切边：
  1. **A. 半冠真实 3D 粉樱异种移植**（上冠粉樱对下冠原生翠叶投射统一 `v02` 柔和树冠阴影）；
  2. **B. 四瑞百宝解析异形嵌合树**（五裂红枫 + 扇形金银杏 + 三维穿孔龟背竹 + 九羽蕨叶同株异步摇曳）；
  3. **C. 任意 2D 二值剪影转 3D 生态树**（右上角展示输入 2D 凤尾蝶剪影图，枝头石青凤尾蝶与青瓷飞鸟保持锐利双翼眼斑孔洞随风扑翼）。
- **文件下载**：[showcase_03_xenograft_chimera_and_2d_silhouette.webm](../ASSETS_SERVER_ONLY.json)（`1432×632`, `5.30 MB`） · [showcase_03_xenograft_chimera_and_2d_silhouette.mp4](../ASSETS_SERVER_ONLY.json)（`4.30 MB`） · [showcase_03_xenograft_chimera_and_2d_silhouette.gif](../figures/showcase_03_xenograft_chimera_and_2d_silhouette.gif)（`8.10 MB`）

![跨株移植与 2D 剪影三维共生](../figures/showcase_03_xenograft_chimera_and_2d_silhouette.gif)

---

## 4. 同株四大自然艺术流派 `360°` 环绕与微风巡礼（零“浴帘笔触闪烁”）

- **展示重点**：在同一株融合粉樱、红枫、银杏与凤尾蝶的奇幻嵌合树上，同步 `360°` 旋转 + 湍流微风对比 **吉卜力水粉**、**印象派外光厚涂油画**、**宋画院体没骨水墨设色** 与 **博物志透明水彩** 四大画风，验证三维笔触刚性附着于叶面带来的完美多视角与动态时间一致性。
- **文件下载**：[showcase_04_4master_npr_styles_turntable.webm](../ASSETS_SERVER_ONLY.json)（`1280×782`, `4.40 MB`） · [showcase_04_4master_npr_styles_turntable.mp4](../ASSETS_SERVER_ONLY.json)（`3.44 MB`） · [showcase_04_4master_npr_styles_turntable.gif](../figures/showcase_04_4master_npr_styles_turntable.gif)（`5.44 MB`）

![四大自然艺术流派 360° 巡礼](../figures/showcase_04_4master_npr_styles_turntable.gif)

---

## 5. 四维植物器官连续萌发、四季转色与化蝶延时演化

- **展示重点**：左窗全景 `360°` 环绕 + 右窗 `2.35×` 树冠特写，连续演绎叶片围绕各自叶柄基部铰链 $\mathbf{p}_{\text{base}}$ 从 **`0.42×` 春芽萌发** → **`1.05×` 盛夏浓荫** → **自下而上金秋枫杏转色与粉樱凤尾蝶绽放（`1.15×`）** → **四季轮回归敛** 的无断缝四维生命周期动画。
- **文件下载**：[showcase_05_4d_growth_and_metamorphosis.webm](../ASSETS_SERVER_ONLY.json)（`1248×616`, `4.53 MB`） · [showcase_05_4d_growth_and_metamorphosis.mp4](../ASSETS_SERVER_ONLY.json)（`3.95 MB`） · [showcase_05_4d_growth_and_metamorphosis.gif](../figures/showcase_05_4d_growth_and_metamorphosis.gif)（`7.79 MB`）

![四维植物生长与化蝶演化](../figures/showcase_05_4d_growth_and_metamorphosis.gif)
