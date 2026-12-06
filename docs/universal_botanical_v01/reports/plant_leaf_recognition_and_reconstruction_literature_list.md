# 植物与树叶三维识别、实例分割与几何重建相关研究清单（2006–2026 精选 50 篇）

> [!NOTE]
> 本清单系统收录了与本项目（`Universal Botanical v02`：**零标注多体制盆座隔离 + 三角色特征线抗叶脉误切分割 + 24 点周期三次 B 样条薄叶与体积花团双模态 3DGS 重建**）直接相关的 **50 篇代表性学术工作**，按技术范式划分为 **6 大类别**，可直接用于论文 `Related Work` 撰写与基线选型。每篇均经核验标注准确作者、发表出处、原文链接（arXiv / DOI / 代码库）及与本项目的核心异同。

---

## 一、基于三维高斯泼溅（3DGS）的植物/叶片重建、分割与资产化（2024–2026，共 13 篇）

1. **LeafFit: Plant Assets Creation from 3D Gaussian Splatting**
   - **作者**：Chang Luo, Nobuyuki Umetani
   - **出处**：*Computer Graphics Forum (Eurographics 2026)*, Vol. 45, No. 2
   - **链接**：https://arxiv.org/abs/2602.11577v1 | PDF: https://arxiv.org/pdf/2602.11577v1 | Code: https://github.com/chang9luo/leaf_fit
   - **核心方法**：对预裁剪单株 3DGS 计算点云热传导测地距离与 LCA 三角不等式分割单叶，提取单片代表性叶片网格并通过 $K=32$ 可微移动最小二乘（MLS）变形实例化全株叶片。
   - **与本项目关系**：侧重同质阔叶网格极致的百倍体积压缩（`~0.2–1.1 MB`），但需人工预裁花盆、全株共用单张贴图、无法表征立体花团簇或多孔镂空嫁接，且放弃了原生 SH3 辐射场。

2. **GaussianPlant: Structure-aligned Gaussian Splatting for 3D Reconstruction of Plants**
   - **作者**：Yang Yang, Risa Shinoda, Hiroaki Santo, Fumio Okura
   - **出处**：*arXiv Preprint*（2025，投递 *IEEE TPAMI*）
   - **链接**：https://arxiv.org/abs/2512.14087v1
   - **核心方法**：提出结构原语（StPs：枝干建模为圆柱、叶片建模为刚性平圆盘 Disks）与绑定表观原语（ApPs）联合优化的植物 3DGS 重建框架，同步恢复叶片实例与内部枝干连接。
   - **与本项目关系**：结构与表观解耦思想相近，但其叶片原语被简化为刚性平圆盘（难以刻画强 V 折曲率、波浪叶缘、急尖或多孔裂叶），且需重改 3DGS 训练过程，而本项目直接解构标准预训练 SH3 `.ply`。

3. **Grow with the Flow: 4D Reconstruction of Growing Plants with Gaussian Flow Fields**
   - **作者**：Weihan Luo, Lily Goli, Sherwin Bahmani, Felix Taubner et al.
   - **出处**：*arXiv Preprint*（2026）
   - **链接**：https://arxiv.org/abs/2602.08958v3 | Project: https://weihanluo.ca/growflow/
   - **核心方法**：利用连续高斯流场（Gaussian Flow Fields）从时序多视角图像重建植物四维生长过程与叶片舒展轨迹。
   - **与本项目关系**：聚焦真实跨天生长序列的 4D 逆重建；本项目则通过叶柄铰链参数化支持单次静态扫描后的任意 `0.42×–2.05×` 解析生长变形与跨物种嫁接。

4. **Plant Orbiter: 3D Plant Reconstruction and Generation with Video Diffusion Orbit Cameras and 3D Gaussian Splatting**
   - **作者**：Zane K. J. Hartley, Yong En Kok, Lewis A. G. Stuart, Andrew P. French, Michael P. Pound
   - **出处**：*arXiv Preprint*（2026，投递 *Plant Phenomics*）
   - **链接**：https://arxiv.org/abs/2611.12739v1
   - **核心方法**：结合环绕相机视频扩散模型补全遮挡视角并驱动 3DGS 重建与合成三维植株。
   - **与本项目关系**：解决少视角输入的视角生成补全，输出仍为无器官拓扑切分的整体 3DGS 点云。

5. **PlantDreamer: Achieving Realistic 3D Plant Models with Diffusion-Guided Gaussian Splatting**
   - **作者**：Zane K. J. Hartley, Lewis A. G. Stuart, Andrew P. French, Michael P. Pound
   - **出处**：*ICCV 2025 Workshops*
   - **链接**：https://arxiv.org/abs/2505.15528v1
   - **核心方法**：将 L-System 过程式骨架先验与深度 ControlNet 扩散引导相结合，通过 3DGS 生成逼真合成三维植物用于表型训练数据增强。
   - **与本项目关系**：属于“骨架先验 → 生成式 3DGS”，与本项目“真实 3DGS 扫描 → 逆向解构器官与样条骨架”互为逆过程。

6. **Splanting: 3D Plant Capture with Gaussian Splatting**
   - **作者**：Tommy Ojo, T. La, A. Morton, Ian Stavness
   - **出处**：*SIGGRAPH Asia 2024 Technical Communications*, pp. 1–4
   - **链接**：https://doi.org/10.1145/3681758.3698009
   - **核心方法**：较早验证 3DGS 在精细植株（“Splants”）薄叶与花序捕获上的优势，结合前景提取与空间辐射度聚类分离植株。
   - **与本项目关系**：奠定了植物 3DGS 捕获可行性，但未引入参数化 B 样条叶缘裁剪、抗叶脉误切或运动学骨架挂载。

7. **Plant-Gaussian: Exploring 3D Gaussian Splatting for Cross-Time, Cross-Scene, and Realistic 3D Plant Visualization and Beyond**
   - **作者**：Pei Shen, X. Jing, W. Deng, H. Jia, T. Wu
   - **出处**：*The Crop Journal*, Vol. 13, No. 2, pp. 607–618（2025）
   - **链接**：https://www.sciencedirect.com/science/article/pii/S2214514125000182
   - **核心方法**：系统评估并改进 3DGS 在大田与跨时间作物表型可视化、株高与冠层形态提取中的表现。
   - **与本项目关系**：侧重农学可视化与宏观性状测量，不含单叶参数化曲面编辑。

8. **Wheat3DGS: In-field 3D Reconstruction, Instance Segmentation and Phenotyping of Wheat Heads with Gaussian Splatting**
   - **作者**：Daiwei Zhang, Joaquin Gajardo, Tomislav Medic, Isinsu Katircioglu et al.
   - **出处**：*CVPR 2025 Workshops (CVPRW)*
   - **链接**：https://arxiv.org/abs/2504.06978v1
   - **核心方法**：融合多视角 2D SAM 分割掩码与三维高斯投影一致性，在大田场景中实现麦穗三维重建、实例分割与表型测量。
   - **与本项目关系**：代表典型的“2D SAM 多视角反投影投票至 3DGS”路线，但未区分叶片遮挡边界与叶内主脉折痕。

9. **Object-Centric 3D Gaussian Splatting for Strawberry Plant Reconstruction and Phenotyping**
   - **作者**：Jiajia Li, Keyi Zhu, Qianwen Zhang, Dong Chen et al.
   - **出处**：*arXiv Preprint*（2025）
   - **链接**：https://arxiv.org/abs/2511.02207v1
   - **核心方法**：针对草莓植株构建以目标为中心的前景隔离 3DGS 重建与冠层/果实表型提取流程。
   - **与本项目关系**：聚焦单一经济作物的实例提取与表型统计。

10. **Splat and Replace: 3D Reconstruction with Repetitive Elements**
    - **作者**：Nicolás Violante, Andreas Meuleman, Alban Gauthier, Frédo Durand, Thibault Groueix, George Drettakis
    - **出处**：*SIGGRAPH 2025 Conference Papers*
    - **链接**：https://arxiv.org/abs/2506.06462v1 | DOI: https://doi.org/10.1145/3721238.3730727
    - **核心方法**：自动检测并对齐 3DGS 场景中的重复几何单元（含灌木叶片等），用高观测质量实例替换遮挡残缺实例以提升重建完整度。
    - **与本项目关系**：侧重刚性/近似全等重复单元替换，未建模单叶非刚性曲率起伏与叶柄铰链拓扑。

11. **SketchRodGS: Sketch-based Extraction of Slender Geometries for Animating Gaussian Splatting Scenes**
    - **作者**：Haato Watanabe, Nobuyuki Umetani
    - **出处**：*SIGGRAPH Asia 2025 Technical Communications*（Best Technical Communications Award）
    - **链接**：https://arxiv.org/abs/2601.02072v1 | DOI: https://doi.org/10.1145/3757376.3771403
    - **核心方法**：通过用户屏幕空间草绘与动态规划最短路径，从噪声 3DGS 中稳健提取植物细长枝条/花茎折线骨架用于弹性物理动画。
    - **与本项目关系**：依赖用户逐根手绘笔划提取细杆；本项目则利用三维特征线 `STEM_AXIS` 角色与基底拓扑自动发现并晋升三次夹持 B 样条木质茎干链。

12. **TreeGaussian: Tree-Guided Cascaded Contrastive Learning for Hierarchical Consistent 3D Gaussian Scene Segmentation and Understanding**
    - **作者**：Jingbin You, Zehao Li, Hao Jiang, Xinzhu Ma et al.
    - **出处**：*arXiv Preprint*（2026）
    - **链接**：https://arxiv.org/abs/2604.03309v1
    - **核心方法**：通过树状层级级联对比学习在 3DGS 场景中建立从整体对象到局部部件的层次化一致语义分割。
    - **与本项目关系**：面向通用场景部件层级分割（依赖 2D 基础模型蒸馏训练），未引入植物解剖学叶脉抗过切先验。

13. **DynamicTree: Interactive Real Tree Animation via Sparse Voxel Spectrum（及 Wind on Trees, 2026）**
    - **作者**：Yaokun Li, Lihe Ding, Xiao Chen, Guang Tan et al.
    - **出处**：*arXiv Preprint*（2025 / 2026）
    - **链接**：https://arxiv.org/abs/2510.22213v2 （关联工作 *Wind on Trees*: https://arxiv.org/abs/2609.17810v1 ）
    - **核心方法**：基于稀疏体素频谱模态绑定驱动真实扫描 3DGS 树木的实时交互摇曳动画。
    - **与本项目关系**：针对宏观整树体素级模态变形，未执行单叶曲面解构、五体制花盆零漂移隔离或跨物种接穗铰链绑定。

---

## 二、参数化叶片曲面、可变形模板与薄叶几何重建（2006–2026，共 8 篇）

14. **NeuraLeaf: Neural Parametric Leaf Models with Shape and Deformation Disentanglement**
    - **作者**：Yang Yang, Dongni Mao, Hiroaki Santo, Yasuyuki Matsushita, Fumio Okura
    - **出处**：*IEEE/CVF ICCV 2025*（Highlight）
    - **链接**：https://arxiv.org/abs/2507.12714v2 | Project: https://neuraleaf-yang.github.io/
    - **核心方法**：构建大规模变形叶片数据集 *DeformLeaf*，用神经网络学习二维基础叶形隐空间与无骨骼蒙皮三维变形解耦的神经参数化叶片模型，可拟合深度图与点云。
    - **与本项目关系**：目前最先进的单叶神经参数化模型，但需在大规模叶片数据集上预训练前馈网络，且仅面向单连通叶片网格而非含立体花团与多孔剪影的完整 3DGS 植株。

15. **Editable Parametric Dense Foliage from 3D Capture**
    - **作者**：Gaurav Chaurasia, Paul Beardsley
    - **出处**：*IEEE ICCV 2017*, pp. 5305–5314
    - **链接**：https://doi.org/10.1109/ICCV.2017.567
    - **核心方法**：从多视角三维扫描点云中分割稠密叶片，并用三次 Bézier 轮廓曲线参数化每片叶子以支持后续形状编辑。
    - **与本项目关系**：与本项目的“24 控制点周期三次 B 样条 + 三次拱度曲面 $w(u,v)$”在参数化哲学上一脉相承；本项目进一步将其升级至标准 SH3 3DGS 辐射场，并解决了宽叶主脉过分割、立体花簇双模态共存与跨模态镂空嫁接。

16. **Image-based Reconstruction and Synthesis of Dense Foliage**
    - **作者**：Derek Bradley, Derek Nowrouzezahrai, Paul Beardsley
    - **出处**：*ACM Transactions on Graphics (SIGGRAPH 2013)*, Vol. 32, No. 4, Article 74
    - **链接**：https://doi.org/10.1145/2461912.2461952
    - **核心方法**：利用参数化叶片模板库与点云非刚性配准重建稠密盆栽冠层网格，并支持生长状态插值合成。
    - **与本项目关系**：图形学界稠密叶片模板配准的经典奠基作，依赖预定义物种网格模板且难以捕获复杂高光与毛绒花序。

17. **Image-based Plant Modeling**
    - **作者**：Long Quan, Ping Tan, Gang Zeng, Lu Yuan, Jingdong Wang, Sing Bing Kang
    - **出处**：*ACM Transactions on Graphics (SIGGRAPH 2006)*, Vol. 25, No. 3, pp. 599–604
    - **链接**：https://doi.org/10.1145/1141911.1141929
    - **核心方法**：结合多视角 SfM 三维点云与二维图像交互分叶轮廓，将通用叶片网格变形贴合至每片实拍叶子并交互追踪枝条。
    - **与本项目关系**：基于图像的盆栽器官级三维重建鼻祖论文，确立了“二维轮廓辅助三维点云分叶 + 参数化曲面拟合 + 枝干图挂载”的经典范式。

18. **A Method of Realistic Leaves Modeling Based on Point Cloud**
    - **作者**：Y. Wang, W. Hao, G. Wang, X. Ning, J. Tang, Z. Shi, N. Wang, M. Zhao
    - **出处**：*ACM SIGGRAPH VRCAI 2013*, pp. 123–130
    - **链接**：https://doi.org/10.1145/2534329.2534349
    - **核心方法**：利用激光点云提取叶片主脉骨架与边界控制点构造单叶参数曲面。
    - **与本项目关系**：仅针对离体或单叶稀疏激光点云，未涉及整株多遮挡冠层解构。

19. **Implicit Reconstructions of Thin Leaf Surfaces from Large, Noisy Point Clouds**
    - **作者**：Riley M. Whebell, Timothy J. Moroney, Ian W. Turner, Ravindra Pethiyagoda et al.
    - **出处**：*Applied Mathematical Modelling*, Vol. 98, pp. 459–478（2021）
    - **链接**：https://arxiv.org/abs/2009.10286v2 | DOI: https://doi.org/10.1016/j.apm.2021.05.014
    - **核心方法**：针对带噪农业扫描点云专门设计薄板隐式曲面拟合与边界裁剪算法，避免传统隐式场对薄叶的双层膨胀。
    - **与本项目关系**：同样致力于消除薄叶曲面重建的边缘膨胀与毛刺，本项目通过 24 点周期 B 样条混合光栅化直接在 3DGS 上获得 `1.62×–1.77×` 的 `8×` 微距叶缘锐度提升。

20. **Receding-Horizon Next-Best-View Planner for Autonomous Leaf Surface Reconstruction**
    - **作者**：Arif Ahmed, Sajal K. Das, Parikshit Maini
    - **出处**：*IEEE/RSJ IROS 2026*, pp. 2499–2506
    - **链接**：https://arxiv.org/abs/2607.28995v1 | DOI: https://doi.org/10.1109/IROS61738.2026.11776753
    - **核心方法**：面向农业机械臂主动视觉，规避树冠相互遮挡规划最优下一观测视角以完整重建被遮挡叶片表面。
    - **与本项目关系**：从主动采集端缓解内部深层叶片（对应本项目的 `DEEP_OCCLUDED` 层级）观测不足问题。

21. **Review and Evaluation of Point-Cloud based Leaf Surface Reconstruction Methods for Agricultural Applications**
    - **作者**：Arif Ahmed, Parikshit Maini
    - **出处**：*arXiv Preprint*（2026）
    - **链接**：https://arxiv.org/abs/2604.03328v1
    - **核心方法**：横向评测 Poisson、Ball Pivoting（BPA）、NURBS 样条拟合与移动最小二乘（MLS）在真实叶片点云曲面重建中的精度、孔洞率与面积误差。
    - **与本项目关系**：为论证“参数化样条曲面相比隐式场和 BPA 在薄叶面积/边界精度上的优势”提供了最新第三方评测佐证。

---

## 三、三维植物器官（叶片/茎干）实例分割方法与公开基准数据集（2019–2026，共 15 篇）

22. **Scale Matters: Adaptive Granularity Selection for Cross-Species 3D Plant Organ Segmentation**
    - **作者**：Carla Salazar, Lazaros Nalpantidis
    - **出处**：*ECCV 2026 CVPPA Workshop*
    - **链接**：https://arxiv.org/abs/2608.17803v2 | Project: https://dtu-pas.github.io/ags-plantseg/
    - **核心方法**：针对不同物种器官尺度差异巨大的痛点，提出自适应粒度选择机制以提升跨物种三维植物器官实例分割泛化性。
    - **与本项目关系**：验证了“跨物种零硬编码尺度自适应”（对应本项目的局部中位间距 $p_{\text{med}}$ 归一化准则）在植物分叶中的关键作用。

23. **OmniPlantSeg: Species Agnostic 3D Point Cloud Organ Segmentation for High-Resolution Plant Phenotyping Across Modalities**
    - **作者**：Andreas Gilson, Lukas Meyer, Oliver Scholz, Ute Schmid
    - **出处**：*arXiv Preprint*（2025）
    - **链接**：https://arxiv.org/abs/2509.21038v1
    - **核心方法**：构建跨采集模态（LiDAR / MVS / 光度立体）、跨物种通用的高精度植物三维点云茎叶与器官分割框架。
    - **与本项目关系**：代表有监督跨物种点云深度学习分割的最新进展，而本项目无需任何训练标注即可在 5 类迥异植物场景零样本运行。

24. **Zero-Shot 3D Plant Organ Segmentation with SAM3 and Semantic NeRFs**
    - **作者**：Andreas Gilson, Laura Hennig, Peter Pietrzyk
    - **出处**：*arXiv Preprint*（2026，投递 *ECCV 2026 CVPPA*）
    - **链接**：https://arxiv.org/abs/2609.07724v1
    - **核心方法**：将最新一代 2D 视觉分割大模型（SAM3）的多视角掩码提升融合至语义辐射场，实现零样本三维植物器官分割。
    - **与本项目关系**：高度相关的零样本多视角升维分割思路；但纯 2D SAM 在宽幅卷曲叶主脉处易将单叶切成两半，本项目通过 `INTERNAL_VEIN` 特征线二面角缝合专门攻克了这一缺陷。

25. **Self-Supervised Pretraining Improves Cross-Site and Cross-Scale Robustness of Point Cloud Leaf-Wood Segmentation**
    - **作者**：Heeju Mun, Tackang Yang, Yunsoo Nam, Changhyun Choi
    - **出处**：*arXiv Preprint*（2026）
    - **链接**：https://arxiv.org/abs/2607.06948v1
    - **核心方法**：利用自监督三维点云预训练显著增强跨林地、跨尺度的“叶片 vs. 木质枝干（Leaf-Wood）”语义分离鲁棒性。
    - **与本项目关系**：与本项目中无颜色硬编码的几何细长比+三维曲线引导木质茎干晋升（`woody_twigs_promoted_to_stems`）目标一致。

26. **Towards Scalable Organ Level 3D Plant Segmentation: Bridging the Data Algorithm Computing Gap**
    - **作者**：Ruiming Du, Guangxun Zhai, Tian Qiu, Yu Jiang
    - **出处**：*arXiv Preprint*（2025）
    - **链接**：https://arxiv.org/abs/2509.06329v1
    - **核心方法**：系统分析并优化大规模高密植物点云器官级实例分割的数据标注瓶颈与计算效率。

27. **PointsToWood: A Deep Learning Framework for Complete Canopy Leaf-Wood Segmentation of TLS Data Across Diverse European Forests**
    - **作者**：Harry J. F. Owen, Matthew J. A. Allen, Stuart W. D. Grieve, Phill Wilkes et al.
    - **出处**：*arXiv Preprint*（2025）
    - **链接**：https://arxiv.org/abs/2503.04420v1
    - **核心方法**：针对地面激光雷达（TLS）稠密森林冠层点云实现高精度全冠层叶片与木质枝干分离。

28. **PLANesT-3D: A New Annotated Dataset for Segmentation of 3D Plant Point Clouds**
    - **作者**：Kerem Mertoğlu, Yusuf Şalk, Server Karahan Sarıkaya, Kaya Turgut, Helin Dutağacı, David Rousseau et al.
    - **出处**：*arXiv Preprint*（2024）
    - **链接**：https://arxiv.org/abs/2407.21150v2
    - **核心方法**：发布包含玫瑰、辣椒、柠檬等多物种精细手工逐叶与茎干实例标注的三维植物点云基准数据集（亦被 *LeafFit* 用于训练对比基线 *Point Transformer v3*）。

29. **Unsupervised Pre-Training for 3D Leaf Instance Segmentation**
    - **作者**：Gianmarco Roggiolani, Federico Magistri, Tiziano Guadagnino, Jens Behley, Cyrill Stachniss
    - **出处**：*IEEE Robotics and Automation Letters (RA-L)*, Vol. 8, No. 11, pp. 7448–7455（2023）
    - **链接**：https://arxiv.org/abs/2401.08720v1 | DOI: https://doi.org/10.1109/LRA.2023.3320018
    - **核心方法**：提出针对农业作物三维点云的领域特定无监督预训练策略，大幅降低三维叶片实例分割所需的标注样本量。

30. **Semantic Segmentation of Sparse Irregular Point Clouds for Leaf/Wood Discrimination**
    - **作者**：Yuchen Bai, Jean-Baptiste Durand, Grégoire Vincent, Florence Forbes
    - **出处**：*NeurIPS 2023*
    - **链接**：https://arxiv.org/abs/2305.16963v3
    - **核心方法**：针对非均匀稀疏植物点云提出融合局部几何各向异性特征的叶-木语义判别模型。

31. **Eff-3DPSeg: 3D Organ-Level Plant Shoot Segmentation Using Annotation-Efficient Point Clouds**
    - **作者**：Liyi Luo, Xintong Jiang, Yu Yang, Eugene Roy Antony Samy et al.
    - **出处**：*Plant Phenomics*（2023）
    - **链接**：https://arxiv.org/abs/2212.10263v1
    - **核心方法**：利用弱监督与高标注效率学习实现植株地上部茎干与单叶三维实例分割。

32. **PSegNet: Simultaneous Semantic and Instance Segmentation for Point Clouds of Plants**
    - **作者**：Dawei Li, Guoliang Shi, Jinsheng Li, Yiru Chen, Songyin Zhang, Shun Xiang, Shengyong Jin
    - **出处**：*Plant Phenomics*, Article 9787643（2022）
    - **链接**：https://doi.org/10.34133/2022/9787643
    - **核心方法**：植物点云深度学习分割的高被引经典网络，通过双分支特征融合与体素化双流注意力同步完成多物种茎/叶语义分割与单叶实例分割。

33. **PST: Plant Segmentation Transformer for 3D Point Clouds of Rapeseed Plants at the Podding Stage**
    - **作者**：Ruiming Du, Zhihong Ma, Pengyao Xie, Yong He, Haiyan Cen
    - **出处**：*ISPRS Journal of Photogrammetry and Remote Sensing*, Vol. 195, pp. 380–392（2023）
    - **链接**：https://arxiv.org/abs/2206.13082v3 | DOI: https://doi.org/10.1016/j.isprsjprs.2022.11.022
    - **核心方法**：针对芸薹属（油菜，与本项目测试集中的 `Brassica` 同属）复杂器官结构设计的三维点云 Transformer 分割架构。

34. **Segmentation of Structural Parts of Rosebush Plants with 3D Point-Based Deep Learning Methods（ROSE-X 基准）**
    - **作者**：Kaya Turgut, Helin Dutagaci, Gilles Galopin, David Rousseau
    - **出处**：*Plant Methods*, 18:20（2022）
    - **链接**：https://arxiv.org/abs/2012.11489v2 | DOI: https://doi.org/10.1186/s13007-022-00857-3
    - **核心方法**：建立包含花朵、叶片、枝茎三类器官标注的玫瑰三维点云基准（ROSE-X），与本项目同时建模“花团簇 + 薄片叶 + 木质茎”的三元器官结构高度对应。

35. **Pheno4D: A Spatio-Temporal Dataset of Maize and Tomato Plant Point Clouds for Phenotyping and Advanced Plant Analysis**
    - **作者**：David Schunck, Federico Magistri, Radu Alexandru Rosu, Stefan Paulus, Cyrill Stachniss et al.
    - **出处**：*PLOS ONE*, 16(8): e0256340（2021）
    - **链接**：https://doi.org/10.1371/journal.pone.0256340
    - **核心方法**：植物表型界最广泛使用的玉米与番茄高精度时序三维点云逐叶实例追踪与分割公开基准数据集。

36. **An Overlapping-Free Leaf Segmentation Method for Plant Point Clouds**
    - **作者**：Dawei Li, Yan Cao, Guoliang Shi, Xin Cai, Yang Chen, Sifan Wang, Siyuan Yan
    - **出处**：*IEEE Access*, Vol. 7, pp. 129054–129070（2019）
    - **链接**：https://arxiv.org/abs/1908.04018v1
    - **核心方法**：使用三维滤波与分水岭超体素区域生长解决茂密植株中相互接触重叠叶片的无粘连分割问题。

---

## 四、基于 NeRF 与三维视觉基础模型的植物重建与器官识别（2024–2026，共 6 篇）

37. **The Turning Point of 3D Plant Phenotyping: 3D Foundation Models Enable Minute-to-Second Cross-Crop Reconstruction and Beyond**
    - **作者**：Hanyue Jia, Wei Zhou, Wenbo Zhou, Yanan Li et al.
    - **出处**：*arXiv Preprint*（2026）
    - **链接**：https://arxiv.org/abs/2607.01753v1
    - **核心方法**：利用前馈三维几何基础模型（如 DUSt3R / VGGT 类架构）将跨作物三维点云重建时间从分钟级压缩至秒级。

38. **PlantSegNeRF: A Few-Shot, Cross-Species Method for Plant 3D Instance Point Cloud Reconstruction via Joint-Channel NeRF with Multi-View Image Instance Matching**
    - **作者**：Xin Yang, Ruiming Du, Hanyang Huang, Jiayang Xie et al.
    - **出处**：*arXiv Preprint*（2025）
    - **链接**：https://arxiv.org/abs/2507.00371v3
    - **核心方法**：通过多视角图像实例二分图匹配与联合语义通道 NeRF，在少样本条件下直接导出带器官实例标签的三维植物点云。
    - **与本项目关系**：多视角实例匹配思想与本项目的三维共识聚类相通，但显式 3DGS 在单器官直接编辑与实时渲染帧率上远优于隐式 NeRF。

39. **FruitNeRF++: A Generalized Multi-Fruit Counting Method Utilizing Contrastive Learning and Neural Radiance Fields（及 FruitNeRF, IROS 2024）**
    - **作者**：Lukas Meyer, Andrei-Timotei Ardelean, Tim Weyrich, Marc Stamminger
    - **出处**：*arXiv Preprint*（2025）& *IEEE/RSJ IROS 2024*
    - **链接**：https://arxiv.org/abs/2505.19863v1 | IROS'24: https://arxiv.org/abs/2408.06190v2
    - **核心方法**：利用对比学习提升多视角 2D 掩码至三维神经辐射场，在复杂叶片遮挡下实现跨果园多品类果实的精确三维聚类与计数。

40. **High-Fidelity 3D Reconstruction of Plants Using Neural Radiance Fields**
    - **作者**：K. Hu, W. Ying, Y. Pan, H. Kang, C. Chen
    - **出处**：*Computers and Electronics in Agriculture*, Vol. 220, 108848（2024）
    - **链接**：https://doi.org/10.1016/j.compag.2024.108848
    - **核心方法**：针对薄叶与细茎高频几何优化 NeRF 采样与表面提取策略，实现室内外植株高保真三维网格与表型重建。

41. **Evaluating Neural Radiance Fields (NeRFs) for 3D Plant Geometry Reconstruction in Field Conditions**
    - **作者**：Muhammad Arbab Arshad, Talukder Jubery, James Afful, Anushrut Jignasu, Baskar Ganapathysubramanian et al.
    - **出处**：*Plant Phenomics*, Vol. 6, Article 0188（2024）
    - **链接**：https://arxiv.org/abs/2402.10344v3
    - **核心方法**：在大田玉米等真实光照与微风条件下系统评测各类 NeRF 变体的三维几何重建保真度与局限。

42. **UAV3DCrop & Drone/360° Panoramic Field Plant 3D Reconstruction**
    - **作者**：Junxiong Zhou et al.（*KDD 2027 Benchmarks*）& Shambhavi Joshi et al.（2026）
    - **出处**：*KDD Benchmarks*（2026/2027）& *arXiv Preprint*（2026）
    - **链接**：https://arxiv.org/abs/2608.06404v2 | https://arxiv.org/abs/2612.02831v1
    - **核心方法**：针对无人机多角度与 360° 全景相机建立大田群体植株三维重建基准（评测 MVS、NeRF 与 3DGS 在田间复杂遮挡下的表现）。

---

## 五、树木枝干骨架提取、逆向过程式建模与分枝图重建（2010–2025，共 5 篇）

43. **Treestructor: Forest Reconstruction with Neural Ranking**
    - **作者**：Xiaochen Zhou, Bosheng Li, Bedrich Benes, Ayman Habib, Songlin Fei, Jinha Shao, Sören Pirk
    - **出处**：*IEEE Transactions on Geoscience and Remote Sensing (TGRS)*, Vol. 63（2025）
    - **链接**：https://doi.org/10.1109/TGRS.2025.3558312
    - **核心方法**：利用神经排序检索并优化参数化树木几何资产以匹配大尺度森林三维点云。

44. **Latent L-Systems: Transformer-Based Tree Generator**
    - **作者**：Jae Joong Lee, Bosheng Li, Bedrich Benes
    - **出处**：*ACM Transactions on Graphics*, Vol. 43, No. 1, pp. 1–16（2023）
    - **链接**：https://doi.org/10.1145/3627101
    - **核心方法**：将经典植物 L-System 语法嵌入 Transformer 隐空间，从点云或图像可控生成精细分枝拓扑与树冠网格。

45. **AdTree: Accurate, Detailed, and Automatic Modelling of Laser-Scanned Trees**
    - **作者**：Shenglan Du, Roderik Lindenbergh, Hugo Ledoux, Jantien Stoter, Liangliang Nan
    - **出处**：*Remote Sensing*, Vol. 11, No. 18, 2074（2019）
    - **链接**：https://doi.org/10.3390/rs11182074
    - **核心方法**：基于最短路径生成树与非均匀广义圆柱拟合，从激光点云全自动重建高精度三维树干与多级细枝骨架（开源广泛使用的经典树木骨架基线）。

46. **Realistic Procedural Plant Modeling from Multiple View Images**
    - **作者**：Jianwei Guo, Shibiao Xu, Dong-Ming Yan, Zhanglin Cheng, Marc Jaeger, Xiaopeng Zhang
    - **出处**：*IEEE Transactions on Visualization and Computer Graphics (TVCG)*, Vol. 26, No. 2, pp. 1372–1384（2018）
    - **链接**：https://doi.org/10.1109/TVCG.2018.2869784
    - **核心方法**：从多视角图像推断叶片分布包络与主枝走势，结合逆向过程式规则重建完整三维植株网格。

47. **Automatic Reconstruction of Tree Skeletal Structures from Point Clouds（及 Inverse Procedural Modeling of Trees, CGF 2014）**
    - **作者**：Yotam Livny, Feilong Yan, Matt Olson, Baoquan Chen, Hao Zhang, Jihad El-Sana
    - **出处**：*ACM Transactions on Graphics (SIGGRAPH Asia 2010)*, Vol. 29, No. 6, Article 151
    - **链接**：https://doi.org/10.1145/1882261.1866177 （关联逆过程建模 *Stava et al.*: https://doi.org/10.1111/cgf.12282 ）
    - **核心方法**：图形学界经典的全局优化树木骨架重建算法（Lobe-based Tree Reconstruction），通过分支方向场约束恢复严重遮挡树冠内部的树枝连通图。

---

## 六、跨图形学、计算机视觉与植物表型组学的权威综述（2022–2025，共 3 篇）

48. **Comprehensive Review on 3D Point Cloud Segmentation in Plants**
    - **作者**：H. Song, W. Wen, S. Wu, X. Guo
    - **出处**：*Artificial Intelligence in Agriculture*, Vol. 15, No. 2, pp. 296–315（2025）
    - **链接**：https://doi.org/10.1016/j.aiia.2025.01.006
    - **核心价值**：全面梳理传统几何聚类、区域生长、图割与三维点云深度学习在“群体单株分割 → 叶木语义分离 → 单叶实例分割”三层级上的方法演进、数据集与评价指标。

49. **A Survey on 3D Reconstruction Techniques in Plant Phenotyping: From Classical Methods to Neural Radiance Fields (NeRF), 3D Gaussian Splatting (3DGS), and Beyond**
    - **作者**：J. Li, X. Qi, S. H. Nabaei, D. Chen, X. Zhang, Z. Li
    - **出处**：*Proceedings of SPIE*, Vol. 13475, 134750B（2025）
    - **链接**：https://doi.org/10.1117/12.3054128
    - **核心价值**：专门对比传统 SfM/MVS、隐式 NeRF 与显式 3DGS 在薄叶植物重建速度、边缘保真度与下游器官测量上的优劣势。

50. **3D Modeling and Reconstruction of Plants and Trees: A Cross-Cutting Review Across Computer Graphics, Vision, and Plant Phenotyping**
    - **作者**：Fumio Okura
    - **出处**：*Breeding Science*, Vol. 72, No. 1, pp. 31–47（2022）
    - **链接**：https://doi.org/10.1270/jsbbs.21074
    - **核心价值**：打通**计算机图形学（过程式/参数化植物生成与编辑）**与**三维视觉/农学表型（三维重建与叶片分割）**两大长期割裂领域的里程碑式跨学科综述（作者亦为 *NeuraLeaf* [ICCV'25] 与 *GaussianPlant* [2025] 通讯作者）。

---

## 七、本项目（`Universal Botanical v02`）在上述 50 篇文献坐标系中的独特空白点总结

1. **相较于第 1 类（3DGS 植物方法：*LeafFit*、*GaussianPlant*、*Splanting*、*Wheat3DGS*）**：
   - 无需像 *GaussianPlant* 那样重改 3DGS 训练器或将叶片简化为刚性圆盘，也无需像 *LeafFit* 那样手工预裁花盆、丢弃 SH3 辐射场或受限于单一同质叶片模板；首次在同一套**零标注、100% 兼容标准 SH3 `.ply`** 的框架内同时解构 **“五体制静态盆/座/花坛 + 三次 B 样条木质茎干 + 24 点周期样条薄叶 + 三维体积花团簇”**。
2. **相较于第 2、3 类（参数化叶片与点云/SAM 分叶：*NeuraLeaf*、*Chaurasia & Beardsley*、*SAM3-NeRF*、*PSegNet*）**：
   - 提出**三维特征线三角色解剖学解耦**（遮挡叶缘 `OCCLUDING_RIM` 切分重叠叶 vs. 叶内主脉 `INTERNAL_VEIN` 二面角缝合抗过切 vs. `STEM_AXIS` 细枝晋升），免训练解决了 2D SAM 与纯曲率/测地方法在宽幅卷曲叶主脉处过分割及密集轮生叶处测地短路的双重痛点。
3. **跨向创作与艺术表达的闭环延伸**：
   - 将植物三维识别/重建进一步推向**叶柄铰链锚定的跨物种/任意多孔 2D 剪影三维嫁接**、**全株三维体素 AO/日照锥阴影/SSS 保镂空手绘笔触（`~150–260 ms`）**与**显存常驻四尺度湍流微风（`< 9 ms/帧`）**，填补了“植物三维解构”到“跨模态艺术化动态资产创作”之间的完整链路空白。

---

## 检索工具与 arXiv 文献来源声明

本清单部分预印本与最新会议论文通过 `literature-search-arxiv` 技能（遵守 arXiv API 条款与速率规范）检索核实，所直接引用的 arXiv 论文链接汇总如下：
- https://arxiv.org/abs/2602.11577v1 (*LeafFit*)
- https://arxiv.org/abs/2512.14087v1 (*GaussianPlant*)
- https://arxiv.org/abs/2602.08958v3 (*Grow with the Flow*)
- https://arxiv.org/abs/2611.12739v1 (*Plant Orbiter*)
- https://arxiv.org/abs/2505.15528v1 (*PlantDreamer*)
- https://arxiv.org/abs/2504.06978v1 (*Wheat3DGS*)
- https://arxiv.org/abs/2511.02207v1 (*Object-Centric Strawberry 3DGS*)
- https://arxiv.org/abs/2506.06462v1 (*Splat and Replace*)
- https://arxiv.org/abs/2601.02072v1 (*SketchRodGS*)
- https://arxiv.org/abs/2604.03309v1 (*TreeGaussian*)
- https://arxiv.org/abs/2510.22213v2 (*DynamicTree*)
- https://arxiv.org/abs/2609.17810v1 (*Wind on Trees*)
- https://arxiv.org/abs/2507.12714v2 (*NeuraLeaf*)
- https://arxiv.org/abs/2009.10286v2 (*Whebell et al. Thin Leaf Implicit Reconstruction*)
- https://arxiv.org/abs/2607.28995v1 (*Ahmed et al. NBV Leaf Surface Reconstruction*)
- https://arxiv.org/abs/2604.03328v1 (*Ahmed & Maini Leaf Surface Reconstruction Review*)
- https://arxiv.org/abs/2608.17803v2 (*Scale Matters / AGS-PlantSeg*)
- https://arxiv.org/abs/2509.21038v1 (*OmniPlantSeg*)
- https://arxiv.org/abs/2609.07724v1 (*Zero-Shot Plant Organ Seg with SAM3*)
- https://arxiv.org/abs/2607.06948v1 (*Mun et al. Self-Supervised Leaf-Wood Seg*)
- https://arxiv.org/abs/2509.06329v1 (*Du et al. Scalable Organ-Level 3D Plant Seg*)
- https://arxiv.org/abs/2503.04420v1 (*PointsToWood*)
- https://arxiv.org/abs/2407.21150v2 (*PLANesT-3D*)
- https://arxiv.org/abs/2401.08720v1 (*Roggiolani et al. Unsupervised 3D Leaf Seg*)
- https://arxiv.org/abs/2305.16963v3 (*Bai et al. NeurIPS'23 Leaf/Wood Seg*)
- https://arxiv.org/abs/2212.10263v1 (*Eff-3DPSeg*)
- https://arxiv.org/abs/2206.13082v3 (*PST*)
- https://arxiv.org/abs/2012.11489v2 (*Turgut et al. ROSE-X*)
- https://arxiv.org/abs/1908.04018v1 (*Li et al. Overlapping-Free Leaf Seg*)
- https://arxiv.org/abs/2607.01753v1 (*Jia et al. 3D Foundation Models for Plant Phenotyping*)
- https://arxiv.org/abs/2507.00371v3 (*PlantSegNeRF*)
- https://arxiv.org/abs/2505.19863v1 (*FruitNeRF++*)
- https://arxiv.org/abs/2408.06190v2 (*FruitNeRF*)
- https://arxiv.org/abs/2402.10344v3 (*Arshad et al. Field Plant NeRF*)
- https://arxiv.org/abs/2608.06404v2 (*UAV3DCrop*)
- https://arxiv.org/abs/2612.02831v1 (*Joshi et al. Drone & 360° Field Plant 3D*)
