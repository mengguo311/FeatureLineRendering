# 更新版 `v02` 管线在跨物种三维嫁接与多物种共生嵌合体上的应用报告

## 1. 为什么跨物种嫁接曾是最难做得自然的场景？

在早期的三维高斯（3DGS）植物嫁接与旧版 `v01` 非真实感风格化（NPR）中，把来自不同拍摄环境的真实供体器官（如室内盆景台上的 `Bonsai` 粉樱花团、户外花坛中的 `Flowers` 美人蕉）或解析重构的异形叶片（五裂红枫、扇形金银杏、穿孔龟背竹）嫁接到宿主键叶柄铰链 $\mathbf{p}_{\text{base},o}$ 上时，存在三大核心违和感：

1. **原始 3DGS 异源烘焙光照割裂（Baked-Lighting Seam）**：供体与宿主各自携带原拍摄场景的球谐（SH3）烘焙阴影与色温——例如 `Bonsai` 樱花团内部自带室内暗部灰斑，直接移植到纯白影棚光下的 `Ficus` 枝头时，接穗与砧木互不投射阴影，呈现出明显的“三维剪贴感”。
2. **旧版 `v01` 风格化对嫁接物种色彩的抹除与斑马纹伪影**：旧版 `v01`（如 `ghibli_gouache` 与 `vangogh_impasto`）采用全局固定调色板或刚性正弦色带覆盖全树，导致粉樱、红枫、金银杏与原生翠榕在风格化后被**强行涂成同一种塑料绿或蓝黄斑马条纹**，完全丧失了“一树多花、异叶共生”的核心审美价值。
3. **异构高斯核粒度冲突与精细镂空破损**：扫描樱花团（团簇状粗核）、原生复叶（稀疏细长片）与解析雕刻叶片（高密规则网格）在同一树冠中共存时，核尺度差异显著；而若盲目重采样为粗笔触，又容易糊平五裂枫叶的深裂缺刻（V-sinus）、银杏扇叶的中央裂口与龟背竹的三维内孔。

---

## 2. 更新版 `v02` 嫁接自然风格化架构（`v02` 识别 + 方向 1 + 方向 2）

我们在 [grafted_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/grafted_npr_v02.py) 中将前序完成的三大核心升级完整贯通至嫁接管线：

```mermaid
flowchart LR
    A["v02 精修宿主与供体库<br/>(折痕缝合 + 次级木质枝晋升)"] --> B["选择性半冠异种移植 &<br/>多物种四瑞嵌合体组装"]
    B --> C["方向 1：全株联合三维光场计算<br/>(跨砧木-接穗互投阴影 + 接触 AO + SSS)"]
    C --> D["本征物种色相蒸馏<br/>(保留樱粉/枫红/银杏金/翠绿脉络)"]
    D --> E["方向 2：三路自适应三维笔触原语"]
    E --> E1["原生/供体叶片：<br/>实体占据门控叶脉笔触"]
    E --> E2["供体花团簇：<br/>切向旋涡圆润花瓣点彩"]
    E --> E3["精细镂空接穗 (枫/银杏/龟背竹)：<br/>保边辐射叶脉笔触 + 双表皮鬃毛"]
    E1 & E2 & E3 --> F["四尺度随机湍流微风驱动<br/>(零笔触闪烁 · 0.0000 盆座漂移)"]
```

### 2.1 全株联合三维光场（Global Joint 3D Canopy AO + Sun-Cone Cast Shadow）
不同于先各自风格化再拼接，我们在**嫁接组装完成后的完整植株点云 $\mathcal{P}_{\text{graft}}$** 上统一求解三维植物光场：

$$
I_{\text{joint}}(i) = V_{\text{sun}}\!\left(\mathbf{x}_i;\,\mathcal{P}_{\text{host}} \cup \mathcal{P}_{\text{scion}}\right)\cdot \max\!\left(0,\,\tilde{\mathbf{n}}_i \cdot \mathbf{l}_{\text{sun}}\right) + \alpha_{\text{sky}}\,A_{\text{contact}}\!\left(\mathbf{x}_i;\,\mathcal{P}_{\text{graft}}\right)\,A_{\text{crown}}(\mathbf{x}_i) + \beta_{\text{sss}}\,T_{\text{sss}}(\mathbf{x}_i)
$$

- **跨物种互投三维阴影**：上层嫁接的粉樱花簇或五裂红枫会向正下方的原生翠榕叶片与木质分枝投下清透的天青/淡紫冷调树冠阴影（$V_{\text{sun}}$ 与 $A_{\text{contact}}$ 同时作用于砧木与接穗），彻底消除异源拼接缝；
- **保留物种本征色相 + 脉络微对比度**：每枚接穗在各自局部叶柄坐标系 $s \in [0, 1]$ 上保留真实的叶脉明暗起伏 $\Delta L_{\text{vein}}$，使吉卜力水粉、外光派厚涂、宋画院体没骨花鸟（花青 + 胭脂 + 赭石 + 藤黄）与博物学透明水彩均能自然区分同株上的每一种植物器官。

### 2.2 面向异构接穗的三路自适应三维笔触语法（Cutout-Aware 3D Brushstrokes）
针对同一株嫁接植物上的三类异构器官，`stylize_grafted_botanical_v02` 自动分流至最契合的三维笔触生成核：
1. **精细镂空与深裂接穗（`precision_cutout_oids`：五裂红枫、二裂银杏、穿孔龟背竹）**：锁定解析曲面的精确采样核坐标（使五角星裂口、银杏 V 形缺刻与龟背竹三维孔洞保持 100% 锐利），将切向协方差沿叶柄基部向外辐射的掌状/扇状叶脉流场 $\mathbf{f}_i \propto 0.45\,\mathbf{e}_1 + 0.55\,\widehat{\mathbf{x}_i - \mathbf{p}_{\text{base}}}$ 对齐，并在 $\pm 0.22\,p_{\text{med}}$ 双表皮法向壳层叠加 `3.9:1` 干画法鬃毛笔触；
2. **原生与扫描层状叶片（`LAMINAR_BLADE`）**：采用实体占据门控（$d_{\text{occ}} \le \tau_{\text{occ}}$ 且叶心实心度核验通过时才绘制书法中脉），杜绝复叶小叶间隙被粗笔触桥接；
3. **扫描立体花团簇（`VOLUMETRIC_CLUSTER`，如 `Bonsai` 樱花簇与 `Flowers` 花序）**：重整为沿平滑外法向切平面旋涡排列的圆润花瓣点彩块（彻底消除原始 3DGS 海胆状细针伪影）。

---

## 3. 实验结果与多维视觉消融验证

我们在 `v02` 精修宿主模型（`Ficus` 8 条木质主/次干、`Bonsai` 古桩盆景、`Brassica` 100% 缝合莲座叶）上构建了 **4 组代表性嫁接标本**：
1. **`ficus_sakura_symbiosis`（翠榕·绯樱半冠同株共生）**：保留 `119` 个原生翠榕叶簇，在向阳上半冠嫁接 `89` 簇真实扫描 `Bonsai` 粉樱花团；
2. **`ficus_4season_chimera`（翠榕·绯樱·霜枫·金银杏四瑞百宝树）**：同一株 8 干榕树分冠共生 `72` 簇原生翠榕、`43` 簇真实粉樱、`49` 枚五裂红枫与 `44` 枚扇形金银杏；
3. **`bonsai_autumn_momiji`（古桩霜枫·银杏·残樱秋色盆景）**：在苍劲盘曲的盆景主干上嫁接 `78` 枚五裂霜枫与 `41` 枚金黄银杏扇叶，点缀 `41` 簇淡粉残樱；
4. **`brassica_canna_monstera`（草本莲座·金琥珀美人蕉·三维穿孔龟背竹共生）**：原生莲座叶（`237`）与真实 `Flowers` 琥珀色花叶接穗（`119`）及三维穿孔翡翠龟背竹（`113`）同株共生。

### 3.1 直观消融：原始未重光照嫁接 vs 旧版 `v01` NPR vs 更新版 `v02`（方向 1+2）

> [!IMPORTANT]
> 对比第 2、4 列（旧版 `v01`）与第 3、5、6 列（更新版 `v02`）：旧版 `v01` 将四瑞百宝树与古桩红枫上的樱粉、枫红、银杏金全部抹平为单一绿色或蓝黄条纹；而更新版 `v02` 在完整保留各接穗植物学本色的同时，用统一的阳光斑驳与天青树冠接触阴影将接穗与宿主枝干融为一体。

![原始嫁接 vs 旧版 v01 vs 更新版 v02 消融对比](../figures/grafted_raw_vs_v01_vs_v02_ablation.png)

### 3.2 四组嫁接标本 × 四大艺术流派完整风格矩阵

![4 组跨物种嫁接标本 x 4 种自然手绘流派矩阵](../figures/grafted_4specimens_x_4styles_matrix.png)

### 3.3 `3.0x` 微距特写证明：嫁接交界处互投阴影与锐利镂空叶缘

![3.0x 微距特写：樱榕交界、五裂霜枫与银杏缺刻、古桩秋枫、龟背竹穿孔](../figures/grafted_3x_macro_junction_and_cutout_proof.png)

### 3.4 四尺度随机湍流微风动画验证（零“浴帘闪烁” · `0.0000` 盆座漂移）

由于全部三维笔触原语与双表皮鬃毛层均刚性绑定在各自叶柄铰链 $\mathbf{p}_{\text{base},o}$ 与木质枝条运动学图上，在四尺度 Kraichnan 湍流阵风与叶尖卡门涡街颤振（`lively_gusty_breeze`）驱动下，粉樱花团、五裂红枫、扇形银杏与穿孔龟背竹呈现出自然的异步摇曳，且**完全消除了 2D 视频滤镜常见的屏幕空间“浴帘笔触闪烁”**：

````carousel
![4 组 v02 手绘风格化嫁接标本在随机湍流微风中的动态表现](../figures/anim_grafted_v02_4master_breeze.gif)
<!-- slide -->
![四瑞百宝树微风动态消融：原始嫁接 vs 旧版 v01 vs 更新版 v02 水粉与宋画没骨](../figures/anim_grafted_ablation_raw_vs_v01_vs_v02_breeze.gif)
````

---

## 4. 定量评估汇总（摘自 `GRAFTED_NPR_V02_REPORT.json`）

| 嫁接标本 | 宿主与接穗器官构成 | 输入嫁接核数 | `v02` 风格化核数 | 保边镂空接穗数 | 重采样叶片笔触簇 | 花瓣/团簇点彩簇 | 盆/座/台微风最大漂移 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ficus_sakura_symbiosis`** | 原生翠榕 `119` + 真实粉樱 `89` | `212,438` | `127,839` | `0` | `52` | `156` | **`0.0000 p_med`** |
| **`ficus_4season_chimera`** | 翠榕 `72` + 粉樱 `43` + 红枫 `49` + 银杏 `44` | `211,301` | `201,113` | `93` | `20` | `95` | **`0.0000 p_med`** |
| **`bonsai_autumn_momiji`** | 残樱 `41` + 五裂红枫 `78` + 金银杏 `41` | `94,027` | `103,105` | `119` | `7` | `34` | **`0.0000 p_med`** |
| **`brassica_canna_monstera`** | 莲座叶 `237` + 美人蕉 `119` + 穿孔龟背竹 `113` | `319,432` | `334,041` | `113` | `56` | `300` | **`0.0000 p_med`** |

---

## 5. 安全与工作区隔离验证（Security & Isolation Verification）

遵循安全编码规范（`mandatory-secure-web-skills`）与通用架构红线，本次更新通过以下全部核验：
- **零场景名硬编码 AST 审计**：对包含 [grafted_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/grafted_npr_v02.py) 与 [natural_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/natural_npr_v02.py) 在内的全部 **12 个核心算法模块**执行 Python AST 静态扫描，确认零硬编码场景名字符串；
- **路径边界与安全反序列化**：所有模型缓存加载强制 `np.load(..., allow_pickle=False)` 并经由 `resolve_read_path` 白名单校验；所有 `.png`、`.gif`、标准 SH3 `.ply` 与 JSON 报告写入均经 `resolve_write_path` 限定于 `/home/u00134/.gemini/antigravity/scratch/universal_botanical_v01` 沙箱内并通过 `atomic_write_text`（临时文件 + `os.replace`）原子落盘；
- **只读上游目录零触碰与全套单元测试**：上游研究目录 `/home/u00134/Documents/Codex/2026-11-26/ficus-leaf-kernels-v04-hybrid-botanical/` 保持严格只读；[test_universal_botanical.py](../../../experiments/universal_botanical_v01/tests/test_universal_botanical.py) 全部 **11/11 项单元测试**（含新增的 `test_grafted_npr_v02_partial_xenograft_and_chimera_brushstrokes` 及 Web 安全头/CSRF/零 `innerHTML` 审计）100% 通过。
