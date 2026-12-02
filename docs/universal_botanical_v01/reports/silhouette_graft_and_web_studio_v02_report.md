# 任意 2D 剪影嫁接接入 `v02` 联合光场笔触系统与交互式嫁接画风工作台报告

## 1. 核心架构升级总览

本次开发将**任意自定义 2D 剪影（蝴蝶、飞鸟、剪纸花叶及用户上传/在线手绘 PNG）三维嫁接方案**与**交互式点选器官嫁接 & `v02` 自然画风 Web 工作台**全面打通：

```mermaid
flowchart LR
    subgraph S1["三源异构接穗供给库 (Zero Scene Hardcoding)"]
        A1["任意 2D 剪影库 & 在线对称手绘/上传<br/>(凤尾蝶 / 展翅飞鸟 / 手绘五瓣花 / 剪纸菩提 / 自定义 PNG)"]
        A2["解析三维异形叶模板<br/>(五裂霜枫 / 扇形银杏 / 穿孔龟背竹 / 复合蕨)"]
        A3["跨株真实扫描 3D 器官库<br/>(自动提取各 v02 场景花团与叶片)"]
    end
    A1 --> B["中轴变换 EDT 三维隆起肋 +<br/>内外孔轮廓保边曲面核生成"]
    A2 & A3 & B --> C["Web 工作台交互器官选择<br/>(单击点选 / 涂抹扫选整枝 / 树冠六分区)"]
    C --> D["方向 1：跨砧木-接穗全株联合三维光场<br/>(互投日照阴影 + 树冠接触 AO + 逆光 SSS)"]
    D --> E["方向 2：镂空保边辐射叶脉三维笔触<br/>(内缩鬃毛门控 · 眼斑/羽孔/尾突 100% 锐利)"]
    E --> F["实时视口预览 & 微风耦合循环 & 标准 SH3 PLY 导出"]
```

### 1.1 任意 2D 二值/透明剪影到 `v02` 联合光场与保边三维笔触的无缝融合
在 [grafted_npr_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/grafted_npr_v02.py) 的 `synthesize_single_silhouette_organ_3d` 与 `compose_botanical_chimera_graft` 中：
1. **三维中轴浮雕与内外孔保边采样（`SILHOUETTE:<id>`）**：对任意输入 2D 掩膜自动计算欧氏距离变换（Medial-Axis EDT）驱动三维结构主肋隆起：
   $$
   w(s,\tau) = 0.13\,L_t\,\sigma_{\text{down}}\,s^{1.80} + 0.045\,W_t\,\tau^2 + 0.032\,L_t\,\bigl(\text{EDT}(s,\tau)\bigr)^{0.80}
   $$
   并利用 `RETR_CCOMP` 同时提取外轮廓与**内部镂空孔洞轮廓**（如凤尾蝶眼斑窗、飞鸟羽眼孔、剪纸菱形窗、在线手绘星莲三孔），在孔缘加密采样 `0.72×` 紧致保边核。
2. **生物拟态与传统矿物设色调色板（`SCION_BOTANICAL_PALETTES`）**：新增 `morpho_azure_butterfly`（闪蝶石青宝蓝）、`monarch_amber_butterfly`（金斑琥珀橙黄）、`sakura_rose_blossom`（绯樱胭脂粉白）、`celadon_dove_jade`（秘色青瓷白羽）等调色板，融合宿主真实脉络起伏与剪影中轴肋对比度 $(0.90 + 0.22\,\text{EDT}^{0.85})$，实现由叶柄基部向翅尖/瓣尖的自然二维径向设色过渡。
3. **内缩鬃毛门控的 `v02` 保边三维笔触**：所有 `SILHOUETTE:<id>` 接穗自动注册至 `precision_cutout_oids`，参与全株联合三维树冠接触 AO 与太阳软阴影投射；同时双表皮干画法鬃毛层施加内缩门控（仅在距中心 $d_{\text{ctr}} \le 0.62$ 区域生成），确保细小翅孔、燕尾流苏与尖锐锯齿在四大手绘流派下保持 **100% 锐利通透**。

---

## 2. 交互式器官嫁接与 `v02` 画风 Web 工作台（`http://127.0.0.1:18790`）

我们在 [interactive_editor_engine.py](../../../experiments/universal_botanical_v01/universal_botanical/interactive_editor_engine.py)、[web_editor_server.py](../../../experiments/universal_botanical_v01/universal_botanical/web_editor_server.py) 与前端 [index.html](../../../experiments/universal_botanical_v01/universal_botanical/web_static/index.html) / [editor.js](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.js) 中新增了完整的交互创作闭环：

> [!TIP]
> 本地守护服务已启动并监听于 **`http://127.0.0.1:18790`**。打开页面后点击左侧 **`🌸 交互点选嫁接 & 自定义 2D 剪影工作台`** 即可直接体验以下全部功能：

- **三种交互器官选定方式**：
  1. **单击 / `Shift+单击` 深度门控点选**：精准选中任意单枚叶片或花团；
  2. **按住鼠标涂抹扫选（Sweep Select）**：沿任意分枝一笔划过，自动通过首层深度门控批量拾取整枝前景叶片；
  3. **树冠六分区快捷框选**：一键选中 `☀ 上层阳冠`、`🌿 下层阴冠`、`◐ 左半树冠`、`◑ 右半树冠`、`✨ 外层主叶` 或 `🌳 全冠叶片`（自动保护花盆、底座与木质树干）。
- **三合一接穗库 + 在线镜像对称手绘 2D 剪影画板**：
  - **`🦋 2D 剪影库`**：内置 6 款高精度剪影缩略图（凤尾蝶、展翅飞鸟、手绘五瓣樱梅、剪纸镂空菩提、长尾水青蛾、刺叶冬青），支持**上传本地 `.png/.jpg/.bmp` 剪影**，更内置 **`✏️ 在线手绘 2D 剪影画板`**（支持**左右镜像对称绘制**与**镂空打孔橡皮**，数秒内即可手绘出自定义蝴蝶/飞鸟/镂空花叶并实时转为三维曲面模板！）；
  - **`🍁 3D 异形叶` & `🌸 跨株供体`**：自由混搭五裂红枫、扇形银杏、穿孔龟背竹及跨株真实扫描器官，支持逐次叠加嫁接、局部 **`还原原生`** 与 25 步 **`↶ 撤销 / ↷ 重做`**。
- **顶部模式栏 `6. 🎨 v02 自然手绘成图` 与 `▶ 自动微风`**：随时在原始 3DGS 与 4 大 `v02` 自然画风（吉卜力水粉、外光厚涂、宋画院体没骨、博物志透明水彩 + 宣纸/水彩纸肌理底）之间实时切换，并在 `5. 随机微风检验` 中一键播放手绘笔触植株的湍流微风动态！

![Web 工作台交互点选/分区框选 -> 2D 蝴蝶与红枫混搭嫁接 -> 实时切换三大 v02 画风实机流程](../figures/studio_interactive_graft_and_npr_workflow.png)

---

## 3. 任意 2D 剪影嫁接 × `v02` 四大画风矩阵与 `3.0x` 微距消融验证

### 3.1 四组 2D 剪影嫁接标本 × 四大艺术流派全景矩阵（右上角附输入 2D 掩膜）

![4 组自定义 2D 剪影嫁接标本（凤尾蝶/飞鸟/水青蛾+剪纸叶/在线手绘三孔星莲）x 4 种 v02 画风](../figures/silhouette_graft_v02_4specimens_x_4styles.png)

### 3.2 `3.0x` 微距证明：蝶翅眼斑孔、飞鸟羽孔、剪纸菱形窗与手绘三孔 100% 锐利保留

> [!IMPORTANT]
> 对比第 2 列（旧版 `v01` 将石青凤尾蝶、青瓷飞鸟、琥珀水青蛾与手绘胭脂星莲全部抹成单一绿色）与第 3、4 列（更新版 `v02` 吉卜力水粉与宋画石青/胭脂没骨）：`v02` 不仅完整保留了每种剪影的设色与三维树冠阴影互投，更将全部微小内孔与燕尾尖端清晰保留。

![3.0x 微距消融对比：原始 2D->3D 剪影 vs 旧版 v01 vs 更新版 v02 水粉与宋画矿物设色](../figures/silhouette_graft_3x_macro_cutout_and_shadow_proof.png)

### 3.3 四尺度随机湍流微风动态表现（`0.0000 p_med` 盆座漂移）

![4 组 2D 剪影嫁接 v02 手绘植株在四尺度随机湍流微风中的鲜活摇曳](../figures/anim_silhouette_graft_v02_breeze.gif)

---

## 4. 安全与工作区隔离验证（Security & Isolation Verification）

严格遵循 `mandatory-secure-web-skills`（含 Web 后端文件上传安全与前端安全 DOM 规范）：
- **自定义 2D 剪影上传纵深防御（`/api/silhouette/upload`）**：
  1. **严格大小与扩展名白名单**：单文件严格限制 `<= 2 MB`，仅允许 `.png`、`.jpg`、`.jpeg`、`.bmp`（单元测试验证 `.svg` 等扩展名直接拦截）；
  2. **文件头魔数（Magic Bytes）与结构双重校验**：核验 `\x89PNG\r\n\x1a\n`、`\xff\xd8\xff` 或 `BM` 魔数并通过 `PIL.Image.verify()` 结构完整性检查（单元测试验证伪造文件头直接拦截）；
  3. **CDR（内容净化与像素重编码）**：将图像解码为纯灰度 `uint8` 矩阵并从零重编码为最小 PNG，100% 剥离潜在 EXIF/XMP/恶意块；
  4. **随机 UUID 命名与静态根目录隔离**：使用 CSPRNG 生成 `custom_<12hex>.png` 存放于 Web 静态目录之外的 `outputs/editor_silhouettes_v02/uploads/`，设置不可执行权限 `0o600`，下载接口强制返回 `Content-Disposition: attachment` 与 `X-Content-Type-Options: nosniff`。
- **回环绑定、CSRF 同步令牌与零不安全 DOM**：服务仅绑定 `127.0.0.1:18790`；全部 `POST` 接口（含 `multipart/form-data` 上传）强制校验 `HttpOnly` + `SameSite=Strict` 会话与 `X-CSRF-Token`；全站启用按请求动态 Nonce 的严格 CSP（无内联样式/脚本），前端 `editor.js` 零 `innerHTML` / `eval` / `localStorage`。
- **零硬编码 AST 审计与全套测试**：12 个核心模块全部通过零场景名硬编码 AST 审计；[test_universal_botanical.py](../../../experiments/universal_botanical_v01/tests/test_universal_botanical.py) 共 **12/12 项单元与安全测试**全部通过。
