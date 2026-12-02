# 植物 3DGS `v02` 识别模型完善与交互式三维样条精修工作台报告

围绕现有四阶段零场景硬编码植物分解管线，我们完成了两项紧密衔接的核心升级：
1. **`v02` 识别模型精修与线资产三角色闭环**（[recognition_refiner.py](../../../experiments/universal_botanical_v01/universal_botanical/recognition_refiner.py)）：补齐了次级木质侧枝晋升、局部二面角宽叶折痕缝合、上游 `v05` 三维线资产的**“外遮挡叶缘 / 叶内主侧脉 / 茎干轴线”三元角色分类**，并为每片器官自动计算识别置信度、最佳无遮挡检视相机与**待修建议队列（AI Review Queue）**。
2. **实时 GPU 驱动的三维器官与 24 控制点样条 Web 编辑器**（[interactive_editor_engine.py](../../../experiments/universal_botanical_v01/universal_botanical/interactive_editor_engine.py)、[web_editor_server.py](../../../experiments/universal_botanical_v01/universal_botanical/web_editor_server.py)、[editor.js](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.js)）：当前已在本地回环地址 **`http://127.0.0.1:18790`** 守护运行，支持开发者在浏览器中对任何未完美识别的局部区域执行**点选/多选三维合并、2D 折线射线三维切分（含跨界核保 SH3 分裂）、首层深度门控 3D 高斯画笔涂抹、五类语义重分类、24 控制点周期三次 B 样条与叶柄铰链 $\mathbf{p}_{\text{base}}$ 实时拖拽、25 步撤销/重做及标准 `.npz` / `.ply` 原子导出**。

> [!IMPORTANT]
> **端到端人机协同精度闭环（以 `Brassica` 留出视角 `test_00` 宽大褶皱叶片 A / B / C 抽检为例）**
> - **早期 `v04` 基线**：Blade A = `42.54%`，Blade B = `30.32%`，Blade C = `26.42%`（主簇均值 `33.09%`）
> - **`v01` 通用管线**：Blade A = `100.00%`，Blade B = `75.76%`，Blade C = `86.27%`（主簇均值 `87.34%`）
> - **`v02` 自动精修模型**：Blade A = **`100.00%`**，Blade B = `75.76%`（自动送入待修队列首位！），Blade C = **`100.00%`**（主簇均值 **`91.92%`**）
> - **Web 编辑器点击 1 次“一键合并修复”后**：Blade A = **`100.00%`**，Blade B = **`99.88%`**，Blade C = **`100.00%`**（三片宽叶主簇均值达 **`99.96%`**！）

---

## 1. `v02` 识别模型架构与三角色线资产融合

```mermaid
flowchart LR
    V01["v01 初始分解模型<br/>+ 32 构建视角 + v05 3D 曲线网"] --> S1["Step 1: 盆口襟边清理 &<br/>自发现茎色匹配的次级木质侧枝晋升"]
    S1 --> S2["Step 2: 18·p_med 接缝带局部二面角拟合<br/>w(u,v) 含 |u|,|v| 折痕项 + 零深度阶跃门控"]
    S2 --> S3["Step 3: v05 三维线资产三元解耦<br/>OCCLUDING_RIM / INTERNAL_VEIN / STEM_AXIS"]
    S3 --> S4["Step 4: 器官置信度打分 + 最佳无遮挡相机定位<br/>生成 Web 编辑器 AI 待修建议队列"]
```

### 五场景 `v01 -> v02` 自动精修与三维线资产解耦统计（源自 [V02_RECOGNITION_BENCHMARK.json](../results/V02_RECOGNITION_BENCHMARK.json)）

| 场景 | 器官总数（`v01 -> v02`） | 验证三维茎干链（`v01 -> v02`） | 薄片叶片数（`v01 -> v02`） | 外遮挡叶缘线点数 (`RIM`) | 叶内主侧脉点数 (`VEIN`) | 茎轴线点数 (`STEM`) | 平均器官置信度 | 待修建议队列条数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ficus`** | `212 -> 208` | `5` $\to$ **`8`（晋升 3 条侧枝）** | `104 -> 108` | `2,986` | `4,757` | `179` | `80.1%` | `24` |
| **`Brassica`** | `477 -> 469` | `0 -> 0` | `77` $\to$ **`100`** | `3,294` | `4,657` | `0` | `77.7%` | `24` |
| **`Bonsai`** | `162 -> 160` | `1` $\to$ **`2`** | `21` $\to$ **`49`** | `2,206` | `2,900` | `14` | `80.7%` | `24` |
| **`Garden`** | `101 -> 100` | `1` $\to$ **`2`** | `6 -> 7` | `2,201` | `2,648` | `21` | `66.4%` | `10` |
| **`Flowers`** | `154 -> 153` | `0 -> 0` | `52` $\to$ **`66`** | `887` | `1,245` | `0` | `81.2%` | `24` |

![五场景 v01 vs v02 识别精修、三角色线资产解耦与待修队列标记对比](../figures/v01_vs_v02_recognition_and_line_roles.png)

---

## 2. 交互式 3DGS 器官与样条精修 Web 工作台（`Botanical 3DGS Studio v02`）

Web 工作台由前端交互画布（[index.html](../../../experiments/universal_botanical_v01/universal_botanical/web_static/index.html)、[editor.css](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.css)、[editor.js](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.js)）与 GPU 同步编辑引擎（[interactive_editor_engine.py](../../../experiments/universal_botanical_v01/universal_botanical/interactive_editor_engine.py)）组成，所有屏幕空间交互均通过标定针孔相机与首层深度门控实时回投至三维高斯点云。

### 2.1 五种实时视口检视模式

开发者可在顶部模式栏随时切换 5 类检视视图（同时支持 37 个训练/测试标定相机切换，以及围绕植株中心的自由偏航 `Yaw`、俯仰 `Pitch` 与光学变焦 `Zoom`）：
1. **真实混合渲染（`SH3 + 3D Splines`）**：原生 3 阶球谐光照渲染 + 恒定视角带宽解析 B 样条锐化；
2. **实例分叶 ID 色图（`Organ Instance IDs`）**：黄金分割色相散列，相邻器官强对比着色，一秒识别过分割或粘连；
3. **识别置信度热力图（`QA Confidence Map`）**：翠绿代表高置信度，琥珀黄/珊瑚红高亮自动筛查出的疑似异常器官；
4. **三角色线资产（`Dual-Role Line Assets`）**：同屏叠加绿色的外遮挡叶缘线、青蓝色的三维叶内中脉/叶脉线与橙色的主干样条链；
5. **随机微风耦合检验（`Live Breeze Test`）**：拖动风场相位滑块，当场检验刚合并/切分/改类后的器官在四尺度湍流风下是否自然摆动、叶柄是否脱节、花盆是否保持零漂移。

![Web 编辑器五种实时视口检视模式跨物种全览](../figures/editor_5modes_viewport_gallery.png)

---

### 2.2 六大三维交互精修工具与实测效果

| 编辑工具 | 前端操作方式 | 后端三维高斯（3DGS）几何执行逻辑 |
| :--- | :--- | :--- |
| **1. 点选 / 多选合并 (`Merge`)** | 单击拾取前景器官，`Shift+点击`（或点 AI 队列中的 **⚡ 一键合并修复**） | 合并全部 `kernel_indices`，重算统一正交架 $(\mathbf{e}_1,\mathbf{e}_2,\mathbf{e}_3)$、8 项三次波浪曲面 $w(u,v)$ 与 24 控制点周期三次 B 样条轮廓 |
| **2. 划线三维切分 (`Polyline Split`)** | 在粘连器官上点击 2 个以上节点绘制红色切割折线 | 计算器官核投影到最近折线段的带符号侧向距离；对压在切线上的宽高斯核执行**保完整 SH3 的一分为二分裂**，重拟合两片独立子叶样条 |
| **3. 3D 深度门控画笔 (`3D Brush`)** | 调节画笔半径（`4–55 px`）在杂乱边缘直接涂抹 | 提取笔刷掩码内第 12 百分位首层深度 $+ 5\,p_{\text{med}}$ 内的前景核（**绝不穿透涂改后方背景叶**），重分配至目标叶、新建独立叶、茎秆或静态盆 |
| **4. 语义重分类 (`Reclassify`)** | 右侧面板一键切换 `薄片叶 / 体积簇 / 茎秆链 / 静态花盆` | 转为茎秆时自动沿主轴分段拟合新增 `StemSplineChain`；转为静态盆时立即写入零风动硬锁掩码 |
| **5. 24 点样条与铰链拖拽 (`Spline & Hinge`)** | 在画布上直接拖拽 24 个绿色极径控制点、橙色叶柄菱形 $\mathbf{p}_{\text{base}}$ 或叶尖锐度 $\gamma$ 滑块 | 将鼠标像素射线与叶片局部三维切平面 $(\mathbf{c}, \mathbf{e}_3)$ 求交，实时反解归一化极径 `periodic_ctrl_r`（带 $C^2$ 邻点平滑耦合）与三维铰链点 |
| **6. 历史栈与原子保存 (`Undo/Redo/Save`)** | `Ctrl+Z` / `Ctrl+Y`（25 步深度）与 **💾 保存精修模型** | 经沙箱路径校验与 `os.replace` 原子导出 `model_human_refined.npz`、完整三阶球谐 `human_refined_sh3.ply` 及 `human_edit_audit_log.json` |

下图展示了真实执行 **`Brassica` Blade B 一键合并（主簇覆盖率 `75.8% -> 99.9%`）** 以及 **`Ficus` 单叶划线三维切分 + 24 控制点样条极径与尖端锐度微距精修** 的前后对比（量化记录见 [EDITOR_WORKFLOW_REPORT.json](../results/EDITOR_WORKFLOW_REPORT.json)）：

![人机协同三维合并、射线切分与 24 控制点样条拖拽实测前后对比](../figures/editor_human_in_the_loop_repairs.png)

---

## 3. 启动与使用方式

当前编辑器服务已在后台守护进程运行，可直接打开浏览器访问 **`http://127.0.0.1:18790`**；后续如需手动重启或指定初始场景，可执行（见 [run_organ_editor_server.py](../../../experiments/universal_botanical_v01/scripts/run_organ_editor_server.py)）：

```bash
cd /home/u00134/.gemini/antigravity/scratch/universal_botanical_v01
CUDA_VISIBLE_DEVICES=1 /mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/env/bin/python \
  scripts/run_organ_editor_server.py --host 127.0.0.1 --port 18790 --scene brassica
```

---

## 4. Verification Plan & Security Review（Web 安全加固与隔离核验）

遵循 `mandatory-secure-web-skills` 全栈安全规范，所有安全控制措施均已内建并通过 [test_universal_botanical.py](../../../experiments/universal_botanical_v01/tests/test_universal_botanical.py) 中的自动化测试（`9/9 OK`）验证：

- **本地回环绑定与方法白名单**：[run_organ_editor_server.py](../../../experiments/universal_botanical_v01/scripts/run_organ_editor_server.py) 与 [web_editor_server.py](../../../experiments/universal_botanical_v01/universal_botanical/web_editor_server.py) 强制校验仅监听 `127.0.0.1`（拒绝 `0.0.0.0`），`before_request` 严格仅放行 `GET` 与 `POST`（`PUT` / `DELETE` / `TRACE` 均返回 `405`），设置 `512 KB` 请求体上限与单 IP 滑动窗口限流（防 DoS）。
- **CSPRNG 密钥、硬化会话与全路由 CSRF 防护**：绝不硬编码会话密钥（优先读取环境变量 `BOTANICAL_EDITOR_SECRET_KEY`，未配置时由操作系统 CSPRNG `secrets.token_hex(32)` 生成实例隔离临时密钥）；会话 Cookie 强制启用 `HttpOnly=True`、`SameSite=Strict` 与 `2h` 生命周期，提供 `/api/logout` 销毁服务端会话并触发前端清空内存重载；全部状态变更 `POST` 接口均强制校验同源 `Origin` 头及基于 `hmac.compare_digest` 的 `X-CSRF-Token` 同步器令牌（缺失或伪造立即返回 `403`）。
- **严格 Nonce CSP 与零不安全 DOM 操作**：每个 HTTP 响应动态生成密码学随机 Nonce 并下发 `Content-Security-Policy: default-src 'self'; script-src 'self' 'nonce-...' ; style-src 'self'; object-src 'none'; frame-ancestors 'none'`（零 `unsafe-inline`、零 `unsafe-eval`、零第三方 CDN）、`X-Frame-Options: DENY`、`X-Content-Type-Options: nosniff`、`Permissions-Policy` 与 `Cache-Control: no-store`；单元测试对 [editor.js](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.js) 与 [index.html](../../../experiments/universal_botanical_v01/universal_botanical/web_static/index.html) 执行静态扫描，确认**零 `innerHTML` / `outerHTML` / `document.write`、零内联事件/样式属性、零 `localStorage` / `sessionStorage` 敏感存储、零原生阻塞弹窗（`alert/confirm/prompt`）**。
- **沙箱边界保护与可演进性标注**：全部 `10` 个核心与编辑器模块通过 AST 零场景名硬编码审计；所有读写经 `resolve_read_path` / `resolve_write_path` 严格隔离，上游实验目录全程零改动；针对未来若需脱离单机 `127.0.0.1` 部署到多用户公网场景的 TLS `__Host-` 前缀与 OAuth2/OIDC+MFA 扩展点，已在 [web_editor_server.py](../../../experiments/universal_botanical_v01/universal_botanical/web_editor_server.py#L90-L92) 显式保留 `TODO(security)` 注释说明。
