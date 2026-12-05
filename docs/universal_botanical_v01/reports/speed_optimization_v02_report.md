# 方案 4 运算速度全面优化报告（CUDA 三维体素光场 · 批量三维笔触 · 显存常驻微风 · 60 FPS WebGL2 轨迹球）

> [!IMPORTANT]
> **核心加速成果概览（NVIDIA RTX A6000 实测，5 场景 + 异形/2D 剪影嫁接全覆盖，13/13 单元测试全通过）**
> 1. **方向 1 全株三维树冠 AO + 日照锥投射阴影 + 法向重建**：由 CPU `cKDTree` 多轮邻域查询（`4,778 ms`）升级为 **CUDA 三维体素可分离高斯卷积 + 三线性 `grid_sample` + 单遍张量器官反照率蒸馏**，耗时降至 **`52.5–77.8 ms`**（在 `Ficus` 上提速 **74.8×**）。
> 2. **方向 1 + 2 完整 `v02` 自然手绘三维笔触合成（含复合叶精确三维欧氏占空门控与 2D 剪影镂空切边）**：由 `5,864 ms` 降至 **`137.9–175.8 ms`**（提速 **14.3×–33.4×**；复杂凤尾蝶 2D 剪影 + 五裂霜枫 3D 混种嫁接植株由 `5,101 ms` 降至 **`229.9 ms`**，提速 **22.2×**）。
> 3. **四尺度 Kraichnan + Kármán 涡街随机湍流微风单帧步进**：由 CPU `float64` 旋转矩阵构造（`335–768 ms/帧`）升级为 **100% 显存常驻 `GpuStochasticWindEngine`**，单帧步进降至 **`5.30–9.24 ms`**（在 `Brassica` 上提速 **111.3×**，静态花盆/底座漂移严格保持 `0.00000000 m`，与 CPU 浮点参考最大位置误差 `≤ 2e-7 m`）。
> 4. **Web 工作台冷启动、编辑后 QA 刷新与实时交互视口**：
>    - 场景冷启动由 **`17,041 ms` 降至 `353–893 ms`**（提速 **19.1×**）；
>    - 每次合并/切分/嫁接后的 `_refresh_qa_fast` 由 **`2,005 ms` 降至 `19.2–95.9 ms`**（提速 **21×–104×**）；
>    - 服务端显存常驻动态微风/手绘帧流由 **`546 ms/帧`（1.8 FPS）降至 `12.0–28.0 ms/帧`（`36–83 FPS`）**，并新增客户端 **`60 FPS`（`< 1 ms/帧`）WebGL2 三维高斯点云自由旋转/滚轮缩放轨迹球层**，松手瞬间像素级无缝对齐切换至 CUDA 精渲画面。

---

## 1. 系统加速架构与瓶颈消除路径

```mermaid
flowchart LR
  subgraph IO["1. 毫秒级场景加载与增量 QA"]
    C1["load_canonical_cameras_fast\n免图像解压相机加载 (<15 ms)"] --> SESS["BotanicalSceneEditorSession\n冷启动 17.0s -> 0.35~0.89s"]
    C2["argsort + searchsorted\nO(N log N) 器官核切分 (<1.5 ms)"] --> SESS
    C3["load_cached_qa_and_midribs_v02\n& 向量化 6 段中脉增量刷新"] --> SESS
  end

  subgraph GPU["2. CUDA 体素光场与批量三维笔触 (gpu_accel_v02.py)"]
    SESS --> LF["compute_3d_botanical_light_field_gpu\n3D 体素可分离 conv3d + grid_sample\n4.78s -> 63.9ms (74.8x)"]
    LF --> ST["stylize_grafted_botanical_v02_gpu\n精确 3D 欧氏占空门控 + 批量四元数笔触\n全流程 5.86s -> 175.8ms (33.4x)"]
  end

  subgraph VRAM["3. 100% 显存常驻渲染与双层 60 FPS 交互"]
    ST --> RES["GpuResidentCloud (SH3 常驻显存)\n消除每帧 55 MB CPU->GPU 拷贝"]
    RES --> WND["GpuStochasticWindEngine\n显存内四尺度湍流步进 5.3~9.2ms (最高 111x)"]
    WND --> JPG["/api/viewport.jpg (CUDA 精渲帧)\n静态 12~19ms | 微风 21~28ms (36~47 FPS)"]
    RES --> WGL["/api/webgl_cloud (16 B/splat 二进制包)\n浏览器 WebGL2 60 FPS 零延迟轨迹球旋转缩放"]
  end
```

### 关键工程模块实现
- [gpu_accel_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/gpu_accel_v02.py)：实现纯 PyTorch CUDA 批量 Shepperd 旋转矩阵转四元数、Rodrigues 轴角旋转、上三角三维协方差 `cov6` 构造、HSV 颜料色温偏移、`compute_3d_botanical_light_field_gpu`、`stylize_grafted_botanical_v02_gpu`、`GpuResidentCloud`、`GpuStochasticWindEngine`、`render_universal_spline_hybrid_gpu` 与 `pack_webgl_splat_packet`。
- [schema_and_io.py](../../../experiments/universal_botanical_v01/universal_botanical/schema_and_io.py#L493-L637) 与 [recognition_refiner.py](../../../experiments/universal_botanical_v01/universal_botanical/recognition_refiner.py#L745-L885)：实现 `load_canonical_cameras_fast`、向量化 `argsort + searchsorted` 器官核索引切分、`load_cached_qa_and_midribs_v02` 以及 `fast_interactive=True` 快速相机朝向评分与向量化中脉提取。
- [interactive_editor_engine.py](../../../experiments/universal_botanical_v01/universal_botanical/interactive_editor_engine.py#L640-L875) 与 [web_editor_server.py](../../../experiments/universal_botanical_v01/universal_botanical/web_editor_server.py#L239-L303)：接入显存常驻缓存、批量 `(L, 48, 3)` 三维 B 样条轮廓矩阵投影、`/api/viewport.jpg`（含 `X-Render-Ms` 实时耗时响应头）及 `/api/webgl_cloud` 二进制点云接口。
- [index.html](../../../experiments/universal_botanical_v01/universal_botanical/web_static/index.html)、[editor.css](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.css) 与 [editor.js](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.js#L242-L545)：新增 `🚀 60FPS 自由轨迹球` 工具（并在所有编辑工具中支持**鼠标右键/中键/`Alt+左键`拖拽旋转 + 滚轮缩放**），在浏览器端通过 WebGL2 着色器以精确标定针孔相机模型渲染 46k 高斯椭球圆盘，松手后无闪烁切换至服务端 CUDA 精渲图。

---

## 2. 五场景与嫁接植株实测性能基准

![五场景与七阶段延迟加速基准图](../figures/speed_v02_cpu_vs_cuda_benchmark_chart.png)

完整 JSON 评测日志见 [SPEED_OPTIMIZATION_V02_REPORT.json](../results/SPEED_OPTIMIZATION_V02_REPORT.json)（由评测脚本 [run_speed_optimization_v02_benchmark.py](../../../experiments/universal_botanical_v01/scripts/run_speed_optimization_v02_benchmark.py) 生成）：

| 植物场景 (`高斯核数` / `器官数`) | 会话冷启动 `ms` | 方向 1 三维光场 CPU → CUDA (`加速比`) | 完整 `v02` 手绘合成 CPU → CUDA (`加速比`) | 四尺度微风步进 CPU → CUDA (`加速比`) | 实时手绘静态帧 / 微风帧 (`FPS`) | 编辑后增量 QA 刷新 `ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FICUS** (`284,910` / `208`) | `892.9 ms` *(原 17,041 ms, **19.1×**)* | `4,778 ms` → **`63.9 ms`** (**74.8×**) | `5,864 ms` → **`175.8 ms`** (**33.4×**) | `335.3 ms` → **`9.24 ms`** (**36.3×**) | `16.6 ms` (`60 FPS`) / `28.0 ms` (**35.7 FPS**) | `46.9 ms` *(原 2,005 ms, **42.8×**)* |
| **BRASSICA** (`214,697` / `469`) | `850.0 ms` | `3,802 ms` → **`52.5 ms`** (**72.5×**) | `5,137 ms` → **`155.2 ms`** (**33.1×**) | `768.0 ms` → **`6.90 ms`** (**111.3×**) | `15.5 ms` (`64 FPS`) / `24.7 ms` (**40.5 FPS**) | `95.9 ms` |
| **BONSAI** (`103,680` / `160`) | `413.2 ms` | `1,853 ms` → **`77.8 ms`** (**23.8×**) | `2,404 ms` → **`143.6 ms`** (**16.7×**) | `323.4 ms` → **`8.18 ms`** (**39.5×**) | `12.3 ms` (`81 FPS`) / `23.8 ms` (**42.0 FPS**) | `39.1 ms` |
| **GARDEN** (`83,439` / `100`) | `352.9 ms` | `1,673 ms` → **`59.4 ms`** (**28.2×**) | `1,967 ms` → **`137.9 ms`** (**14.3×**) | `167.5 ms` → **`9.16 ms`** (**18.3×**) | `12.0 ms` (`83 FPS`) / `21.5 ms` (**46.5 FPS**) | `19.2 ms` |
| **FLOWERS** (`243,462` / `153`) | `786.0 ms` | `3,331 ms` → **`67.7 ms`** (**49.2×**) | `4,085 ms` → **`168.6 ms`** (**24.2×**) | `410.5 ms` → **`5.30 ms`** (**77.5×**) | `12.1 ms` (`83 FPS`) / `21.2 ms` (**47.1 FPS**) | `35.1 ms` |
| **嫁接混种树** (`302k`: 凤尾蝶 2D + 霜枫 3D) | — | — | `5,101 ms` → **`229.9 ms`** (**22.2×**) | — | 支持实时切换四大画风与微风 | — |

---

## 3. CPU 参考 vs CUDA 批量三维笔触画质与 `3.0×` 微距一致性核验

> [!TIP]
> 在实现批量叶片三维笔触重采样时，我们专门采用**自适应物理步长网格 `(nu, nv)` + 分块三维欧氏最近邻距离门控 `d_occ <= occ_tol`** 替代粗糙二维网格膨胀，确保 `Ficus` 复合轮生小叶之间的天空缝隙、以及凤尾蝶双翼眼斑镂空孔洞 **100% 通透锐利、绝无粘连桥接**。

![CPU 参考与 CUDA 加速 3.0x 微距画质一致性对比](../figures/speed_v02_cpu_vs_cuda_visual_parity.png)

---

## 4. 安全与边界隔离核验（Security & Isolation Verification）

遵循 `mandatory-secure-web-skills` 安全规范，本次加速升级通过 [test_universal_botanical.py](../../../experiments/universal_botanical_v01/tests/test_universal_botanical.py#L868-L995) 全部 **13/13** 项自动化核验：
1. **严格目录写边界隔离**：所有基准与缓存输出均经 `resolve_write_path` 限制在项目 `outputs/` 与当前会话 `brain/` 目录内，上游 `Codex` 与其他工作区保持 100% 只读零触碰；全套 `.npz` 均强制 `allow_pickle=False`。
2. **AST 零场景名硬编码审计**：对包含新增 [gpu_accel_v02.py](../../../experiments/universal_botanical_v01/universal_botanical/gpu_accel_v02.py) 在内的全部 `universal_botanical/*.py` 核心模块执行 Python AST 静态遍历，确认零植物场景名字符串字面量硬编码。
3. **Web 前后端安全基线**：
   - 仅绑定本地回环地址 `127.0.0.1`（拒绝 `0.0.0.0`），会话 Cookie 启用 `HttpOnly` + `SameSite=Strict`，所有 `POST` 修改请求强制 `hmac.compare_digest` 校验同步器 CSRF Token 与同源 `Origin`；
   - 新增 `/api/webgl_cloud`（参数 `max_points` 有限区间钳制 `[4000, 90000]`，强制 `X-Content-Type-Options: nosniff`）与 `/api/viewport.jpg`（参数白名单校验 + `Cache-Control: no-store`）；
   - 前端 [index.html](../../../experiments/universal_botanical_v01/universal_botanical/web_static/index.html) 零内联 `style=` / `on*=` 属性，[editor.js](../../../experiments/universal_botanical_v01/universal_botanical/web_static/editor.js) 零 `innerHTML` / `outerHTML` / `eval` / `localStorage` / `alert(` 调用，全程通过带随机 `nonce` 的严格 `Content-Security-Policy`（无 `unsafe-inline`、无 `unsafe-eval`）。

---

## 5. 一键启动 60 FPS 加速版交互工作台

```bash
cd /home/u00134/.gemini/antigravity/scratch/universal_botanical_v01 && \
CUDA_VISIBLE_DEVICES=1 /mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/env/bin/python \
  scripts/run_organ_editor_server.py --host 127.0.0.1 --port 18790 --scene ficus
```
