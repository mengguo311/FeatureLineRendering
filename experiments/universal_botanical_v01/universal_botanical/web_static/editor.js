/* Botanical 3DGS Recognition, Grafting, Custom 2D Silhouette & v02 NPR Studio - Secure DOM Frontend */
(function () {
  "use strict";

  const csrfMeta = document.querySelector('meta[name="csrf-token"]');
  const csrfToken = csrfMeta ? csrfMeta.getAttribute("content") : "";

  const DEFAULT_SIL_PALETTES = {
    swallowtail_butterfly: "morpho_azure_butterfly",
    soaring_songbird_dove: "celadon_dove_jade",
    handdrawn_sakura_blossom: "sakura_rose_blossom",
    kirigami_lace_heart: "jade_monstera",
    crescent_moon_moth: "monarch_amber_butterfly",
    spiny_holly_crest: "host_chlorophyll"
  };

  const DEFAULT_MORPH_PALETTES = {
    palmate_maple_5lobe: "crimson_maple",
    ginkgo_biloba_fan: "golden_ginkgo",
    monstera_fenestrated: "jade_monstera",
    pinnate_fern_compound: "spring_fern",
    origami_lotus_pleated: "sakura_rose_blossom",
    helical_corkscrew_360: "host_chlorophyll",
    dwarf_micro_04x: "host_chlorophyll",
    giant_macro_20x: "jade_monstera"
  };

  const state = {
    scene: "",
    viewIdx: 0,
    yaw: 0.0,
    pitch: 0.0,
    zoom: 1.0,
    mode: "sh3_hybrid",
    nprPreset: "raw_sh3",
    paperGround: true,
    showSplines: true,
    breezeDeg: 60,
    breezeTimer: null,
    breezeBusy: false,
    tool: "select",
    graftCategory: "silhouette",
    selectedSilId: "SILHOUETTE:swallowtail_butterfly",
    multiSelect: false,
    selectedIds: [],
    activeHandles: null,
    splitPoints: [],
    brushStroke: [],
    sweepStroke: [],
    isPainting: false,
    isSweeping: false,
    draggingHandleIdx: null,
    draggingPBase: false,
    imgNaturalW: 800,
    imgNaturalH: 800,
    summary: null,
    catalog: null,
    toastTimer: null,
    sketchDrawing: false,
    sketchLastPt: null,
    isOrbiting: false,
    orbitStartX: 0,
    orbitStartY: 0,
    orbitStartYaw: 0,
    orbitStartPitch: 0,
    wheelSnapTimer: null,
    prevBlobUrl: null,
    viewportReqSeq: 0,
    webglReady: false,
    webglPointCount: 0,
    webglPivot: [0.0, 0.0, 0.0]
  };

  const el = {
    sceneSelect: document.getElementById("scene-select"),
    viewSelect: document.getElementById("view-select"),
    modeTabs: document.getElementById("mode-tabs"),
    nprPresetSelect: document.getElementById("npr-preset-select"),
    chkPaperGround: document.getElementById("chk-paper-ground"),
    chkSplines: document.getElementById("chk-show-splines"),
    breezeBox: document.getElementById("breeze-controls"),
    btnBreezePlay: document.getElementById("btn-breeze-play"),
    breezeSlider: document.getElementById("breeze-slider"),
    breezeVal: document.getElementById("breeze-val"),
    toolButtons: document.getElementById("tool-buttons"),
    panelOrbit: document.getElementById("tool-panel-orbit"),
    panelSelect: document.getElementById("tool-panel-select"),
    panelSplit: document.getElementById("tool-panel-split"),
    panelBrush: document.getElementById("tool-panel-brush"),
    panelSpline: document.getElementById("tool-panel-spline"),
    panelGraft: document.getElementById("tool-panel-graft"),
    chkMulti: document.getElementById("chk-multiselect"),
    selectedChips: document.getElementById("selected-chips"),
    splitCount: document.getElementById("split-count"),
    brushRadius: document.getElementById("brush-radius"),
    brushRadiusVal: document.getElementById("brush-radius-val"),
    brushTarget: document.getElementById("brush-target"),
    cuspSlider: document.getElementById("cusp-slider"),
    cuspVal: document.getElementById("cusp-val"),
    crownSectorBtns: document.getElementById("crown-sector-buttons"),
    graftSelCount: document.getElementById("graft-sel-count"),
    graftCatTabs: document.getElementById("graft-cat-tabs"),
    graftCatSil: document.getElementById("graft-cat-silhouette"),
    graftCatMorph: document.getElementById("graft-cat-morph"),
    graftCatDonor: document.getElementById("graft-cat-donor"),
    silGrid: document.getElementById("silhouette-grid"),
    silTitleInput: document.getElementById("sil-title-input"),
    silFileInput: document.getElementById("sil-file-input"),
    btnUploadSil: document.getElementById("btn-upload-sil"),
    btnToggleSketch: document.getElementById("btn-toggle-sketch"),
    sketchBox: document.getElementById("sketchpad-box"),
    sketchCanvas: document.getElementById("sketch-canvas"),
    chkSketchSym: document.getElementById("chk-sketch-sym"),
    chkSketchErase: document.getElementById("chk-sketch-erase"),
    sketchSize: document.getElementById("sketch-size"),
    sketchSizeVal: document.getElementById("sketch-size-val"),
    btnSketchClear: document.getElementById("btn-sketch-clear"),
    btnSketchIngest: document.getElementById("btn-sketch-ingest"),
    morphSelect: document.getElementById("morph-select"),
    donorSelect: document.getElementById("donor-select"),
    graftPaletteSelect: document.getElementById("graft-palette-select"),
    graftScaleSlider: document.getElementById("graft-scale-slider"),
    graftScaleVal: document.getElementById("graft-scale-val"),
    btnApplyGraft: document.getElementById("btn-apply-graft"),
    btnRestoreNative: document.getElementById("btn-restore-native"),
    sceneStats: document.getElementById("scene-stats"),
    toast: document.getElementById("toast-banner"),
    viewportImg: document.getElementById("viewport-img"),
    webglCanvas: document.getElementById("webgl-canvas"),
    canvas: document.getElementById("overlay-canvas"),
    hudStatus: document.getElementById("hud-status"),
    hudPerf: document.getElementById("hud-perf"),
    hudCoords: document.getElementById("hud-coords"),
    hudCam: document.getElementById("hud-cam"),
    inspEmpty: document.getElementById("organ-inspector-empty"),
    inspBody: document.getElementById("organ-inspector-body"),
    inspKv: document.getElementById("inspector-kv"),
    queueBadge: document.getElementById("queue-badge"),
    queueList: document.getElementById("review-queue-list"),
    organFilter: document.getElementById("organ-filter"),
    chkFlaggedOnly: document.getElementById("chk-flagged-only"),
    organList: document.getElementById("organ-list")
  };

  const ctx = el.canvas.getContext("2d");
  const sketchCtx = el.sketchCanvas.getContext("2d");

  function resetSketchCanvas() {
    sketchCtx.fillStyle = "#ffffff";
    sketchCtx.fillRect(0, 0, el.sketchCanvas.width, el.sketchCanvas.height);
    // Draw subtle center symmetry guide line only at init? Keep pure white so exported PNG is 100% clean mask!
    // Pre-seed a tiny starter petiole stem at bottom center so users immediately see apex-up orientation!
    sketchCtx.fillStyle = "#111111";
    sketchCtx.fillRect(107, 188, 6, 24);
  }
  resetSketchCanvas();

  function showToast(msg, isError) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    el.toast.classList.toggle("toast-error", Boolean(isError));
    if (state.toastTimer) {
      window.clearTimeout(state.toastTimer);
    }
    state.toastTimer = window.setTimeout(function () {
      el.toast.classList.add("hidden");
    }, 4500);
  }

  function setStatus(msg) {
    el.hudStatus.textContent = msg;
  }

  function camPayload() {
    return {
      view_idx: state.viewIdx,
      yaw_offset_deg: state.yaw,
      pitch_offset_deg: state.pitch,
      zoom: state.zoom
    };
  }

  async function apiGet(url) {
    const resp = await fetch(url, {
      method: "GET",
      credentials: "same-origin",
      headers: { "Accept": "application/json" }
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "请求失败");
    }
    return data;
  }

  async function apiPost(url, bodyObj) {
    const resp = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-CSRF-Token": csrfToken
      },
      body: JSON.stringify(bodyObj || {})
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "操作失败");
    }
    return data;
  }

  async function apiUploadForm(url, formData) {
    const resp = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Accept": "application/json",
        "X-CSRF-Token": csrfToken
      },
      body: formData
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "上传失败");
    }
    return data;
  }

  function addKvRow(container, labelText, valText) {
    const k = document.createElement("div");
    k.className = "stat-k";
    k.textContent = labelText;
    const v = document.createElement("div");
    v.className = "stat-v";
    v.textContent = String(valText);
    container.appendChild(k);
    container.appendChild(v);
  }

  const PAPER_BG_RGB = {
    raw_sh3: [1.0, 1.0, 1.0],
    oga_ghibli_gouache: [0.975, 0.974, 0.958],
    plein_air_impasto: [0.972, 0.968, 0.952],
    song_ink_celadon: [0.962, 0.942, 0.892],
    curtis_botanical_watercolor: [0.978, 0.965, 0.935]
  };

  // -----------------------------------------------------------------------
  // Client-Side 60 FPS WebGL2 3D Point-Splat Trackball Preview Engine
  // -----------------------------------------------------------------------
  let gl = null;
  let glProg = null;
  let glVao = null;
  let glVbo = null;
  let glUniforms = {};
  let webglCacheSig = "";

  function initWebgl2SplatEngine() {
    if (!el.webglCanvas) {
      return;
    }
    try {
      gl = el.webglCanvas.getContext("webgl2", { antialias: true, alpha: false, depth: true });
    } catch (_e) {
      gl = null;
    }
    if (!gl) {
      return;
    }
    const vsSrc = [
      "#version 300 es",
      "layout(location = 0) in vec3 a_pos;",
      "layout(location = 1) in vec3 a_col;",
      "layout(location = 2) in float a_sz;",
      "uniform mat3 u_rw2c;",
      "uniform vec3 u_tw2c;",
      "uniform vec4 u_intr; // fx, fy, cx, cy",
      "uniform vec2 u_res;  // outW, outH",
      "out vec3 v_col;",
      "void main() {",
      "  vec3 xc = u_rw2c * a_pos + u_tw2c;",
      "  if (xc.z <= 0.10) {",
      "    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);",
      "    gl_PointSize = 0.0;",
      "    v_col = a_col;",
      "    return;",
      "  }",
      "  float u = u_intr.x * (xc.x / xc.z) + u_intr.z;",
      "  float v = u_intr.y * (xc.y / xc.z) + u_intr.w;",
      "  float ndcX = (u / u_res.x) * 2.0 - 1.0;",
      "  float ndcY = 1.0 - (v / u_res.y) * 2.0;",
      "  float ndcZ = clamp((xc.z - 0.10) / 10.0, 0.0, 1.0) * 2.0 - 1.0;",
      "  gl_Position = vec4(ndcX, ndcY, ndcZ, 1.0);",
      "  float pxScale = (a_sz / 48.0) * 0.0042 * u_intr.x / xc.z;",
      "  gl_PointSize = clamp(pxScale * 2.35, 1.8, 22.0);",
      "  v_col = a_col;",
      "}"
    ].join("\n");

    const fsSrc = [
      "#version 300 es",
      "precision mediump float;",
      "in vec3 v_col;",
      "out vec4 outColor;",
      "void main() {",
      "  vec2 d = gl_PointCoord * 2.0 - 1.0;",
      "  float r2 = dot(d, d);",
      "  if (r2 > 1.0) discard;",
      "  float shade = 1.0 - 0.14 * r2;",
      "  outColor = vec4(v_col * shade, 1.0);",
      "}"
    ].join("\n");

    function compileShader(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        gl.deleteShader(sh);
        return null;
      }
      return sh;
    }

    const vs = compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) {
      gl = null;
      return;
    }
    glProg = gl.createProgram();
    gl.attachShader(glProg, vs);
    gl.attachShader(glProg, fs);
    gl.linkProgram(glProg);
    if (!gl.getProgramParameter(glProg, gl.LINK_STATUS)) {
      gl = null;
      return;
    }
    glUniforms = {
      rw2c: gl.getUniformLocation(glProg, "u_rw2c"),
      tw2c: gl.getUniformLocation(glProg, "u_tw2c"),
      intr: gl.getUniformLocation(glProg, "u_intr"),
      res: gl.getUniformLocation(glProg, "u_res")
    };
    glVao = gl.createVertexArray();
    glVbo = gl.createBuffer();
    gl.bindVertexArray(glVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, glVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 16, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, false, 16, 15);
    gl.bindVertexArray(null);
    gl.enable(gl.DEPTH_TEST);
  }
  initWebgl2SplatEngine();

  async function syncWebglCloud(forceReload) {
    if (!gl || !state.scene) {
      return;
    }
    const sig = state.scene + "|" + state.nprPreset + "|" + (state.summary ? state.summary.total_kernels : 0) + "|" + (state.summary ? state.summary.undo_depth : 0);
    if (!forceReload && sig === webglCacheSig && state.webglReady) {
      return;
    }
    webglCacheSig = sig;
    try {
      const q = new URLSearchParams({ scene: state.scene, npr_preset: state.nprPreset, max_points: "46000" });
      const resp = await fetch("/api/webgl_cloud?" + q.toString(), { method: "GET", credentials: "same-origin" });
      if (!resp.ok) {
        return;
      }
      const buf = await resp.arrayBuffer();
      if (buf.byteLength < 20) {
        return;
      }
      const dv = new DataView(buf);
      const magic = dv.getUint32(0, true);
      const count = dv.getUint32(4, true);
      if (magic !== 0x33444753 || buf.byteLength < 20 + count * 16) {
        return;
      }
      state.webglPivot = [dv.getFloat32(8, true), dv.getFloat32(12, true), dv.getFloat32(16, true)];
      state.webglPointCount = count;
      gl.bindBuffer(gl.ARRAY_BUFFER, glVbo);
      gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(buf, 20, count * 16), gl.STATIC_DRAW);
      state.webglReady = true;
    } catch (_err) {
      // Keep graceful PNG/JPEG fallback if network/context busy
    }
  }

  function mat3Mul(A, B) {
    const out = new Array(9);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        out[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
      }
    }
    return out;
  }

  function mat3Vec(M, v) {
    return [
      M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
      M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
      M[6] * v[0] + M[7] * v[1] + M[8] * v[2]
    ];
  }

  function rodriguesMat3(axisUnit, angRad) {
    const x = axisUnit[0], y = axisUnit[1], z = axisUnit[2];
    const c = Math.cos(angRad), s = Math.sin(angRad), t = 1.0 - c;
    return [
      c + x * x * t,     x * y * t - z * s, x * z * t + y * s,
      y * x * t + z * s, c + y * y * t,     y * z * t - x * s,
      z * x * t - y * s, z * y * t + x * s, c + z * z * t
    ];
  }

  function renderWebglTrackballFrame() {
    if (!gl || !state.webglReady || !state.summary || !Array.isArray(state.summary.views)) {
      return false;
    }
    const vw = state.summary.views[state.viewIdx] || state.summary.views[0];
    if (!vw || !Array.isArray(vw.c2w)) {
      return false;
    }
    const scaleRes = Math.min(1.0, 760.0 / Math.max(vw.width, vw.height));
    const outW = Math.max(64, Math.round(vw.width * scaleRes));
    const outH = Math.max(64, Math.round(vw.height * scaleRes));
    if (el.webglCanvas.width !== outW || el.webglCanvas.height !== outH) {
      el.webglCanvas.width = outW;
      el.webglCanvas.height = outH;
    }
    const zoom = Math.max(0.55, Math.min(6.0, state.zoom));
    const fx = vw.fx * scaleRes * zoom;
    const fy = vw.fy * scaleRes * zoom;
    const cx = outW * 0.5 + (vw.cx * scaleRes - outW * 0.5) * zoom;
    const cy = outH * 0.5 + (vw.cy * scaleRes - outH * 0.5) * zoom;

    const baseR = [
      vw.c2w[0][0], vw.c2w[0][1], vw.c2w[0][2],
      vw.c2w[1][0], vw.c2w[1][1], vw.c2w[1][2],
      vw.c2w[2][0], vw.c2w[2][1], vw.c2w[2][2]
    ];
    const baseCtr = vw.cam_center || [vw.c2w[0][3], vw.c2w[1][3], vw.c2w[2][3]];
    const piv = state.summary.pivot_3d || state.webglPivot;

    const yawR = (state.yaw * Math.PI) / 180.0;
    const pitchR = (state.pitch * Math.PI) / 180.0;
    const Rz = rodriguesMat3([0.0, 0.0, 1.0], yawR);
    const rightRaw = mat3Vec(Rz, [baseR[0], baseR[3], baseR[6]]);
    const rLen = Math.max(Math.hypot(rightRaw[0], rightRaw[1], rightRaw[2]), 1e-8);
    const Rp = rodriguesMat3([rightRaw[0] / rLen, rightRaw[1] / rLen, rightRaw[2] / rLen], pitchR);
    const Rorb = mat3Mul(Rp, Rz);

    const relC = [baseCtr[0] - piv[0], baseCtr[1] - piv[1], baseCtr[2] - piv[2]];
    const rotC = mat3Vec(Rorb, relC);
    const camCtr = [piv[0] + rotC[0], piv[1] + rotC[1], piv[2] + rotC[2]];
    const Rc2w = mat3Mul(Rorb, baseR);

    // Rw2c = transpose(Rc2w); column-major upload for GLSL mat3!
    const Rw2cRow = [
      Rc2w[0], Rc2w[3], Rc2w[6],
      Rc2w[1], Rc2w[4], Rc2w[7],
      Rc2w[2], Rc2w[5], Rc2w[8]
    ];
    const tw2c = [
      -(Rw2cRow[0] * camCtr[0] + Rw2cRow[1] * camCtr[1] + Rw2cRow[2] * camCtr[2]),
      -(Rw2cRow[3] * camCtr[0] + Rw2cRow[4] * camCtr[1] + Rw2cRow[5] * camCtr[2]),
      -(Rw2cRow[6] * camCtr[0] + Rw2cRow[7] * camCtr[1] + Rw2cRow[8] * camCtr[2])
    ];
    // Convert row-major Rw2cRow into GLSL column-major Float32Array
    const rw2cColMajor = new Float32Array([
      Rw2cRow[0], Rw2cRow[3], Rw2cRow[6],
      Rw2cRow[1], Rw2cRow[4], Rw2cRow[7],
      Rw2cRow[2], Rw2cRow[5], Rw2cRow[8]
    ]);

    const bg = (state.paperGround && PAPER_BG_RGB[state.nprPreset]) ? PAPER_BG_RGB[state.nprPreset] : [1.0, 1.0, 1.0];
    el.webglCanvas.classList.remove("hidden");
    gl.viewport(0, 0, outW, outH);
    gl.clearColor(bg[0], bg[1], bg[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(glProg);
    gl.uniformMatrix3fv(glUniforms.rw2c, false, rw2cColMajor);
    gl.uniform3f(glUniforms.tw2c, tw2c[0], tw2c[1], tw2c[2]);
    gl.uniform4f(glUniforms.intr, fx, fy, cx, cy);
    gl.uniform2f(glUniforms.res, outW, outH);
    gl.bindVertexArray(glVao);
    gl.drawArrays(gl.POINTS, 0, state.webglPointCount);
    gl.bindVertexArray(null);
    el.hudPerf.textContent = "WebGL2 60FPS 轨迹球 (" + (state.webglPointCount / 1000).toFixed(0) + "k splats)";
    return true;
  }

  function updateCameraHud() {
    el.hudCam.textContent =
      "Yaw " + state.yaw.toFixed(0) + "° | Pitch " + state.pitch.toFixed(0) + "° | Zoom " + state.zoom.toFixed(2) + "x";
  }

  async function refreshViewportImage() {
    const reqId = ++state.viewportReqSeq;
    const params = new URLSearchParams();
    params.set("scene", state.scene);
    params.set("view_idx", String(state.viewIdx));
    params.set("yaw", String(state.yaw));
    params.set("pitch", String(state.pitch));
    params.set("zoom", String(state.zoom));
    params.set("mode", state.mode);
    params.set("npr_preset", state.nprPreset);
    params.set("paper", state.paperGround ? "1" : "0");
    params.set("splines", state.showSplines ? "1" : "0");
    params.set("breeze_deg", String(state.breezeDeg));
    if (state.selectedIds.length > 0) {
      params.set("sel", state.selectedIds.slice(0, 260).join(","));
    }
    params.set("_t", String(Date.now()));
    state.breezeBusy = true;
    updateCameraHud();

    try {
      const resp = await fetch("/api/viewport.jpg?" + params.toString(), {
        method: "GET",
        credentials: "same-origin"
      });
      if (!resp.ok || reqId !== state.viewportReqSeq) {
        state.breezeBusy = false;
        return;
      }
      const srvMs = resp.headers.get("X-Render-Ms") || "";
      const blob = await resp.blob();
      if (reqId !== state.viewportReqSeq) {
        state.breezeBusy = false;
        return;
      }
      const nextUrl = URL.createObjectURL(blob);
      el.viewportImg.dataset.pendingRevoke = state.prevBlobUrl || "";
      state.prevBlobUrl = nextUrl;
      el.viewportImg.src = nextUrl;
      if (srvMs) {
        el.hudPerf.textContent = "CUDA 渲染: " + srvMs + " ms";
      }
    } catch (_err) {
      state.breezeBusy = false;
      el.viewportImg.src = "/api/viewport.png?" + params.toString();
    }
  }

  el.viewportImg.addEventListener("load", function () {
    state.breezeBusy = false;
    const oldUrl = el.viewportImg.dataset.pendingRevoke;
    if (oldUrl) {
      URL.revokeObjectURL(oldUrl);
      el.viewportImg.dataset.pendingRevoke = "";
    }
    if (!state.isOrbiting) {
      el.webglCanvas.classList.add("hidden");
    }
    state.imgNaturalW = el.viewportImg.naturalWidth || 800;
    state.imgNaturalH = el.viewportImg.naturalHeight || 800;
    el.canvas.width = state.imgNaturalW;
    el.canvas.height = state.imgNaturalH;
    drawOverlayCanvas();
    setStatus("就绪 (" + state.imgNaturalW + "×" + state.imgNaturalH + ")");
  });

  el.viewportImg.addEventListener("error", function () {
    state.breezeBusy = false;
  });

  function stopBreezePlayback() {
    if (state.breezeTimer) {
      window.clearInterval(state.breezeTimer);
      state.breezeTimer = null;
    }
    el.btnBreezePlay.textContent = "▶ 自动微风";
  }

  function canvasPointFromEvent(ev) {
    const rect = el.canvas.getBoundingClientRect();
    const scaleX = state.imgNaturalW / Math.max(rect.width, 1);
    const scaleY = state.imgNaturalH / Math.max(rect.height, 1);
    const u = Math.max(0, Math.min(state.imgNaturalW - 1, (ev.clientX - rect.left) * scaleX));
    const v = Math.max(0, Math.min(state.imgNaturalH - 1, (ev.clientY - rect.top) * scaleY));
    return [u, v];
  }

  function drawOverlayCanvas() {
    ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);

    if (state.tool === "split" && state.splitPoints.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#ff4d4f";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      state.splitPoints.forEach(function (pt, i) {
        if (i === 0) {
          ctx.moveTo(pt[0], pt[1]);
        } else {
          ctx.lineTo(pt[0], pt[1]);
        }
      });
      ctx.stroke();
      ctx.setLineDash([]);
      state.splitPoints.forEach(function (pt) {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#ff4d4f";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });
      ctx.restore();
    }

    if (state.tool === "brush" && state.brushStroke.length > 0) {
      const r = Number(el.brushRadius.value) || 14;
      ctx.save();
      ctx.strokeStyle = "rgba(47, 129, 247, 0.55)";
      ctx.lineWidth = r * 2;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      state.brushStroke.forEach(function (pt, i) {
        if (i === 0) {
          ctx.moveTo(pt[0], pt[1]);
        } else {
          ctx.lineTo(pt[0], pt[1]);
        }
      });
      ctx.stroke();
      ctx.restore();
    }

    if (state.tool === "graft" && state.sweepStroke.length > 1) {
      ctx.save();
      ctx.strokeStyle = "rgba(163, 113, 247, 0.62)";
      ctx.lineWidth = 30;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      state.sweepStroke.forEach(function (pt, i) {
        if (i === 0) {
          ctx.moveTo(pt[0], pt[1]);
        } else {
          ctx.lineTo(pt[0], pt[1]);
        }
      });
      ctx.stroke();
      ctx.restore();
    }

    if (state.activeHandles && state.tool === "spline") {
      const h = state.activeHandles;
      if (Array.isArray(h.loop_uv) && h.loop_uv.length > 2) {
        ctx.save();
        ctx.strokeStyle = "#00f2fe";
        ctx.lineWidth = 2;
        ctx.beginPath();
        h.loop_uv.forEach(function (pt, idx) {
          if (idx === 0) {
            ctx.moveTo(pt[0], pt[1]);
          } else {
            ctx.lineTo(pt[0], pt[1]);
          }
        });
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      }

      if (Array.isArray(h.ctrl_uv)) {
        h.ctrl_uv.forEach(function (pt, idx) {
          ctx.save();
          ctx.fillStyle = idx === state.draggingHandleIdx ? "#ffd60a" : "#1db968";
          ctx.strokeStyle = "#0a1118";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], 5.0, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        });
      }

      if (Array.isArray(h.p_base_uv) && h.p_base_uv.length === 2) {
        const bx = h.p_base_uv[0];
        const by = h.p_base_uv[1];
        ctx.save();
        ctx.fillStyle = "#ff9f1c";
        ctx.strokeStyle = "#111111";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(bx, by - 7);
        ctx.lineTo(bx + 7, by);
        ctx.lineTo(bx, by + 7);
        ctx.lineTo(bx - 7, by);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  function renderSelectedChips() {
    el.graftSelCount.textContent = state.selectedIds.length + " 个";
    el.selectedChips.replaceChildren();
    if (state.selectedIds.length === 0) {
      const span = document.createElement("span");
      span.className = "hint-text";
      span.textContent = "尚未选中器官";
      el.selectedChips.appendChild(span);
      return;
    }
    state.selectedIds.slice(0, 14).forEach(function (oid) {
      const chip = document.createElement("span");
      chip.className = "sel-chip";
      chip.textContent = "#" + oid;
      el.selectedChips.appendChild(chip);
    });
    if (state.selectedIds.length > 14) {
      const more = document.createElement("span");
      more.className = "mono-badge";
      more.textContent = "+" + (state.selectedIds.length - 14) + " 个";
      el.selectedChips.appendChild(more);
    }
  }

  function renderInspector(handles) {
    state.activeHandles = handles;
    if (!handles) {
      el.inspEmpty.classList.remove("hidden");
      el.inspBody.classList.add("hidden");
      drawOverlayCanvas();
      return;
    }
    el.inspEmpty.classList.add("hidden");
    el.inspBody.classList.remove("hidden");
    el.inspKv.replaceChildren();
    addKvRow(el.inspKv, "器官 ID", "#" + handles.organ_id);
    addKvRow(el.inspKv, "当前嫁接状态", handles.graft_tag ? handles.graft_tag : "原生宿主器官");
    addKvRow(el.inspKv, "几何类别", handles.organ_kind);
    addKvRow(el.inspKv, "遮挡层级", handles.visibility_tier);
    addKvRow(el.inspKv, "3D 高斯核数", handles.kernel_count);
    addKvRow(el.inspKv, "尺寸 L×W×T", handles.length_cm + " × " + handles.width_cm + " × " + handles.thickness_cm + " cm");
    addKvRow(el.inspKv, "挂载主干链", handles.parent_chain_id >= 0 ? "Chain #" + handles.parent_chain_id : "基底直接锚定");
    addKvRow(el.inspKv, "自动识别置信度", (handles.confidence * 100).toFixed(1) + "%");

    const gammaInt = Math.round((handles.apex_cusp_gamma || 0) * 100);
    el.cuspSlider.value = String(gammaInt);
    el.cuspVal.textContent = (gammaInt / 100).toFixed(2);
    drawOverlayCanvas();
  }

  async function fetchHandlesForPrimarySelection() {
    if (state.selectedIds.length === 0) {
      renderInspector(null);
      return;
    }
    try {
      const primary = state.selectedIds[0];
      const payload = Object.assign({ organ_id: primary }, camPayload());
      const info = await apiPost("/api/organ/handles", payload);
      renderInspector(info);
    } catch (_err) {
      renderInspector(null);
    }
  }

  function renderStudioCatalog(catalog) {
    if (!catalog) {
      return;
    }
    state.catalog = catalog;

    // 1. NPR Presets dropdown
    if (el.nprPresetSelect.options.length !== catalog.npr_presets.length) {
      el.nprPresetSelect.replaceChildren();
      catalog.npr_presets.forEach(function (p) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.label;
        el.nprPresetSelect.appendChild(opt);
      });
    }
    el.nprPresetSelect.value = state.nprPreset;

    // 2. Palettes dropdown
    if (el.graftPaletteSelect.options.length !== catalog.palettes.length) {
      const prevVal = el.graftPaletteSelect.value;
      el.graftPaletteSelect.replaceChildren();
      catalog.palettes.forEach(function (pal) {
        const opt = document.createElement("option");
        opt.value = pal.id;
        opt.textContent = pal.label;
        el.graftPaletteSelect.appendChild(opt);
      });
      if (prevVal) {
        el.graftPaletteSelect.value = prevVal;
      } else {
        el.graftPaletteSelect.value = "morpho_azure_butterfly";
      }
    }

    // 3. 3D Morphological archetypes dropdown
    if (el.morphSelect.options.length !== catalog.morph_archetypes.length) {
      el.morphSelect.replaceChildren();
      catalog.morph_archetypes.forEach(function (ma) {
        const opt = document.createElement("option");
        opt.value = ma.id;
        opt.textContent = ma.label;
        el.morphSelect.appendChild(opt);
      });
    }

    // 4. Real 3D Donor banks dropdown
    el.donorSelect.replaceChildren();
    catalog.donor_banks.forEach(function (db) {
      const opt = document.createElement("option");
      opt.value = db.id;
      opt.textContent = db.label;
      el.donorSelect.appendChild(opt);
    });

    // 5. 2D Silhouette visual thumbnail grid
    el.silGrid.replaceChildren();
    catalog.silhouettes.forEach(function (sil) {
      const card = document.createElement("div");
      card.className = "sil-card" + (state.selectedSilId === sil.id ? " selected" : "");

      const img = document.createElement("img");
      img.className = "sil-thumb";
      img.src = sil.icon_data_url;
      img.alt = sil.title;

      const lbl = document.createElement("div");
      lbl.className = "sil-label";
      lbl.textContent = sil.title;

      card.appendChild(img);
      card.appendChild(lbl);

      card.addEventListener("click", function () {
        state.selectedSilId = sil.id;
        const suggestedPal = DEFAULT_SIL_PALETTES[sil.sil_id];
        if (suggestedPal) {
          el.graftPaletteSelect.value = suggestedPal;
        }
        renderStudioCatalog(state.catalog);
      });

      el.silGrid.appendChild(card);
    });
  }

  function renderSceneSummary(summary) {
    state.summary = summary;
    if (summary.active_npr_preset) {
      state.nprPreset = summary.active_npr_preset;
    }
    if (typeof summary.use_paper_ground === "boolean") {
      state.paperGround = summary.use_paper_ground;
      el.chkPaperGround.checked = state.paperGround;
    }
    if (summary.studio_catalog) {
      renderStudioCatalog(summary.studio_catalog);
    }

    el.sceneStats.replaceChildren();
    addKvRow(el.sceneStats, "基底支撑体制", summary.basal_regime);
    addKvRow(el.sceneStats, "总高斯核数", summary.total_kernels);
    addKvRow(el.sceneStats, "识别器官总数", summary.num_organs);
    addKvRow(el.sceneStats, "已嫁接器官数", summary.num_grafted_organs || 0);
    addKvRow(el.sceneStats, "当前 v02 画风", state.nprPreset);
    addKvRow(el.sceneStats, "三维茎干链数", summary.num_stem_chains);
    addKvRow(el.sceneStats, "可撤销 / 重做", summary.undo_depth + " / " + summary.redo_depth);

    if (el.viewSelect.options.length !== summary.views.length) {
      el.viewSelect.replaceChildren();
      summary.views.forEach(function (vw) {
        const opt = document.createElement("option");
        opt.value = String(vw.view_idx);
        opt.textContent = "[" + vw.split.toUpperCase() + "] #" + vw.view_idx + " " + vw.view_name;
        el.viewSelect.appendChild(opt);
      });
    }
    el.viewSelect.value = String(state.viewIdx);

    el.queueBadge.textContent = String(summary.review_queue.length);
    el.queueList.replaceChildren();
    if (summary.review_queue.length === 0) {
      const okMsg = document.createElement("div");
      okMsg.className = "empty-note";
      okMsg.textContent = "当前无高优先级待核验异常项。";
      el.queueList.appendChild(okMsg);
    } else {
      summary.review_queue.forEach(function (item) {
        const card = document.createElement("div");
        card.className = "queue-card";

        const head = document.createElement("div");
        head.className = "queue-card-head";
        const typeSpan = document.createElement("span");
        typeSpan.textContent = item.action_type + " · 优先级 " + item.priority_score.toFixed(2);
        const vwSpan = document.createElement("span");
        vwSpan.className = "mono-badge";
        vwSpan.textContent = item.best_view_name;
        head.appendChild(typeSpan);
        head.appendChild(vwSpan);

        const reason = document.createElement("div");
        reason.className = "queue-reason";
        reason.textContent = item.reason;

        const btnRow = document.createElement("div");
        btnRow.className = "btn-row";

        const btnFocus = document.createElement("button");
        btnFocus.type = "button";
        btnFocus.className = "btn btn-compact btn-secondary";
        btnFocus.textContent = "👁 定位查看";
        btnFocus.addEventListener("click", function () {
          state.viewIdx = item.best_view_idx;
          state.yaw = 0;
          state.pitch = 0;
          state.zoom = 1.0;
          state.selectedIds = item.organ_ids.slice();
          el.viewSelect.value = String(state.viewIdx);
          renderSelectedChips();
          refreshViewportImage();
          fetchHandlesForPrimarySelection();
          renderOrganList();
        });
        btnRow.appendChild(btnFocus);

        if (item.action_type === "MERGE_PAIR" && item.organ_ids.length >= 2) {
          const btnFix = document.createElement("button");
          btnFix.type = "button";
          btnFix.className = "btn btn-compact btn-primary";
          btnFix.textContent = "⚡ 一键合并修复";
          btnFix.addEventListener("click", async function () {
            try {
              const res = await apiPost("/api/edit/merge", { organ_ids: item.organ_ids });
              state.viewIdx = item.best_view_idx;
              state.selectedIds = [res.merged_organ_id];
              renderSelectedChips();
              renderSceneSummary(res.summary);
              refreshViewportImage();
              await fetchHandlesForPrimarySelection();
              showToast("已合并器官为 #" + res.merged_organ_id, false);
            } catch (err) {
              showToast(err.message, true);
            }
          });
          btnRow.appendChild(btnFix);
        } else if (item.action_type === "CONVERT_TO_STEM" && item.organ_ids.length === 1) {
          const btnStem = document.createElement("button");
          btnStem.type = "button";
          btnStem.className = "btn btn-compact btn-primary";
          btnStem.textContent = "⚡ 转为茎秆";
          btnStem.addEventListener("click", async function () {
            try {
              const res = await apiPost("/api/edit/reclassify", {
                organ_id: item.organ_ids[0],
                new_domain: "STEM_SKELETON"
              });
              state.selectedIds = [];
              renderSelectedChips();
              renderSceneSummary(res.summary);
              renderInspector(null);
              refreshViewportImage();
              showToast("已转为三维茎秆链", false);
            } catch (err) {
              showToast(err.message, true);
            }
          });
          btnRow.appendChild(btnStem);
        }

        card.appendChild(head);
        card.appendChild(reason);
        card.appendChild(btnRow);
        el.queueList.appendChild(card);
      });
    }

    renderOrganList();
    syncWebglCloud(false);
  }

  function renderOrganList() {
    el.organList.replaceChildren();
    if (!state.summary) {
      return;
    }
    const q = (el.organFilter.value || "").trim().toLowerCase();
    const flaggedOnly = el.chkFlaggedOnly.checked;

    state.summary.organs_brief.forEach(function (o) {
      if (flaggedOnly && (!o.flags || o.flags.length === 0)) {
        return;
      }
      const matchId = String(o.organ_id).includes(q);
      const matchKind = o.organ_kind.toLowerCase().includes(q);
      const matchTag = (o.graft_tag || "").toLowerCase().includes(q);
      if (q && !(matchId || matchKind || matchTag)) {
        return;
      }
      const row = document.createElement("div");
      row.className = "organ-row" + (state.selectedIds.includes(o.organ_id) ? " selected" : "");

      const left = document.createElement("span");
      left.textContent = "#" + o.organ_id + " · " + (o.organ_kind === "LAMINAR_BLADE" ? "薄片叶" : "体积簇") + " (" + o.kernel_count + ")";

      const right = document.createElement("span");
      if (o.graft_tag) {
        right.className = "graft-pill";
        right.textContent = o.graft_tag;
      } else if (o.flags && o.flags.length > 0) {
        right.className = "flag-pill";
        right.textContent = "⚠ " + (o.confidence * 100).toFixed(0) + "%";
      } else {
        right.className = "mono-badge";
        right.textContent = (o.confidence * 100).toFixed(0) + "%";
      }

      row.appendChild(left);
      row.appendChild(right);
      row.addEventListener("click", function (ev) {
        if (ev.shiftKey || el.chkMulti.checked) {
          const idx = state.selectedIds.indexOf(o.organ_id);
          if (idx >= 0) {
            state.selectedIds.splice(idx, 1);
          } else {
            state.selectedIds.push(o.organ_id);
          }
        } else {
          state.selectedIds = [o.organ_id];
        }
        renderSelectedChips();
        renderOrganList();
        refreshViewportImage();
        fetchHandlesForPrimarySelection();
      });
      el.organList.appendChild(row);
    });
  }

  function setModeTabUI(modeName) {
    state.mode = modeName;
    Array.from(el.modeTabs.querySelectorAll(".mode-tab")).forEach(function (t) {
      t.classList.toggle("active", t.getAttribute("data-mode") === modeName);
    });
    if (modeName !== "breeze_preview") {
      stopBreezePlayback();
    }
    el.breezeBox.classList.toggle("hidden", modeName !== "breeze_preview");
  }

  function setTool(toolName) {
    state.tool = toolName;
    state.splitPoints = [];
    state.brushStroke = [];
    state.sweepStroke = [];
    el.splitCount.textContent = "0";
    Array.from(el.toolButtons.querySelectorAll(".tool-btn")).forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-tool") === toolName);
    });
    el.panelOrbit.classList.toggle("hidden", toolName !== "orbit");
    el.panelSelect.classList.toggle("hidden", toolName !== "select");
    el.panelSplit.classList.toggle("hidden", toolName !== "split");
    el.panelBrush.classList.toggle("hidden", toolName !== "brush");
    el.panelSpline.classList.toggle("hidden", toolName !== "spline");
    el.panelGraft.classList.toggle("hidden", toolName !== "graft");
    el.canvas.classList.toggle("cursor-grab", toolName === "orbit");
    drawOverlayCanvas();
  }

  function setGraftCategory(catName) {
    state.graftCategory = catName;
    Array.from(el.graftCatTabs.querySelectorAll(".subtab-btn")).forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-cat") === catName);
    });
    el.graftCatSil.classList.toggle("hidden", catName !== "silhouette");
    el.graftCatMorph.classList.toggle("hidden", catName !== "morph");
    el.graftCatDonor.classList.toggle("hidden", catName !== "donor");

    if (catName === "morph") {
      const mVal = el.morphSelect.value;
      if (DEFAULT_MORPH_PALETTES[mVal]) {
        el.graftPaletteSelect.value = DEFAULT_MORPH_PALETTES[mVal];
      }
    } else if (catName === "donor") {
      el.graftPaletteSelect.value = "host_chlorophyll";
    }
  }

  // Suppress browser context menu on viewport canvas so Right-Click Drag smoothly orbits in all tools!
  el.canvas.addEventListener("contextmenu", function (ev) {
    ev.preventDefault();
  });

  // Smooth 60 FPS WebGL2 mouse-wheel zoom with automatic CUDA SH3/NPR snap on pause!
  el.canvas.addEventListener("wheel", function (ev) {
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.10 : (1.0 / 1.10);
    state.zoom = Math.max(0.55, Math.min(5.5, +(state.zoom * factor).toFixed(3)));
    updateCameraHud();
    renderWebglTrackballFrame();
    if (state.wheelSnapTimer) {
      window.clearTimeout(state.wheelSnapTimer);
    }
    state.wheelSnapTimer = window.setTimeout(function () {
      refreshViewportImage();
      fetchHandlesForPrimarySelection();
    }, 130);
  }, { passive: false });

  // Viewport Canvas Pointer Events
  el.canvas.addEventListener("mousemove", function (ev) {
    const pt = canvasPointFromEvent(ev);
    el.hudCoords.textContent = "u: " + pt[0].toFixed(0) + ", v: " + pt[1].toFixed(0);

    if (state.isOrbiting) {
      const dx = ev.clientX - state.orbitStartX;
      const dy = ev.clientY - state.orbitStartY;
      state.yaw = Math.max(-180, Math.min(180, state.orbitStartYaw - dx * 0.42));
      state.pitch = Math.max(-62, Math.min(62, state.orbitStartPitch + dy * 0.34));
      updateCameraHud();
      renderWebglTrackballFrame();
      return;
    }

    if (state.tool === "brush" && state.isPainting) {
      state.brushStroke.push(pt);
      drawOverlayCanvas();
      return;
    }

    if (state.tool === "graft" && state.isSweeping) {
      state.sweepStroke.push(pt);
      drawOverlayCanvas();
      return;
    }

    if (state.tool === "spline" && state.activeHandles) {
      if (state.draggingHandleIdx !== null && Array.isArray(state.activeHandles.ctrl_uv)) {
        state.activeHandles.ctrl_uv[state.draggingHandleIdx] = pt;
        drawOverlayCanvas();
      } else if (state.draggingPBase) {
        state.activeHandles.p_base_uv = pt;
        drawOverlayCanvas();
      }
    }
  });

  async function pickOrganSingleClick(pt, appendMode) {
    const res = await apiPost("/api/pick", Object.assign({ u: pt[0], v: pt[1] }, camPayload()));
    if (!res.hit) {
      showToast("点击处为背景空白", false);
      return;
    }
    if (res.label < 0) {
      showToast("拾取到静态/木质茎干域：" + res.domain + " (受保护不参与叶片嫁接)", false);
      return;
    }
    const oid = res.label;
    if (appendMode) {
      const idx = state.selectedIds.indexOf(oid);
      if (idx >= 0) {
        state.selectedIds.splice(idx, 1);
      } else {
        state.selectedIds.push(oid);
      }
    } else {
      state.selectedIds = [oid];
    }
    renderSelectedChips();
    renderOrganList();
    renderInspector(res.organ || null);
    refreshViewportImage();
  }

  el.canvas.addEventListener("mousedown", async function (ev) {
    const wantOrbit = (state.tool === "orbit" && ev.button === 0) || ev.button === 1 || ev.button === 2 || (ev.button === 0 && ev.altKey);
    if (wantOrbit) {
      ev.preventDefault();
      stopBreezePlayback();
      state.isOrbiting = true;
      state.orbitStartX = ev.clientX;
      state.orbitStartY = ev.clientY;
      state.orbitStartYaw = state.yaw;
      state.orbitStartPitch = state.pitch;
      el.canvas.classList.add("cursor-grabbing");
      ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
      renderWebglTrackballFrame();
      return;
    }

    if (ev.button !== 0) {
      return;
    }
    const pt = canvasPointFromEvent(ev);

    if (state.tool === "select") {
      try {
        await pickOrganSingleClick(pt, ev.shiftKey || el.chkMulti.checked);
      } catch (err) {
        showToast(err.message, true);
      }
      return;
    }

    if (state.tool === "graft") {
      state.isSweeping = true;
      state.sweepStroke = [pt];
      state._graftAppendKey = Boolean(ev.shiftKey || el.chkMulti.checked);
      return;
    }

    if (state.tool === "split") {
      state.splitPoints.push(pt);
      el.splitCount.textContent = String(state.splitPoints.length);
      drawOverlayCanvas();
      return;
    }

    if (state.tool === "brush") {
      state.isPainting = true;
      state.brushStroke = [pt];
      drawOverlayCanvas();
      return;
    }

    if (state.tool === "spline" && state.activeHandles) {
      if (Array.isArray(state.activeHandles.p_base_uv)) {
        const dxB = pt[0] - state.activeHandles.p_base_uv[0];
        const dyB = pt[1] - state.activeHandles.p_base_uv[1];
        if (Math.hypot(dxB, dyB) <= 10.0) {
          state.draggingPBase = true;
          return;
        }
      }
      if (Array.isArray(state.activeHandles.ctrl_uv)) {
        let bestIdx = -1;
        let bestD = 11.0;
        state.activeHandles.ctrl_uv.forEach(function (cp, idx) {
          const d = Math.hypot(pt[0] - cp[0], pt[1] - cp[1]);
          if (d < bestD) {
            bestD = d;
            bestIdx = idx;
          }
        });
        if (bestIdx >= 0) {
          state.draggingHandleIdx = bestIdx;
        }
      }
    }
  });

  window.addEventListener("mouseup", async function () {
    if (state.isOrbiting) {
      state.isOrbiting = false;
      el.canvas.classList.remove("cursor-grabbing");
      await refreshViewportImage();
      await fetchHandlesForPrimarySelection();
      return;
    }

    if (state.tool === "graft" && state.isSweeping) {
      state.isSweeping = false;
      const stroke = state.sweepStroke.slice(0, 480);
      state.sweepStroke = [];
      drawOverlayCanvas();
      if (stroke.length === 0) {
        return;
      }
      const p0 = stroke[0];
      const pEnd = stroke[stroke.length - 1];
      const movedDist = Math.hypot(pEnd[0] - p0[0], pEnd[1] - p0[1]);
      try {
        if (stroke.length <= 2 && movedDist < 8.0) {
          await pickOrganSingleClick(p0, state._graftAppendKey);
        } else {
          const res = await apiPost("/api/edit/sweep_select", Object.assign({
            stroke_uv: stroke,
            radius_px: 18.0
          }, camPayload()));
          if (res.selected_ids && res.selected_ids.length > 0) {
            if (state._graftAppendKey) {
              res.selected_ids.forEach(function (id) {
                if (!state.selectedIds.includes(id)) {
                  state.selectedIds.push(id);
                }
              });
            } else {
              state.selectedIds = res.selected_ids;
            }
            renderSelectedChips();
            renderOrganList();
            refreshViewportImage();
            await fetchHandlesForPrimarySelection();
            showToast("扫选拾取到 " + res.selected_ids.length + " 个前景器官", false);
          } else {
            showToast("扫选路径未命中前景叶片器官", false);
          }
        }
      } catch (err) {
        showToast(err.message, true);
      }
      return;
    }

    if (state.tool === "brush" && state.isPainting) {
      state.isPainting = false;
      if (state.brushStroke.length >= 1) {
        const tMode = el.brushTarget.value;
        const primary = state.selectedIds.length > 0 ? state.selectedIds[0] : null;
        try {
          const res = await apiPost("/api/edit/brush", Object.assign({
            stroke_uv: state.brushStroke.slice(0, 480),
            radius_px: Number(el.brushRadius.value) || 14,
            target_mode: tMode,
            target_organ_id: primary
          }, camPayload()));
          state.brushStroke = [];
          if (res.destination_label >= 0) {
            state.selectedIds = [res.destination_label];
            renderSelectedChips();
          }
          renderSceneSummary(res.summary);
          refreshViewportImage();
          await fetchHandlesForPrimarySelection();
          showToast("3D 画笔已重分配 " + res.reassigned_kernels + " 个前景高斯核", false);
        } catch (err) {
          state.brushStroke = [];
          drawOverlayCanvas();
          showToast(err.message, true);
        }
      }
      return;
    }

    if (state.tool === "spline" && state.activeHandles) {
      const oid = state.activeHandles.organ_id;
      if (state.draggingHandleIdx !== null) {
        const idx = state.draggingHandleIdx;
        const uv = state.activeHandles.ctrl_uv[idx];
        state.draggingHandleIdx = null;
        try {
          const res = await apiPost("/api/edit/spline", Object.assign({
            organ_id: oid,
            dragged_ctrl_idx: idx,
            dragged_uv: uv
          }, camPayload()));
          renderSceneSummary(res.summary);
          renderInspector(res.handles);
          refreshViewportImage();
          showToast("已更新叶片 #" + oid + " 三维样条控制点", false);
        } catch (err) {
          showToast(err.message, true);
        }
      } else if (state.draggingPBase) {
        const pb = state.activeHandles.p_base_uv;
        state.draggingPBase = false;
        try {
          const res = await apiPost("/api/edit/spline", Object.assign({
            organ_id: oid,
            p_base_uv: pb
          }, camPayload()));
          renderSceneSummary(res.summary);
          renderInspector(res.handles);
          refreshViewportImage();
          showToast("已更新叶片 #" + oid + " 的叶柄基部铰链 p_base", false);
        } catch (err) {
          showToast(err.message, true);
        }
      }
    }
  });

  // -----------------------------------------------------------------------
  // Interactive 2D Silhouette Hand-Sketchpad Logic
  // -----------------------------------------------------------------------
  function sketchCoords(ev) {
    const r = el.sketchCanvas.getBoundingClientRect();
    const sx = el.sketchCanvas.width / Math.max(r.width, 1);
    const sy = el.sketchCanvas.height / Math.max(r.height, 1);
    return [(ev.clientX - r.left) * sx, (ev.clientY - r.top) * sy];
  }

  function strokeSketchSegment(p0, p1) {
    const sz = Number(el.sketchSize.value) || 11;
    const isErase = el.chkSketchErase.checked;
    const isSym = el.chkSketchSym.checked;
    const W = el.sketchCanvas.width;

    sketchCtx.save();
    sketchCtx.strokeStyle = isErase ? "#ffffff" : "#111111";
    sketchCtx.lineWidth = sz;
    sketchCtx.lineCap = "round";
    sketchCtx.lineJoin = "round";

    sketchCtx.beginPath();
    sketchCtx.moveTo(p0[0], p0[1]);
    sketchCtx.lineTo(p1[0], p1[1]);
    sketchCtx.stroke();

    if (isSym) {
      sketchCtx.beginPath();
      sketchCtx.moveTo(W - p0[0], p0[1]);
      sketchCtx.lineTo(W - p1[0], p1[1]);
      sketchCtx.stroke();
    }
    sketchCtx.restore();
  }

  el.sketchCanvas.addEventListener("mousedown", function (ev) {
    if (ev.button !== 0) {
      return;
    }
    state.sketchDrawing = true;
    const p = sketchCoords(ev);
    state.sketchLastPt = p;
    strokeSketchSegment(p, p);
  });

  el.sketchCanvas.addEventListener("mousemove", function (ev) {
    if (!state.sketchDrawing || !state.sketchLastPt) {
      return;
    }
    const p = sketchCoords(ev);
    strokeSketchSegment(state.sketchLastPt, p);
    state.sketchLastPt = p;
  });

  window.addEventListener("mouseup", function () {
    state.sketchDrawing = false;
    state.sketchLastPt = null;
  });

  el.sketchSize.addEventListener("input", function () {
    el.sketchSizeVal.textContent = el.sketchSize.value;
  });

  el.btnToggleSketch.addEventListener("click", function () {
    const nowHidden = el.sketchBox.classList.toggle("hidden");
    el.btnToggleSketch.textContent = nowHidden ? "✏️ 展开在线手绘 2D 剪影画板" : "🔼 收起在线手绘 2D 剪影画板";
  });

  el.btnSketchClear.addEventListener("click", function () {
    resetSketchCanvas();
  });

  el.btnSketchIngest.addEventListener("click", function () {
    el.sketchCanvas.toBlob(async function (blob) {
      if (!blob) {
        showToast("画板导出失败", true);
        return;
      }
      const fd = new FormData();
      fd.append("silhouette_file", blob, "hand_sketched.png");
      const titleText = (el.silTitleInput.value || "").trim() || "在线手绘剪影";
      fd.append("title", titleText);
      try {
        setStatus("正在提取手绘剪影中轴肋与三维模板...");
        const res = await apiUploadForm("/api/silhouette/upload", fd);
        state.selectedSilId = "SILHOUETTE:" + res.uploaded.sil_id;
        renderStudioCatalog(res.studio_catalog);
        setStatus("手绘三维剪影模板已就绪");
        showToast("已将「" + res.uploaded.title + "」加入 2D 剪影库并自动选中！", false);
      } catch (err) {
        showToast(err.message, true);
      }
    }, "image/png");
  });

  el.btnUploadSil.addEventListener("click", async function () {
    const files = el.silFileInput.files;
    if (!files || files.length === 0) {
      showToast("请先选择一个本地 .png / .jpg / .bmp 剪影文件", true);
      return;
    }
    const fd = new FormData();
    fd.append("silhouette_file", files[0]);
    const titleText = (el.silTitleInput.value || "").trim();
    if (titleText) {
      fd.append("title", titleText);
    }
    try {
      setStatus("正在进行安全校验并生成三维中轴曲面模板...");
      const res = await apiUploadForm("/api/silhouette/upload", fd);
      state.selectedSilId = "SILHOUETTE:" + res.uploaded.sil_id;
      el.silFileInput.value = "";
      renderStudioCatalog(res.studio_catalog);
      setStatus("自定义剪影入库完成");
      showToast("上传成功：已生成三维剪影模板「" + res.uploaded.title + "」", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // -----------------------------------------------------------------------
  // Grafting, Crown Sector Selection & Live v02 NPR Style Controls
  // -----------------------------------------------------------------------
  Array.from(el.graftCatTabs.querySelectorAll(".subtab-btn")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      setGraftCategory(btn.getAttribute("data-cat") || "silhouette");
    });
  });

  el.morphSelect.addEventListener("change", function () {
    const mVal = el.morphSelect.value;
    if (DEFAULT_MORPH_PALETTES[mVal]) {
      el.graftPaletteSelect.value = DEFAULT_MORPH_PALETTES[mVal];
    }
  });

  el.graftScaleSlider.addEventListener("input", function () {
    el.graftScaleVal.textContent = (Number(el.graftScaleSlider.value) / 100).toFixed(2) + "×";
  });

  Array.from(el.crownSectorBtns.querySelectorAll("button[data-sector]")).forEach(function (btn) {
    btn.addEventListener("click", async function () {
      const sec = btn.getAttribute("data-sector") || "UPPER_CROWN";
      try {
        const res = await apiPost("/api/edit/crown_select", { sector: sec });
        state.selectedIds = res.selected_ids || [];
        renderSelectedChips();
        renderOrganList();
        refreshViewportImage();
        if (state.selectedIds.length > 0) {
          await fetchHandlesForPrimarySelection();
        }
        showToast("已选中树冠分区 [" + sec + "] 共 " + state.selectedIds.length + " 个可嫁接器官", false);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  function resolveActiveSpecMode() {
    if (state.graftCategory === "silhouette") {
      return state.selectedSilId;
    }
    if (state.graftCategory === "morph") {
      return el.morphSelect.value;
    }
    return el.donorSelect.value;
  }

  el.btnApplyGraft.addEventListener("click", async function () {
    if (state.selectedIds.length === 0) {
      showToast("请先在视口点选、扫选或使用上方分区按钮选中至少 1 个目标器官", true);
      return;
    }
    const specMode = resolveActiveSpecMode();
    if (!specMode) {
      showToast("请选择一个有效的嫁接模板或跨株供体", true);
      return;
    }
    const pal = el.graftPaletteSelect.value || "host_chlorophyll";
    const scaleMult = (Number(el.graftScaleSlider.value) || 110) / 100.0;
    try {
      setStatus("正在执行三维嫁接并更新联合光场与笔触...");
      const res = await apiPost("/api/edit/graft", {
        organ_ids: state.selectedIds,
        spec_mode: specMode,
        palette_name: pal,
        size_multiplier: scaleMult
      });
      renderSceneSummary(res.summary);
      refreshViewportImage();
      await fetchHandlesForPrimarySelection();
      showToast("已完成 " + res.grafted_organs + " 个器官的三维嫁接 (" + specMode + ")！", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el.btnRestoreNative.addEventListener("click", async function () {
    if (state.selectedIds.length === 0) {
      showToast("请先选中需要还原的已嫁接器官", true);
      return;
    }
    try {
      const res = await apiPost("/api/edit/graft", {
        organ_ids: state.selectedIds,
        spec_mode: "RESTORE_NATIVE"
      });
      renderSceneSummary(res.summary);
      refreshViewportImage();
      await fetchHandlesForPrimarySelection();
      showToast("已将 " + res.restored_organs + " 个器官还原为宿主原生形态", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  async function applyNprPresetSelection(newPreset, autoSwitchMode) {
    state.nprPreset = newPreset;
    state.paperGround = el.chkPaperGround.checked;
    try {
      if (newPreset !== "raw_sh3") {
        setStatus("正在求解全株联合三维树冠 AO、日照阴影与三维笔触 (" + newPreset + ")...");
      }
      const res = await apiPost("/api/npr/style", {
        preset: state.nprPreset,
        use_paper_ground: state.paperGround
      });
      if (autoSwitchMode && newPreset !== "raw_sh3" && state.mode !== "breeze_preview") {
        setModeTabUI("npr_v02");
      } else if (newPreset === "raw_sh3" && state.mode === "npr_v02") {
        setModeTabUI("sh3_hybrid");
      }
      renderSceneSummary(res.summary);
      refreshViewportImage();
      if (newPreset !== "raw_sh3") {
        showToast("已应用 v02 自然手绘风格：" + newPreset + " (方向1联合光场 + 方向2保边三维笔触)", false);
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  el.nprPresetSelect.addEventListener("change", function () {
    applyNprPresetSelection(el.nprPresetSelect.value, true);
  });

  el.chkPaperGround.addEventListener("change", function () {
    state.paperGround = el.chkPaperGround.checked;
    applyNprPresetSelection(state.nprPreset, false);
  });

  // -----------------------------------------------------------------------
  // Standard Scene / Camera / Mode / Recognition Controls
  // -----------------------------------------------------------------------
  el.sceneSelect.addEventListener("change", async function () {
    const newSc = el.sceneSelect.value;
    stopBreezePlayback();
    try {
      setStatus("正在加载场景 " + newSc + "...");
      const summary = await apiPost("/api/scene/select", { scene: newSc });
      state.scene = summary.scene;
      state.viewIdx = 0;
      state.yaw = 0;
      state.pitch = 0;
      state.zoom = 1.0;
      state.selectedIds = [];
      renderSelectedChips();
      renderInspector(null);
      renderSceneSummary(summary);
      refreshViewportImage();
      showToast("已切换至场景 " + state.scene.toUpperCase(), false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el.viewSelect.addEventListener("change", function () {
    state.viewIdx = Number(el.viewSelect.value) || 0;
    state.yaw = 0;
    state.pitch = 0;
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });

  document.getElementById("btn-yaw-left").addEventListener("click", function () {
    state.yaw -= 15;
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });
  document.getElementById("btn-yaw-right").addEventListener("click", function () {
    state.yaw += 15;
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });
  document.getElementById("btn-pitch-up").addEventListener("click", function () {
    state.pitch = Math.min(60, state.pitch + 10);
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });
  document.getElementById("btn-pitch-down").addEventListener("click", function () {
    state.pitch = Math.max(-60, state.pitch - 10);
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });
  document.getElementById("btn-zoom-in").addEventListener("click", function () {
    state.zoom = Math.min(5.0, +(state.zoom * 1.25).toFixed(2));
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });
  document.getElementById("btn-zoom-out").addEventListener("click", function () {
    state.zoom = Math.max(0.6, +(state.zoom / 1.25).toFixed(2));
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });
  document.getElementById("btn-cam-reset").addEventListener("click", function () {
    state.yaw = 0;
    state.pitch = 0;
    state.zoom = 1.0;
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });
  const btnOrbitReset = document.getElementById("btn-orbit-reset");
  if (btnOrbitReset) {
    btnOrbitReset.addEventListener("click", function () {
      state.yaw = 0;
      state.pitch = 0;
      state.zoom = 1.0;
      refreshViewportImage();
      fetchHandlesForPrimarySelection();
    });
  }

  Array.from(el.modeTabs.querySelectorAll(".mode-tab")).forEach(function (tab) {
    tab.addEventListener("click", async function () {
      const m = tab.getAttribute("data-mode") || "sh3_hybrid";
      setModeTabUI(m);
      if (m === "npr_v02" && state.nprPreset === "raw_sh3") {
        el.nprPresetSelect.value = "oga_ghibli_gouache";
        await applyNprPresetSelection("oga_ghibli_gouache", false);
        return;
      }
      refreshViewportImage();
    });
  });

  el.chkSplines.addEventListener("change", function () {
    state.showSplines = el.chkSplines.checked;
    refreshViewportImage();
  });

  el.breezeSlider.addEventListener("input", function () {
    state.breezeDeg = Number(el.breezeSlider.value) || 0;
    el.breezeVal.textContent = state.breezeDeg + "°";
    refreshViewportImage();
  });

  el.btnBreezePlay.addEventListener("click", function () {
    if (state.breezeTimer) {
      stopBreezePlayback();
      return;
    }
    el.btnBreezePlay.textContent = "⏸ 暂停微风";
    state.breezeTimer = window.setInterval(function () {
      if (state.breezeBusy) {
        return;
      }
      state.breezeDeg = (state.breezeDeg + 6) % 360;
      el.breezeSlider.value = String(state.breezeDeg);
      el.breezeVal.textContent = state.breezeDeg + "°";
      refreshViewportImage();
    }, 42);
  });

  Array.from(el.toolButtons.querySelectorAll(".tool-btn")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      setTool(btn.getAttribute("data-tool") || "select");
    });
  });

  document.getElementById("btn-clear-sel").addEventListener("click", function () {
    state.selectedIds = [];
    renderSelectedChips();
    renderInspector(null);
    renderOrganList();
    refreshViewportImage();
  });

  document.getElementById("btn-merge").addEventListener("click", async function () {
    if (state.selectedIds.length < 2) {
      showToast("请先选中至少 2 个待合并的叶片器官", true);
      return;
    }
    try {
      const res = await apiPost("/api/edit/merge", { organ_ids: state.selectedIds });
      state.selectedIds = [res.merged_organ_id];
      renderSelectedChips();
      renderSceneSummary(res.summary);
      refreshViewportImage();
      await fetchHandlesForPrimarySelection();
      showToast("三维合并完成：生成统一器官 #" + res.merged_organ_id, false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-clear-split").addEventListener("click", function () {
    state.splitPoints = [];
    el.splitCount.textContent = "0";
    drawOverlayCanvas();
  });

  document.getElementById("btn-apply-split").addEventListener("click", async function () {
    if (state.selectedIds.length === 0) {
      showToast("请先点选需要切分的目标器官", true);
      return;
    }
    if (state.splitPoints.length < 2) {
      showToast("请在视口中点击至少 2 个点绘制切割线", true);
      return;
    }
    const targetOid = state.selectedIds[0];
    try {
      const res = await apiPost("/api/edit/split", Object.assign({
        organ_id: targetOid,
        polyline_uv: state.splitPoints
      }, camPayload()));
      state.splitPoints = [];
      el.splitCount.textContent = "0";
      state.selectedIds = [res.organ_a, res.organ_b];
      renderSelectedChips();
      renderSceneSummary(res.summary);
      refreshViewportImage();
      await fetchHandlesForPrimarySelection();
      showToast("切分成功：#" + res.organ_a + " 与 #" + res.organ_b, false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el.brushRadius.addEventListener("input", function () {
    el.brushRadiusVal.textContent = el.brushRadius.value + " px";
  });

  el.cuspSlider.addEventListener("input", function () {
    el.cuspVal.textContent = (Number(el.cuspSlider.value) / 100).toFixed(2);
  });

  document.getElementById("btn-apply-cusp").addEventListener("click", async function () {
    if (!state.activeHandles) {
      showToast("请先选中一片叶片器官", true);
      return;
    }
    const oid = state.activeHandles.organ_id;
    const gamma = Number(el.cuspSlider.value) / 100.0;
    try {
      const res = await apiPost("/api/edit/spline", Object.assign({
        organ_id: oid,
        apex_cusp_gamma: gamma
      }, camPayload()));
      renderSceneSummary(res.summary);
      renderInspector(res.handles);
      refreshViewportImage();
      showToast("已更新叶尖锐度 γ = " + gamma.toFixed(2), false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-jump-best").addEventListener("click", function () {
    if (!state.activeHandles) {
      return;
    }
    state.viewIdx = state.activeHandles.best_view_idx || 0;
    state.yaw = 0;
    state.pitch = 0;
    state.zoom = 1.0;
    el.viewSelect.value = String(state.viewIdx);
    refreshViewportImage();
    fetchHandlesForPrimarySelection();
  });

  async function reclassifyActive(domain) {
    if (state.selectedIds.length === 0) {
      showToast("请先选中一个器官", true);
      return;
    }
    const oid = state.selectedIds[0];
    try {
      const res = await apiPost("/api/edit/reclassify", { organ_id: oid, new_domain: domain });
      if (domain === "STEM_SKELETON" || domain === "BASAL_SUPPORT" || domain === "STATIC_STAND") {
        state.selectedIds = [];
        renderSelectedChips();
        renderInspector(null);
      }
      renderSceneSummary(res.summary);
      refreshViewportImage();
      if (state.selectedIds.length > 0) {
        await fetchHandlesForPrimarySelection();
      }
      showToast("已重分类为 " + domain, false);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  document.getElementById("btn-dom-laminar").addEventListener("click", function () { reclassifyActive("LAMINAR_BLADE"); });
  document.getElementById("btn-dom-volumetric").addEventListener("click", function () { reclassifyActive("VOLUMETRIC_CLUSTER"); });
  document.getElementById("btn-dom-stem").addEventListener("click", function () { reclassifyActive("STEM_SKELETON"); });
  document.getElementById("btn-dom-support").addEventListener("click", function () { reclassifyActive("BASAL_SUPPORT"); });

  document.getElementById("btn-undo").addEventListener("click", async function () {
    try {
      const res = await apiPost("/api/edit/undo", {});
      if (!res.undone) {
        showToast("没有可撤销的历史步骤", false);
        return;
      }
      renderSceneSummary(res.summary);
      refreshViewportImage();
      await fetchHandlesForPrimarySelection();
      showToast("已撤销：" + (res.restored_action || "上一步操作"), false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-redo").addEventListener("click", async function () {
    try {
      const res = await apiPost("/api/edit/redo", {});
      if (!res.redone) {
        showToast("没有可重做的历史步骤", false);
        return;
      }
      renderSceneSummary(res.summary);
      refreshViewportImage();
      await fetchHandlesForPrimarySelection();
      showToast("已重做操作", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-reset").addEventListener("click", async function () {
    try {
      const res = await apiPost("/api/edit/reset", {});
      state.selectedIds = [];
      renderSelectedChips();
      renderInspector(null);
      renderSceneSummary(res.summary);
      refreshViewportImage();
      showToast("已恢复至初始 v02 自动识别结果", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-save").addEventListener("click", async function () {
    try {
      const res = await apiPost("/api/edit/save", {});
      const extra = res.styled_ply_path ? (" + 手绘 PLY: " + res.styled_ply_path) : "";
      showToast("已原子保存模型与点云：" + res.npz_path + extra, false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("btn-logout").addEventListener("click", async function () {
    stopBreezePlayback();
    try {
      await apiPost("/api/logout", {});
    } finally {
      state.summary = null;
      state.selectedIds = [];
      state.activeHandles = null;
      window.location.reload();
    }
  });

  el.organFilter.addEventListener("input", renderOrganList);
  el.chkFlaggedOnly.addEventListener("change", renderOrganList);

  window.addEventListener("keydown", function (ev) {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      document.getElementById("btn-undo").click();
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
      ev.preventDefault();
      document.getElementById("btn-redo").click();
    }
  });

  async function bootstrap() {
    try {
      const summary = await apiGet("/api/bootstrap");
      state.scene = summary.scene;
      el.sceneSelect.replaceChildren();
      summary.available_scenes.forEach(function (sc) {
        const opt = document.createElement("option");
        opt.value = sc;
        opt.textContent = sc.toUpperCase();
        el.sceneSelect.appendChild(opt);
      });
      el.sceneSelect.value = state.scene;
      renderSelectedChips();
      renderSceneSummary(summary);
      refreshViewportImage();
    } catch (err) {
      showToast("初始化加载失败: " + err.message, true);
    }
  }

  bootstrap();
})();
