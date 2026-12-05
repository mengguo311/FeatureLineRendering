"""Secure Localhost Web Server for Interactive 3DGS Botanical Recognition, Grafting & v02 NPR Studio.

Strictly enforces mandatory secure web backend & file-upload guidelines:
- Binds exclusively to 127.0.0.1 (refuses 0.0.0.0).
- Ephemeral/env-sourced CSPRNG secret key (zero hardcoded secret literals).
- Hardened HttpOnly, SameSite=Strict session cookies with finite 2h lifetime & session invalidation on logout.
- Synchronizer-token CSRF validation (hmac.compare_digest) on every POST endpoint (including multipart uploads).
- Hardened 2D silhouette image upload: 2 MB size cap, extension allow-list, magic-byte inspection, PIL verify(),
  full CDR pixel-matrix re-encoding (strips all metadata/chunks), random UUID filenames outside web root, 0o600 mode,
  and attachment + nosniff download headers.
- Strict HTTP method allow-list (GET, POST), per-IP rate limiting, same-origin CORS guard,
  and strict per-request nonce Content-Security-Policy (no unsafe-inline / unsafe-eval) + nosniff + DENY frame headers.
"""

from __future__ import annotations

import hmac
import logging
import math
import os
import re
import secrets
import threading
import time
from collections import deque
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
from flask import Flask, Response, g, jsonify, render_template, request, send_from_directory, session

from .interactive_editor_engine import (
    ALLOWED_CROWN_SECTORS,
    ALLOWED_DOMAINS,
    ALLOWED_NPR_MODES,
    ALLOWED_SCENES,
    ALLOWED_VIEW_MODES,
    BotanicalSceneEditorSession,
    BotanicalStudioAssetRegistry,
    CameraState,
)
from .schema_and_io import resolve_read_path

logger = logging.getLogger("botanical_web_editor")


def _resolve_secret_key() -> str:
    env_key = os.getenv("BOTANICAL_EDITOR_SECRET_KEY", "").strip()
    if len(env_key) >= 32:
        return env_key
    logger.warning("BOTANICAL_EDITOR_SECRET_KEY unset; generating ephemeral CSPRNG secret (instance-isolated).")
    return secrets.token_hex(32)


def _select_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    torch.cuda.set_device(dev)
    return dev


def _clamp_finite(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return max(lo, min(hi, f))
    except (TypeError, ValueError):
        return default


def _parse_camera(data: dict[str, Any]) -> CameraState:
    return CameraState(
        view_idx=int(_clamp_finite(data.get("view_idx", 0), 0, 200, 0)),
        yaw_offset_deg=_clamp_finite(data.get("yaw_offset_deg", 0.0), -180.0, 180.0, 0.0),
        pitch_offset_deg=_clamp_finite(data.get("pitch_offset_deg", 0.0), -65.0, 65.0, 0.0),
        zoom=_clamp_finite(data.get("zoom", 1.0), 0.55, 6.0, 1.0),
    )


def create_editor_app(
    project_root: Path | None = None,
    default_scene: str | None = None,
    device: torch.device | None = None,
) -> Flask:
    """Create configured, security-hardened Flask application for the 3DGS Botanical Grafting & NPR Studio."""
    pkg_dir = Path(__file__).resolve().parent
    proj_root = project_root or pkg_dir.parent
    static_dir = pkg_dir / "web_static"
    gpu_dev = device or _select_gpu()

    app = Flask(
        __name__,
        static_folder=str(static_dir),
        template_folder=str(static_dir),
    )

    https_mode = os.getenv("BOTANICAL_EDITOR_HTTPS", "0") == "1"
    # TODO(security): enable __Host- cookie prefix & Secure=True behind TLS reverse proxy if deployed beyond 127.0.0.1 loopback.
    # TODO(security): integrate OAuth 2.0 / OIDC + MFA + RBAC if exposed to multi-user network environments.
    # TODO(security): integrate sandboxed AV scanner API alongside CDR pixel re-encoding if exposed to public uploads.
    app.config.update(
        SECRET_KEY=_resolve_secret_key(),
        SESSION_COOKIE_NAME="__Host-botanical_sid" if https_mode else "botanical_editor_sid",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SECURE=https_mode,
        SESSION_COOKIE_SAMESITE="Strict",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=2),
        MAX_CONTENT_LENGTH=3 * 1024 * 1024,  # 3 MB max HTTP request envelope (2 MB strict file limit)
    )

    state_lock = threading.Lock()
    shared_registry = BotanicalStudioAssetRegistry(proj_root)
    sessions_cache: dict[str, BotanicalSceneEditorSession] = {}
    init_sc = default_scene if (default_scene in ALLOWED_SCENES) else ALLOWED_SCENES[0]
    active_scene_ref = {"name": init_sc}
    rate_buckets: dict[str, deque[float]] = {}

    def _get_editor(scene_name: str | None = None) -> BotanicalSceneEditorSession:
        sc = scene_name or active_scene_ref["name"]
        if sc not in ALLOWED_SCENES:
            raise ValueError("Invalid scene identifier.")
        if sc not in sessions_cache:
            sessions_cache[sc] = BotanicalSceneEditorSession(sc, proj_root, gpu_dev, registry=shared_registry)
        active_scene_ref["name"] = sc
        return sessions_cache[sc]

    def _ensure_local_auth_session() -> str:
        session.permanent = True
        if not session.get("authenticated_local_dev"):
            session["authenticated_local_dev"] = True
            session["issued_at"] = round(time.time(), 2)
        tok = session.get("csrf_token")
        if not isinstance(tok, str) or len(tok) < 24:
            tok = secrets.token_urlsafe(32)
            session["csrf_token"] = tok
        return tok

    @app.before_request
    def _security_gate() -> Response | None:
        g.csp_nonce = secrets.token_urlsafe(18)

        # 1. Strict HTTP method allow-list
        if request.method not in ("GET", "POST"):
            return jsonify({"error": "Method not allowed"}), 405

        # 2. Per-IP sliding-window rate limiter (1800 requests / 60s for 30 FPS GPU breeze & interactive viewport updates)
        client_ip = request.remote_addr or "127.0.0.1"
        now = time.monotonic()
        dq = rate_buckets.setdefault(client_ip, deque())
        while dq and (now - dq[0]) > 60.0:
            dq.popleft()
        if len(dq) >= 1800:
            return jsonify({"error": "Rate limit exceeded; slow down requests."}), 429
        dq.append(now)

        # 3. Same-Origin verification on POST requests + Synchronizer CSRF Token validation
        if request.method == "POST":
            origin = request.headers.get("Origin", "")
            if origin:
                from urllib.parse import urlparse
                parsed_o = urlparse(origin)
                expected_host = request.host
                is_same_host = origin in (f"http://{expected_host}", f"https://{expected_host}")
                is_loopback = parsed_o.scheme in ("http", "https") and parsed_o.hostname in ("127.0.0.1", "localhost")
                if not (is_same_host or is_loopback):
                    return jsonify({"error": "Cross-origin request blocked."}), 403

            if not session.get("authenticated_local_dev"):
                return jsonify({"error": "Session expired; reload editor."}), 401

            expected_csrf = session.get("csrf_token", "")
            provided_csrf = request.headers.get("X-CSRF-Token", "")
            if not expected_csrf or not provided_csrf or not hmac.compare_digest(expected_csrf, provided_csrf):
                return jsonify({"error": "CSRF token validation failed."}), 403

        return None

    @app.after_request
    def _apply_security_headers(resp: Response) -> Response:
        nonce = getattr(g, "csp_nonce", "")
        csp = (
            "default-src 'self'; "
            f"script-src 'self' 'nonce-{nonce}'; "
            "style-src 'self'; "
            "img-src 'self' blob: data:; "
            "connect-src 'self'; "
            "font-src 'self'; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "frame-ancestors 'none';"
        )
        resp.headers["Content-Security-Policy"] = csp
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        resp.headers["Referrer-Policy"] = "same-origin"
        if request.path == "/" or request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/", methods=["GET"])
    def index() -> str:
        csrf_tok = _ensure_local_auth_session()
        return render_template("index.html", csrf_token=csrf_tok, csp_nonce=g.csp_nonce)

    @app.route("/static/<path:filename>", methods=["GET"])
    def serve_static(filename: str) -> Response:
        return send_from_directory(app.static_folder, filename)

    @app.route("/api/bootstrap", methods=["GET"])
    def api_bootstrap() -> Response:
        _ensure_local_auth_session()
        with state_lock:
            ed = _get_editor()
            payload = ed.summary_payload()
            payload["available_scenes"] = list(ALLOWED_SCENES)
        return jsonify(payload)

    @app.route("/api/logout", methods=["POST"])
    def api_logout() -> Response:
        session.clear()
        return jsonify({"logged_out": True})

    @app.route("/api/scene/select", methods=["POST"])
    def api_select_scene() -> Response:
        body = request.get_json(silent=True) or {}
        sc = str(body.get("scene", "")).lower().strip()
        if sc not in ALLOWED_SCENES:
            return jsonify({"error": "Invalid scene name."}), 400
        with state_lock:
            ed = _get_editor(sc)
            payload = ed.summary_payload()
            payload["available_scenes"] = list(ALLOWED_SCENES)
        return jsonify(payload)

    def _handle_viewport_request(img_format: str) -> Response:
        _ensure_local_auth_session()
        sc = request.args.get("scene", "").lower().strip()
        mode = request.args.get("mode", "sh3_hybrid").strip()
        if mode not in ALLOWED_VIEW_MODES:
            mode = "sh3_hybrid"
        cam = CameraState(
            view_idx=int(_clamp_finite(request.args.get("view_idx", 0), 0, 200, 0)),
            yaw_offset_deg=_clamp_finite(request.args.get("yaw", 0.0), -180.0, 180.0, 0.0),
            pitch_offset_deg=_clamp_finite(request.args.get("pitch", 0.0), -65.0, 65.0, 0.0),
            zoom=_clamp_finite(request.args.get("zoom", 1.0), 0.55, 6.0, 1.0),
        )
        show_splines = request.args.get("splines", "1") == "1"
        breeze_deg = _clamp_finite(request.args.get("breeze_deg", 0.0), 0.0, 3600.0, 0.0)
        npr_arg = request.args.get("npr_preset", "").strip()
        npr_preset = npr_arg if (npr_arg in ALLOWED_NPR_MODES) else None
        paper_arg = request.args.get("paper")
        paper_ground = (paper_arg == "1") if paper_arg in ("0", "1") else None

        sel_raw = request.args.get("sel", "").strip()
        sel_ids: list[int] = []
        if sel_raw:
            for part in sel_raw.split(",")[:300]:
                if part.strip().isdigit():
                    sel_ids.append(int(part.strip()))

        with state_lock:
            ed = _get_editor(sc if sc in ALLOWED_SCENES else None)
            enc_bytes, w, h, render_ms = ed.render_viewport_frame(
                cam=cam,
                mode=mode,
                selected_ids=sel_ids,
                show_splines=show_splines,
                breeze_phase_deg=breeze_deg,
                npr_preset=npr_preset,
                paper_ground=paper_ground,
                img_format=img_format,
            )
        mime = "image/jpeg" if img_format == "jpeg" else "image/png"
        resp = Response(enc_bytes, mimetype=mime)
        resp.headers["X-Viewport-Width"] = str(w)
        resp.headers["X-Viewport-Height"] = str(h)
        resp.headers["X-Render-Ms"] = f"{render_ms:.2f}"
        return resp

    @app.route("/api/viewport.png", methods=["GET"])
    def api_viewport_png() -> Response:
        return _handle_viewport_request("png")

    @app.route("/api/viewport.jpg", methods=["GET"])
    def api_viewport_jpg() -> Response:
        return _handle_viewport_request("jpeg")

    @app.route("/api/webgl_cloud", methods=["GET"])
    def api_webgl_cloud() -> Response:
        _ensure_local_auth_session()
        sc = request.args.get("scene", "").lower().strip()
        npr_arg = request.args.get("npr_preset", "").strip()
        npr_preset = npr_arg if (npr_arg in ALLOWED_NPR_MODES) else None
        max_pts = int(_clamp_finite(request.args.get("max_points", 46000), 4000, 90000, 46000))
        with state_lock:
            ed = _get_editor(sc if sc in ALLOWED_SCENES else None)
            pkt = ed.get_webgl_splat_packet(npr_preset=npr_preset, max_points=max_pts)
        resp = Response(pkt, mimetype="application/octet-stream")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    @app.route("/api/organ/handles", methods=["POST"])
    def api_organ_handles() -> Response:
        body = request.get_json(silent=True) or {}
        oid = int(_clamp_finite(body.get("organ_id", -1), -1, 100000, -1))
        cam = _parse_camera(body)
        with state_lock:
            ed = _get_editor()
            info = ed.get_organ_projected_handles(oid, cam)
        if info is None:
            return jsonify({"error": "Organ not found."}), 404
        return jsonify(info)

    @app.route("/api/pick", methods=["POST"])
    def api_pick() -> Response:
        body = request.get_json(silent=True) or {}
        u_px = _clamp_finite(body.get("u", 0.0), 0.0, 4096.0, 0.0)
        v_px = _clamp_finite(body.get("v", 0.0), 0.0, 4096.0, 0.0)
        cam = _parse_camera(body)
        with state_lock:
            ed = _get_editor()
            res = ed.pick_at_pixel(u_px, v_px, cam)
        return jsonify(res)

    @app.route("/api/edit/crown_select", methods=["POST"])
    def api_crown_select() -> Response:
        body = request.get_json(silent=True) or {}
        sector = str(body.get("sector", "")).strip()
        if sector not in ALLOWED_CROWN_SECTORS:
            return jsonify({"error": "Invalid crown sector."}), 400
        with state_lock:
            ed = _get_editor()
            ids = ed.select_organs_by_crown_sector(sector)
        return jsonify({"selected_ids": ids, "count": len(ids), "sector": sector})

    @app.route("/api/edit/sweep_select", methods=["POST"])
    def api_sweep_select() -> Response:
        body = request.get_json(silent=True) or {}
        stroke = body.get("stroke_uv", [])
        if not isinstance(stroke, list) or len(stroke) < 1 or len(stroke) > 512:
            return jsonify({"error": "Valid sweep stroke required."}), 400
        clean_stroke: list[list[float]] = []
        for pt in stroke:
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                clean_stroke.append([_clamp_finite(pt[0], 0.0, 4096.0, 0.0), _clamp_finite(pt[1], 0.0, 4096.0, 0.0)])
        radius = _clamp_finite(body.get("radius_px", 18.0), 6.0, 85.0, 18.0)
        cam = _parse_camera(body)
        with state_lock:
            ed = _get_editor()
            ids = ed.pick_organs_along_stroke(clean_stroke, radius, cam)
        return jsonify({"selected_ids": ids, "count": len(ids)})

    @app.route("/api/edit/graft", methods=["POST"])
    def api_edit_graft() -> Response:
        body = request.get_json(silent=True) or {}
        raw_ids = body.get("organ_ids", [])
        if not isinstance(raw_ids, list) or len(raw_ids) < 1 or len(raw_ids) > 800:
            return jsonify({"error": "Select at least 1 target organ to graft."}), 400
        spec_mode = str(body.get("spec_mode", "")).strip()[:80]
        if not re.fullmatch(r"[A-Za-z0-9_:\-]{3,80}", spec_mode):
            return jsonify({"error": "Invalid graft specification format."}), 400
        pal_raw = str(body.get("palette_name", "host_chlorophyll")).strip()[:40]
        pal = pal_raw if re.fullmatch(r"[a-z0-9_]{3,40}", pal_raw) else "host_chlorophyll"
        sz_mult = _clamp_finite(body.get("size_multiplier", 1.05), 0.50, 2.00, 1.05)

        try:
            oids = [int(x) for x in raw_ids]
            with state_lock:
                ed = _get_editor()
                res = ed.graft_selected_organs(oids, spec_mode=spec_mode, palette_name=pal, size_multiplier=sz_mult)
                res["summary"] = ed.summary_payload()
            return jsonify(res)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during graft_selected_organs")
            return jsonify({"error": "Internal grafting error."}), 500

    @app.route("/api/npr/style", methods=["POST"])
    def api_npr_style() -> Response:
        body = request.get_json(silent=True) or {}
        preset = str(body.get("preset", "raw_sh3")).strip()
        if preset not in ALLOWED_NPR_MODES:
            return jsonify({"error": "Unsupported NPR style preset."}), 400
        use_paper = bool(body.get("use_paper_ground", True))
        try:
            with state_lock:
                ed = _get_editor()
                res = ed.set_npr_style(preset=preset, use_paper_ground=use_paper)
                res["summary"] = ed.summary_payload()
            return jsonify(res)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during set_npr_style")
            return jsonify({"error": "Internal stylization error."}), 500

    @app.route("/api/silhouette/upload", methods=["POST"])
    def api_silhouette_upload() -> Response:
        if "silhouette_file" not in request.files:
            return jsonify({"error": "No silhouette_file found in multipart upload."}), 400
        f_obj = request.files["silhouette_file"]
        raw_name = os.path.basename(f_obj.filename or "custom_silhouette.png")
        custom_lbl = str(request.form.get("title", "")).strip()[:32]
        raw_bytes = f_obj.read(2 * 1024 * 1024 + 1024)
        try:
            with state_lock:
                meta = shared_registry.ingest_custom_silhouette(
                    raw_bytes=raw_bytes,
                    filename_hint=raw_name,
                    custom_label=custom_lbl or None,
                )
                cat = shared_registry.catalog_payload()
            return jsonify({"uploaded": meta, "studio_catalog": cat})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during silhouette upload")
            return jsonify({"error": "Failed to process silhouette image."}), 500

    @app.route("/api/silhouette/download/<sil_id>", methods=["GET"])
    def api_silhouette_download(sil_id: str) -> Response:
        _ensure_local_auth_session()
        if not re.fullmatch(r"[a-z0-9_]{3,48}", sil_id):
            return jsonify({"error": "Invalid silhouette identifier."}), 400
        with state_lock:
            entry = shared_registry.silhouettes.get(sil_id)
            if entry is None:
                return jsonify({"error": "Silhouette not found."}), 404
            safe_p = resolve_read_path(entry["path"])
            png_bytes = safe_p.read_bytes()
        resp = Response(png_bytes, mimetype="image/png")
        resp.headers["Content-Disposition"] = f'attachment; filename="{sil_id}.png"'
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    @app.route("/api/edit/merge", methods=["POST"])
    def api_edit_merge() -> Response:
        body = request.get_json(silent=True) or {}
        raw_ids = body.get("organ_ids", [])
        if not isinstance(raw_ids, list) or len(raw_ids) < 2 or len(raw_ids) > 16:
            return jsonify({"error": "Select between 2 and 16 organs to merge."}), 400
        try:
            oids = [int(x) for x in raw_ids]
            with state_lock:
                ed = _get_editor()
                res = ed.merge_organs(oids)
                res["summary"] = ed.summary_payload()
            return jsonify(res)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during merge_organs")
            return jsonify({"error": "Internal processing error."}), 500

    @app.route("/api/edit/split", methods=["POST"])
    def api_edit_split() -> Response:
        body = request.get_json(silent=True) or {}
        oid = int(_clamp_finite(body.get("organ_id", -1), 0, 100000, -1))
        poly = body.get("polyline_uv", [])
        if oid < 0 or not isinstance(poly, list) or len(poly) < 2 or len(poly) > 256:
            return jsonify({"error": "Valid organ_id and 2..256 polyline points required."}), 400
        clean_poly: list[list[float]] = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                clean_poly.append([_clamp_finite(pt[0], 0.0, 4096.0, 0.0), _clamp_finite(pt[1], 0.0, 4096.0, 0.0)])
        cam = _parse_camera(body)
        try:
            with state_lock:
                ed = _get_editor()
                res = ed.split_organ_by_polyline(oid, clean_poly, cam)
                res["summary"] = ed.summary_payload()
            return jsonify(res)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during split_organ")
            return jsonify({"error": "Internal processing error."}), 500

    @app.route("/api/edit/brush", methods=["POST"])
    def api_edit_brush() -> Response:
        body = request.get_json(silent=True) or {}
        stroke = body.get("stroke_uv", [])
        if not isinstance(stroke, list) or len(stroke) < 1 or len(stroke) > 512:
            return jsonify({"error": "Valid brush stroke required."}), 400
        clean_stroke: list[list[float]] = []
        for pt in stroke:
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                clean_stroke.append([_clamp_finite(pt[0], 0.0, 4096.0, 0.0), _clamp_finite(pt[1], 0.0, 4096.0, 0.0)])
        radius = _clamp_finite(body.get("radius_px", 14.0), 3.0, 85.0, 14.0)
        t_mode = str(body.get("target_mode", "EXISTING_ORGAN")).strip()
        if t_mode not in ("EXISTING_ORGAN", "NEW_ORGAN", "STEM_SKELETON", "BASAL_SUPPORT", "STATIC_STAND"):
            return jsonify({"error": "Invalid brush target_mode."}), 400
        t_oid_raw = body.get("target_organ_id")
        t_oid = int(t_oid_raw) if isinstance(t_oid_raw, (int, float)) else None
        cam = _parse_camera(body)
        try:
            with state_lock:
                ed = _get_editor()
                res = ed.paint_brush_reassign(clean_stroke, radius, t_mode, t_oid, cam)
                res["summary"] = ed.summary_payload()
            return jsonify(res)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during paint_brush")
            return jsonify({"error": "Internal processing error."}), 500

    @app.route("/api/edit/reclassify", methods=["POST"])
    def api_edit_reclassify() -> Response:
        body = request.get_json(silent=True) or {}
        oid = int(_clamp_finite(body.get("organ_id", -1), 0, 100000, -1))
        dom = str(body.get("new_domain", "")).strip()
        if oid < 0 or dom not in ALLOWED_DOMAINS:
            return jsonify({"error": "Invalid organ_id or target domain."}), 400
        try:
            with state_lock:
                ed = _get_editor()
                res = ed.reclassify_organ_domain(oid, dom)
                res["summary"] = ed.summary_payload()
            return jsonify(res)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during reclassify_organ")
            return jsonify({"error": "Internal processing error."}), 500

    @app.route("/api/edit/spline", methods=["POST"])
    def api_edit_spline() -> Response:
        body = request.get_json(silent=True) or {}
        oid = int(_clamp_finite(body.get("organ_id", -1), 0, 100000, -1))
        if oid < 0:
            return jsonify({"error": "Invalid organ_id."}), 400
        cam = _parse_camera(body)

        c_idx_raw = body.get("dragged_ctrl_idx")
        c_idx = int(_clamp_finite(c_idx_raw, 0, 64, 0)) if c_idx_raw is not None else None

        d_uv_raw = body.get("dragged_uv")
        d_uv = (
            [_clamp_finite(d_uv_raw[0], 0.0, 4096.0, 0.0), _clamp_finite(d_uv_raw[1], 0.0, 4096.0, 0.0)]
            if isinstance(d_uv_raw, (list, tuple)) and len(d_uv_raw) == 2
            else None
        )

        pb_raw = body.get("p_base_uv")
        pb_uv = (
            [_clamp_finite(pb_raw[0], 0.0, 4096.0, 0.0), _clamp_finite(pb_raw[1], 0.0, 4096.0, 0.0)]
            if isinstance(pb_raw, (list, tuple)) and len(pb_raw) == 2
            else None
        )

        gamma_raw = body.get("apex_cusp_gamma")
        gamma = _clamp_finite(gamma_raw, 0.0, 1.0, 0.0) if gamma_raw is not None else None

        try:
            with state_lock:
                ed = _get_editor()
                handles = ed.update_spline_and_hinge(
                    oid, cam, dragged_ctrl_idx=c_idx, dragged_uv=d_uv, apex_cusp_gamma=gamma, p_base_uv=pb_uv
                )
                return jsonify({"handles": handles, "summary": ed.summary_payload()})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during update_spline")
            return jsonify({"error": "Internal processing error."}), 500

    @app.route("/api/edit/undo", methods=["POST"])
    def api_edit_undo() -> Response:
        with state_lock:
            ed = _get_editor()
            res = ed.undo()
            res["summary"] = ed.summary_payload()
        return jsonify(res)

    @app.route("/api/edit/redo", methods=["POST"])
    def api_edit_redo() -> Response:
        with state_lock:
            ed = _get_editor()
            res = ed.redo()
            res["summary"] = ed.summary_payload()
        return jsonify(res)

    @app.route("/api/edit/reset", methods=["POST"])
    def api_edit_reset() -> Response:
        with state_lock:
            ed = _get_editor()
            res = ed.reset_to_initial_v02()
            res["summary"] = ed.summary_payload()
        return jsonify(res)

    @app.route("/api/edit/save", methods=["POST"])
    def api_edit_save() -> Response:
        try:
            with state_lock:
                ed = _get_editor()
                res = ed.save_checkpoint()
            return jsonify(res)
        except Exception:
            logger.exception("Unexpected error during save_checkpoint")
            return jsonify({"error": "Internal processing error."}), 500

    return app
