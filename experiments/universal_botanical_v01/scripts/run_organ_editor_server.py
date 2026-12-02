#!/usr/bin/env python3
"""Launch the Localhost-Only Interactive 3DGS Botanical Organ & Spline Web Editor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from universal_botanical.web_editor_server import create_editor_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3DGS Botanical Recognition & Spline Web Editor")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind address (must be 127.0.0.1 or localhost)")
    parser.add_argument("--port", type=int, default=18790, help="Local TCP port (avoids AnkiConnect 8765)")
    parser.add_argument("--scene", default="brassica", help="Initial plant scene to load")
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise ValueError("Refusing to bind outside localhost (127.0.0.1) per security policy.")

    app = create_editor_app(project_root=PROJECT_ROOT, default_scene=args.scene)
    print(f"[BotanicalEditor] Ready on http://127.0.0.1:{args.port} (initial scene={args.scene})", flush=True)
    app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
