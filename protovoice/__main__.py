"""CLI entry point for Lishu-ProtoVoice 1.0 (`python -m protovoice webui | serve | speak`)."""
from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(prog="protovoice", description="Lishu-ProtoVoice 1.0 — Evolutionary Articulatory Vocal Synthesizer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ui = sub.add_parser("webui", help="Launch 4-Tab Chinese Gradio Studio")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7870)
    p_ui.add_argument("--share", action="store_true")

    p_srv = sub.add_parser("serve", help="Launch Ultra-Low-Latency FastAPI HTTP + WebSocket Server (for Java/Minecraft/Unity/UE)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7871)

    p_sp = sub.add_parser("speak", help="Synthesize tokens directly to WAV")
    p_sp.add_argument("--stage", default="stage3_proto_sinospheric")
    p_sp.add_argument("--tokens", default="10,26,42,63,79")
    p_sp.add_argument("--out", default="./protovoice_out.wav")
    p_sp.add_argument("--env", default="cave_hearth")
    p_sp.add_argument("--distance", type=float, default=2.5)

    args = parser.parse_args()
    if args.cmd == "webui":
        from protovoice.webui import launch
        launch(host=args.host, port=args.port, share=args.share)
    elif args.cmd == "serve":
        import uvicorn
        from protovoice.server import create_app
        uvicorn.run(create_app(), host=args.host, port=args.port)
    elif args.cmd == "speak":
        from protovoice.pipeline import ProtoVoiceEngine
        eng = ProtoVoiceEngine()
        toks = [int(x.strip()) for x in args.tokens.split(",") if x.strip()]
        _, meta = eng.speak_tokens(toks, stage=args.stage, environment=args.env, distance_m=args.distance, out_wav=args.out)
        meta.pop("glyph_svg", None)
        print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
