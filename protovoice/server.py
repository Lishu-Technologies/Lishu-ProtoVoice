"""Ultra-Low-Latency FastAPI HTTP + WebSocket Server (`server.py`) for Lishu-ProtoVoice 1.0.

Allows any Java (e.g. Minecraft Forge/Fabric Mod), Unity, Unreal Engine, MuJoCo, or Python ALife
simulation to synthesize evolutionary vocalizations in < 15ms over local HTTP or WebSocket!
"""
from __future__ import annotations

import base64
import io
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel
import soundfile as sf

from protovoice.evolution_channel import EvolutionStage
from protovoice.pipeline import ProtoVoiceEngine
from protovoice.vocal_tract import PhysiologyState


class SpeakRequest(BaseModel):
    tokens: List[int] = [1, 2]
    stage: str = EvolutionStage.STAGE1_DUAL_SLOT.value
    alphabet: int = 3
    slots: int = 2
    age: float = 0.65
    sex_timbre: float = 0.75
    tension: float = 0.30
    breathiness: float = 0.25
    shiver: float = 0.0
    effort: float = 0.70
    speaking_rate: float = 1.0
    environment: str = "cave_hearth"
    distance_m: float = 2.5
    noise_level: float = 0.20
    seed: int = 42


def create_app() -> FastAPI:
    app = FastAPI(title="Lishu-ProtoVoice 1.0 Real-Time Acoustic Server", version="1.0.0")
    engine = ProtoVoiceEngine()

    @app.get("/health")
    def health():
        return {"status": "ok", "engine": "Lishu-ProtoVoice 1.0", "sample_rate": engine.sr}

    @app.post("/v1/speak")
    def speak_wav(req: SpeakRequest):
        phys = PhysiologyState(
            age=req.age, sex_timbre=req.sex_timbre, tension=req.tension,
            breathiness=req.breathiness, shiver=req.shiver,
            effort=req.effort, speaking_rate=req.speaking_rate,
        )
        wav, meta = engine.speak_tokens(
            req.tokens, stage=req.stage, phys=phys, alphabet=req.alphabet, slots=req.slots,
            environment=req.environment, distance_m=req.distance_m,
            noise_level=req.noise_level, seed=req.seed,
        )
        buf = io.BytesIO()
        sf.write(buf, wav, engine.sr, format="WAV", subtype="PCM_16")
        return Response(
            content=buf.getvalue(),
            media_type="audio/wav",
            headers={
                "X-ProtoVoice-Ms": str(meta["synth_ms"]),
                "X-ProtoVoice-Notation": meta["phonetic_notation"].encode("ascii", "ignore").decode("ascii"),
            },
        )

    @app.post("/v1/closed_loop")
    def closed_loop(req: SpeakRequest):
        phys = PhysiologyState(
            age=req.age, sex_timbre=req.sex_timbre, tension=req.tension,
            breathiness=req.breathiness, shiver=req.shiver,
            effort=req.effort, speaking_rate=req.speaking_rate,
        )
        wav, res = engine.run_acoustic_closed_loop(
            req.tokens, stage=req.stage, phys=phys,
            distance_m=req.distance_m, environment=req.environment,
            noise_level=req.noise_level, seed=req.seed,
        )
        buf = io.BytesIO()
        sf.write(buf, wav, engine.sr, format="WAV", subtype="PCM_16")
        res["wav_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return res

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                data = await ws.receive_json()
                req = SpeakRequest(**data)
                phys = PhysiologyState(
                    age=req.age, sex_timbre=req.sex_timbre, tension=req.tension,
                    breathiness=req.breathiness, shiver=req.shiver,
                    effort=req.effort, speaking_rate=req.speaking_rate,
                )
                wav, meta = engine.speak_tokens(
                    req.tokens, stage=req.stage, phys=phys, alphabet=req.alphabet, slots=req.slots,
                    environment=req.environment, distance_m=req.distance_m,
                    noise_level=req.noise_level, seed=req.seed,
                )
                buf = io.BytesIO()
                sf.write(buf, wav, engine.sr, format="WAV", subtype="PCM_16")
                await ws.send_json({
                    "meta": {k: v for k, v in meta.items() if k != "glyph_svg"},
                    "wav_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
        except WebSocketDisconnect:
            return

    return app
