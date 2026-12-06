"""Unified SDK & Stereo Multi-Speaker Spatial Camp Mixer (`pipeline.py`) for Lishu-ProtoVoice 1.0."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import soundfile as sf

from protovoice.evolution_channel import (
    AcousticReceiverDecoder,
    EvolutionStage,
    EvolutionaryVocabCodec,
    PhysicalAirChannel,
)
from protovoice.vocal_tract import ArticulatoryVocalTract, PhysiologyState, SR_DEFAULT


@dataclass
class SpeakerProfile:
    """Anatomical profile of an individual tribe/NPC speaker (supports stereo spatial placement)."""
    speaker_id: str = "adult_01"
    label: str = "Adult Explorer"
    phys: PhysiologyState = field(default_factory=PhysiologyState)
    pan: float = 0.0        # -1.0 (left) .. 0.0 (center) .. +1.0 (right)
    distance_m: float = 2.5


DEFAULT_TRIBE_SPEAKERS: dict[str, SpeakerProfile] = {
    "infant_01": SpeakerProfile(
        "infant_01", "Infant 01 (Short Vocal Tract Babble)",
        PhysiologyState(age=0.12, sex_timbre=0.45, tension=0.25, breathiness=0.42, effort=0.55, speaking_rate=0.92),
        pan=-0.55, distance_m=1.8,
    ),
    "elder_43": SpeakerProfile(
        "elder_43", "Elder Artisan (Deep Chest Voice)",
        PhysiologyState(age=0.90, sex_timbre=0.92, tension=0.22, breathiness=0.22, effort=0.72, speaking_rate=0.84),
        pan=+0.48, distance_m=2.4,
    ),
    "scout_02": SpeakerProfile(
        "scout_02", "Valley Scout (High-Tension Distant Alarm)",
        PhysiologyState(age=0.58, sex_timbre=0.82, tension=0.85, breathiness=0.18, effort=0.95, speaking_rate=1.18),
        pan=-0.82, distance_m=14.0,
    ),
    "gatherer_03": SpeakerProfile(
        "gatherer_03", "Gatherer (Bright Feminine Timbre)",
        PhysiologyState(age=0.52, sex_timbre=0.12, tension=0.30, breathiness=0.26, effort=0.68, speaking_rate=1.02),
        pan=+0.22, distance_m=3.2,
    ),
    "shiver_04": SpeakerProfile(
        "shiver_04", "Winter Hearth Keeper (6.5 Hz Cold Shiver)",
        PhysiologyState(age=0.68, sex_timbre=0.72, tension=0.55, breathiness=0.40, shiver=0.82, effort=0.62, speaking_rate=0.90),
        pan=-0.18, distance_m=2.0,
    ),
    "chronicler_05": SpeakerProfile(
        "chronicler_05", "Tonal Chronicler (Archaic 5-Tone Chant)",
        PhysiologyState(age=0.75, sex_timbre=0.78, tension=0.28, breathiness=0.20, effort=0.78, speaking_rate=0.88),
        pan=0.0, distance_m=2.2,
    ),
}


class ProtoVoiceEngine:
    """Ultra-low-latency (< 15ms/syllable) Evolutionary Vocal Tract & Acoustic Channel Engine."""

    def __init__(self, sr: int = SR_DEFAULT):
        self.sr = int(sr)
        self.tract = ArticulatoryVocalTract(sr=self.sr)
        self.codec = EvolutionaryVocabCodec()
        self.channel = PhysicalAirChannel(sr=self.sr)
        self.decoder = AcousticReceiverDecoder(sr=self.sr)

    def speak_tokens(
        self,
        tokens: Sequence[int],
        *,
        stage: str | EvolutionStage = EvolutionStage.STAGE1_DUAL_SLOT,
        phys: PhysiologyState | None = None,
        alphabet: int = 3,
        slots: int = 2,
        environment: str = "cave_hearth",
        distance_m: float = 2.5,
        noise_level: float = 0.25,
        seed: int = 42,
        out_wav: str | Path | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Synthesize discrete tokens -> physical vocal tract -> physical air channel -> optional 24-bit WAV."""
        t0 = time.perf_counter()
        syls = self.codec.decode_tokens_to_syllables(tokens, stage=stage, alphabet=alphabet, slots=slots)
        dry = self.tract.synthesize_sequence(syls, phys=phys, seed=seed)
        wet, ch_meta = self.channel.transmit(
            dry, distance_m=distance_m, environment=environment, noise_level=noise_level, seed=seed + 7
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        notation = self.codec.format_phonetic_notation(syls)
        glyph_svg = self.codec.render_proto_glyph_svg(tokens, stage=stage)

        if out_wav is not None:
            p = Path(out_wav)
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(p), wet, self.sr, subtype="PCM_24")

        return wet, {
            "stage": stage.value if isinstance(stage, EvolutionStage) else str(stage),
            "tokens": [int(x) for x in tokens],
            "phonetic_notation": notation,
            "glyph_svg": glyph_svg,
            "synth_ms": round(elapsed_ms, 2),
            "sample_rate": self.sr,
            **ch_meta,
        }

    def speak_custom_syllables(
        self,
        syllables: Sequence[tuple[str, str, str, float]],
        *,
        phys: PhysiologyState | None = None,
        environment: str = "cave_hearth",
        distance_m: float = 2.5,
        noise_level: float = 0.25,
        seed: int = 42,
        out_wav: str | Path | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Directly synthesize explicit `(onset, rime, tone, dur_ms)` syllable sequences."""
        t0 = time.perf_counter()
        dry = self.tract.synthesize_sequence(syllables, phys=phys, seed=seed)
        wet, ch_meta = self.channel.transmit(
            dry, distance_m=distance_m, environment=environment, noise_level=noise_level, seed=seed + 7
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        notation = self.codec.format_phonetic_notation(syllables)
        if out_wav is not None:
            p = Path(out_wav)
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(p), wet, self.sr, subtype="PCM_24")
        return wet, {
            "phonetic_notation": notation,
            "synth_ms": round(elapsed_ms, 2),
            "sample_rate": self.sr,
            **ch_meta,
        }

    def render_camp_dialogue(
        self,
        events: Sequence[dict],
        *,
        environment: str = "cave_hearth",
        noise_level: float = 0.28,
        out_wav: str | Path | None = None,
        seed: int = 2026,
    ) -> tuple[np.ndarray, dict]:
        """Mix a multi-speaker stereo 3D-panned tribe dialogue timeline!

        Each event dict:
          {"t_sec": 0.4, "speaker": "scout_02", "stage": "stage1_dual_slot", "tokens": [5, 7], ...}
        """
        t0 = time.perf_counter()
        rendered: list[tuple[int, np.ndarray, float]] = []
        max_end = int(2.0 * self.sr)

        for idx, ev in enumerate(events):
            sp_key = ev.get("speaker", "elder_43")
            sp = DEFAULT_TRIBE_SPEAKERS.get(sp_key, DEFAULT_TRIBE_SPEAKERS["elder_43"])
            st = ev.get("stage", EvolutionStage.STAGE1_DUAL_SLOT.value)
            dist = float(ev.get("distance_m", sp.distance_m))
            pan = float(np.clip(ev.get("pan", sp.pan), -1.0, 1.0))

            if "syllables" in ev:
                syls = ev["syllables"]
            else:
                syls = self.codec.decode_tokens_to_syllables(ev.get("tokens", [1, 2]), stage=st)

            dry = self.tract.synthesize_sequence(syls, phys=sp.phys, seed=seed + idx * 131)
            # Propagate speaker individually (distance + cave IR) without duplicating ambient bed!
            wet, _ = self.channel.transmit(dry, distance_m=dist, environment=environment, noise_level=0.0, seed=seed + idx)
            s_idx = max(0, int(round(float(ev.get("t_sec", 0.0)) * self.sr)))
            max_end = max(max_end, s_idx + len(wet) + int(0.6 * self.sr))
            rendered.append((s_idx, wet, pan))

        # Stereo spatial mix using constant-power panning + unified stereo ambient bed
        stereo = np.zeros((max_end, 2), dtype=np.float64)
        for s_idx, mono, pan in rendered:
            ang = (pan + 1.0) * 0.25 * math.pi
            gl, gr = math.cos(ang), math.sin(ang)
            e_idx = s_idx + len(mono)
            stereo[s_idx:e_idx, 0] += mono * gl
            stereo[s_idx:e_idx, 1] += mono * gr

        rng = np.random.default_rng(seed + 999)
        bed_l = self.channel._make_ambient_bed(max_end, environment, noise_level, rng)
        bed_r = self.channel._make_ambient_bed(max_end, environment, noise_level, rng)
        stereo[:, 0] += bed_l
        stereo[:, 1] += bed_r

        peak = float(np.max(np.abs(stereo)))
        if peak > 0.94:
            stereo *= 0.92 / peak
        out_arr = stereo.astype(np.float32)

        if out_wav is not None:
            p = Path(out_wav)
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(p), out_arr, self.sr, subtype="PCM_24")

        return out_arr, {
            "events": len(events),
            "duration_sec": round(max_end / self.sr, 2),
            "environment": environment,
            "synth_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "sample_rate": self.sr,
        }

    def run_acoustic_closed_loop(
        self,
        tokens: Sequence[int],
        *,
        stage: str | EvolutionStage = EvolutionStage.STAGE3_PROTO_SINOSPHERIC,
        phys: PhysiologyState | None = None,
        distance_m: float = 8.0,
        environment: str = "rain_forest",
        noise_level: float = 0.45,
        seed: int = 42,
    ) -> tuple[np.ndarray, dict]:
        """Full Sender -> Physical Air Channel -> Receiver Acoustic Decoder closed-loop experiment."""
        wav, tx_meta = self.speak_tokens(
            tokens, stage=stage, phys=phys, environment=environment,
            distance_m=distance_m, noise_level=noise_level, seed=seed,
        )
        syls = self.codec.decode_tokens_to_syllables(tokens, stage=stage)
        expected_active = sum(1 for o, r, _, _ in syls if not (o == "_" and r == "_"))
        rx_meta = self.decoder.decode_waveform(wav, expected_slots=expected_active)
        expected_tones = [t for o, r, t, _ in syls if not (o == "_" and r == "_")]
        got_tones = [p["decoded_tone"] for p in rx_meta["pulses"]]
        matches = sum(1 for a, b in zip(expected_tones, got_tones) if a == b)
        acc = round(matches / max(1, len(expected_tones)), 3)
        return wav, {
            "tx": tx_meta,
            "rx": rx_meta,
            "expected_tones": expected_tones,
            "decoded_tones": got_tones,
            "tone_accuracy": acc,
        }
