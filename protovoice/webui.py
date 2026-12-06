"""Lishu-ProtoVoice 1.0 — Zero-Code 4-Tab Evolutionary Vocal Tract & Acoustic Studio (`webui.py`)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import socket
import time

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import spectrogram
import soundfile as sf

from protovoice.evolution_channel import (
    ENVIRONMENT_LABELS,
    EvolutionStage,
    STAGE_LABELS,
)
from protovoice.pipeline import ProtoVoiceEngine
from protovoice.vocal_tract import CONSONANT_SPECS, PhysiologyState, RIME_SPECS, TONE_CONTOURS

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "webui_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _find_free_port(host: str, preferred: int, span: int = 30) -> int:
    for p in range(preferred, preferred + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return preferred


def _parse_int_tokens(raw: str) -> list[int]:
    cleaned = raw.replace(" ", ",")
    vals = []
    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            vals.append(int(part))
        except ValueError:
            continue
    return vals or [1, 2, 5]


def _render_spectrogram_pil(wav: np.ndarray, sr: int, title: str = "Lishu-ProtoVoice Acoustic Spectrogram") -> Image.Image:
    mono = wav[:, 0] if wav.ndim == 2 else wav
    f, t, Sxx = spectrogram(mono, fs=sr, nperseg=512, noverlap=384)
    mask = f <= 5500
    Sdb = 10.0 * np.log10(Sxx[mask] + 1e-10)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 4.2), dpi=115, gridspec_kw={"height_ratios": [1, 2.2]})
    fig.patch.set_facecolor("#0f172a")
    t_w = np.arange(len(mono)) / sr
    ax1.set_facecolor("#0f172a")
    ax1.plot(t_w, mono, color="#facc15", linewidth=0.7)
    ax1.set_xlim(0, max(0.1, t_w[-1]))
    ax1.set_ylim(-1.02, 1.02)
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    ax1.set_title(title, color="#f8fafc", fontsize=10, pad=6)
    ax1.grid(alpha=0.15, color="#475569")

    ax2.set_facecolor("#0f172a")
    ax2.pcolormesh(t, f[mask], Sdb, shading="gouraud", cmap="inferno", vmin=float(np.percentile(Sdb, 15)), vmax=float(np.max(Sdb)))
    ax2.set_ylabel("Hz", color="#cbd5e1", fontsize=8)
    ax2.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8)
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_app() -> gr.Blocks:
    eng = ProtoVoiceEngine()
    vc_holder: dict[str, object] = {"engine": None}
    stage_choices = [(v, k) for k, v in STAGE_LABELS.items()]
    env_choices = [(v, k) for k, v in ENVIRONMENT_LABELS.items()]
    tone_choices = [(f"{v['label']} ({k})", k) for k, v in TONE_CONTOURS.items()]

    def _run_evolution(
        stage, tokens_str, alphabet, slots, age, sex, tension, breath, shiver, rate,
        env, dist, noise, seed, use_vc, ref_wav, semi_shift,
    ):
        toks = _parse_int_tokens(tokens_str)
        phys = PhysiologyState(age=age, sex_timbre=sex, tension=tension, breathiness=breath, shiver=shiver, speaking_rate=rate)
        out_p = OUT_DIR / f"evo_{stage}_{int(time.time()*1000)}.wav"
        wav, meta = eng.speak_tokens(
            toks, stage=stage, phys=phys, alphabet=int(alphabet), slots=int(slots),
            environment="clean_studio" if (use_vc and ref_wav) else env,
            distance_m=1.0 if (use_vc and ref_wav) else dist,
            noise_level=0.0 if (use_vc and ref_wav) else noise,
            seed=int(seed), out_wav=out_p,
        )
        mode_note = "Mode A · Pure CPU Physical Vocal Tract (0 GB VRAM)"
        out_sr = eng.sr
        if use_vc:
            if not ref_wav:
                mode_note = "Mode B checked, but no reference WAV uploaded — fell back to Mode A"
            else:
                try:
                    from protovoice.neural_voice_vc import NeuralVoiceFleshEngine
                    if vc_holder["engine"] is None:
                        vc_holder["engine"] = NeuralVoiceFleshEngine()
                    vc = vc_holder["engine"]
                    if not vc.is_ready():
                        mode_note = "Seed-VC 44 kHz offline weights not found — fell back to Mode A"
                    else:
                        t_vc = time.perf_counter()
                        wav44, sr44 = vc.resynthesize(
                            out_p, ref_wav, diffusion_steps=25, cfg_rate=0.72,
                            auto_f0_adjust=True, semi_tone_shift=float(semi_shift), out_wav=out_p,
                        )
                        wav = wav44
                        out_sr = sr44
                        mode_note = f"**Mode B · 44.1 kHz Real-Human Vocal Resynthesis** (Seed-VC `{time.perf_counter()-t_vc:.2f}s`)"
                except Exception as exc:
                    mode_note = f"Mode B unavailable (`{exc}`) — fell back to Mode A"

        spec_img = _render_spectrogram_pil(wav, out_sr, f"{stage} | {meta['phonetic_notation']} | {meta['synth_ms']}ms")
        md = (
            f"**Physical Synthesis: `{meta['synth_ms']} ms`** | Mode: {mode_note} | Duration `{meta['duration_sec']}s`\n\n"
            f"- **Emergent Phonetic Notation**: `{meta['phonetic_notation']}`\n"
            f"- **Discrete Token Input**: `{meta['tokens']}`"
        )
        return str(out_p), spec_img, meta["glyph_svg"], md

    def _run_sinospheric_builder(o1, r1, t1, o2, r2, t2, o3, r3, t3, o4, r4, t4, age, sex, tension, env, dist):
        syls = [
            (o1, r1, t1, 255.0),
            (o2, r2, t2, 255.0),
            (o3, r3, t3, 255.0),
            (o4, r4, t4, 265.0),
        ]
        phys = PhysiologyState(age=age, sex_timbre=sex, tension=tension, breathiness=0.22, effort=0.78, speaking_rate=0.92)
        out_p = OUT_DIR / f"sino_{int(time.time()*1000)}.wav"
        wav, meta = eng.speak_custom_syllables(syls, phys=phys, environment=env, distance_m=dist, noise_level=0.18, out_wav=out_p)
        spec_img = _render_spectrogram_pil(wav, eng.sr, f"Proto-Sinospheric | {meta['phonetic_notation']}")
        return str(out_p), spec_img, f"**Synthesized 4-Syllable Tonal Phrase** (`{meta['synth_ms']} ms`): `{meta['phonetic_notation']}`"

    def _run_camp_scene(scene_name, env, noise):
        presets = {
            "Wolf Approach: Distant Scout Alarm -> Cave Hearth Response": [
                {"t_sec": 0.25, "speaker": "scout_02", "stage": "stage1_dual_slot", "tokens": [8, 5, 8], "distance_m": 14.0, "pan": -0.82},
                {"t_sec": 1.55, "speaker": "elder_43", "stage": "stage2_tribal_syllables", "tokens": [14, 33, 5], "distance_m": 2.2, "pan": +0.45},
                {"t_sec": 2.85, "speaker": "gatherer_03", "stage": "stage2_tribal_syllables", "tokens": [9, 21, 44], "distance_m": 3.0, "pan": +0.20},
                {"t_sec": 4.10, "speaker": "infant_01", "stage": "stage0_infant_babble", "tokens": [1, 3, 2], "distance_m": 1.6, "pan": -0.52},
            ],
            "Winter Hearth: Infant Babble, Shivering Keeper & Elder Demonstration": [
                {"t_sec": 0.30, "speaker": "elder_43", "stage": "stage2_tribal_syllables", "tokens": [22, 41], "distance_m": 2.0, "pan": +0.35},
                {"t_sec": 1.45, "speaker": "infant_01", "stage": "stage0_infant_babble", "tokens": [0, 2, 5, 1], "distance_m": 1.5, "pan": -0.45},
                {"t_sec": 2.95, "speaker": "shiver_04", "stage": "stage2_tribal_syllables", "tokens": [42, 19, 7], "distance_m": 2.2, "pan": -0.15},
                {"t_sec": 4.35, "speaker": "elder_43", "stage": "stage3_proto_sinospheric", "tokens": [15, 31, 62], "distance_m": 2.0, "pan": +0.35},
            ],
            "High-Bandwidth Emergence: Archaic 5-Tone Cave Council": [
                {"t_sec": 0.30, "speaker": "chronicler_05", "syllables": [
                    ("sh", "an", "T1_high_55", 250), ("h", "uo", "T3_dipping_214", 280), ("m", "ok", "T5_entering_5", 220)
                ], "distance_m": 2.0, "pan": -0.25},
                {"t_sec": 1.75, "speaker": "gatherer_03", "syllables": [
                    ("l", "ai", "T2_rising_35", 260), ("t", "ang", "T4_falling_51", 250), ("g", "u", "T3_dipping_214", 270)
                ], "distance_m": 2.6, "pan": +0.42},
                {"t_sec": 3.30, "speaker": "elder_43", "syllables": [
                    ("k", "ang", "T1_high_55", 260), ("d", "at", "T5_entering_5", 210), ("n", "ing", "T2_rising_35", 270), ("w", "uo", "T4_falling_51", 260)
                ], "distance_m": 2.1, "pan": 0.0},
            ],
        }
        evs = presets[scene_name]
        out_p = OUT_DIR / f"camp_{int(time.time()*1000)}.wav"
        stereo, meta = eng.render_camp_dialogue(evs, environment=env, noise_level=noise, out_wav=out_p)
        spec_img = _render_spectrogram_pil(stereo, eng.sr, f"Stereo Camp Scene | {meta['duration_sec']}s | {meta['synth_ms']}ms")
        return str(out_p), spec_img, f"**Stereo Multi-Speaker Scene Rendered** (`{meta['synth_ms']} ms` | `{meta['duration_sec']}s` | env: `{env}`)"

    def _run_closed_loop(stage, tokens_str, dist, env, noise):
        toks = _parse_int_tokens(tokens_str)
        wav, res = eng.run_acoustic_closed_loop(toks, stage=stage, distance_m=dist, environment=env, noise_level=noise)
        out_p = OUT_DIR / f"loop_{int(time.time()*1000)}.wav"
        sf.write(str(out_p), wav, eng.sr, subtype="PCM_24")
        spec_img = _render_spectrogram_pil(wav, eng.sr, f"Closed-Loop RX | SNR={res['tx']['snr_db']} dB | Acc={res['tone_accuracy']*100:.0f}%")
        md = (
            f"### Physical Air-Channel Closed-Loop Benchmark\n"
            f"- **Distance**: `{res['tx']['distance_m']} m` | **Environment**: `{env}` | **Measured SNR**: `{res['tx']['snr_db']} dB`\n"
            f"- **Transmitted Notation**: `{res['tx']['phonetic_notation']}`\n"
            f"- **Expected Tone Sequence**: `{res['expected_tones']}`\n"
            f"- **Decoded Receiver Tones**: `{res['decoded_tones']}`\n"
            f"- **Noise-Robust Tone Accuracy**: **`{res['tone_accuracy']*100:.1f}%`**"
        )
        return str(out_p), spec_img, md, json.dumps(res["rx"], ensure_ascii=False, indent=2)

    with gr.Blocks(title="Lishu-ProtoVoice 1.0 | Evolutionary Vocal Tract & Proto-Language Studio") as demo:
        gr.Markdown(
            """
            # Lishu-ProtoVoice 1.0 — Evolutionary Articulatory Vocal Tract Studio
            **Lishu Technologies · MIT License**
            - **Mode A (Pure CPU, `< 25 ms`, 0 GB VRAM)**: LF glottal source + 5 time-varying formant resonators + cave/rain physical air channel.
            - **Mode B (Optional GPU, 44.1 kHz)**: F0-locked `Seed-VC + BigVGAN-44k` real-human throat resynthesis preserving exact tones and rhythm.
            """
        )

        with gr.Tabs():
            with gr.Tab("1. 4-Stage Bandwidth Evolution"):
                with gr.Row():
                    with gr.Column(scale=5):
                        e_stage = gr.Dropdown(label="Evolution Bandwidth Stage", choices=stage_choices, value=EvolutionStage.STAGE3_PROTO_SINOSPHERIC.value)
                        e_toks = gr.Textbox(label="Discrete Token Sequence (comma-separated integers)", value="10, 26, 42, 63, 79")
                        with gr.Row():
                            e_alp = gr.Slider(2, 9, value=3, step=1, label="Stage 1 Alphabet Size")
                            e_slt = gr.Radio([1, 2], value=2, label="Stage 1 Slots")
                        with gr.Row():
                            e_age = gr.Slider(0.05, 1.0, value=0.72, step=0.02, label="Vocal Tract Age (0.1=Infant, 0.9=Elder)")
                            e_sex = gr.Slider(0.0, 1.0, value=0.80, step=0.05, label="Chest Timbre (0=Bright, 1=Deep)")
                        with gr.Row():
                            e_ten = gr.Slider(0.0, 1.0, value=0.30, step=0.05, label="Glottal Tension / Alarm Rasp")
                            e_brt = gr.Slider(0.0, 1.0, value=0.25, step=0.05, label="Breathiness Ratio")
                        with gr.Row():
                            e_shv = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Cold Hypothermia Shiver (6.5 Hz)")
                            e_rat = gr.Slider(0.6, 1.5, value=0.95, step=0.05, label="Speaking Rate")
                        with gr.Row():
                            e_env = gr.Dropdown(label="Physical Environment", choices=env_choices, value="cave_hearth")
                            e_dst = gr.Slider(0.5, 35.0, value=2.5, step=0.5, label="Distance (m)")
                            e_noi = gr.Slider(0.0, 1.0, value=0.22, step=0.05, label="Ambient Noise Level")
                        e_seed = gr.Number(value=42, precision=0, label="Seed")
                        with gr.Accordion("Mode B (Optional): 44.1 kHz Real-Human Vocal Resynthesis (F0-Locked Seed-VC)", open=False):
                            e_use_vc = gr.Checkbox(value=False, label="Enable 44.1 kHz Real-Human Throat Resynthesis")
                            e_ref = gr.Audio(label="Target Human Reference Voice (3-10 s WAV/MP3)", type="filepath")
                            e_shift = gr.Slider(-6.0, 10.0, value=0.0, step=0.5, label="Pitch Semitone Shift (+7 for infant, -2 for deep elder)")
                        btn_e = gr.Button("Synthesize Vocalization", variant="primary")
                    with gr.Column(scale=5):
                        e_aud = gr.Audio(label="Synthesized Audio (24-bit WAV)", type="filepath")
                        e_spec = gr.Image(label="Waveform & Formant Spectrogram", type="pil")
                        e_glyph = gr.HTML(label="Procedural Proto-Glyph Strokes (SVG)")
                        e_md = gr.Markdown("Click **Synthesize Vocalization** to audition...")
                btn_e.click(
                    _run_evolution,
                    [e_stage, e_toks, e_alp, e_slt, e_age, e_sex, e_ten, e_brt, e_shv, e_rat, e_env, e_dst, e_noi, e_seed, e_use_vc, e_ref, e_shift],
                    [e_aud, e_spec, e_glyph, e_md],
                )

            with gr.Tab("2. Sino-Tibetan 5-Tone Sculptor"):
                onsets = list(CONSONANT_SPECS.keys())
                rimes = list(RIME_SPECS.keys())
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Row():
                            o1 = gr.Dropdown(onsets, value="sh", label="Syl 1 Onset"); r1 = gr.Dropdown(rimes, value="an", label="Rime"); t1 = gr.Dropdown(tone_choices, value="T1_high_55", label="Tone")
                        with gr.Row():
                            o2 = gr.Dropdown(onsets, value="h", label="Syl 2 Onset"); r2 = gr.Dropdown(rimes, value="uo", label="Rime"); t2 = gr.Dropdown(tone_choices, value="T3_dipping_214", label="Tone")
                        with gr.Row():
                            o3 = gr.Dropdown(onsets, value="m", label="Syl 3 Onset"); r3 = gr.Dropdown(rimes, value="ok", label="Rime"); t3 = gr.Dropdown(tone_choices, value="T5_entering_5", label="Tone")
                        with gr.Row():
                            o4 = gr.Dropdown(onsets, value="l", label="Syl 4 Onset"); r4 = gr.Dropdown(rimes, value="ai", label="Rime"); t4 = gr.Dropdown(tone_choices, value="T2_rising_35", label="Tone")
                        with gr.Row():
                            s_age = gr.Slider(0.1, 1.0, value=0.75, label="Age"); s_sex = gr.Slider(0.0, 1.0, value=0.80, label="Timbre"); s_ten = gr.Slider(0.0, 1.0, value=0.28, label="Tension")
                        with gr.Row():
                            s_env = gr.Dropdown(env_choices, value="cave_hearth", label="Environment"); s_dst = gr.Slider(1.0, 20.0, value=2.2, label="Distance (m)")
                        btn_s = gr.Button("Synthesize 4-Syllable Tonal Phrase", variant="primary")
                    with gr.Column(scale=5):
                        s_aud = gr.Audio(label="Synthesized Phrase", type="filepath")
                        s_spec = gr.Image(label="Spectrogram", type="pil")
                        s_md = gr.Markdown("")
                btn_s.click(_run_sinospheric_builder, [o1, r1, t1, o2, r2, t2, o3, r3, t3, o4, r4, t4, s_age, s_sex, s_ten, s_env, s_dst], [s_aud, s_spec, s_md])

            with gr.Tab("3. Stereo Multi-Speaker Camp Theater"):
                with gr.Row():
                    with gr.Column(scale=4):
                        c_scene = gr.Radio(
                            choices=[
                                "Wolf Approach: Distant Scout Alarm -> Cave Hearth Response",
                                "Winter Hearth: Infant Babble, Shivering Keeper & Elder Demonstration",
                                "High-Bandwidth Emergence: Archaic 5-Tone Cave Council",
                            ],
                            value="Wolf Approach: Distant Scout Alarm -> Cave Hearth Response",
                            label="Multi-Speaker Tribal Scene Preset",
                        )
                        c_env = gr.Dropdown(env_choices, value="cave_hearth", label="Acoustic Space")
                        c_noi = gr.Slider(0.0, 0.8, value=0.24, step=0.04, label="Ambient Bed Level")
                        btn_c = gr.Button("Render Stereo Multi-Speaker Scene", variant="primary")
                    with gr.Column(scale=6):
                        c_aud = gr.Audio(label="Stereo 24-bit WAV Scene", type="filepath")
                        c_spec = gr.Image(label="Timeline Spectrogram", type="pil")
                        c_md = gr.Markdown("")
                btn_c.click(_run_camp_scene, [c_scene, c_env, c_noi], [c_aud, c_spec, c_md])

            with gr.Tab("4. Acoustic Closed-Loop Decoder Lab"):
                with gr.Row():
                    with gr.Column(scale=4):
                        l_stage = gr.Dropdown(stage_choices, value=EvolutionStage.STAGE3_PROTO_SINOSPHERIC.value, label="Sender Bandwidth Stage")
                        l_toks = gr.Textbox(value="10, 26, 42, 63, 79", label="Sender Token Sequence")
                        l_dst = gr.Slider(1.0, 35.0, value=6.0, step=1.0, label="Transmission Distance (m)")
                        l_env = gr.Dropdown(env_choices, value="rain_forest", label="Noisy Channel Environment")
                        l_noi = gr.Slider(0.0, 1.0, value=0.30, step=0.05, label="Noise Intensity")
                        btn_l = gr.Button("Transmit Waveform -> Noisy Air -> Decode Tones", variant="primary")
                    with gr.Column(scale=6):
                        l_aud = gr.Audio(label="Received Noisy Waveform", type="filepath")
                        l_spec = gr.Image(label="Receiver Spectrogram", type="pil")
                        l_md = gr.Markdown("")
                        l_json = gr.Code(label="Per-Syllable Receiver Decoding JSON", language="json")
                btn_l.click(_run_closed_loop, [l_stage, l_toks, l_dst, l_env, l_noi], [l_aud, l_spec, l_md, l_json])

    return demo


def launch(host: str = "127.0.0.1", port: int = 7870, share: bool = False) -> None:
    app = build_app()
    chosen = _find_free_port(host, int(port))
    if chosen != int(port):
        print(f"[ProtoVoice] Port {port} busy, switched to http://{host}:{chosen}")
    app.launch(server_name=host, server_port=chosen, share=share, inbrowser=True)
