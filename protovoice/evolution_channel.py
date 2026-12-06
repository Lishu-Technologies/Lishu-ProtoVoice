"""4-Stage Bandwidth Language Evolution Codec, Physical Air Channel & Closed-Loop Acoustic Decoder (`evolution_channel.py`).

Bridges discrete symbolic agent channels into continuous human articulatory acoustics and back:
  - Stage 0 (`stage0_infant_babble`)    : Unstructured infant vocal exploration & babbling
  - Stage 1 (`stage1_dual_slot`)        : Clocked dual-slot vocal pulse packets (`slots=2, alphabet=3..9`, 0=silence)
  - Stage 2 (`stage2_tribal_syllables`) : Expanded CV syllable inventory (`alphabet=32..64`)
  - Stage 3 (`stage3_proto_sinospheric`): High-bandwidth tonal proto-language (`Onset x Rime x 5 Sino-Tibetan Tones`)
Plus:
  - `PhysicalAirChannel`: Real distance attenuation, atmospheric air absorption, Cave Hearth / Rain / Winter Gale acoustics
  - `AcousticReceiverDecoder`: Real waveform pitch-contour & pulse decoder for true acoustic closed-loop experiments!
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from protovoice.vocal_tract import SR_DEFAULT


class EvolutionStage(str, Enum):
    STAGE0_INFANT_BABBLE = "stage0_infant_babble"
    STAGE1_DUAL_SLOT = "stage1_dual_slot"
    STAGE2_TRIBAL_SYLLABLES = "stage2_tribal_syllables"
    STAGE3_PROTO_SINOSPHERIC = "stage3_proto_sinospheric"


STAGE_LABELS: dict[str, str] = {
    EvolutionStage.STAGE0_INFANT_BABBLE.value: "Stage 0: Infant Babble (short vocal tract / unstructured exploration)",
    EvolutionStage.STAGE1_DUAL_SLOT.value: "Stage 1: Low-Bandwidth Dual-Slot Calls (3x3 = 9 packets / camp alarms)",
    EvolutionStage.STAGE2_TRIBAL_SYLLABLES.value: "Stage 2: Mid-Bandwidth Tribal Syllables (combinatorial CV inventory)",
    EvolutionStage.STAGE3_PROTO_SINOSPHERIC.value: "Stage 3: High-Bandwidth Proto-Sinospheric (Onset x Rime x 5 Tones)",
}

ENVIRONMENT_LABELS: dict[str, str] = {
    "clean_studio": "Clean Studio (near-field dry vocal)",
    "open_valley": "Open Valley (distance air absorption + canyon reflection)",
    "cave_hearth": "Cave Hearth (stone cavern early reflections + subtle crackling fire)",
    "rain_forest": "Rainforest Storm (multi-band rain masking + wet foliage damping)",
    "winter_gale": "Winter Gale (low-frequency cold wind masking)",
}

# Backwards-compatible aliases
STAGE_LABELS_ZH = STAGE_LABELS
ENVIRONMENT_LABELS_ZH = ENVIRONMENT_LABELS


# Curated syllable inventories for each evolutionary bandwidth expansion tier
_STAGE1_PULSES = [
    ("_", "_", "T0_neutral", 150.0),      # 0 = silence slot
    ("h", "uh", "P_grunt_low", 190.0),    # 1 = low chest vocal pulse
    ("", "a", "P_alarm_rise", 190.0),     # 2 = bright sharp rising pulse
    ("m", "o", "T1_high_55", 195.0),      # 3 = nasal sustained pulse (when alphabet > 3)
    ("k", "a", "T4_falling_51", 180.0),   # 4 = plosive sharp drop
    ("w", "u", "T2_rising_35", 200.0),    # 5 = rounded rising call
    ("n", "i", "T1_high_55", 185.0),      # 6 = high front nasal call
    ("t", "o", "T5_entering_5", 160.0),   # 7 = abrupt checked call
    ("sh", "e", "T3_dipping_214", 210.0), # 8 = fricative dipping call
]

_STAGE2_ONSETS = ["", "m", "n", "p", "t", "k", "h", "w", "l", "s", "b", "d", "g", "sh"]
_STAGE2_RIMES = ["a", "o", "u", "e", "i", "ai", "ao", "an"]

_STAGE3_ONSETS = ["", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "x", "ts", "sh", "ch", "s", "w", "j"]
_STAGE3_RIMES = ["a", "o", "e", "i", "u", "ai", "ao", "ou", "ei", "an", "ang", "en", "eng", "in", "ing", "ong", "uo", "ak", "ok", "at"]
_STAGE3_TONES = ["T1_high_55", "T2_rising_35", "T3_dipping_214", "T4_falling_51", "T5_entering_5"]


class EvolutionaryVocabCodec:
    """Maps discrete integer tokens / packets to articulatory syllable sequences across all 4 bandwidth stages."""

    def decode_tokens_to_syllables(
        self,
        tokens: Sequence[int],
        stage: str | EvolutionStage = EvolutionStage.STAGE1_DUAL_SLOT,
        *,
        alphabet: int = 3,
        slots: int = 2,
    ) -> list[tuple[str, str, str, float]]:
        st = EvolutionStage(stage) if isinstance(stage, str) else stage
        out: list[tuple[str, str, str, float]] = []

        if st == EvolutionStage.STAGE0_INFANT_BABBLE:
            babble_pool = [
                ("", "a", "P_babble_wave", 240.0),
                ("m", "a", "P_babble_wave", 230.0),
                ("b", "a", "T2_rising_35", 210.0),
                ("w", "u", "P_babble_wave", 250.0),
                ("", "uh", "T0_neutral", 190.0),
                ("n", "a", "T1_high_55", 220.0),
                ("h", "e", "T4_falling_51", 200.0),
            ]
            for tk in tokens:
                out.append(babble_pool[int(tk) % len(babble_pool)])
            return out

        if st == EvolutionStage.STAGE1_DUAL_SLOT:
            alp = max(2, min(len(_STAGE1_PULSES), int(alphabet)))
            for pkt in tokens:
                p = int(pkt)
                if slots == 2:
                    s1 = (p // alp) % alp
                    s2 = p % alp
                    out.append(_STAGE1_PULSES[s1])
                    out.append(_STAGE1_PULSES[s2])
                else:
                    out.append(_STAGE1_PULSES[p % alp])
            return out

        if st == EvolutionStage.STAGE2_TRIBAL_SYLLABLES:
            n_r = len(_STAGE2_RIMES)
            n_o = len(_STAGE2_ONSETS)
            tones_2 = ["T1_high_55", "T4_falling_51", "T2_rising_35"]
            for tk in tokens:
                v = abs(int(tk))
                onset = _STAGE2_ONSETS[(v // n_r) % n_o]
                rime = _STAGE2_RIMES[v % n_r]
                tone = tones_2[(v // (n_r * 2)) % len(tones_2)]
                out.append((onset, rime, tone, 235.0))
            return out

        # Stage 3: High-bandwidth Proto-Sinospheric / Old-Chinese-like tonal language!
        n_t = len(_STAGE3_TONES)
        n_r = len(_STAGE3_RIMES)
        n_o = len(_STAGE3_ONSETS)
        for tk in tokens:
            v = abs(int(tk))
            tone = _STAGE3_TONES[v % n_t]
            rime = _STAGE3_RIMES[(v // n_t) % n_r]
            onset = _STAGE3_ONSETS[(v // (n_t * n_r)) % n_o]
            # Entering tone automatically favors checked rimes when chosen, sounding distinctly archaic Chinese!
            if tone == "T5_entering_5" and rime not in ("ak", "ok", "at"):
                rime = ("ak", "ok", "at")[v % 3]
            out.append((onset, rime, tone, 245.0))
        return out

    def format_phonetic_notation(self, syllables: Sequence[tuple[str, str, str, float]]) -> str:
        tone_marks = {
            "T1_high_55": "⁵⁵",
            "T2_rising_35": "³⁵",
            "T3_dipping_214": "²¹⁴",
            "T4_falling_51": "⁵¹",
            "T5_entering_5": "⁵ʔ",
            "T0_neutral": "⁰",
            "P_alarm_rise": "↗!",
            "P_grunt_low": "↘",
            "P_babble_wave": "~",
        }
        parts = []
        for o, r, t, _ in syllables:
            if o == "_" and r == "_":
                parts.append("·")
            else:
                parts.append(f"{o}{r}{tone_marks.get(t, '')}")
        return " ".join(parts)

    def render_proto_glyph_svg(self, tokens: Sequence[int], stage: str | EvolutionStage) -> str:
        """Render deterministic primitive cuneiform / oracle-bone wedge glyphs corresponding to evolved tokens."""
        st = EvolutionStage(stage) if isinstance(stage, str) else stage
        w_per = 64
        n = max(1, min(12, len(tokens)))
        W, H = n * w_per + 24, 96
        elems = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'style="background:#141210;border-radius:10px;border:1px solid #3a3228;">'
        ]
        # More strokes emerge as channel bandwidth expands (Stage 0 -> Stage 3)
        stroke_budget = {
            EvolutionStage.STAGE0_INFANT_BABBLE: 1,
            EvolutionStage.STAGE1_DUAL_SLOT: 2,
            EvolutionStage.STAGE2_TRIBAL_SYLLABLES: 4,
            EvolutionStage.STAGE3_PROTO_SINOSPHERIC: 6,
        }[st]
        for i, tk in enumerate(tokens[:12]):
            rng = np.random.default_rng(abs(int(tk)) * 7919 + stroke_budget * 31 + 17)
            cx = 12 + i * w_per + w_per // 2
            cy = H // 2
            # Subtle clay/bone tile frame
            elems.append(f'<rect x="{cx-25}" y="12" width="50" height="72" rx="6" fill="#1e1a16" stroke="#44392c" stroke-width="1"/>')
            for _ in range(stroke_budget):
                x1 = cx + float(rng.uniform(-16, 16))
                y1 = cy + float(rng.uniform(-24, 24))
                ang = float(rng.choice([0.0, 0.78, 1.57, 2.35, -0.5])) + float(rng.uniform(-0.15, 0.15))
                ln = float(rng.uniform(12, 24))
                x2 = np.clip(x1 + math.cos(ang) * ln, cx - 20, cx + 20)
                y2 = np.clip(y1 + math.sin(ang) * ln, 18, H - 18)
                # Wedge-headed cuneiform/oracle stroke
                nx, ny = -math.sin(ang) * 2.6, math.cos(ang) * 2.6
                pts = f"{x1+nx:.1f},{y1+ny:.1f} {x1-nx:.1f},{y1-ny:.1f} {x2:.1f},{y2:.1f}"
                elems.append(f'<polygon points="{pts}" fill="#e6c78b" opacity="0.92"/>')
        elems.append("</svg>")
        return "".join(elems)


class PhysicalAirChannel:
    """Real physical acoustic air channel: distance attenuation, air absorption, cave reverb & weather noise."""

    def __init__(self, sr: int = SR_DEFAULT):
        self.sr = int(sr)

    def _make_cave_ir(self, rng: np.random.Generator, rt60: float = 0.75) -> np.ndarray:
        n = int(rt60 * self.sr)
        ir = np.zeros(n, dtype=np.float64)
        ir[0] = 1.0
        # Distinct rocky cave early reflections (8ms .. 85ms)
        for d_ms, g in [(11, 0.42), (19, -0.34), (29, 0.28), (43, -0.22), (61, 0.18), (83, 0.14)]:
            idx = int(d_ms * self.sr / 1000.0)
            if idx < n:
                ir[idx] += g
        # Warm stone diffuse tail (low-passed decaying noise)
        t = np.arange(n) / self.sr
        tail = rng.standard_normal(n) * np.exp(-6.9 * t / max(0.15, rt60))
        b, a = butter(2, 2600.0 / (self.sr * 0.5), btype="low")
        tail = lfilter(b, a, tail)
        ir += 0.16 * tail / (float(np.std(tail)) + 1e-8)
        return ir

    def _make_ambient_bed(self, n: int, env_type: str, noise_level: float, rng: np.random.Generator) -> np.ndarray:
        if env_type == "clean_studio" or noise_level <= 0.001:
            return np.zeros(n, dtype=np.float64)
        if env_type == "cave_hearth":
            # Warm low rumble + occasional gentle campfire wood crackles
            b, a = butter(2, 280.0 / (self.sr * 0.5), btype="low")
            rumble = lfilter(b, a, rng.standard_normal(n))
            rumble = rumble / (float(np.std(rumble)) + 1e-8) * 0.045
            crackle = np.zeros(n, dtype=np.float64)
            n_pops = max(1, int(n / self.sr * 6.0))
            for pos in rng.integers(0, max(1, n - 40), size=n_pops):
                pop_len = int(rng.integers(12, 36))
                crackle[pos : pos + pop_len] += rng.standard_normal(pop_len) * np.exp(-np.linspace(0, 4, pop_len)) * float(rng.uniform(0.06, 0.18))
            return (rumble + crackle) * noise_level
        if env_type == "rain_forest":
            sos = butter(3, [500.0 / (self.sr * 0.5), 7500.0 / (self.sr * 0.5)], btype="bandpass", output="sos")
            rain = sosfilt(sos, rng.standard_normal(n))
            rain = rain / (float(np.std(rain)) + 1e-8) * 0.11
            return rain * noise_level
        if env_type == "winter_gale":
            # Howling slowly modulated wind band
            sos = butter(3, [140.0 / (self.sr * 0.5), 1100.0 / (self.sr * 0.5)], btype="bandpass", output="sos")
            wind = sosfilt(sos, rng.standard_normal(n))
            mod = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.45 * np.arange(n) / self.sr + rng.uniform(0, 6.28))
            wind = wind / (float(np.std(wind)) + 1e-8) * 0.12 * mod
            return wind * noise_level
        # open_valley: subtle breeze
        b, a = butter(2, 650.0 / (self.sr * 0.5), btype="low")
        breeze = lfilter(b, a, rng.standard_normal(n))
        return breeze / (float(np.std(breeze)) + 1e-8) * 0.025 * noise_level

    def transmit(
        self,
        wav: np.ndarray,
        *,
        distance_m: float = 3.0,
        environment: str = "cave_hearth",
        noise_level: float = 0.35,
        seed: int = 101,
    ) -> tuple[np.ndarray, dict]:
        """Transmit vocal wave through physical distance, air absorption, reverb & weather masking."""
        rng = np.random.default_rng(int(seed))
        x = wav.astype(np.float64)
        dist = float(np.clip(distance_m, 0.5, 60.0))

        # 1. Atmospheric high-frequency air absorption + inverse-distance attenuation
        if environment != "clean_studio":
            # Distance rolls off highs naturally (1m -> 10kHz, 30m -> 2.4kHz)
            fc = float(np.clip(11000.0 * math.exp(-dist / 22.0), 1600.0, self.sr * 0.46))
            b_air, a_air = butter(2, fc / (self.sr * 0.5), btype="low")
            x = lfilter(b_air, a_air, x)
            atten = 1.0 / (1.0 + 0.16 * max(0.0, dist - 1.0))
            x = x * atten

        # 2. Environment room / cave / valley impulse response
        pad_tail = int(0.45 * self.sr) if environment in ("cave_hearth", "open_valley") else int(0.15 * self.sr)
        if environment == "cave_hearth":
            ir = self._make_cave_ir(rng, rt60=0.68)
            wet = fftconvolve(x, ir)[: len(x) + pad_tail]
            dry_pad = np.pad(x, (0, pad_tail))
            wet_mix = float(np.clip(0.28 + 0.015 * dist, 0.25, 0.65))
            x_prop = dry_pad * (1.0 - wet_mix) + wet * wet_mix
        elif environment == "open_valley":
            x_prop = np.pad(x, (0, pad_tail))
            # Distant hillside slapback echo (~180ms)
            d_echo = int(0.18 * self.sr)
            if d_echo < len(x_prop):
                b_e, a_e = butter(2, 2200.0 / (self.sr * 0.5), btype="low")
                echo = lfilter(b_e, a_e, x) * 0.16
                e_end = min(len(x_prop), d_echo + len(echo))
                x_prop[d_echo:e_end] += echo[: e_end - d_echo]
        else:
            x_prop = np.pad(x, (0, pad_tail))

        # 3. Real weather / campfire noise bed
        sig_rms = float(np.sqrt(np.mean(x_prop[: len(wav)] ** 2) + 1e-10))
        noise = self._make_ambient_bed(len(x_prop), environment, noise_level, rng)
        noise_rms = float(np.sqrt(np.mean(noise ** 2) + 1e-10))
        snr_db = float(20.0 * math.log10((sig_rms + 1e-8) / (noise_rms + 1e-8))) if noise_rms > 1e-6 else 60.0

        y = x_prop + noise
        peak = float(np.max(np.abs(y)))
        if peak > 0.96:
            y = y * (0.95 / peak)

        return y.astype(np.float32), {
            "distance_m": round(dist, 1),
            "environment": environment,
            "snr_db": round(snr_db, 1),
            "duration_sec": round(len(y) / self.sr, 3),
        }


class AcousticReceiverDecoder:
    """Closed-loop acoustic receiver: decodes real noisy waveforms back into pulse & tone contours!"""

    def __init__(self, sr: int = SR_DEFAULT):
        self.sr = int(sr)

    def _estimate_f0_track(self, seg: np.ndarray) -> tuple[np.ndarray, float]:
        """Autocorrelation pitch tracker returning `(f0_hz_frames, voiced_ratio)`."""
        win = int(0.032 * self.sr)
        hop = int(0.010 * self.sr)
        min_lag = max(1, int(self.sr / 480.0))
        max_lag = min(win - 2, int(self.sr / 75.0))
        # Bandpass 75..900 Hz to isolate fundamental strongly against rain/wind noise!
        sos = butter(3, [75.0 / (self.sr * 0.5), 900.0 / (self.sr * 0.5)], btype="bandpass", output="sos")
        filt = sosfilt(sos, seg.astype(np.float64))
        f0s = []
        voiced = 0
        total = 0
        for s in range(0, max(1, len(filt) - win), hop):
            frame = filt[s : s + win] * np.hanning(win)
            e0 = float(np.dot(frame, frame))
            total += 1
            if e0 < 1e-6:
                continue
            ac = np.correlate(frame, frame, mode="full")[win - 1 :]
            if max_lag <= min_lag:
                continue
            sub = ac[min_lag:max_lag]
            idx = int(np.argmax(sub))
            peak = float(sub[idx] / (ac[0] + 1e-8))
            if peak > 0.34:
                voiced += 1
                f0s.append(self.sr / float(min_lag + idx))
        if not f0s:
            return np.array([], dtype=np.float64), 0.0
        return np.array(f0s, dtype=np.float64), float(voiced / max(1, total))

    def classify_tone_from_f0(self, f0s: np.ndarray, dur_sec: float) -> tuple[str, float]:
        """Classify received F0 contour into Sino-Tibetan 5-tone class + confidence."""
        if len(f0s) < 3:
            return "T0_neutral", 0.25
        med = float(np.median(f0s))
        semi = 12.0 * np.log2(np.maximum(f0s, 50.0) / max(50.0, med))
        n = len(semi)
        s_start = float(np.mean(semi[: max(1, n // 3)]))
        s_mid = float(np.mean(semi[n // 3 : max(n // 3 + 1, 2 * n // 3)]))
        s_end = float(np.mean(semi[max(1, 2 * n // 3) :]))
        slope = s_end - s_start
        dip = min(s_start, s_end) - s_mid

        if dur_sec < 0.215 and abs(slope) < 2.6:
            return "T5_entering_5", 0.86
        if dip > 1.4:
            return "T3_dipping_214", float(np.clip(0.55 + 0.12 * dip, 0.55, 0.96))
        if slope > 1.8:
            return "T2_rising_35", float(np.clip(0.55 + 0.10 * slope, 0.55, 0.96))
        if slope < -2.2:
            return "T4_falling_51", float(np.clip(0.55 + 0.10 * abs(slope), 0.55, 0.96))
        return "T1_high_55", 0.80

    def decode_waveform(self, wav: np.ndarray, expected_slots: int = 2) -> dict:
        """Segment noisy received waveform into syllable pulses and decode pitch/tone & spectral centroid."""
        x = wav.astype(np.float64)
        # Voice band (120..3600 Hz) energy envelope for robust noise-immune pulse detection
        sos = butter(3, [120.0 / (self.sr * 0.5), 3600.0 / (self.sr * 0.5)], btype="bandpass", output="sos")
        vb = sosfilt(sos, x)
        win = int(0.020 * self.sr)
        hop = int(0.010 * self.sr)
        rms = np.array([math.sqrt(float(np.mean(vb[i : i + win] ** 2)) + 1e-10) for i in range(0, max(1, len(vb) - win), hop)])
        noise_floor = float(np.percentile(rms, 20))
        peak_e = float(np.percentile(rms, 97))
        thresh = noise_floor + 0.24 * max(1e-5, peak_e - noise_floor)
        active = rms > thresh

        # Extract contiguous active pulse segments (> 45ms)
        segs: list[tuple[int, int]] = []
        in_seg = False
        st_i = 0
        for i, a in enumerate(active):
            if a and not in_seg:
                st_i = i
                in_seg = True
            elif not a and in_seg:
                if (i - st_i) >= 4:
                    segs.append((st_i * hop, min(len(x), i * hop + win)))
                in_seg = False
        if in_seg and (len(active) - st_i) >= 4:
            segs.append((st_i * hop, len(x)))

        decoded_pulses = []
        for s0, s1 in segs:
            chunk = x[s0:s1]
            dur_s = (s1 - s0) / self.sr
            f0s, vr = self._estimate_f0_track(chunk)
            tone, conf = self.classify_tone_from_f0(f0s, dur_s)
            # Spectral centroid (distinguishes low chest pulse vs bright open pulse)
            spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
            freqs = np.fft.rfftfreq(len(chunk), d=1.0 / self.sr)
            centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-8))
            mean_f0 = float(np.median(f0s)) if len(f0s) else 0.0
            decoded_pulses.append({
                "start_ms": round(s0 * 1000.0 / self.sr, 1),
                "end_ms": round(s1 * 1000.0 / self.sr, 1),
                "mean_f0_hz": round(mean_f0, 1),
                "centroid_hz": round(centroid, 1),
                "decoded_tone": tone,
                "confidence": round(conf * max(0.3, vr), 3),
            })

        return {
            "detected_pulse_count": len(decoded_pulses),
            "expected_slots": int(expected_slots),
            "pulses": decoded_pulses,
        }
