# Lishu-ProtoVoice 1.0

**Real-Time Physical Articulatory Vocal Tract, Evolutionary Tonal Proto-Language & Closed-Loop Acoustic Channel Engine**  
*Released by **[Lishu Technologies](https://github.com/Lishu-Technologies)** · **MIT License***

<p align="center">
  <b>&lt; 25 ms Pure CPU (Mode A)</b> &nbsp;|&nbsp;
  <b>Optional 44.1 kHz Real-Human Throat (Mode B · Seed-VC)</b> &nbsp;|&nbsp;
  <b>LF Glottal + 5-Formant Coarticulation</b> &nbsp;|&nbsp;
  <b>Sino-Tibetan 5 Tones (55 / 35 / 214 / 51 / 5ʔ)</b> &nbsp;|&nbsp;
  <b>Cave &amp; Rain Physical Air Channel + Decoder</b> &nbsp;|&nbsp;
  <b>HTTP + WebSocket API (Java / Unity / Unreal / Python)</b>
</p>

---

## Why Lishu-ProtoVoice?

Modern neural TTS engines read **existing modern human dictionaries** — they cannot synthesize:

1. **Emergent non-semantic vocal signals**: infant babble, clocked dual-slot discrete calls, procedural game NPC languages, or custom conlangs with zero dictionary.
2. **Continuous physiological vocal-tract control**: anatomical vocal-tract length scaling (short infant tract → weathered elder chest voice), glottal tension/rasp under threat, `6.5 Hz` cold hypothermia shiver, and breathy sighing.
3. **Sub-25 ms real-time multi-agent chorus latency on pure CPU**: zero GPU VRAM competition with game engines or RL simulations.
4. **True physical acoustic closed-loop transmission**: distance air absorption, cave hearth reflections, rain/wind noise masking, plus a built-in autocorrelation pitch-contour acoustic receiver decoder.
5. **Optional 44.1 kHz real-human flesh resynthesis (Mode B)**: lock the exact physical F0 pitch contour, cold shiver, and non-semantic rhythm while replacing synthetic formant tone with a living human throat via `Seed-VC 44kHz F0 + BigVGAN-44k`.

---

## Five Core Application Domains

| Domain | What Lishu-ProtoVoice Solves | Recommended Mode |
| :--- | :--- | :---: |
| **Game Dev & Indie NPC Languages** | Procedurally voice alien, prehistoric, fantasy, or sandbox tribes (similar to *Animal Crossing*, *Hollow Knight*, *The Sims*, or *Minecraft* mods) driven directly by HP, fear, cold shiver, age, and 3D cave distance — **0 GB VRAM, < 25 ms CPU**. | Mode A (Pure CPU) |
| **Film, Animation & Conlang Dubbing** | Turn syllable and tone sliders into **100% living human-throat studio dialogue** for prehistoric tribes, sci-fi species, or ancient chants via Mode B (`44.1 kHz` F0-locked resynthesis) with zero licensing friction. | Mode B (44.1 kHz VC) |
| **Multi-Agent (MARL) & ALife Research** | Replace silent discrete integer tokens (`[5, 8, 2]`) with real physical acoustic waveforms transmitted over noisy air channels and decoded back to symbols — enabling physical-channel robustness benchmarks and compelling paper videos. | Mode A + Closed-Loop |
| **Historical Linguistics & Acoustics Education** | Interactively demonstrate vocal-tract length, `F1–F5` formant trajectories, glottal tension, and how 5 Sino-Tibetan tones (`55 / 35 / 214 / 51 / 5ʔ`) emerge alongside proto-glyph strokes as channel bandwidth expands. | 4-Tab WebUI Studio |
| **Offline Edge Devices & AI Companions** | Give desktop robots, toys, or edge hardware warm non-semantic vocal emotions (infant babble, urgent alarm, shiver, gentle sigh) on CPU alone — far more expressive than beeps, with zero cloud API cost. | Mode A (Edge CPU) |

---

## 4-Stage Language Bandwidth Evolution Ladder

| Stage | Channel Bandwidth | Acoustic & Phonetic Structure | Typical Role |
| :--- | :---: | :--- | :--- |
| `stage0_infant_babble` | ~1.5–2 bits | Short infant vocal tract, unstable pitch waves, open breathy vowels | Juvenile exploration, infant AI lifeforms |
| `stage1_dual_slot` | `alphabet × slots` (e.g., 3×3 = 9) | Clocked 1–2 slot vocal pulses (`0` = silence, `1..N` = distinct glottal calls) | Emergent camp alarms & foraging conventions |
| `stage2_tribal_syllables` | 64+ syllables | Combinatorial `Consonant Onset + Vowel Rime` sequences | Tribal NPC chatter, procedural sandbox conlangs |
| `stage3_proto_sinospheric` | 1,000+ syllables | **`Onset × Rime × 5 Sino-Tibetan Tones` (`55 / 35 / 214 / 51 / 5ʔ entering glottal stop`)** + procedural cuneiform/oracle-bone proto-glyph SVGs | Archaic tonal language & script emergence |

---

## Dual-Mode Architecture

```text
Discrete Tokens / Explicit Syllables + PhysiologyState (age, sex, tension, breath, shiver)
        │
        ▼
┌──────────────────────────────────────────────────────────────────┐
│  Mode A · Pure CPU Articulatory Vocal Tract (< 25 ms, 0 GB VRAM) │
│  Rosenberg-LF Glottal Source -> 1/f Jitter & 6.5 Hz Shiver       │
│  -> 5 Time-Varying Formant Resonators (F1..F5) + Nasal + Plosive │
└───────────────┬───────────────────────────────────┬──────────────┘
                │                                   │
                │ (Default: Real-Time CPU)          │ (Optional Studio Upgrade)
                ▼                                   ▼
   PhysicalAirChannel                     Mode B · NeuralVoiceFleshEngine
   (Distance + Cave/Valley IR + Rain)     (44.1 kHz F0-Locked Seed-VC + BigVGAN)
                │                                   │
                ▼                                   ▼
   24-bit WAV / AcousticReceiverDecoder   44.1 kHz Studio Real-Human Vocal WAV
```

---

## Quickstart

### 1. Install (Core CPU Engine — Zero GPU Required)

```bash
git clone https://github.com/Lishu-Technologies/Lishu-ProtoVoice.git
cd Lishu-ProtoVoice
pip install -e .
```

### 2. Launch the 4-Tab Interactive Studio

```bash
python -m protovoice ui --port 7870
# Or on Windows, double-click: launch_studio.bat
```

The Studio lets you:
- Audition all **4 bandwidth evolution stages** with live spectrograms and procedural proto-glyph SVGs
- Sculpt **4-syllable Sino-Tibetan 5-tone phrases** (`55 / 35 / 214 / 51 / 5ʔ`)
- Mix **multi-speaker 3D stereo cave dialogues**
- Run **physical air-channel closed-loop decoding** through rain/wind noise
- Optionally enable **Mode B (44.1 kHz Real-Human Vocal Resynthesis)** by uploading any 3–10 s target voice clip

### 3. Python SDK (`< 25 ms` on Pure CPU)

```python
from protovoice import ProtoVoiceEngine, PhysiologyState, EvolutionStage

engine = ProtoVoiceEngine()
wav, meta = engine.speak_tokens(
    [10, 26, 42, 63, 79],
    stage=EvolutionStage.STAGE3_PROTO_SINOSPHERIC,
    phys=PhysiologyState(age=0.75, sex_timbre=0.82, tension=0.30, shiver=0.0),
    environment="cave_hearth",
    distance_m=2.5,
    noise_level=0.18,
    out_wav="proto_sinospheric.wav",
)
print(f"{meta['synth_ms']} ms | {meta['phonetic_notation']}")
```

### 4. Acoustic Closed-Loop Robustness Test

```python
wav, report = engine.run_acoustic_closed_loop(
    [10, 26, 42, 63, 79],
    stage=EvolutionStage.STAGE3_PROTO_SINOSPHERIC,
    distance_m=8.0,
    environment="rain_forest",
    noise_level=0.35,
)
print("SNR (dB):", report["tx"]["snr_db"], "| Tone Accuracy:", report["tone_accuracy"])
```

### 5. Real-Time HTTP & WebSocket Server (Java / Minecraft / Unity / Unreal / MuJoCo)

```bash
python -m protovoice serve --host 127.0.0.1 --port 7871
```

Endpoints:
- `POST /v1/speak` — returns 24-bit WAV bytes + `X-ProtoVoice-Ms` latency header
- `POST /v1/closed_loop` — runs full sender → physical noise channel → receiver tone decoder and returns JSON telemetry
- `WS /ws/live` — low-latency bidirectional WebSocket stream for multi-agent simulations

See [`examples/JavaClientExample.java`](examples/JavaClientExample.java) for a zero-dependency Java 17+ client.

---

## Optional Mode B: 44.1 kHz Real-Human Vocal Resynthesis (`Seed-VC`)

Mode B upgrades dry physical waveforms into studio-grade living human voices while locking the exact F0 tone contour and syllable rhythm.

1. Clone [`Plachtaa/seed-vc`](https://github.com/Plachtaa/seed-vc) into `third_party/seed-vc` and install optional deps:
   ```bash
   git clone https://github.com/Plachtaa/seed-vc.git third_party/seed-vc
   pip install torch torchaudio librosa transformers munch einops pyyaml
   ```
2. Place the offline weights under `~/.cache/lishu-protovoice/seed_vc_44k/` (or point `PROTOVOICE_VC_WEIGHTS_DIR` to your local cache):
   - `Seed-VC/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth` & `.yml`
   - `bigvgan_44k/bigvgan_generator.pt` & `config.json`
   - `rmvpe/rmvpe.pt`
   - `campplus/campplus_cn_common.bin`
   - `whisper-small/`
3. Call `NeuralVoiceFleshEngine().resynthesize(dry_wav, target_ref_wav)` or toggle **Mode B** inside Tab 1 of the WebUI.

---

## Companion Open-Source Project

Pair **Lishu-ProtoVoice** with **[Lishu-OpenSeedAudio](https://github.com/Lishu-Technologies/Lishu-OpenSeedAudio)** (48 kHz video-to-foley cinema soundscapes + 3-second zero-shot voice cloning) to place real-human prehistoric/sci-fi vocalizations inside crackling cave hearths, rainstorms, and cinematic soundscapes.

---

## License

Released under the **[MIT License](LICENSE)** — 100% free for commercial, game development, film/media, academic, and embodied AI use.
