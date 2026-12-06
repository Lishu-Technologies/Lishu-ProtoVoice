"""Mode B: 44.1 kHz F0-Locked Neural Real-Human Vocal Resynthesis Engine (`neural_voice_vc.py`).

Takes dry physical vocal-tract waveforms from `ArticulatoryVocalTract` (infant babble, dual-slot calls,
tribal syllables, or Sino-Tibetan 5-tone sequences) and resynthesizes them through a 100% real living
human throat via `Seed-VC 44kHz F0 + BigVGAN-44k` (Apache-2.0) — preserving exact F0 pitch contours,
cold shiver, and syllable rhythm while replacing synthetic formant tone with visceral human flesh!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml


class NeuralVoiceFleshEngine:
    """Offline 44.1 kHz F0-Conditioned Zero-Shot Voice Conversion wrapper for Lishu-ProtoVoice."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        code_dir: str | Path | None = None,
        device: str = "cuda",
    ):
        if weights_dir is None:
            env_dir = os.environ.get("PROTOVOICE_VC_WEIGHTS_DIR")
            weights_dir = Path(env_dir) if env_dir else (Path.home() / ".cache" / "lishu-protovoice" / "seed_vc_44k")
        self.weights_dir = Path(weights_dir).resolve()
        if code_dir is None:
            code_dir = Path(__file__).resolve().parent.parent / "third_party" / "seed-vc"
        self.code_dir = Path(code_dir).resolve()
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self._loaded = False

    def is_ready(self) -> bool:
        return (
            (self.weights_dir / "Seed-VC" / "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth").exists()
            and (self.weights_dir / "bigvgan_44k" / "bigvgan_generator.pt").exists()
            and (self.weights_dir / "rmvpe" / "rmvpe.pt").exists()
            and (self.weights_dir / "campplus" / "campplus_cn_common.bin").exists()
            and (self.weights_dir / "whisper-small").exists()
        )

    def load(self) -> None:
        if self._loaded:
            return
        if not self.is_ready():
            raise FileNotFoundError(f"Seed-VC 44kHz weights incomplete in {self.weights_dir}")

        if str(self.code_dir) not in sys.path:
            sys.path.insert(0, str(self.code_dir))

        # Avoid descript-audiotools protobuf/ffmpy dependency bloat when Seed-VC only needs VectorQuantize
        if "dac" not in sys.modules:
            import importlib.util, types
            try:
                import dac.nn.quantize  # noqa: F401
            except Exception:
                _spec = importlib.util.find_spec("dac")
                if _spec and _spec.submodule_search_locations:
                    _dac_root = Path(list(_spec.submodule_search_locations)[0])
                    _dac_pkg = types.ModuleType("dac")
                    _dac_pkg.__path__ = [str(_dac_root)]
                    _dac_nn = types.ModuleType("dac.nn")
                    _dac_nn.__path__ = [str(_dac_root / "nn")]
                    sys.modules["dac"] = _dac_pkg
                    sys.modules["dac.nn"] = _dac_nn
                else:
                    # Fallback dummy when vector_quantize=False (standard Seed-VC 44kHz F0 config)
                    _dac_pkg = types.ModuleType("dac")
                    _dac_nn = types.ModuleType("dac.nn")
                    _dac_q = types.ModuleType("dac.nn.quantize")
                    _dac_q.VectorQuantize = object
                    sys.modules["dac"] = _dac_pkg
                    sys.modules["dac.nn"] = _dac_nn
                    sys.modules["dac.nn.quantize"] = _dac_q

        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.rmvpe import RMVPE
        from modules.campplus.DTDNN import CAMPPlus
        from modules.bigvgan import bigvgan
        from modules.audio import mel_spectrogram
        from transformers import AutoFeatureExtractor, WhisperModel

        dit_ckpt = self.weights_dir / "Seed-VC" / "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
        dit_cfg = self.weights_dir / "Seed-VC" / "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
        cfg = yaml.safe_load(open(dit_cfg, "r", encoding="utf-8"))
        mp = recursive_munch(cfg["model_params"])
        mp.dit_type = "DiT"

        self.sr = int(cfg["preprocess_params"]["sr"])
        self.hop_length = int(cfg["preprocess_params"]["spect_params"]["hop_length"])

        model = build_model(mp, stage="DiT")
        model, _, _, _ = load_checkpoint(model, None, str(dit_ckpt), load_only_params=True, ignore_modules=[], is_distributed=False)
        for k in model:
            model[k].eval().to(self.device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        self.model = model

        # RMVPE F0 extractor
        self.f0_extractor = RMVPE(str(self.weights_dir / "rmvpe" / "rmvpe.pt"), is_half=False, device=self.device)

        # CAMPPlus speaker style encoder
        camp = CAMPPlus(feat_dim=80, embedding_size=192)
        camp.load_state_dict(torch.load(str(self.weights_dir / "campplus" / "campplus_cn_common.bin"), map_location="cpu"))
        self.campplus = camp.eval().to(self.device)

        # BigVGAN 44.1 kHz studio vocoder (loaded 100% offline!)
        bv_dir = self.weights_dir / "bigvgan_44k"
        bv_cfg = json.loads((bv_dir / "config.json").read_text(encoding="utf-8"))
        from munch import Munch
        h = Munch(bv_cfg)
        bv = bigvgan.BigVGAN(h, use_cuda_kernel=False)
        sd = torch.load(str(bv_dir / "bigvgan_generator.pt"), map_location="cpu")
        bv.load_state_dict(sd["generator"] if "generator" in sd else sd)
        bv.remove_weight_norm()
        self.vocoder = bv.eval().to(self.device)

        # Whisper-small offline encoder (matches config_dit_mel_seed_uvit_whisper_base_f0_44k.yml -> 768-dim)
        w_dir = str(self.weights_dir / "whisper-small")
        w_mod = WhisperModel.from_pretrained(w_dir, dtype=torch.float16).to(self.device).eval()
        del w_mod.decoder
        self.whisper = w_mod
        self.whisper_fe = AutoFeatureExtractor.from_pretrained(w_dir)

        mel_args = {
            "n_fft": cfg["preprocess_params"]["spect_params"]["n_fft"],
            "win_size": cfg["preprocess_params"]["spect_params"]["win_length"],
            "hop_size": self.hop_length,
            "num_mels": cfg["preprocess_params"]["spect_params"]["n_mels"],
            "sampling_rate": self.sr,
            "fmin": cfg["preprocess_params"]["spect_params"].get("fmin", 0),
            "fmax": None if cfg["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
            "center": False,
        }
        self._mel_fn = lambda x: mel_spectrogram(x, **mel_args)
        self._loaded = True

    def _semantic(self, waves_16k: torch.Tensor) -> torch.Tensor:
        inp = self.whisper_fe(
            [waves_16k.squeeze(0).cpu().numpy()],
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        feats = self.whisper._mask_input_features(inp.input_features, attention_mask=inp.attention_mask).to(self.device)
        with torch.no_grad():
            out = self.whisper.encoder(feats.to(self.whisper.encoder.dtype), return_dict=True)
        s_ori = out.last_hidden_state.float()
        return s_ori[:, : waves_16k.size(-1) // 320 + 1]

    @torch.inference_mode()
    def resynthesize(
        self,
        source_wav: np.ndarray | str | Path,
        target_ref_wav: str | Path,
        *,
        source_sr: int = 24000,
        diffusion_steps: int = 25,
        cfg_rate: float = 0.7,
        auto_f0_adjust: bool = False,
        semi_tone_shift: float = 0.0,
        out_wav: str | Path | None = None,
    ) -> tuple[np.ndarray, int]:
        """Convert dry ProtoVoice waveform into 44.1 kHz studio-grade real human throat!"""
        self.load()
        if isinstance(source_wav, (str, Path)):
            src_np, _ = librosa.load(str(source_wav), sr=self.sr)
        else:
            src_np = librosa.resample(source_wav.astype(np.float32), orig_sr=source_sr, target_sr=self.sr) if source_sr != self.sr else source_wav.astype(np.float32)

        ref_np, _ = librosa.load(str(target_ref_wav), sr=self.sr)
        ref_np = ref_np[: self.sr * 12]  # Clean <= 12s reference prompt

        src_t = torch.tensor(src_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        ref_t = torch.tensor(ref_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        src_16k = torchaudio.functional.resample(src_t, self.sr, 16000)
        ref_16k = torchaudio.functional.resample(ref_t, self.sr, 16000)

        s_alt = self._semantic(src_16k)
        s_ori = self._semantic(ref_16k)

        mel = self._mel_fn(src_t)
        mel2 = self._mel_fn(ref_t)
        tgt_len = torch.LongTensor([mel.size(2)]).to(self.device)
        ref_len = torch.LongTensor([mel2.size(2)]).to(self.device)

        feat2 = torchaudio.compliance.kaldi.fbank(ref_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self.campplus(feat2.unsqueeze(0))

        f0_ori = torch.from_numpy(self.f0_extractor.infer_from_audio(ref_16k[0], thred=0.03)).to(self.device)[None]
        f0_alt = torch.from_numpy(self.f0_extractor.infer_from_audio(src_16k[0], thred=0.03)).to(self.device)[None]

        shifted_f0 = f0_alt.clone()
        if auto_f0_adjust and (f0_ori > 1).any() and (f0_alt > 1).any():
            med_ori = torch.median(torch.log(f0_ori[f0_ori > 1] + 1e-5))
            med_alt = torch.median(torch.log(f0_alt[f0_alt > 1] + 1e-5))
            log_alt = torch.log(f0_alt + 1e-5)
            log_alt[f0_alt > 1] = log_alt[f0_alt > 1] - med_alt + med_ori
            shifted_f0 = torch.exp(log_alt)
        if abs(semi_tone_shift) > 0.05:
            shifted_f0[f0_alt > 1] = shifted_f0[f0_alt > 1] * (2.0 ** (semi_tone_shift / 12.0))

        cond, *_ = self.model.length_regulator(s_alt, ylens=tgt_len, n_quantizers=3, f0=shifted_f0)
        p_cond, *_ = self.model.length_regulator(s_ori, ylens=ref_len, n_quantizers=3, f0=f0_ori)
        cat_cond = torch.cat([p_cond, cond], dim=1)

        with torch.autocast(device_type=self.device.type, dtype=torch.float16 if self.device.type == "cuda" else torch.float32):
            vc_mel = self.model.cfm.inference(
                cat_cond,
                torch.LongTensor([cat_cond.size(1)]).to(self.device),
                mel2,
                style2,
                None,
                int(diffusion_steps),
                inference_cfg_rate=float(cfg_rate),
            )
            vc_mel = vc_mel[:, :, mel2.size(-1) :]

        wave = self.vocoder(vc_mel.float()).squeeze().cpu().numpy().astype(np.float32)
        pk = float(np.max(np.abs(wave)))
        if pk > 0.96:
            wave = wave * (0.94 / pk)

        if out_wav is not None:
            p = Path(out_wav)
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(p), wave, self.sr, subtype="PCM_24")
        return wave, self.sr

    def unload(self) -> None:
        if self._loaded:
            del self.model, self.f0_extractor, self.campplus, self.vocoder, self.whisper
            self._loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
