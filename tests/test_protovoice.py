"""Automated pytest verification suite for Lishu-ProtoVoice 1.0 (Pure CPU Core)."""

from __future__ import annotations

import numpy as np

from protovoice import (
    EvolutionStage,
    PhysiologyState,
    ProtoVoiceEngine,
)


def test_all_four_evolution_stages_cpu_synthesis():
    engine = ProtoVoiceEngine()
    stages = [
        EvolutionStage.STAGE0_INFANT_BABBLE,
        EvolutionStage.STAGE1_DUAL_SLOT,
        EvolutionStage.STAGE2_TRIBAL_SYLLABLES,
        EvolutionStage.STAGE3_PROTO_SINOSPHERIC,
    ]
    for st in stages:
        wav, meta = engine.speak_tokens(
            [1, 3, 5],
            stage=st,
            phys=PhysiologyState(age=0.5, sex_timbre=0.5, tension=0.2, shiver=0.0),
        )
        assert isinstance(wav, np.ndarray)
        assert wav.size > 1000
        assert np.all(np.isfinite(wav))
        assert float(np.max(np.abs(wav))) > 1e-4
        assert isinstance(meta, dict)


def test_physiology_state_modulation_changes_waveform():
    engine = ProtoVoiceEngine()
    wav_infant, _ = engine.speak_tokens(
        [10, 26],
        stage=EvolutionStage.STAGE3_PROTO_SINOSPHERIC,
        phys=PhysiologyState(age=0.05, sex_timbre=0.1, tension=0.1, shiver=0.0),
    )
    wav_elder, _ = engine.speak_tokens(
        [10, 26],
        stage=EvolutionStage.STAGE3_PROTO_SINOSPHERIC,
        phys=PhysiologyState(age=0.95, sex_timbre=0.9, tension=0.6, shiver=0.5),
    )
    n = min(len(wav_infant), len(wav_elder))
    assert float(np.mean(np.abs(wav_infant[:n] - wav_elder[:n]))) > 1e-3


def test_physical_channel_closed_loop():
    engine = ProtoVoiceEngine()
    wav, report = engine.run_acoustic_closed_loop(
        tokens=[1, 2, 1],
        stage=EvolutionStage.STAGE1_DUAL_SLOT,
        distance_m=2.0,
        noise_level=0.05,
    )
    assert isinstance(wav, np.ndarray) and wav.size > 0
    assert isinstance(report, dict)
