---
title: 'Lishu-ProtoVoice 1.0: A Sub-25ms CPU Articulatory Vocal Tract, Evolutionary Tonal Proto-Language, and Physical Acoustic Channel Engine'
tags:
  - Python
  - speech synthesis
  - articulatory synthesis
  - vocal tract
  - evolutionary linguistics
  - multi-agent systems
  - acoustics
authors:
  - name: Shu Li
    affiliation: 1
    corresponding: true
affiliations:
  - name: Lishu Technologies
    index: 1
date: 14 December 2026
bibliography: paper.bib
---

# Summary

Modern neural text-to-speech (TTS) models synthesize speech by mapping fixed modern lexicons into mel-spectrograms using large GPU-resident transformers. As a result, they cannot synthesize emergent non-semantic vocalizations, procedural game or artificial-life (ALife) proto-languages without dictionaries, or continuous anatomical vocal-tract variations under strict CPU-only latency budgets.

**Lishu-ProtoVoice 1.0** is an MIT-licensed Python package implementing a real-time (`< 25 ms` on pure CPU, `0 GB` VRAM) physical articulatory vocal tract synthesizer coupled with a four-stage evolutionary tonal language ladder and a closed-loop physical air-channel transmission and acoustic decoding simulator. Driven by a Rosenberg–Liljencrants–Fant (LF) glottal source [@fant1985four], physiological jitter and `6.5 Hz` hypothermia shiver modulation, and five time-varying formant resonators ($F_1$–$F_5$) with nasal and plosive coupling [@klatt1980software], Lishu-ProtoVoice translates discrete multi-agent symbols or explicit syllable-tone sequences (`55 / 35 / 214 / 51 / 5ʔ`) directly into waveforms, propagates them through distance attenuation, cave/valley impulse responses, and rain/wind noise, and decodes them back into symbols via an autocorrelation pitch-contour acoustic receiver.

# Statement of need

Three distinct research and engineering communities lack a lightweight, zero-GPU physical vocal synthesis engine:

1. **Multi-agent reinforcement learning (MARL) and emergent communication:** Emergent communication benchmarks typically transmit noise-free discrete integer tokens (`[5, 8, 2]`) across idealized channels [@lazaridou2020emergent]. Lishu-ProtoVoice enables researchers to ground discrete agent vocabularies in real physical acoustics transmitted over noisy, reverberant air channels and recovered by a physical decoder.
2. **Historical linguistics, phonetics, and acoustics education:** Demonstrating how vocal-tract length, glottal tension, coarticulation, and contour tones emerge as channel capacity expands from juvenile babble to tonal proto-languages requires interactive, parameterized physical models rather than black-box neural TTS checkpoints.
3. **Interactive simulations, edge robotics, and indie game engines:** Rendering expressive non-semantic multi-speaker vocalizations driven by continuous physiological states (age, sex timbre, fear tension, breathiness, cold shiver) requires sub-25 ms CPU synthesis with zero GPU VRAM contention.

# State of the field

Classical formant and articulatory synthesizers such as Klatt [@klatt1980software] and Praat [@boersma2001praat] laid the acoustic foundations of source-filter modeling, while modern neural voice conversion systems [@casanova2022yourtts] prioritize studio realism at high GPU cost. However, existing tools rarely unify real-time Python physical vocal-tract synthesis, continuous physiological state modulation, a structured multi-stage evolutionary bandwidth ladder (including five Sino-Tibetan contour/entering tones), procedural proto-glyph generation, and closed-loop physical channel decoding in a single MIT-licensed SDK with HTTP/WebSocket APIs.

# Software design and architecture

Lishu-ProtoVoice (`protovoice`) separates core CPU physical synthesis from optional studio-grade neural voice resynthesis:

- **`protovoice.vocal_tract`:** Implements `PhysiologyState` (age, sex timbre, tension, breathiness, shiver) and `ArticulatoryVocalTract` combining a Rosenberg–LF glottal waveform generator, $1/f$ vocal jitter, five coarticulated formant filters (`VOWEL_FORMANTS`, `CONSONANT_SPECS`), and five contour tone targets (`TONE_CONTOURS`).
- **`protovoice.evolution_channel`:** Defines the four-stage `EvolutionStage` ladder (`stage0_infant_babble`, `stage1_dual_slot`, `stage2_tribal_syllables`, `stage3_proto_sinospheric`), `EvolutionaryVocabCodec`, `PhysicalAirChannel` (distance air absorption, cave/valley reflections, rain/wind noise), and `AcousticReceiverDecoder` for closed-loop acoustic decoding.
- **`protovoice.pipeline`:** Exposes `ProtoVoiceEngine` and `SpeakerProfile` for single-call CPU synthesis (`speak_tokens`), multi-speaker 3D stereo dialogues, and closed-loop robustness benchmarking (`run_acoustic_closed_loop`), alongside an optional HTTP/WebSocket service and 4-tab interactive Studio UI.

# Verification and availability

Automated unit tests (`tests/test_protovoice.py`) and GitHub Actions CI verify sub-25 ms pure-CPU synthesis across all four evolutionary stages, continuous physiological parameter sensitivity, physical air-channel propagation, and closed-loop acoustic receiver decoding on every commit. Lishu-ProtoVoice 1.0 is freely available under the MIT License at `https://github.com/Lishu-Technologies/Lishu-ProtoVoice`.

# Acknowledgements

The author thanks the open-source acoustics, linguistics, and Python scientific computing communities.

# References
