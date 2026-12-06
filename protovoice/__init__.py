"""Lishu-ProtoVoice 1.0 — Evolutionary Articulatory Vocal Tract & Tonal Proto-Language Synthesizer.

Released by Lishu Technologies (Huaian Lishu Intelligent Technology Co., Ltd.) under the MIT License.
"""
from protovoice.vocal_tract import (
    ArticulatoryVocalTract,
    PhysiologyState,
    TONE_CONTOURS,
    VOWEL_FORMANTS,
    CONSONANT_SPECS,
)
from protovoice.evolution_channel import (
    AcousticReceiverDecoder,
    EvolutionStage,
    EvolutionaryVocabCodec,
    PhysicalAirChannel,
)
from protovoice.pipeline import ProtoVoiceEngine, SpeakerProfile

__version__ = "1.0.0"

__all__ = [
    "ArticulatoryVocalTract",
    "PhysiologyState",
    "TONE_CONTOURS",
    "VOWEL_FORMANTS",
    "CONSONANT_SPECS",
    "AcousticReceiverDecoder",
    "EvolutionStage",
    "EvolutionaryVocabCodec",
    "PhysicalAirChannel",
    "ProtoVoiceEngine",
    "SpeakerProfile",
]
