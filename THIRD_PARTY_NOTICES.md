# Third-party runtime notices

The lock file is authoritative for the exact model revisions used by saved projects.

| Component | Intended license | Purpose |
|---|---|---|
| MLX-Audio | MIT | Apple-Silicon speech model inference |
| MLX-LM | MIT | Qwen translation inference |
| MLX Whisper | MIT | Speech recognition |
| Qwen3 / Qwen3-TTS weights | Apache-2.0 | Translation and donor performance |
| Chatterbox code and weights | MIT | Direct TTS and voice conversion |
| Silero VAD | MIT | Speech segmentation and speech-mask confidence |
| torchcrepe | MIT | Confidence-aware pitch extraction |
| 3D-Speaker models | Apache-2.0 | Speaker verification and leakage checks |
| MOSS-TTS v1.5 models | Apache-2.0 | Experimental direct synthesis |
| DeepFilterNet | MIT | Assisted reference cleanup |
| FFmpeg | Build-dependent LGPL/GPL | Media, timing, mixing, muxing |
| Optional pyannote Community-1 model | CC-BY-4.0 | Assisted offline diarization |
| Optional TranslateGemma 12B model | Gemma terms | Literal translation candidate |
| Optional COMETKiwi/XCOMET models | CC-BY-NC-SA-4.0 | Translation evaluation |
| Optional SAM-Audio model | Model-specific terms | Assisted source separation |

Terms-governed components are separate packs. They cannot run until their exact
manifest terms digest has an immutable local acceptance record. The application
does not include or recommend Seed-VC.

Chatterbox embeds an imperceptible watermark. `RenderAttempt.watermark_present` and every export manifest disclose it.

These software licenses do not grant copyright, publicity, performance, biometric, contractual, or synthetic-voice rights. Users are responsible for source-media rights and actor consent.
