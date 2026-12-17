# Anomaly engine design

Code: `echo/scene/` (stream, fusion) and `echo/anomaly/`.
Status: all code is tested on synthetic inputs. Nothing has been measured on
real model output yet, because the trained model (Phase 4) does not exist.

## Flow

audio -> 4 s windows, 1 s overlap -> model per window -> merged timeline
(scene JSON) -> detectors give candidates -> score -> profile threshold -> alerts.

## Detectors

| Detector | Signals | Failure modes |
|---|---|---|
| deepfake (`deepfake.py`) | `spoof_score` from the model; `codec_jump`: how far the segment's channel features sit from its neighbours | A good clone through a phone codec looks like a codec jump from a clean neighbour. A real speaker on a bad line may score as spoof. |
| splice (`splice.py`) | `seam_score`: change in background noise, bandwidth, flatness and decay across each gap between segments | Sounds starting or stopping in a clean clip also change the background. Splices from the same channel and room are invisible. |
| speaker consistency (`speaker_consistency.py`) | `drift`: 1 minus similarity to the speaker's running centre, only for a returning speaker | Illness, shouting, or a bad microphone move the embedding. Two similar voices get merged by the clusterer, hiding a swap. |
| env mismatch (`env_mismatch.py`) | `clash_share`, `expected_missing`, from a small table (`configs/env_rules.yaml`, 7 settings) | Keywords can be wrong ("home" in a call centre script). The event tagger may miss or invent sounds. An LLM claim extractor is optional and falls back to keywords. |

Stress inconsistency is a stretch goal and is not built.

## Scoring

- Each candidate has a fixed signal order (`SIGNAL_ORDER` in `engine.py`).
- If a trained `LogisticFusion` exists for that alert type, it scores the signals. Otherwise a fixed rule is used (spoof score as is; drift x3; clash share; seam score).
- `PlattCalibrator` and `threshold_at_false_alarm` are there to calibrate on validation data.
- Profiles (`configs/profiles/`) hold one threshold per alert type. Defence is the most sensitive, enterprise the least. The numbers now are placeholders (0.35 / 0.5 / 0.7) until calibration on real validation output.

## What was measured

Only one real measurement exists. Splice seam features were fed to the logistic
fusion and tested on held-out scenes built with the fake TTS from Phase 2
(120 scenes, 80 for fitting, 40 for testing, seam level):

| Score | AUC |
|---|---|
| Fused (learned) | 0.656 |
| Plain size of the feature change | 0.579 |
| Best single feature (bandwidth) | 0.654 |

That is weak. A clean scene already changes background when a sound event
starts or stops, and the fake corpus has little acoustic variety. Real TTS
and the real event mix will behave differently. Treat 0.66 as a floor, not as
a result. Do not quote it in the report.

## Shortcut risk (from the plan)

The splice detector can learn artefacts of our own corpus builder. Before
trusting it: build test splices with different assembly settings (other
rooms, other noise levels, other codecs) than the ones used to fit it.

## Open items

- [ ] Calibrate fusion and thresholds on real validation scenes
- [ ] Precision / recall / F1 per attack type, seen vs held-out generators
- [ ] Splice localisation within 1 s on real scenes
- [ ] False-alarm rate per profile on clean clips
