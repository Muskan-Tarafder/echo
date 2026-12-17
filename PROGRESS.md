# PROGRESS: where are we?

Quick status board. One look should tell you what is done, what is not,
and what is next. The story of *how and why* lives in `LOG.md`.
The full spec lives in `plan.md`.

Legend: [x] done and tested here, [~] code done but not run on real data/GPU, [ ] not started

## Scope cut (deadline mode)

Agreed with you: **10 hours of generated audio, Hindi and English only.**
Tamil/Telugu, Urdu, Bangla, Mandarin are stretch. VoxCeleb, IEMOCAP and
AudioSet are skipped (slow approvals); ESC-50 covers sounds, CREMA-D covers
emotion. Held-out TTS systems are now IndicF5 and MMS-TTS (CosyVoice dropped).
`plan.md` is unchanged: read its 100+ hours and Tamil items as stretch.

## Phase map

| # | Phase | Status |
|---|---|---|
| 1 | Repo setup and public data foundation | IN PROGRESS (code done, real data pending) |
| 2 | Generated corpus and attack suite | IN PROGRESS (code done and tested on fake TTS; real corpus needs a GPU) |
| 3 | Baseline pipeline | IN PROGRESS (code done and tested with stubs; real run needs a GPU) |
| 4 | Multi-task model training | not started |
| 5 | Scene graph and anomaly engine | IN PROGRESS (code done, tested on synthetic input; needs Phase 4 model to measure) |
| 6 | Reasoning and explainability | IN PROGRESS (code done, tested with a scripted fake LLM; needs a real LLM review) |
| 7 | Serving and real-time | not started |
| 8 | Evaluation suite | not started |
| 9 | Showcase website | not started |
| 10 | Report, paper, packaging | not started |

## Phase 1 tasks

- [x] 1. Repo skeleton (layout, pyproject, ruff/black, pre-commit config, CI file)
- [~] 1b. README setup steps for Kaggle/Colab/local (local written; Kaggle/Colab untested)
- [x] 2. Common utilities: config, audio, seed, hub, llm (cache + 429 retry + fallback)
- [~] 3. Dataset downloaders (`scripts/download.py`, list in `configs/datasets.yaml`)
- [~] 4. Converters: esc50, crema_d, common_voice, asvspoof2019, voxceleb1, voxconverse
- [ ] 4b. Converters still missing: IndicVoices, Kathbath, MUCS, AMI, ESD, AudioSet, ASVspoof2021, In-the-Wild, MLAAD
- [x] 5. Unified dataloader with per-task masks (`echo/data/loader.py`)
- [~] 6. Dataset inventory (`docs/datasets.md`; hours blank until data is downloaded; some licenses marked "verify")
- [x] 7. Event label map (`configs/events.yaml`, 33 classes)

## Phase 1 acceptance criteria

- [x] `pytest` passes locally (25 tests). CI file written but not yet run on GitHub (not pushed)
- [x] Manifest lines validate against the Pydantic schema
- [~] Dataloader gives mixed-task batches with correct masks (tested on CPU with fake audio; not on a Kaggle T4)
- [x] `llm.py` survives a forced 429 and falls back to the next provider (unit test)
- [~] Inventory lists a license for every dataset (some say "verify")

## Phase 2 tasks

- [x] 1. Script generation from an LLM, strict JSON, dedupe, IDs (`echo/gen/scripts.py`)
- [x] 2. Voice bank with train/val/test pools, no overlap (`echo/gen/voices.py`)
- [~] 3. Speech synthesis: all four adapters written (Parler, XTTS, IndicF5, MMS), none run on a GPU yet
- [x] 4. Scene assembly: gaps, overlap, ground-truth segments (`echo/gen/assemble.py`)
- [~] 5. Acoustics: background at SNR, room, codecs (AMR/GSM need a full ffmpeg; emulated here)
- [x] 6. Attacks: clone, splice, env_mismatch, replay, all logged with exact spans
- [x] 7. Bona fide pool: real public speech mixed in as real speakers
- [x] 8. Build command: `scripts/build_corpus.py` (--hours --seed --attack-rate --langs)
- [ ] 9. Real corpus build: 10 hours, hi + en (needs GPU + Phase 1 data). Keep private until the ethics question is answered

## Phase 2 acceptance criteria

- [x] No voice ID or script ID in more than one split (test, on fake TTS)
- [x] Held-out generators only appear in test (test)
- [x] No TTS segment is bona fide (test + schema rule)
- [~] Labels line up with audio within 100 ms: checked automatically on fake audio; the 30-clip listen test on real TTS is still to do
- [x] Corpus build is reproducible from a seed (test: same seed gives byte-identical audio and manifests)

## Phase 3 tasks

- [~] 1. Baseline components: Silero VAD, Whisper, pyannote, emotion, events, AASIST (adapters written, never run)
- [x] 1b. Baseline anomaly rules: spoof threshold, no splice, keyword-vs-event env check
- [x] 2. Runner: manifest in, scene JSON out, resumes (`eval/runners/baseline.py`)
- [x] 3. Metrics: WER/CER, EER, DER, UA/WA, event F1/AP, span P/R/F1, RTF (basic versions, Phase 8 adds t-DCF and DET plots)
- [ ] 3b. First metrics pass on real test sets (needs GPU + data)
- [~] 4. `docs/baseline_report.md` written as a template with no numbers; failure analysis waits for the run

## Phase 3 acceptance criteria

- [ ] Baseline runs end to end on every test set without manual steps (only proven with stubs)
- [x] Output scene JSON validates against the schema (Pydantic, also rejects alerts citing missing segments)
- [ ] Baseline numbers exist for every task and language (none yet)

## Phase 5 tasks

- [x] 1. Streaming inference: 4 s windows, 1 s overlap, overlap averaging (`echo/scene/stream.py`)
- [x] 2. Temporal fusion: merge words, online speaker clustering, smoothing, scene JSON (`echo/scene/fusion.py`)
- [x] 3. Detectors: deepfake, splice, speaker consistency, env mismatch (`echo/anomaly/`); stress is stretch and skipped
- [~] 4. Score fusion: logistic fusion + Platt calibration + profiles written; not yet fitted on real validation data
- [x] 5. Alert builder: type, span, score, evidence signals, cited segments (`echo/anomaly/engine.py`)

## Phase 5 acceptance criteria

- [x] Scene JSON valid (schema rejects alerts that cite missing segments; tested)
- [~] Speaker IDs stable over a long stream: 300 turns, 3 speakers, under 2% swaps on synthetic embeddings; real embeddings not tested
- [ ] Precision / recall / F1 per attack type, seen and held-out (needs the model)
- [ ] Splice alerts within 1 s of the true boundary (needs real scenes)
- [ ] False-alarm rate per profile on clean clips (needs real scenes)

## Phase 6 tasks

- [x] 1. Prompt templates: summary, alert_explain, qa; strict JSON checked by Pydantic (`echo/reason/prompts/`, `schemas.py`)
- [x] 2. Grounding guard: bad citations, invented speakers, languages, sounds, numbers; one retry; then a template (`guard.py`)
- [~] 3. Providers: Groq, Gemini, OpenRouter through `llm.py`; offline config for a local Qwen server (`configs/llm_offline.yaml`); never run against a real LLM
- [~] 4. Saliency: occlusion maps as PNG, linked in the alert (Grad-CAM swapped for occlusion; see LOG)
- [~] 5. Grounding eval: sheet generator and reader written (`scripts/grounding_sheet.py`); the 100-alert manual review is not done

## Phase 6 acceptance criteria

- [x] 100% of outputs pass schema validation (after retry or fallback): the fallback always passes; tested on 100 random scenes
- [ ] Above 90% of sampled rationales fully grounded (needs a real LLM and a person)
- [x] Offline mode produces valid output with the network off (tested with a dead transport)
- [~] Saliency PNG for every deepfake and event alert (works in tests; not run on real scenes)

## Needs you (I cannot do these)

- Request access today: IEMOCAP, VoxCeleb, AudioSet, Hugging Face gated sets (Common Voice, IndicVoices)
- Put API keys in env vars: GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY
- Run the downloads + converters on Kaggle/Colab (big data, not on this laptop)
- Push to GitHub if you want CI to run

- Listen to Tamil/Telugu TTS samples early; drop to one language if poor
- Decide the clone-attack ethics question (see LOG.md, Phase 2, "Open question")

- Accept the pyannote model terms on Hugging Face and set `HF_TOKEN`
- Run the baseline on Kaggle (command is in `docs/baseline_report.md`)

## Kaggle run order (T4 notebook, internet on, HF_TOKEN secret set)

```
git clone https://github.com/Muskan-Tarafder/echo && cd echo
pip install -e ".[baseline,codec,hub]" TTS parler-tts
python scripts/download.py esc50
python scripts/download.py common_voice
python scripts/convert.py --dataset esc50 --root data/raw/esc50/ESC-50-master --out data/manifests/esc50.jsonl
python scripts/convert.py --dataset common_voice --root data/raw/common_voice/hi --lang hi --out data/manifests/cv_hi.jsonl
python scripts/build_corpus.py --hours 10 --n-scripts 600 --seed 0 \
  --real-manifests data/manifests/cv_hi.jsonl \
  --event-manifests data/manifests/esc50.jsonl
```
Paths for Common Voice depend on how the download lays out files: check with
`ls data/raw/common_voice` first and tell me what you see if the convert fails.

## Next up

On Kaggle: finish Phase 1 data, write IndicF5 + CosyVoice adapters, build the real corpus.
Then Phase 3 (baseline pipeline).

## Showcase site (preview)
- [x] Static site in `web/` with precomputed example scenes (builds clean)
- [ ] Look at it in a browser and fix layout
- [ ] Replace stand-in audio with real or TTS speech
- [ ] Deploy on Vercel (root directory `web`)
- [ ] Phase 7 server, Phase 8 evaluation: not done; the site does not use them
