# PROGRESS: where are we?

Quick status board. One look should tell you what is done, what is not,
and what is next. The story of *how and why* lives in `LOG.md`.
The full spec lives in `plan.md`.

Legend: [x] done and tested here, [~] code done but not run on real data/GPU, [ ] not started

## Phase map

| # | Phase | Status |
|---|---|---|
| 1 | Repo setup and public data foundation | IN PROGRESS (code done, real data pending) |
| 2 | Generated corpus and attack suite | IN PROGRESS (code done and tested on fake TTS; real corpus needs a GPU) |
| 3 | Baseline pipeline | IN PROGRESS (code done and tested with stubs; real run needs a GPU) |
| 4 | Multi-task model training | not started |
| 5 | Scene graph and anomaly engine | not started |
| 6 | Reasoning and explainability | not started |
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
- [~] 3. Speech synthesis: Parler + XTTS adapters written but never run; IndicF5 + CosyVoice NOT written
- [x] 4. Scene assembly: gaps, overlap, ground-truth segments (`echo/gen/assemble.py`)
- [~] 5. Acoustics: background at SNR, room, codecs (AMR/GSM need a full ffmpeg; emulated here)
- [x] 6. Attacks: clone, splice, env_mismatch, replay, all logged with exact spans
- [x] 7. Bona fide pool: real public speech mixed in as real speakers
- [x] 8. Build command: `scripts/build_corpus.py` (--hours --seed --attack-rate --langs)
- [ ] 9. Real corpus build: 100+ hours, pushed to HF Hub (needs GPU + datasets from Phase 1)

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

## Needs you (I cannot do these)

- Request access today: IEMOCAP, VoxCeleb, AudioSet, Hugging Face gated sets (Common Voice, IndicVoices)
- Put API keys in env vars: GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY
- Run the downloads + converters on Kaggle/Colab (big data, not on this laptop)
- Push to GitHub if you want CI to run

- Listen to Tamil/Telugu TTS samples early; drop to one language if poor
- Decide the clone-attack ethics question (see LOG.md, Phase 2, "Open question")

- Accept the pyannote model terms on Hugging Face and set `HF_TOKEN`
- Run the baseline on Kaggle (command is in `docs/baseline_report.md`)

## Next up

On Kaggle: finish Phase 1 data, write IndicF5 + CosyVoice adapters, build the real corpus.
Then Phase 3 (baseline pipeline).
