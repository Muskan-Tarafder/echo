# PROGRESS: where are we?

Quick status board. One look should tell you what is done, what is not,
and what is next. The story of *how and why* lives in `LOG.md`.
The full spec lives in `plan.md`.

Legend: [x] done and tested here, [~] code done but not run on real data/GPU, [ ] not started

## Phase map

| # | Phase | Status |
|---|---|---|
| 1 | Repo setup and public data foundation | IN PROGRESS (code done, real data pending) |
| 2 | Generated corpus and attack suite | not started |
| 3 | Baseline pipeline | not started |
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

## Needs you (I cannot do these)

- Request access today: IEMOCAP, VoxCeleb, AudioSet, Hugging Face gated sets (Common Voice, IndicVoices)
- Put API keys in env vars: GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY
- Run the downloads + converters on Kaggle/Colab (big data, not on this laptop)
- Push to GitHub if you want CI to run

## Next up

Finish Phase 1 on real data, then Phase 2 (generated corpus).
