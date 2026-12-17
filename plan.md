# Echo: Build Plan

Secure cognitive audio intelligence for multilingual, code-switched Indic audio, with deepfake and scene-anomaly detection.

---

## How to use this file

1. Each time, send **Section A (Project Context)** together with **one phase**.
2. Finish the phase. Check every item in its **Acceptance criteria**, then move to the next phase.
3. If a phase depends on earlier output, paste the relevant files or schemas along with it.

---

# Section A: Project Context (send with every phase)

## A1. What Echo is

Echo takes raw audio, live or from a file, and produces a structured, explainable view of the scene:

- who spoke, when, in which language, and what they said
- each speaker's emotion
- background sound events
- security anomalies: voice deepfakes, spliced audio, speaker inconsistency, environment mismatch

Every alert carries evidence: time spans, scores, supporting segments and a short rationale.

**Headline contribution:** multilingual deepfake and scene-anomaly detection for Indic code-switched audio, plus a generated Indic spoof benchmark with held-out generators.

## A2. Scope

| | MVP | Stretch |
|---|---|---|
| Languages | Hindi, English, Hindi-English code-switch, Tamil or Telugu | Urdu, Bangla, Mandarin |
| Tasks | ASR, language ID, diarization, emotion, audio events, anti-spoof | — |
| Anomalies | deepfake, splice, speaker inconsistency, environment mismatch | stress inconsistency |
| Model | shared encoders + task heads + LLM over scene JSON | end-to-end ALM (audio → projector → LLM) |

## A3. Hard constraints

- **Zero cost:** only free tiers and open-weight models.
- **No recorded audio:** all custom audio is generated. Real speech comes only from public datasets.
- **Compute:** a free 16 GB T4 (Kaggle or Colab). Sessions last up to 12h, so checkpoints go to the Hugging Face Hub and runs resume from them.
- **Bona fide rule:** TTS output is never labeled bona fide. The bona fide class for spoof detection comes only from real public speech.
- **Held-out generators:** at least two TTS/voice-cloning systems are used for testing only.
- **Honest reporting:** every metric is reported on real public test sets as well as on generated sets.

## A4. Coding rules

- Python 3.11, type hints, no code comments
- Short lines (max ~88 chars), small readable functions, no clever one-liners
- Config through YAML files; no hardcoded paths
- Fixed seeds everywhere; every script reproducible from a CLI
- Make minimal changes when editing existing files
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`)

## A5. Free stack

| Need | Choice |
|---|---|
| LLM, live reasoning | Groq free tier (OpenAI-compatible) |
| LLM, bulk generation | Google AI Studio Gemini free tier |
| LLM, backup | OpenRouter free models |
| LLM, offline | Qwen2.5-3B, 4-bit, run locally |
| GPU | Kaggle (primary), Colab free, Lightning AI free credits |
| TTS / cloning | Indic Parler-TTS, IndicF5, XTTS-v2, CosyVoice |
| Encoders | Whisper, WavLM / XLS-R, BEATs or CLAP |
| Diarization | pyannote |
| Anti-spoof baseline | AASIST |
| VAD | Silero VAD |
| Acoustics | pyroomacoustics, ffmpeg codecs |
| Storage | Hugging Face Hub (datasets + checkpoints) |
| Tracking | W&B free tier or MLflow |
| Frontend | Next.js + Tailwind + shadcn/ui, wavesurfer.js, Recharts, on Vercel Hobby |
| Backend | FastAPI; precomputed mode on a free HF CPU Space; live mode via Cloudflare Tunnel |

All LLM calls go through one OpenAI-compatible client so providers are swappable. Cache every LLM response on disk.

## A6. Repo layout

```
echo/
  configs/
  data/
    raw/
    manifests/
    generated/
  echo/
    common/
    data/
    gen/
    baseline/
    models/
    train/
    scene/
    anomaly/
    reason/
    serve/
  eval/
    scenarios/
    runners/
    metrics/
    report/
  web/
  scripts/
  tests/
  docs/
```

## A7. Shared schemas

### Manifest (one JSON line per clip)

```json
{
  "id": "gen_000123",
  "path": "data/generated/audio/gen_000123.wav",
  "source": "generated",
  "split": "train",
  "duration": 42.3,
  "sample_rate": 16000,
  "languages": ["hi", "en"],
  "segments": [
    {
      "start": 0.0,
      "end": 4.1,
      "speaker": "spk_07",
      "lang": "hi-en",
      "text": "...",
      "emotion": "neutral",
      "bona_fide": true,
      "generator": null
    }
  ],
  "events": [
    {"start": 3.0, "end": 9.5, "label": "traffic"}
  ],
  "attacks": [
    {
      "type": "clone",
      "start": 20.0,
      "end": 24.6,
      "target_speaker": "spk_07",
      "generator": "xtts_v2"
    }
  ],
  "meta": {
    "scenario": "field_report",
    "claimed_setting": "office",
    "codec": "amr_nb",
    "snr_db": 10,
    "room": "medium_reverb",
    "seed": 123
  }
}
```

Rules:
- `segments`, `events` and `attacks` are optional per source.
- A task's loss is computed only on clips that have labels for it.
- `split` is assigned by voice and script, never by clip.

### Scene JSON (Echo output per clip or stream)

```json
{
  "clip_id": "gen_000123",
  "segments": [
    {
      "t": [12.4, 16.1],
      "speaker": "S2",
      "lang": "hi-en",
      "text": "...",
      "emotion": "stressed",
      "events": ["traffic", "siren"],
      "spoof_score": 0.91,
      "speaker_sim": 0.42
    }
  ],
  "alerts": [
    {
      "id": "a1",
      "type": "deepfake",
      "t": [12.4, 16.1],
      "score": 0.91,
      "evidence": {
        "segments": [3],
        "signals": {"spoof_score": 0.91, "codec_jump": 0.3},
        "saliency": "saliency/gen_000123_a1.png"
      },
      "rationale": "..."
    }
  ],
  "latency_ms": 2140
}
```

### results.json (eval output, read by the website)

```json
{
  "version": "v1",
  "generated_at": "2027-03-01T10:00:00Z",
  "headline": {
    "wer_rel_drop_codeswitch": 0.21,
    "spoof_eer_indic": 0.048,
    "attack_detection_rate": 0.93,
    "rtf": 0.31
  },
  "packs": [
    {
      "name": "deepfake_gauntlet",
      "metrics": [
        {
          "name": "eer",
          "baseline": 0.142,
          "echo": 0.048,
          "better": "lower",
          "split": "heldout_generators"
        }
      ],
      "plots": ["plots/deepfake_det.png"],
      "caught_vs_missed": [
        {
          "clip_id": "gen_000981",
          "audio": "clips/gen_000981.wav",
          "baseline_flag": false,
          "echo_flag": true,
          "note": "unseen generator, AMR codec"
        }
      ]
    }
  ]
}
```

## A8. Phase map

| # | Phase | Weeks |
|---|---|---|
| 1 | Repo setup and public data foundation | 1–2 |
| 2 | Generated corpus and attack suite | 3–4 |
| 3 | Baseline pipeline | 5 |
| 4 | Multi-task model training | 6–9 |
| 5 | Scene graph and anomaly engine | 10–11 |
| 6 | Reasoning and explainability | 12 |
| 7 | Serving and real-time | 13 |
| 8 | Evaluation suite | 14 |
| 9 | Showcase website | 13–15 |
| 10 | Report, paper and final packaging | 16 |

---

# Phase 1: Repo Setup and Public Data Foundation

**Weeks:** 1–2
**Depends on:** nothing

## Goal

Set up the repo and the shared code. Collect the public datasets and convert all of them into the manifest schema behind one dataloader.

## Tasks

1. **Repo skeleton**
   - Create the layout from A6
   - `pyproject.toml` (uv or poetry), `ruff` and `black` config, `pre-commit`
   - `README.md` with setup steps for Kaggle, Colab and local
   - GitHub Actions: lint + unit tests on push

2. **Common utilities** (`echo/common/`)
   - `config.py`: load YAML configs into typed dataclasses or Pydantic models
   - `audio.py`: load, resample to 16 kHz mono, normalize, chunk with overlap
   - `seed.py`: set global seeds
   - `hub.py`: push/pull datasets and checkpoints to the Hugging Face Hub
   - `llm.py`: one OpenAI-compatible client
     - providers: Groq, Gemini, OpenRouter, local
     - disk cache keyed by prompt hash
     - retry with backoff on 429
     - provider fallback order set in config

3. **Dataset downloaders** (`scripts/download_*.py`). One script per source; each skips files already present.

   | Task | Datasets |
   |---|---|
   | ASR / LID | IndicVoices, Kathbath, Common Voice (hi, ta, te, en) |
   | Code-switch | MUCS 2021 (hi-en) |
   | Diarization | VoxConverse, AMI |
   | Speaker | VoxCeleb1 |
   | Emotion | CREMA-D, ESD (IEMOCAP only if access is granted) |
   | Events | ESC-50, AudioSet subset |
   | Spoof | ASVspoof 2019 LA, ASVspoof 2021, In-the-Wild, MLAAD |

4. **Converters** (`echo/data/convert/`): one module per dataset, each writing manifest JSONL.

5. **Unified dataloader** (`echo/data/loader.py`)
   - Reads multiple manifests
   - Samples task by task with configurable weights
   - Returns audio plus a label dict, plus a mask showing which tasks are labeled
   - Random crops for long clips

6. **Dataset inventory** (`docs/datasets.md`): source, license, hours, languages, tasks, splits used.

7. **Event label map** (`configs/events.yaml`): about 30 security-relevant classes mapped from AudioSet/ESC-50, e.g.:
   - traffic, siren, gunshot-like impulse, crowd, keyboard, office hum
   - vehicle engine, rain, wind, footsteps, door, alarm, phone ring
   - radio static, machinery, animals, music, TV/background speech

## Deliverables

- Working repo with CI
- `data/manifests/*.jsonl` for every downloaded dataset
- `echo/data/loader.py` with tests
- `docs/datasets.md`
- `echo/common/llm.py` with caching and fallback

## Acceptance criteria

- [ ] `pytest` passes; CI is green
- [ ] Every manifest line validates against the schema (Pydantic model in `echo/data/schema.py`)
- [ ] The dataloader yields mixed-task batches with correct masks on a Kaggle T4
- [ ] `llm.py` survives a forced 429 and falls back to the next provider
- [ ] The inventory lists the license for every dataset

## Pitfalls

- Some datasets need registration (IEMOCAP, VoxCeleb, AudioSet). Start access requests on day 1.
- Kaggle working disk is limited. Store processed audio as 16 kHz FLAC on the HF Hub and stream it.

---

# Phase 2: Generated Corpus and Attack Suite

**Weeks:** 3–4
**Depends on:** Phase 1 (`llm.py`, audio utils, manifest schema)

## Goal

Generate a labeled, multi-speaker, code-switched corpus with realistic acoustics, plus attack variants, with no recording at all.

## Tasks

1. **Script generation** (`echo/gen/scripts.py`)
   - The Gemini free tier generates dialogues as strict JSON: speakers, turns, language per turn, emotion per turn, setting
   - Scenarios (`configs/gen/scenarios.yaml`):
     - defence radio check-in
     - field report
     - help-desk call
     - enterprise meeting
     - emergency call
     - casual phone call
   - Language mixes: hi, en, hi-en, ta or te, ta-en or te-en
   - 2–5 speakers per dialogue, 6–30 turns
   - Validate the JSON, dedupe, and assign script IDs

2. **Voice bank** (`echo/gen/voices.py`)
   - Build a pool of distinct synthetic voices per TTS system
   - Record voice ID, generator, language and gender in `voices.jsonl`
   - Split voices into train/val/test pools, with no overlap between them

3. **Speech synthesis** (`echo/gen/tts.py`)
   - Adapters: Indic Parler-TTS, IndicF5, XTTS-v2, CosyVoice
   - Emotion comes from style prompts where the model supports it
   - Code-switched turns are synthesized as one utterance, or as chunks per language and crossfaded
   - Mark generators `train` or `heldout` in `configs/gen/generators.yaml`; at least two are held out

4. **Scene assembly** (`echo/gen/assemble.py`)
   - Place turns on a timeline, with configurable gaps and overlap probability
   - Write ground-truth segments directly from the timeline

5. **Acoustic augmentation** (`echo/gen/acoustics.py`)
   - Background events from ESC-50/AudioSet at SNR 0–20 dB, logged as `events`
   - Room impulse responses from pyroomacoustics
   - Codecs via ffmpeg: AMR-NB, GSM, Opus low bitrate, MP3 low bitrate, radio band-pass
   - `meta.claimed_setting` comes from the script; the actual background may differ

6. **Attack generation** (`echo/gen/attacks.py`). For a chosen share of scenes, create variants:

   | Attack | How |
   |---|---|
   | `clone` | Replace one speaker's turn with a cloned voice of that speaker from a different generator |
   | `splice` | Insert a segment taken from another scene or session, with a mismatched room/noise floor |
   | `env_mismatch` | The script claims setting X; the background is set to a clashing setting Y |
   | `replay` (optional) | Pass a segment through an extra codec and room chain |

   Log every attack in `attacks` with exact time spans.

7. **Bona fide pool**
   - Real speech clips (Common Voice, IndicVoices, VoxCeleb) mixed into scenes as real turns, marked `bona_fide: true`
   - All TTS turns are `bona_fide: false` for the spoof task; they are still valid for ASR, diarization and event tasks

8. **Build CLI** (`scripts/build_corpus.py`)
   - `--hours`, `--seed`, `--attack-rate`, `--langs`
   - Writes audio + `data/manifests/generated_*.jsonl`
   - Writes a corpus card (`docs/corpus_card.md`) with stats

## Deliverables

- Generated corpus v1: 100+ hours, train/val/test by voice and script
- Attack suite v1: clone, splice and env_mismatch test sets, each split into seen-generator and held-out-generator subsets
- `docs/corpus_card.md`: hours per language, speakers, scenarios, attack counts, generators
- Corpus pushed to the HF Hub

## Acceptance criteria

- [ ] No voice ID or script ID appears in more than one split
- [ ] Held-out generators appear only in test
- [ ] No TTS segment is marked `bona_fide: true`
- [ ] A random sample of 30 clips spot-checked: labels line up with audio within 100 ms
- [ ] Corpus build is reproducible from a seed

## Pitfalls

- Free LLM quotas: generate scripts in batches and cache everything.
- Tamil/Telugu TTS quality varies. Listen early; drop to one language if quality is poor.
- Crossfades at code-switch points can create artifacts that make spoofs trivially easy to detect. Randomize the crossfade and apply the same processing to real turns too.

---

# Phase 3: Baseline Pipeline

**Weeks:** 5
**Depends on:** Phases 1–2

## Goal

Build an off-the-shelf pipeline and record baseline numbers. Everything later is measured against it.

## Tasks

1. **Baseline components** (`echo/baseline/`)
   - VAD: Silero
   - ASR + LID: Whisper (zero-shot)
   - Diarization: pyannote pretrained pipeline
   - Emotion: pretrained SER model (WavLM or wav2vec2-based) from the HF Hub
   - Events: pretrained BEATs or PANNs, mapped to `configs/events.yaml`
   - Spoof: pretrained AASIST
   - Anomalies:
     - spoof threshold for deepfakes
     - no splice detection
     - simple keyword vs. event rule for env mismatch

2. **Baseline runner** (`eval/runners/baseline.py`): manifest in → scene JSON out, per clip.

3. **First metrics pass**: run the metrics functions (stubbed in `eval/metrics/` now, completed in Phase 8) on the public test sets and the generated test sets.

4. **Failure analysis** (`docs/baseline_report.md`): where the baseline breaks (code-switch WER, Indic spoofs, codec audio, overlap, unseen generators), with example clip IDs.

## Deliverables

- `eval/runners/baseline.py`
- `eval/report/baseline_results.json`
- `docs/baseline_report.md`

## Acceptance criteria

- [ ] Baseline runs end to end on every test set without manual steps
- [ ] Output scene JSON validates against the schema
- [ ] Baseline numbers exist for every task and language

## Pitfalls

- Pin model versions and record them in `docs/baseline_report.md`.
- pyannote needs an HF token and accepted model terms.

---

# Phase 4: Multi-Task Model Training

**Weeks:** 6–9
**Depends on:** Phases 1–3

## Goal

Train Echo's shared-encoder model with task heads to beat the baseline, within T4 limits.

## Architecture (`echo/models/`)

```
input 16 kHz audio, 4s windows, 1s overlap
  content encoder   Whisper encoder (small/medium for real-time; large-v3 if it fits)
  acoustic encoder  WavLM-base+ or XLS-R-300M, weighted-layer sum
  event encoder     BEATs or CLAP audio tower
heads
  asr_lid     Whisper decoder + LoRA; frame-level LID head on content encoder
  speaker     attentive stats pooling → 192-d embedding (AAM-softmax)
  emotion     weighted layers → attentive pooling → MLP
  events      frame-level multi-label head (sigmoid)
  spoof       AASIST-style graph head on acoustic encoder features
```

## Tasks

1. **Model code**
   - `encoders.py`, `heads.py`, `echo_model.py`
   - Encoders frozen by default; config flags to unfreeze the top N layers
   - LoRA via `peft`

2. **Losses** (`echo/train/losses.py`)
   - CE for ASR tokens, LID, emotion
   - BCE for events
   - AAM-softmax for speaker
   - Weighted CE or OC-softmax for spoof
   - Each loss masked by the task labels present in the batch

3. **Training loop** (`echo/train/trainer.py`)
   - Mixed precision (fp16 on T4), gradient accumulation, gradient checkpointing
   - Task-by-task sampling weights from config
   - Saves a checkpoint to the HF Hub every N steps and resumes automatically
   - W&B or MLflow logging

4. **Stage 1:** train each head on its own with the encoders frozen. Save each head's weights.

5. **Stage 2:** joint fine-tuning
   - Load stage-1 heads
   - Unfreeze the top layers of the acoustic encoder, plus LoRA on the content encoder
   - Tune sampling weights on validation

6. **Spoof robustness**
   - Codec and RIR augmentation during training
   - RawBoost-style augmentation
   - Validate on held-out generators only for model selection

7. **Ablations** (`configs/ablations/`)
   - Single-task heads vs. multi-task
   - With vs. without generated data
   - With vs. without codec augmentation

## Deliverables

- Checkpoints on the HF Hub: stage-1 heads, stage-2 joint model
- `docs/training_log.md`: configs, runs, best checkpoints, GPU hours used
- Ablation table

## Acceptance criteria

- [ ] At least 15% relative WER drop on code-switched test vs. zero-shot Whisper
- [ ] Spoof EER lower than the AASIST baseline on the Indic generated test set and on held-out generators
- [ ] Multi-task model within 1 point of, or better than, single-task models on most tasks
- [ ] Forward pass for one 4s window fits the real-time budget on a T4 (target RTF < 0.5 for the full pipeline later)
- [ ] Training resumes cleanly after a forced session kill

## Pitfalls

- Whisper-large-v3 plus WavLM plus BEATs may not fit in 16 GB with training. Default to Whisper-small/medium and WavLM-base+.
- Spoof models overfit to the generators they've seen. Select models only by held-out generator EER.
- Tasks pull the shared encoder in different directions. If one task drops after joint training, lower its weight or detach its head's gradient from the encoder.

---

# Phase 5: Scene Graph and Anomaly Engine

**Weeks:** 10–11
**Depends on:** Phase 4 checkpoints

## Goal

Turn per-window model outputs into a clean timeline, then detect and score anomalies.

## Tasks

1. **Streaming inference** (`echo/scene/stream.py`)
   - VAD → 4s windows with 1s overlap → model → per-window outputs
   - Overlap handling: average frame-level outputs in the overlap zones

2. **Temporal fusion** (`echo/scene/fusion.py`)
   - Merge ASR across windows (dedupe overlap text by timestamp alignment)
   - Online speaker clustering on embeddings, keeping IDs stable across the stream
   - Smooth LID, emotion and event outputs over time (median filter / HMM)
   - Emit scene JSON (A7)

3. **Anomaly detectors** (`echo/anomaly/`)

   | Detector | Signals |
   |---|---|
   | `deepfake.py` | spoof score per segment; codec/channel jump vs. neighboring segments |
   | `splice.py` | sudden changes in noise floor, reverb estimate, codec fingerprint and spectral statistics at segment boundaries |
   | `speaker_consistency.py` | embedding drift for the same diarized speaker; low similarity to that speaker's earlier segments |
   | `env_mismatch.py` | settings claimed in the transcript (keyword + LLM extraction) vs. detected events; a mapping table in `configs/env_rules.yaml` |
   | `stress.py` (stretch) | emotion/prosody vs. text sentiment; deviation from the speaker's baseline |

4. **Score fusion** (`echo/anomaly/fusion.py`)
   - Calibrate each detector's score (Platt or isotonic on validation)
   - Logistic fusion per alert type
   - Thresholds per profile in `configs/profiles/{defence,government,enterprise}.yaml`

5. **Alert builder**: each alert gets a type, time span, score, evidence signals and the segment indices behind it.

## Deliverables

- `echo/scene/` and `echo/anomaly/` modules
- Calibrated thresholds per profile
- `docs/anomaly_design.md`: each detector, its signals and their failure modes

## Acceptance criteria

- [ ] Scene JSON valid for every test clip
- [ ] Speaker IDs stable across a 5-minute stream (no ID swaps on the generated test set above a set rate)
- [ ] Precision/recall/F1 reported for each attack type, on seen and held-out generators
- [ ] Splice alerts localized within ±1s of the true boundary for most detections
- [ ] False-alarm rate per profile on clean clips is documented

## Pitfalls

- The splice detector can learn shortcuts from your own generation pipeline. Vary the assembly settings and test on splices built with different settings.
- The env-mismatch rules table must be small and explainable. Don't let it grow into hundreds of rules.

---

# Phase 6: Reasoning and Explainability

**Weeks:** 12
**Depends on:** Phase 5 scene JSON

## Goal

Turn scene JSON into readable intelligence, and give every alert evidence that can be verified.

## Tasks

1. **Prompt templates** (`echo/reason/prompts/`)
   - `summary`: scene → 3–5 line situation summary
   - `alert_explain`: one alert + its evidence segments → short rationale
   - `qa`: scene + user question → answer that cites segment indices
   - All outputs are strict JSON validated with Pydantic, and must cite segment indices

2. **Grounding guard** (`echo/reason/guard.py`)
   - Reject outputs that cite segment indices that don't exist
   - Reject outputs that mention speakers, languages, events or numbers not in the scene
   - On rejection, retry once with the error message; then fall back to a template rationale

3. **Providers**
   - Groq for the live path, Gemini as backup, through `llm.py`
   - Offline mode: Qwen2.5-3B, 4-bit, run locally (optional QLoRA on Kaggle using scene → explanation pairs)

4. **Saliency** (`echo/reason/saliency.py`)
   - Grad-CAM over the spectrogram input for the spoof and events heads
   - Saves a PNG per alert, linked in `evidence.saliency`

5. **Grounding eval**: on 100 sampled alerts, check by hand whether each rationale is fully supported by the scene JSON.

## Deliverables

- `echo/reason/` module with providers, prompts, guard and saliency
- `docs/explainability.md`, with example alerts and rationales
- Grounding eval sheet

## Acceptance criteria

- [ ] 100% of LLM outputs pass schema validation (after retry or fallback)
- [ ] Above 90% of sampled rationales judged fully grounded
- [ ] Offline mode produces valid output with the network off
- [ ] Saliency PNG produced for every deepfake and event-based alert

## Pitfalls

- Free-tier limits: cache by scene hash and run reasoning only on alerts and summaries, not every segment.
- Only generated or public data is ever sent to free cloud LLMs.

---

# Phase 7: Serving and Real-Time

**Weeks:** 13
**Depends on:** Phases 4–6

## Goal

Real-time serving on a free T4, plus a precomputed mode that works anywhere.

## Tasks

1. **Export** (`scripts/export.py`)
   - ONNX export of the encoders and heads
   - INT8 quantization (ONNX Runtime or TensorRT)
   - Accuracy comparison: fp16 vs. INT8 on validation

2. **API** (`echo/serve/app.py`, FastAPI)
   - `POST /analyze`: upload a file → scene JSON
   - `WS /stream`: send audio chunks → receive incremental segments and alerts
   - `GET /samples`, `GET /samples/{id}`: precomputed demo clips + scene JSON
   - `GET /results`: serves `results.json`
   - `POST /attack`: apply an attack type to a sample clip (Phase 2 attack code) and return the attacked audio + its scene
   - Env flag `ECHO_MODE=live|precomputed`

3. **Security basics**
   - API key auth, role-based access (viewer/analyst/admin)
   - Encryption at rest for stored audio and scenes
   - An audit log of every request

4. **Packaging**
   - Dockerfile (GPU) and Dockerfile.cpu (precomputed)
   - Launch scripts for Kaggle/Colab with a Cloudflare Tunnel
   - HF Space config for precomputed mode

5. **Benchmark** (`scripts/bench.py`): RTF, p50/p95 latency per window, GPU memory, throughput with 1/2/4 streams.

## Deliverables

- Exported INT8 models on the HF Hub
- Running FastAPI service in both modes
- `docs/serving.md`, `docs/benchmarks.md`

## Acceptance criteria

- [ ] RTF < 0.5 and < 3s end-to-end per window on a T4
- [ ] INT8 accuracy drop documented and within agreed limits
- [ ] Precomputed mode runs on CPU only
- [ ] The stream endpoint holds a 5-minute session without memory growth

---

# Phase 8: Evaluation Suite

**Weeks:** 14
**Depends on:** Phases 3–7

## Goal

A benchmark harness that runs baseline vs. Echo on scenario packs and writes `results.json` for the website. It exists to show results to people, not just to test code.

## Tasks

1. **Metrics** (`eval/metrics/`)
   - `wer.py`: WER/CER per language and on code-switched speech
   - `der.py`: DER with overlap
   - `eer.py`: EER, min t-DCF, DET curve points
   - `classification.py`: emotion UA/WA, confusion matrix
   - `events.py`: mAP
   - `anomaly.py`: precision/recall/F1 per attack type, localization error
   - `latency.py`: RTF, p50/p95

2. **Scenario packs** (`eval/scenarios/*.yaml`)

   | Pack | Content | Main metrics |
   |---|---|---|
   | `multilingual` | real public + generated, per language | WER/CER, LID acc |
   | `crowded_room` | 3–5 speakers, overlap, noise | DER |
   | `deepfake_gauntlet` | clones, seen vs. held-out generators, codecs | EER, min t-DCF, detection rate |
   | `splice_attack` | spliced scenes | F1, localization error |
   | `env_mismatch` | claimed vs. actual setting | F1 |
   | `degraded_channel` | AMR/GSM/Opus/radio, low SNR | WER, EER |
   | `realtime` | 5-min streams | RTF, latency |

3. **Runners**: `eval/runners/baseline.py` (Phase 3) and `eval/runners/echo.py`, both writing scene JSON per clip.

4. **Report builder** (`eval/report/build.py`)
   - Computes all metrics, writes `results.json` (A7)
   - Plots: DET curves, confusion matrices, per-language bars, latency histograms
   - Picks the "caught vs. missed" clips: attacks Echo flagged and the baseline missed, plus a few honest failures
   - Copies the selected clips and saliency PNGs into `eval/report/assets/`

5. **One command**: `python -m eval.run_all --profile defence` runs everything and builds the report.

## Deliverables

- `eval/` complete
- `eval/report/results.json` + assets
- `docs/results.md`: a short write-up of the numbers

## Acceptance criteria

- [ ] One command reproduces all results from checkpoints
- [ ] Every metric has baseline and Echo values, with relative change
- [ ] Results reported on real public test sets and on generated sets, labeled separately
- [ ] The caught-vs-missed list includes some Echo failures, not only wins

---

# Phase 9: Showcase Website

**Weeks:** 13–15 (alongside Phases 7–8; uses mock `results.json` until Phase 8 lands)
**Depends on:** API from Phase 7, `results.json` from Phase 8

## Goal

A polished website that makes Echo's effectiveness obvious in under a minute and still works without a GPU.

## Stack

- Next.js (App Router) + TypeScript
- Tailwind + shadcn/ui
- wavesurfer.js (waveform, regions, speaker lanes)
- Recharts (charts)
- Framer Motion (subtle transitions)
- Data: FastAPI in live mode; static `results.json` and sample files in precomputed mode
- Deployed on Vercel Hobby

## Design direction

- Dark, "operations console" feel; one accent color for alerts and one for "verified"
- Big numbers, few words
- Every claim on the page links to the clip or chart that proves it

## Pages

1. **Home** (`/`)
   - Hero: "Echo hears what's real."
   - Animated headline numbers from `results.json`: code-switch WER drop, Indic spoof EER, attack detection rate, RTF
   - 20-second autoplay demo: a clip plays, a deepfake alert pops up with evidence
   - Architecture diagram, animated in steps

2. **Live Console** (`/console`)
   - Upload audio or pick a sample
   - Waveform with colored speaker lanes and alert regions
   - Live transcript with language tags (hi / en / hi-en / ta)
   - Event chips on the timeline
   - Alert feed: type, score, time span, saliency image, LLM rationale, "jump to segment"
   - Scene summary card
   - Profile switcher (defence / government / enterprise) changes thresholds

3. **Attack Lab** (`/attack-lab`)
   - Pick a clean scene
   - Pick an attack: voice clone, splice, background swap
   - Two players side by side: original vs. attacked
   - Run Echo on both: the clean one stays green, the attacked one lights up with a localized alert
   - Shows the baseline result next to Echo's ("baseline: missed / Echo: caught")

4. **Benchmarks** (`/benchmarks`)
   - Tabs per scenario pack
   - Baseline vs. Echo bar charts with relative improvement
   - DET curves for spoofing (seen vs. held-out generators)
   - Per-language WER chart
   - Latency histogram
   - Caught-vs-missed gallery with audio players and notes
   - Toggle: real public sets / generated sets

5. **Dataset** (`/dataset`)
   - Corpus stats: hours, languages, speakers, scenarios, attack counts, generators
   - Browse scenarios and play samples with ground-truth labels drawn on the waveform

6. **About** (`/about`): method, team, report/paper links, ethics note (generated voices only, no real interception data).

## Tasks

1. Scaffold Next.js app in `web/`, set up theme and layout
2. Typed client for the API and for static `results.json`
3. Build pages in order: Home → Benchmarks → Attack Lab → Console → Dataset → About
4. Mock data (`web/mock/`) matching A7 schemas so the UI is built before Phase 8 finishes
5. Precomputed mode: build-time import of `results.json` and sample assets
6. Performance: lazy-load audio and charts; Lighthouse ≥ 90
7. Deploy to Vercel; set the live API URL as an env var

## Deliverables

- `web/` app deployed on Vercel
- Works fully in precomputed mode; live mode when the tunnel is up

## Acceptance criteria

- [ ] A first-time visitor sees the headline results and one caught deepfake within 30 seconds
- [ ] Attack Lab works end to end on at least 5 sample scenes per attack type
- [ ] Every number on the site comes from `results.json`, with nothing hardcoded
- [ ] Mobile layout is usable
- [ ] Site works with the live API down

---

# Phase 10: Report, Paper and Final Packaging

**Weeks:** 16
**Depends on:** everything

## Goal

Package Echo for review, demo and submission.

## Tasks

1. **Project report** (`docs/report/`)
   - Problem, related work, architecture, data generation, training, anomaly engine, reasoning, evaluation, limitations, ethics
2. **Paper draft**
   - Contributions:
     - the Indic code-switched spoof benchmark with held-out generators
     - multi-signal scene-anomaly fusion
     - results on real public sets and generated sets
3. **Demo video:** 2–3 minutes covering Home → Attack Lab → Console → Benchmarks
4. **Live demo script** with a fallback path in precomputed mode
5. **Release**
   - Tag `v1.0`
   - Model cards and dataset card on the HF Hub
   - README with a quickstart, plus a website link and video link
6. **Ethics and data note**
   - Synthetic voices only
   - No real interception data
   - Dataset licenses respected
   - Intended use and misuse risks

## Deliverables

- Report PDF, paper draft, demo video, slides
- Tagged release, HF model and dataset cards

## Acceptance criteria

- [ ] A fresh clone reproduces the results with the documented commands
- [ ] Every number in the report and paper matches `results.json`
- [ ] Limitations section states openly how much relies on synthetic data and the risk of overfitting to generators

---

# Section B: Team Split (4 people)

| Member | Owns |
|---|---|
| 1 | ASR + LID, TTS generation pipeline (Phase 2 speech), code-switch metrics |
| 2 | Speaker/diarization, spoof head, attack generation, deepfake/splice detectors |
| 3 | Events/emotion, scene fusion, env-mismatch, eval suite |
| 4 | LLM reasoning + guard, FastAPI serving, website |

---

# Section C: Risks

| Risk | Fix |
|---|---|
| Synthetic-only bias | Always report on real public sets; bona fide comes only from real speech |
| Spoof overfits to seen generators | Held-out generators; select models on held-out EER |
| Generation artifacts become shortcuts | Randomize assembly; process real turns the same way |
| T4 memory limits | Smaller encoders, frozen backbones, LoRA, gradient checkpointing |
| Kaggle 12h sessions | Checkpoint to HF Hub, auto-resume |
| Free LLM limits | Cache, batch, fallback providers, offline model |
| Free tier privacy | Send only generated or public data to cloud LLMs |
| Live demo failure | Precomputed mode as the default fallback |
| Scope creep | Stress detection, extra languages and end-to-end ALM stay stretch goals |
