# Baseline report

Status: NOT RUN YET. The pipeline, runner and metrics are built and unit
tested with stub models. The real models need a GPU session, so there are no
baseline numbers in this file. Every number below must come from
`eval/report/baseline_results.json`. Do not type numbers in by hand.

## Pinned models

From `configs/baseline.yaml`:

| Part | Model |
|---|---|
| VAD | Silero VAD |
| ASR + language ID | openai/whisper-small (zero-shot) |
| Diarization | pyannote/speaker-diarization-3.1 |
| Emotion | superb/wav2vec2-base-superb-er (4 classes only) |
| Events | MIT/ast-finetuned-audioset-10-10-0.4593 (replaces BEATs/PANNs) |
| Spoof | AASIST pretrained (clovaai/aasist, trained on ASVspoof 2019 LA) |

After the first real run, add the exact package versions and model revision
hashes here (`pip freeze | grep -E "torch|transformers|whisper|pyannote|silero"`).

## How to run (Kaggle T4)

```
pip install -e ".[baseline,codec]"
git clone https://github.com/clovaai/aasist third_party/aasist
export HF_TOKEN=...   # accept the pyannote terms first
python -m eval.runners.baseline \
  --manifests data/manifests/generated_test.jsonl data/manifests/asvspoof2019_test.jsonl \
              data/manifests/common_voice_hi_test.jsonl \
  --split test
```

Runs resume: scenes already written to `eval/report/scenes/` are reused.

## What the baseline does and does not do

- Deepfake alert: AASIST spoof score above a fixed threshold (0.5).
- Splice: not detected at all, by design. Recall will be 0.
- Environment mismatch: keyword in the transcript against detected sounds.
- No speaker-consistency check, no codec awareness.

## Results

Fill from `baseline_results.json` after the run.

| Task | Public sets | Generated sets |
|---|---|---|
| ASR (WER / CER) per language | TBD | TBD |
| Language ID (exact / component) | TBD | TBD |
| Diarization (DER) | TBD | TBD |
| Emotion (UA / WA, shared 4 classes) | TBD | n/a |
| Events (micro F1) | TBD | TBD |
| Spoof (EER) | TBD | TBD, split seen / heldout |
| Anomalies (P / R / F1 per type) | n/a | TBD |
| Latency (RTF, p50, p95) | TBD | TBD |

## Failure analysis

To fill in with example clip IDs after the run. Where to look, from the
plan. These are things to check, not findings:

- Code-switched WER (generated/code_switch against public/hi)
- Indic spoofs: AASIST was trained on English only
- Codec audio: compare EER by `meta.codec`
- Overlapping speech: DER on clips with overlap
- Unseen generators: EER `generated/seen` against `generated/heldout`

## Known limits of this baseline

- Whisper labels each speech region with one language, so it cannot output `hi-en`. The `component` LID score gives it credit for naming either language in a code-switched segment.
- Emotion models differ in label sets. Only the shared labels are scored.
- Events are scored as clip-level sets (micro F1). mAP needs scores and comes in Phase 8.
