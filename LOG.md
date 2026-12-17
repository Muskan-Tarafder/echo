# LOG: what happened, in plain words

Newest entry at the bottom. Each entry says what was built, why, and how to
try it yourself. Status checkboxes live in `PROGRESS.md`.

---

## Phase 1: Repo setup and data foundation

### The idea in one paragraph
Echo needs many different public datasets (speech, emotion, sounds, fake
voices). They all look different. So we do two things: (1) convert each one
into the same simple file format called a *manifest* (one JSON line per
audio clip), and (2) build one *dataloader* that can read all of them and
hand a model a mixed batch.

### What was built, piece by piece

| Piece | File | In plain words |
|---|---|---|
| Manifest format | `echo/data/schema.py` | The one shape every clip must have. Rejects bad data, e.g. a TTS voice marked "real". |
| Config loader | `echo/common/config.py` | Reads YAML files so nothing is hardcoded. |
| Audio tools | `echo/common/audio.py` | Load a file, make it 16 kHz mono, cut it into overlapping windows, random crop. |
| Seeds | `echo/common/seed.py` | Same seed gives same result every run. |
| HF Hub | `echo/common/hub.py` | Upload/download data and checkpoints to Hugging Face (free storage). Untested: needs a token. |
| LLM client | `echo/common/llm.py` | One client for Groq/Gemini/OpenRouter/local. Saves answers on disk, retries on rate limit (429), then tries the next provider. |
| Event classes | `configs/events.yaml` | 33 sound classes (siren, rain, ...) mapped from ESC-50 and AudioSet names. |
| Converters | `echo/data/convert/*.py` | One per dataset: turns its own layout into manifest lines. |
| Dataloader | `echo/data/loader.py` | Picks a task by weight, picks a clip that has labels for it, crops audio, returns audio + labels + a mask saying which tasks are labeled. |
| Scripts | `scripts/download.py`, `scripts/convert.py` | Command-line entry points. |

### Why the mask matters
Different datasets label different things. ESC-50 has sounds but no words.
CREMA-D has emotion but no transcript. The mask says "this clip has labels
for emotion but not for speech recognition", so the model's training loss
only counts tasks that really have labels.

### A bug the tests caught
A random 4-second crop can cut a sentence in half, which made the
transcript label wrong. For speech-recognition samples the loader now
crops on sentence boundaries instead, and if a crop would still cut text it
turns the ASR mask off rather than train on a broken label.

### Decisions I made (so nothing is secret)
- **Python 3.13 locally**, not 3.11: 3.11 is not installed here. Code targets 3.11+ and CI uses 3.11.
- **No torch yet.** The loader returns numpy arrays. Wrapping it for PyTorch happens in Phase 4 where it is needed. Keeps Phase 1 light and testable.
- **Splits are by speaker, not by clip**, using a hash of the speaker id, so the same voice never lands in train and test.
- **ESC-50 clips whose class is not in our 33 are skipped**, because labelling them "no events" would be false.
- **Downloaders only automate sources with a public URL or Hugging Face id.** Registration-gated sets print instructions instead. HF repo ids in `configs/datasets.yaml` are from memory: verify on first run.
- **Work is on branch `phase-1-foundation`**, not main.

### What is NOT done (honest list)
- Nothing was downloaded: datasets are huge; do it on Kaggle/Colab.
- 9 of the 15 datasets have no converter yet (see `PROGRESS.md`).
- Not run on a T4 and CI has not run on GitHub.
- Hours per dataset in `docs/datasets.md` are blank until data exists.

### Try it yourself
```
python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/python scripts/download.py esc50
.venv/bin/python scripts/convert.py --dataset esc50 \
    --root data/raw/esc50/ESC-50-master --out data/manifests/esc50.jsonl
```
