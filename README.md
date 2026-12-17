# Echo

Secure cognitive audio intelligence for multilingual, code-switched Indic
audio, with deepfake and scene-anomaly detection.

- Spec: `plan.md`
- Status board: `PROGRESS.md`
- Plain-English build diary: `LOG.md`

## Setup

Local:
```
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

Kaggle / Colab (in a notebook cell):
```
!git clone <repo-url> echo && cd echo && pip install -e ".[hub]"
```
Add `HF_TOKEN` and the LLM keys (`GROQ_API_KEY`, `GEMINI_API_KEY`,
`OPENROUTER_API_KEY`) as notebook secrets.

## Data

```
python scripts/download.py esc50
python scripts/convert.py --dataset esc50 --root data/raw/esc50/ESC-50-master \
    --out data/manifests/esc50.jsonl
```
