# Echo

**You can no longer trust a voice on a phone call. Echo reads Hindi and English
calls and tells you which parts to doubt, and why.**

## Why this matters

- **Voices can be faked.** A few seconds of someone's voice is enough for software
  to say anything in it. A caller who sounds like a relative or a bank officer asks
  for an OTP.
- **Recordings can be edited.** A sentence from another day can be cut into a
  statement. A courier says they are indoors while a horn and an engine run behind them.
- **The tools you have miss it.** Most speech and fake-voice tools are built and
  tested mainly on English. Indian calls switch between Hindi and English inside one
  sentence, and phone compression makes real voices look suspicious. Detectors trained
  on known fake generators often fail on new ones. And a bare "87% fake" does not help
  an officer decide.

## What Echo does

Takes one call and returns one structured record: who spoke when, what was said and in
which language, the emotion and background sounds, and which turns look cloned, cut or
out of place. Every alert names the turns it came from and carries a plain-language
reason that is checked against that record before anyone sees it.

An alert profile (defence, government, enterprise) sets how much doubt raises an alert.
A stricter line misses fewer attacks and raises more false alarms.

## Who needs it

Banks and fintech (voice-clone fraud), police and courts (audio evidence), defence and
government analysts (screening intercepted audio), call centres (caller verification).

## Where it stands

- Built and tested with stand-in models: data pipeline, synthetic corpus generator,
  metrics, splice / deepfake / environment-mismatch detectors, grounded reasoning layer.
- **Not yet run:** the real models (Whisper, pyannote, AASIST, the TTS generators) have
  not been run on a GPU, so there are **no accuracy numbers yet**.
- `web/` is a static showcase built from precomputed example scenes with generated
  voices. It shows the shape of the output; it is not a live detector.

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

## Showcase site

```
python scripts/make_demo_assets.py   # rebuild the example scenes and audio (macOS voices)
cd web && npm install && npm run dev
```
Deploy on Vercel with the root directory set to `web` (static export).
