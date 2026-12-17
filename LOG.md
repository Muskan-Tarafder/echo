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

---

## Phase 2: Generated corpus and attack suite

### The idea in one paragraph
We cannot record audio, so we write fake conversations with an LLM, turn
them into speech with TTS voices, mix in real public speech, put them in
noisy rooms and phone lines, and then attack some of them (fake a voice,
paste in audio from elsewhere, swap the background). Every label is known
exactly because we built the audio ourselves.

### The pipeline, in order

| Step | File | In plain words |
|---|---|---|
| 1 Scripts | `echo/gen/scripts.py` | Asks the LLM for dialogues as strict JSON. Bad JSON is retried then dropped. Duplicates removed. Each script gets an ID from its text. |
| 2 Voices | `echo/gen/voices.py` | Makes a bank of voices. Each person ("identity") lives in exactly one of train/val/test. |
| 3 Speech | `echo/gen/tts.py` | One adapter per TTS system. A fake `DummyTTS` (just tones) lets us test everything without a GPU. |
| 4 Timeline | `echo/gen/assemble.py` | Puts turns one after another, sometimes overlapping. The labels come straight from where each turn was placed. |
| 5 Acoustics | `echo/gen/acoustics.py` | Room echo, background sound at a chosen loudness, phone/radio codecs. |
| 6 Attacks | `echo/gen/attacks.py` | clone, splice, env_mismatch, replay. Each is logged with exact start and end times. |
| 7 Orchestration | `echo/gen/corpus.py` | Builds each scene, then (sometimes) an attacked twin of it. Writes manifests and the corpus card. |
| 8 Command | `scripts/build_corpus.py` | One command with `--hours --seed --attack-rate --langs`. |

### How held-out generators stay held out
Two of the four TTS systems (IndicF5, CosyVoice) are marked `heldout`.
Their voices only exist for people in the test pool, and scenes that use
them are only built for test scripts. So the model never hears them while
training. Test scenes are tagged `generator_set: seen` or `heldout`, and the
attack test files are split that way (`attack_clone_seen.jsonl`,
`attack_clone_heldout.jsonl`, ...). Each also contains the clean twin of each
attacked scene so there are negatives to score against.

### The four attacks
- **clone**: a real speaker's turn is re-made by a TTS system, using that
  speaker's own clip as the voice sample. Labeled not-bona-fide.
- **splice**: a piece of speech from a different scene is inserted between
  two turns. Different room and noise, so there is a seam. Later labels shift
  by the inserted length.
- **env_mismatch**: the script says "office" but the background is something
  that clashes, like a street.
- **replay**: one turn is played through an extra room and low-bitrate codec.

### Decisions I made (rulings)
- **Code-switched turns are made as one utterance**, not chunks glued with a crossfade. The plan warned that crossfade seams make fakes too easy to spot.
- **Cloning voices share one identity.** A cloning TTS copies a base voice, so the same "person" can be rendered by two systems. That is how a clone attack stays the same person.
- **Own room-echo code instead of pyroomacoustics**: fewer heavy dependencies, easy to test. Same idea (decaying noise as the echo).
- **AMR/GSM codecs**: the ffmpeg I could install here has no AMR or GSM encoder. The code uses the real encoder when it exists (Kaggle/Ubuntu ffmpeg does) and otherwise a phone-band approximation. `meta.codec_impl` records which one ran, so you can filter the approximated ones out.
- **Real voices in a scene** are whole speakers from public datasets, so a speaker is either all real or all TTS. Their transcripts come from the dataset, not the script.
- **Replay turns are labeled not-bona-fide** with generator `replay`, since a replay is a spoof even though no TTS was used.
- **Tests use a fake TTS.** Real TTS models are big and need a GPU.

### Open question for you (ethics)
The clone attack copies the voice of a real person from a public dataset.
Phase 10's ethics note says "synthetic voices only". These two disagree.
Until you decide, treat the generated corpus as private: do not push it to
a public Hugging Face repo. Options: (a) keep as is, document consent
of the datasets; (b) only clone synthetic voices, which weakens the
deepfake test because every TTS turn is already "fake".

### What is NOT done (honest list)
- The two held-out TTS adapters (IndicF5, CosyVoice) are not written, so a real corpus build cannot run yet. The plan needs at least two held out.
- The Parler and XTTS adapters were written from memory of their APIs and have never run.
- No real corpus was built: 100+ hours needs a GPU session.
- The "listen to 30 clips" check on real TTS is still to do.
- Tests take about 40 seconds because they build small corpora.

### Try it yourself (fake TTS, runs anywhere)
```
.venv/bin/pytest tests/test_gen_build.py
```
On Kaggle, with real TTS: `python scripts/build_corpus.py --hours 100 --seed 0 --n-scripts 3000 --real-manifests data/manifests/common_voice_hi.jsonl --event-manifests data/manifests/esc50.jsonl`

---

## Phase 3: Baseline pipeline

### The idea in one paragraph
Before training anything, we need a yardstick: what do ready-made models
do on our data? The baseline glues six pretrained models together (find
speech, transcribe, split by speaker, read emotion, name sounds, score
fakeness) and writes the same "scene JSON" Echo will write later. Echo's
whole claim is "better than this", so this must be honest and simple.

### What was built

| Piece | File | In plain words |
|---|---|---|
| Scene JSON | `echo/scene/schema.py` | The shared output shape: segments (who, language, words, emotion, sounds, fake score) and alerts with evidence. Rejects an alert that points at a segment that does not exist. |
| Component slots | `echo/baseline/components.py` | Six plug-in slots (VAD, ASR, diarizer, emotion, events, spoof). Anything with the right method fits. |
| Real adapters | `echo/baseline/models.py` | Silero, Whisper, pyannote, wav2vec2 emotion, AST sounds, AASIST. Load lazily so tests do not need them. |
| Pipeline | `echo/baseline/pipeline.py` | Wires the slots and applies the baseline alert rules. |
| Metrics | `eval/metrics/*.py` | WER/CER, EER, DER, accuracy, event F1, anomaly P/R/F1, speed. |
| Scoring | `eval/report/baseline_metrics.py` | Matches scene output to ground truth and groups by public vs generated, language, seen vs held-out generator. |
| Runner | `eval/runners/baseline.py` | `python -m eval.runners.baseline ...` writes scenes and `baseline_results.json`. Resumes if interrupted. |

### A bug the tests caught
The word-error metric split Hindi words apart. Python's "word character"
rule does not count Devanagari vowel signs, so "नमस्ते" was cut into pieces
and Hindi WER would have been wrong. Text cleaning now keeps letters,
combining marks and digits and drops only punctuation.

### Baseline alert rules (on purpose weak)
- deepfake: spoof score above 0.5
- splice: never raised (the baseline has no splice detector)
- env mismatch: transcript keywords say "office" but the sounds heard clash with office

### Decisions I made (rulings)
- **Events model is AST (AudioSet), not BEATs/PANNs**: it loads in two lines through Hugging Face. Fewer things to break.
- **Whisper via the `openai-whisper` package**, one language label per speech region. It cannot say "hi-en". So LID is reported two ways: exact, and "component" (naming either language of a code-switched segment counts).
- **Emotion is scored only on labels both sides know** (neutral, happy, angry, sad). The pretrained model has just four.
- **Events are scored as clip-level sets (F1) for now.** Proper mAP needs scores and comes in Phase 8.
- **Metrics are plain and local** (own EER, DER code) so they are tested and have no heavy dependency. Phase 8 adds t-DCF and plots.
- **Models are pinned by name in `configs/baseline.yaml`**; exact package versions get added to the report after the first real run.

### What is NOT done (honest list)
- None of the six real models has run. The adapters follow each library's documented usage as I remember it and may need small fixes on the first GPU run. The AASIST one is the most likely (it comes from a research repo, not a package).
- No baseline numbers exist. `docs/baseline_report.md` is a template. The failure analysis (which clips break, and why) can only be written after the run.
- The three acceptance items that need real data and models are still open.

### Try it yourself
```
.venv/bin/pytest tests/test_baseline_pipeline.py tests/test_baseline_runner.py tests/test_metrics.py
```

---

## Scope cut: 10 hours, Hindi and English only

You had a deadline, so the build target shrank. What changed in the code:

- `configs/gen/scenarios.yaml`: only hi, en and hi-en mixes. The code-switch mix is listed twice so it is picked more often, since it is the headline case.
- `configs/gen/generators.yaml`: Parler and XTTS train; **IndicF5 and MMS-TTS are held out** (CosyVoice dropped: hard to install on Kaggle).
- Defaults in `scripts/build_corpus.py`: `--langs hi,en`, 60 voices per language. At 60, the test pool has 6 voices per language, enough for a scene of 5 speakers.
- MMS-TTS cannot clone and has one voice per language, so its voices are made directly in the bank, test pool only.

### A bug found on the way
A code-switch turn is tagged `hi-en`. That tag was passed straight to the TTS
adapters, and XTTS only accepts a single language code like `hi`. Adapters now
get the first language of the pair. Covered by a test.

### Also changed
Cloning adapters need the words spoken in the reference clip. The reference is
now `(audio, sample_rate, text)` instead of just audio and rate.

### Honest status
Still no adapter has run on a GPU. IndicF5's call signature is from memory of
its model card, so it is the most likely to need a one-line fix.

### Rough size
10 hours is about 400 scenes at 1 to 1.5 minutes each. Ask the LLM for about
600 scripts (`--n-scripts 600`) so enough survive validation and dedupe.

---

## Phase 5: Scene graph and anomaly engine

### The idea in one paragraph
The Phase 4 model will give rough per-window guesses. This phase turns
them into one clean timeline (who spoke, what, in which language) and then
asks "does anything look wrong?". Four checks: a fake voice, a pasted-in
piece of audio, a speaker who suddenly sounds different, and a background
that does not fit what people say. Each check produces a small set of numbers
(signals). A score and a threshold decide if an alert is raised. The alert
carries the signals as evidence.

### What was built

| Piece | File | In plain words |
|---|---|---|
| Windows | `echo/scene/stream.py` | Cuts audio into 4 s windows, runs the model, averages the overlaps so there are no seams. |
| Merge | `echo/scene/fusion.py` | Removes duplicate words in overlaps, gives each voice a stable ID (S1, S2, ...), picks the language, emotion and sounds per speech region. |
| Channel features | `echo/anomaly/features.py` | Background noise level, bandwidth (phone line vs full), flatness, echo decay. |
| Detectors | `echo/anomaly/*.py` | One file per alert type, each returning candidates with signals. |
| Fusion | `echo/anomaly/fusion.py` | Small logistic regression and Platt calibration, written in numpy, saved as JSON. |
| Profiles | `configs/profiles/` | Defence reacts at lower scores than enterprise. |
| Engine | `echo/anomaly/engine.py` | Runs everything and builds the alerts. |

### The honest result
The splice detector is weak on our fake corpus: AUC 0.66 on held-out scenes.
I first tried a hand-set threshold on the features: it flagged clean scenes
almost as often as spliced ones (a sound starting up looks like a splice). So
the engine uses learned fusion instead, and `docs/anomaly_design.md` records
the number and says not to quote it. The real answer waits for real TTS audio.

### Bugs found while building
- The bandwidth feature crashed on silent audio (index past the end). Fixed.
- A test seam sat too close to another, so its measurement window mixed two
  channels. The test was wrong, not the code. Seams are now spaced out.

### Decisions I made (rulings)
- **Detectors never decide alone.** They return signals; one scoring step with thresholds per profile decides. That keeps profiles a one-file change.
- **Fallback rules when no fusion is trained**, so the engine works on day one: spoof score as is; drift x3; clash share; seam score.
- **Placeholder thresholds** (defence 0.35, government 0.5, enterprise 0.7) until calibrated on real validation output.
- **Speaker drift counts only for a returning speaker.** A first appearance has nothing to compare against.
- **The environment table is 7 settings**, with a test that keeps it under 10 (plan: keep it small and explainable).
- **No stress detector**: stretch goal.

### What is NOT done (honest list)
- Nothing here has run on real model output. The Phase 4 model does not exist yet.
- The three open acceptance items need real scenes: per-attack-type F1 on seen
  and held-out generators, splice localisation within 1 s, and false alarms per profile.
- Fusion weights are untrained for deepfake, speaker and env: fixed rules are in use.

### Try it yourself
```
.venv/bin/pytest tests/test_anomaly_splice.py tests/test_anomaly_engine.py tests/test_scene_fusion.py
```

---

## Phase 6: Reasoning and explainability

### The idea in one paragraph
The anomaly engine gives numbers. An analyst wants a sentence. A free LLM
can write the sentence, but it can also make things up. So every answer is
checked against the scene before it is shown: if it names a speaker, a
language, a sound or a number that is not in the scene, it is rejected, the
model gets one more try with the exact error, and after that a fixed template
takes over. The user never sees an unchecked answer.

### What was built

| Piece | File | In plain words |
|---|---|---|
| Output shapes | `echo/reason/schemas.py` | Summary (3-5 lines), alert rationale, question answer. All must cite segment numbers. |
| Prompts | `echo/reason/prompts/*.txt` | Three plain text templates. |
| Guard | `echo/reason/guard.py` | The five checks listed in `docs/explainability.md`. |
| Reasoner | `echo/reason/reasoner.py` | Ask, check, retry once, else fall back. Reports which path was taken. |
| Templates | `echo/reason/templates.py` | The fallback text, built only from scene values. |
| Saliency | `echo/reason/saliency.py` | Heat map PNG of which sounds drove an alert. |
| Grounding sheet | `echo/reason/grounding.py`, `scripts/grounding_sheet.py` | Samples 100 alerts into a CSV for a person to mark. |

### Bugs found while building
- **The guard let an invented number through.** "0.12" passed because I
  allowed a percent match with a loose tolerance, and a scene containing 0.0
  matched anything tiny. Percent matching now applies only to whole numbers
  against scores between 0 and 1.
- **A dead network crashed the LLM client** with a raw error instead of
  moving to the next provider. Offline mode needs that to work. The client
  now treats an unreachable server as a failed provider. Fixed and tested.

### Decisions I made (rulings)
- **Rounding is allowed, invention is not.** "7.3" for 7.25 passes; "7.9" does not. Strict matching would reject honest answers, and the retry costs a free-tier call.
- **Occlusion saliency instead of Grad-CAM.** Works with any model, no gradients, testable now. Costs about 270 model calls per 2 seconds of audio.
- **Fallback text is deliberately plain.** It is the safety net, so it only uses scene values.
- **Only alerts and one summary per clip go to the LLM**, to save free-tier quota (plan pitfall).
- **Offline server is Ollama on port 11434** in `configs/llm_offline.yaml`. Change the URL if you run something else.

### What is NOT done (honest list)
- No real LLM has answered anything. The tests use a scripted fake. The "above 90% grounded" criterion needs a real LLM and a person with the CSV.
- QLoRA fine-tuning of the local model is optional in the plan and skipped.
- Saliency has only run on test tones, not on real model scores.

### Try it yourself
```
.venv/bin/pytest tests/test_reason.py tests/test_reason_saliency.py
```

## Showcase site (preview build)

- Built the website in `web/` (Next.js, static export, deployable to Vercel as is).
- Pages: Home, Console, Attack lab, About. No Benchmarks or Dataset page yet, because there are no real numbers to show.
- The calls on the site are **precomputed examples**. `scripts/make_demo_assets.py` makes the scenes and a stand-in sound track (tones shaped like speech, not real speech). The scene files pass the real scene validator.
- Uploading your own audio does nothing yet: the page says so. No accuracy numbers appear anywhere.
- To swap in real audio later, replace the mp3 files in `web/public/samples/` and keep the timings in the scene file in step.
- Not checked in a browser yet (the Chrome extension was not connected). It builds cleanly.

### Voices and layout pass
- Replaced the tone-based audio with real spoken Hindi/Hinglish using the Hindi voice that ships with macOS (Lekha). English words are written in Devanagari first so they sound natural. The second speaker is the same voice lowered in pitch; the "cloned" turns are the same voice with the phase smeared so it sounds slightly synthetic. It is still text-to-speech, not real people.
- Timings in every scene now follow the real length of each spoken line.
- Layout: one shared column, home page shortened (full transcript lives in the Console), alerts sit beside their spectrogram, fixed the Attack lab page overflowing sideways.

### Framing, dial and flow pass
- Home now opens with the stakes (three ways a call lies, why current tools miss it, who needs it) and the proof right after the headline. About was rewritten the same way. README got the same "why this matters" section.
- The profile switch became a real control: a threshold slider plus the three presets, shared across Home, Console and Attack lab. Dragging it fades alert regions in and out on the waveform, and a tile board shows how the six example calls land (caught, missed, false alarm, clear). Tampered/genuine labels on the examples are set by hand, so this shows the trade-off, not accuracy.
- Motion: one headline reveal on load, smooth alert transitions, a sticky nav with an active-page marker. Reduced-motion is respected.
