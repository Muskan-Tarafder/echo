# Explainability

Code: `echo/reason/`. Status: built and tested with a scripted fake LLM. No
real LLM answer has been reviewed yet, so the "above 90% grounded" criterion
is still open.

## What the layer does

1. `Reasoner.summarize(scene)`: 3 to 5 lines about the scene.
2. `Reasoner.explain(scene, alert)`: one or two sentences for one alert.
3. `Reasoner.ask(scene, question)`: an answer that cites segments, or says it cannot answer.
4. Every answer is strict JSON, checked by Pydantic, then by the grounding guard.

Only alerts and one summary per clip go to the LLM, never every segment, to
stay inside free-tier limits. Only generated or public audio transcripts are
ever sent to a cloud provider.

## The grounding guard (`guard.py`)

An answer is rejected if it:
- cites a segment that does not exist, or cites none when the scene has segments (unless a question is marked unanswerable)
- names a speaker (S1, S2, ...) that is not in the scene
- names a language (Hindi, hi-en, ...) that is not in the scene
- names a sound class (siren, traffic, ...) that is not in the scene
- contains a number that matches no time, score, signal or count in the scene

Numbers may be rounded ("7.3" for 7.25) or given as a percent for scores ("91"
for 0.91). A bare invented number is rejected.

On rejection the model gets the exact error and one more try. After that, a
fixed template is used. The template is built only from scene values and
passes the guard by construction (tested on 100 random scenes), so the user
always gets a valid, grounded answer.

## Examples (template fallback, real output of the code)

Summary:
- 2 speech segments over 7.25 seconds.
- Speakers: S1, S2.
- Languages: hi, hi-en.
- 1 alerts raised: deepfake.

Alert rationale:
- deepfake alert, score 0.91, from 4.00 to 7.25 seconds. Signals: spoof_score 0.91, codec_jump 0.30.

These are plain on purpose. A real LLM answer reads better and is held to the
same checks.

## Providers

- Live: Groq first, Gemini second, OpenRouter third (`configs/llm.yaml`).
- Offline: `configs/llm_offline.yaml` points at a local OpenAI-compatible server. Example with Ollama: `ollama pull qwen2.5:3b`, then use that config. With the network off and no local server, the fallback template still returns valid output (tested).

## Saliency maps (`saliency.py`)

For deepfake and environment-mismatch alerts, a heat map of the spectrogram
shows which time and frequency regions drove the score. It is made by
occlusion: hide one patch, re-score, record the drop. The map is saved as a
PNG and linked in `alert.evidence.saliency`.

The plan asks for Grad-CAM. Occlusion was used instead because it works with
any scorer (including an exported ONNX model) and needs no gradients. It is
slower: about 270 model calls per 2 seconds of audio. Swap in Grad-CAM once
the Phase 4 model exists, if speed matters.

## Manual grounding check

```
python scripts/grounding_sheet.py --scenes eval/report/scenes --count 100
```
Fills `docs/grounding_sheet.csv` with 100 sampled alerts, each with its
rationale and the scene facts next to it. A person writes yes or no in the
`fully_supported` column. `grounded_share()` reads the share back. Target: above 90%.

## Open items

- [ ] Run the check above on 100 real alerts with a real LLM
- [ ] Saliency PNG for every deepfake and event alert on real scenes
