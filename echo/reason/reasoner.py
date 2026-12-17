import json
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from echo.common.llm import LLMError
from echo.reason import guard
from echo.reason.facts import scene_text
from echo.reason.schemas import ExplainOut, QAOut, SummaryOut
from echo.reason.templates import explain_fallback, qa_fallback, summary_fallback
from echo.scene.schema import Alert, Scene

PROMPTS = Path(__file__).parent / "prompts"
SYSTEM = "You are a careful audio intelligence analyst. Reply with JSON only."
T = TypeVar("T", bound=BaseModel)


class ChatClient(Protocol):
    def chat(self, messages: list[dict], **params) -> str: ...


@dataclass
class Result(Generic[T]):
    output: T
    source: str
    rejections: list[str]


def load_prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")


def parse_json(reply: str) -> dict:
    text = reply.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.index("{") :]
    return json.loads(text)


class Reasoner:
    def __init__(self, client: ChatClient, retries: int = 1) -> None:
        self.client = client
        self.retries = retries

    def _run(
        self, prompt: str, schema: type[T], scene: Scene, texts, fallback, **flags
    ):
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        rejections: list[str] = []
        for _ in range(self.retries + 1):
            try:
                reply = self.client.chat(messages, temperature=0)
            except LLMError as error:
                rejections.append(str(error))
                break
            problems, parsed = self._validate(reply, schema, scene, texts, **flags)
            if not problems:
                return Result(parsed, "llm", rejections)
            rejections += problems
            messages += [
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": "Rejected: " + "; ".join(problems) + ". Fix and reply "
                    "with JSON only, using only facts from the scene.",
                },
            ]
        return Result(fallback(), "fallback", rejections)

    def _validate(self, reply, schema, scene, texts, **flags):
        try:
            parsed = schema.model_validate(parse_json(reply))
        except (ValueError, ValidationError, KeyError) as error:
            return [f"invalid JSON: {str(error)[:120]}"], None
        required = flags.get("required", True)
        if getattr(parsed, "answerable", True) is False:
            required = False
        cites = parsed.cites
        return guard.check(texts(parsed), cites, scene, required), parsed

    def summarize(self, scene: Scene) -> Result[SummaryOut]:
        prompt = load_prompt("summary").replace("<<SCENE>>", scene_text(scene))
        return self._run(
            prompt,
            SummaryOut,
            scene,
            lambda o: " ".join(o.lines),
            lambda: summary_fallback(scene),
        )

    def explain(self, scene: Scene, alert: Alert) -> Result[ExplainOut]:
        prompt = load_prompt("alert_explain")
        prompt = prompt.replace("<<SCENE>>", scene_text(scene))
        prompt = prompt.replace("<<ALERT>>", alert.id)
        return self._run(
            prompt,
            ExplainOut,
            scene,
            lambda o: o.rationale,
            lambda: explain_fallback(scene, alert),
        )

    def ask(self, scene: Scene, question: str) -> Result[QAOut]:
        prompt = load_prompt("qa").replace("<<SCENE>>", scene_text(scene))
        prompt = prompt.replace("<<QUESTION>>", question)
        return self._run(
            prompt, QAOut, scene, lambda o: o.answer, lambda: qa_fallback(scene)
        )

    def explain_all(self, scene: Scene) -> Scene:
        alerts = []
        for alert in scene.alerts:
            result = self.explain(scene, alert)
            alerts.append(
                alert.model_copy(update={"rationale": result.output.rationale})
            )
        return scene.model_copy(update={"alerts": alerts})
