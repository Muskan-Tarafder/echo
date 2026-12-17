import os
import sys
import time


def step(name: str, action) -> bool:
    began = time.time()
    try:
        detail = action()
        print(f"PASS  {name}  {detail or ''}  ({time.time() - began:.0f}s)")
        return True
    except Exception as error:
        print(f"FAIL  {name}  {repr(error)[:250]}")
        return False


def gpu() -> str:
    import torch

    assert torch.cuda.is_available(), "no GPU: turn on a GPU accelerator"
    return torch.cuda.get_device_name(0)


def token() -> str:
    from huggingface_hub import whoami

    return whoami(token=os.environ["HF_TOKEN"])["name"]


def terms() -> str:
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        "pyannote/speaker-diarization-3.1", "config.yaml", token=os.environ["HF_TOKEN"]
    )
    return "pyannote terms accepted"


def esc50() -> str:
    import subprocess

    subprocess.run([sys.executable, "scripts/download.py", "esc50"], check=True)
    return "downloaded"


def speak(name: str, lang: str) -> str:
    from echo.gen.tts import make_adapter
    from echo.gen.voices import Voice

    voice = Voice(
        id="v",
        generator=name,
        lang=lang,
        gender="female",
        description="A female speaker with a medium voice, clear audio.",
        pool="test",
    )
    text = "namaste, aap kaise hain" if lang == "hi" else "hello, how are you"
    audio, sr = make_adapter(name).synthesize(text, voice, lang, "neutral", None)
    return f"{lang}: {len(audio) / sr:.1f}s of audio"


def main() -> None:
    results = [
        step("GPU", gpu),
        step("HF token", token),
        step("pyannote terms", terms),
        step("ESC-50 download", esc50),
        step("Parler hi", lambda: speak("indic_parler_tts", "hi")),
        step("Parler en", lambda: speak("indic_parler_tts", "en")),
        step("MMS hi", lambda: speak("mms_tts", "hi")),
        step("MMS en", lambda: speak("mms_tts", "en")),
    ]
    print(f"\n{sum(results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
