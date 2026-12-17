import argparse
from pathlib import Path

from echo.common.config import load_config
from echo.common.llm import LLMClient, LLMConfig
from echo.common.seed import set_seed
from echo.gen.config import (
    load_acoustics,
    load_generators,
    load_scenarios,
    load_settings,
)
from echo.gen.corpus import Context, build_corpus, write_outputs
from echo.gen.pools import EventPool, RealPool
from echo.gen.scripts import generate_scripts, read_scripts, write_scripts
from echo.gen.tts import DummyTTS, Synthesizer, make_adapter
from echo.gen.voices import build_voice_bank, write_voices


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the generated corpus")
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attack-rate", type=float, default=0.3)
    parser.add_argument("--langs", default="hi,en,ta")
    parser.add_argument("--voices-per-lang", type=int, default=100)
    parser.add_argument("--scripts", type=Path, default=Path("data/scripts.jsonl"))
    parser.add_argument("--n-scripts", type=int, default=0)
    parser.add_argument("--real-manifests", nargs="*", default=[])
    parser.add_argument("--event-manifests", nargs="*", default=[])
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--tts", choices=["dummy", "real"], default="real")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--generators", default="configs/gen/generators.yaml")
    parser.add_argument("--llm-config", default="configs/llm.yaml")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--card", type=Path, default=Path("docs/corpus_card.md"))
    return parser.parse_args(argv)


def make_synthesizer(kind: str, names: list[str], device: str) -> Synthesizer:
    if kind == "dummy":
        shared = DummyTTS()
        return Synthesizer({name: shared for name in names})
    return Synthesizer({name: make_adapter(name, device) for name in names})


def load_scripts(args: argparse.Namespace):
    if args.n_scripts:
        client = LLMClient(load_config(args.llm_config, LLMConfig))
        scripts = generate_scripts(client, load_scenarios(), args.n_scripts, args.seed)
        write_scripts(args.scripts, scripts)
        return scripts
    return read_scripts(args.scripts)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    generators = load_generators(args.generators)
    langs = args.langs.split(",")
    bank = build_voice_bank(generators, langs, args.voices_per_lang, args.seed)
    write_voices(args.manifest_dir / "voices.jsonl", bank)
    names = list(generators.generators)
    ctx = Context(
        bank=bank,
        synth=make_synthesizer(args.tts, names, args.device),
        generators=generators,
        acoustics=load_acoustics(),
        settings=load_settings(),
        events=EventPool.from_manifests(args.event_manifests, args.data_root),
        real=RealPool.from_manifests(args.real_manifests, args.data_root),
    )
    scripts = load_scripts(args)
    clips = build_corpus(
        scripts, ctx, args.data_root, args.hours, args.attack_rate, args.seed
    )
    write_outputs(clips, args.manifest_dir, args.card)
    print(f"built {len(clips)} clips")
