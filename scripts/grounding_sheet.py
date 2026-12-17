import argparse
from pathlib import Path

from echo.common.config import load_config
from echo.common.llm import LLMClient, LLMConfig
from echo.reason.grounding import build_rows, write_sheet
from echo.reason.reasoner import Reasoner
from echo.scene.schema import Scene


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample alerts for a manual check")
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/grounding_sheet.csv"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--llm-config", default="configs/llm.yaml")
    args = parser.parse_args()
    scenes = [
        Scene.model_validate_json(p.read_text())
        for p in sorted(args.scenes.glob("*.json"))
    ]
    client = LLMClient(load_config(args.llm_config, LLMConfig))
    rows = build_rows(scenes, Reasoner(client), args.count, args.seed)
    write_sheet(rows, args.out)
    print(f"wrote {len(rows)} rows to {args.out}; fill the fully_supported column")


if __name__ == "__main__":
    main()
