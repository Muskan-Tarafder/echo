import argparse
from pathlib import Path

from echo.data.convert import run_converter
from echo.data.schema import write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a dataset to a manifest")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--lang", default=None)
    parser.add_argument("--part", default=None)
    args = parser.parse_args()
    extra = {k: v for k, v in (("lang", args.lang), ("part", args.part)) if v}
    clips = run_converter(args.dataset, args.root, data_root=args.data_root, **extra)
    count = write_manifest(args.out, clips)
    print(f"wrote {count} clips to {args.out}")


if __name__ == "__main__":
    main()
