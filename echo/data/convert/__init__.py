from collections.abc import Callable, Iterator
from pathlib import Path

from echo.data.convert import (
    asvspoof2019,
    common_voice,
    crema_d,
    esc50,
    voxceleb1,
    voxconverse,
)
from echo.data.schema import Clip

Converter = Callable[..., Iterator[Clip]]

CONVERTERS: dict[str, Converter] = {
    "esc50": esc50.convert,
    "crema_d": crema_d.convert,
    "common_voice": common_voice.convert,
    "asvspoof2019": asvspoof2019.convert,
    "voxceleb1": voxceleb1.convert,
    "voxconverse": voxconverse.convert,
}


def run_converter(name: str, root: Path, **kwargs) -> Iterator[Clip]:
    return CONVERTERS[name](root, **kwargs)
