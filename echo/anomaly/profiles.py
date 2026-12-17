from pydantic import BaseModel

from echo.common.config import load_config


class Profile(BaseModel):
    name: str
    thresholds: dict[str, float]


def load_profile(name: str, folder: str = "configs/profiles") -> Profile:
    return load_config(f"{folder}/{name}.yaml", Profile)
