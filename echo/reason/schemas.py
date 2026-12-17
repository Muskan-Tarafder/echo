from pydantic import BaseModel, Field


class SummaryOut(BaseModel):
    lines: list[str] = Field(min_length=3, max_length=5)
    cites: list[int]


class ExplainOut(BaseModel):
    rationale: str = Field(min_length=1)
    cites: list[int]


class QAOut(BaseModel):
    answer: str = Field(min_length=1)
    cites: list[int]
    answerable: bool = True
