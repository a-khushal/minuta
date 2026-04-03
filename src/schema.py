from typing import Literal

from pydantic import BaseModel, Field

ISO_DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


class ActionItem(BaseModel):
    task: str = Field(..., min_length=1)
    owner: str | None = None
    deadline: str | None = Field(default=None, pattern=ISO_DATE_PATTERN)
    priority: Literal["high", "medium", "low"] = "medium"
    owner_uncertain: bool = False
    deadline_uncertain: bool = False


class MeetingOutput(BaseModel):
    meeting_title: str
    date: str = Field(..., pattern=ISO_DATE_PATTERN)
    participants: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    summary: str
