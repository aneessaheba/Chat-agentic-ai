from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    message: str


class EpisodicFact(BaseModel):
    fact: str
    importance: float


class MemoryUse(BaseModel):
    short_term_count: int
    short_term_window: List[Dict[str, Any]]
    session_summary: Optional[str] = None
    lifetime_summary: Optional[str] = None
    episodic_retrieved: List[EpisodicFact] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    used: MemoryUse


class MemorySnapshot(BaseModel):
    last_messages: List[Dict[str, Any]]
    latest_session_summary: Optional[str] = None
    latest_lifetime_summary: Optional[str] = None
    episodic_facts: List[str] = Field(default_factory=list)


class AggregateResponse(BaseModel):
    daily_counts: List[Dict[str, Any]] = Field(default_factory=list)
    summaries: List[Dict[str, Any]] = Field(default_factory=list)

