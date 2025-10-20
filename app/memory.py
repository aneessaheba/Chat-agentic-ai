import asyncio
import hashlib
import logging
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import httpx
except ImportError:
    httpx = None
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import PyMongoError

from .config import settings
from .utils import cosine_similarity

logger = logging.getLogger(__name__)

_FALLBACK_EPISODES: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
_FALLBACK_SUMMARIES: Dict[Tuple[str, Optional[str], str], Dict[str, Any]] = {}


def _latest_user_message(messages: List[Dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user" and msg.get("content"):
            return str(msg["content"])
    if messages and messages[-1].get("content"):
        return str(messages[-1]["content"])
    return ""


async def generate_text(prompt_messages: List[Dict[str, str]], fallback: str) -> str:
    text = fallback.strip() or "I am here to help."
    if httpx is None:
        return "I noted: " + text
    url = settings.ollama_host.rstrip("/") + "/api/chat"
    payload = {"model": settings.chat_model, "messages": prompt_messages, "stream": False}
    timeout = settings.ollama_timeout
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            message = data.get("message") or {}
            content = message.get("content")
            if content:
                return content.strip()
            if isinstance(data.get("response"), str):
                return data["response"].strip()
    except Exception:
        logger.exception("Falling back to heuristic reply")
    return "I noted: " + text


async def embed_text(text: str) -> List[float]:
    if httpx is not None:
        url = settings.ollama_host.rstrip("/") + "/api/embeddings"
        payload = {"model": settings.embed_model, "prompt": text}
        timeout = settings.ollama_timeout
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                vector = data.get("embedding") or data.get("embeddings")
                if isinstance(vector, list):
                    return [float(x) for x in vector]
        except Exception:
            logger.exception("Falling back to deterministic embedding")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [
        int.from_bytes(digest[i : i + 4], "big") / float(2**32)
        for i in range(0, 32, 4)
    ]


async def extract_episodic_facts(message: str) -> List[Tuple[str, float]]:
    cleaned = message.strip()
    if not cleaned:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if not sentences:
        sentences = [cleaned]
    facts: List[Tuple[str, float]] = []
    for idx, sentence in enumerate(sentences[:3]):
        score = min(1.0, max(0.1, len(sentence) / 160.0))
        score *= 1.0 - (idx * 0.1)
        facts.append((sentence[:240], round(score, 3)))
    return facts


async def summarize_messages(bullets_from: List[Dict[str, Any]]) -> str:
    if not bullets_from:
        return ""
    lines = []
    for msg in bullets_from:
        role = msg.get("role", "user")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"- {role}: {content[:200]}")
    return "\n".join(lines)


async def condense_lifetime(summaries: List[str]) -> str:
    if not summaries:
        return ""
    condensed = []
    for idx, summary in enumerate(summaries, start=1):
        condensed.append(f"Session {idx}: {summary.strip()}")
    return "\n".join(condensed)


async def retrieve_top_episodes(
    db: Optional[AsyncIOMotorDatabase],
    user_id: str,
    message: str,
    k: int,
) -> List[Dict[str, Any]]:
    query_vec = await embed_text(message)
    episodes: List[Dict[str, Any]] = []
    if db is not None:
        try:
            cursor = db.episodes.find({"user_id": user_id})
            async for doc in cursor:
                episodes.append(doc)
        except PyMongoError:
            logger.exception("Episode retrieval failed for MongoDB")
    if _FALLBACK_EPISODES.get(user_id):
        episodes.extend(_FALLBACK_EPISODES[user_id])
    for item in episodes:
        embed = item.get("embedding") or []
        item["similarity"] = cosine_similarity(query_vec, embed)
    episodes.sort(key=lambda x: x.get("similarity", 0.0), reverse=True)
    return episodes[:k]


async def upsert_summary(
    db: Optional[AsyncIOMotorDatabase],
    user_id: str,
    session_id: Optional[str],
    scope: str,
    text: str,
) -> None:
    now = datetime.now(timezone.utc)
    doc = {"user_id": user_id, "session_id": session_id, "scope": scope, "text": text, "created_at": now}
    if db is not None:
        try:
            await db.summaries.update_one(
                {"user_id": user_id, "session_id": session_id, "scope": scope},
                {"$set": {"text": text, "created_at": now}},
                upsert=True,
            )
            _FALLBACK_SUMMARIES[(user_id, session_id, scope)] = doc
            return
        except PyMongoError:
            logger.exception("Summary upsert failed for MongoDB")
    _FALLBACK_SUMMARIES[(user_id, session_id, scope)] = doc


async def get_latest_summaries(
    db: Optional[AsyncIOMotorDatabase],
    user_id: str,
    session_id: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    session_summary: Optional[str] = None
    lifetime_summary: Optional[str] = None
    if db is not None and session_id:
        try:
            doc = await db.summaries.find_one(
                {"user_id": user_id, "session_id": session_id, "scope": "session"},
                sort=[("created_at", -1)],
            )
            if doc and doc.get("text"):
                session_summary = doc["text"]
        except PyMongoError:
            logger.exception("Session summary fetch failed for MongoDB")
    key = (user_id, session_id, "session")
    if session_summary is None and key in _FALLBACK_SUMMARIES:
        session_summary = _FALLBACK_SUMMARIES[key]["text"]
    if db is not None:
        try:
            doc = await db.summaries.find_one(
                {"user_id": user_id, "session_id": None, "scope": "user"},
                sort=[("created_at", -1)],
            )
            if doc and doc.get("text"):
                lifetime_summary = doc["text"]
        except PyMongoError:
            logger.exception("Lifetime summary fetch failed for MongoDB")
    key_user = (user_id, None, "user")
    if lifetime_summary is None and key_user in _FALLBACK_SUMMARIES:
        lifetime_summary = _FALLBACK_SUMMARIES[key_user]["text"]
    return session_summary, lifetime_summary


def store_episode_locally(user_id: str, episode: Dict[str, Any]) -> None:
    _FALLBACK_EPISODES[user_id].append(episode)


def iter_fallback_summaries(user_id: str, scope: Optional[str] = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for (uid, _session_id, sc), doc in _FALLBACK_SUMMARIES.items():
        if uid != user_id:
            continue
        if scope is not None and sc != scope:
            continue
        items.append(doc)
    items.sort(key=lambda d: d.get("created_at") or datetime.min)
    return items


async def get_recent_episodes(
    db: Optional[AsyncIOMotorDatabase],
    user_id: str,
    limit: int,
) -> List[Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    if db is not None:
        try:
            cursor = (
                db.episodes.find({"user_id": user_id})
                .sort("created_at", -1)
                .limit(limit)
            )
            episodes.extend([doc async for doc in cursor])
        except PyMongoError:
            logger.exception("Recent episodes fetch failed for MongoDB")
    if _FALLBACK_EPISODES.get(user_id):
        episodes.extend(_FALLBACK_EPISODES[user_id][-limit:])
    episodes.sort(key=lambda d: d.get("created_at") or datetime.min, reverse=True)
    return episodes[:limit]


def format_episode_line(episodes: List[Dict[str, Any]]) -> str:
    if not episodes:
        return ""
    parts = []
    for item in episodes[: settings.top_k_episodes]:
        fact = str(item.get("fact") or item.get("text") or "").strip()
        if not fact:
            continue
        importance = float(item.get("importance", 0.0))
        parts.append(f"{fact} ({importance:.2f})")
    if not parts:
        return ""
    return "Episodic facts: " + " | ".join(parts)


def assemble_prompt(
    primer: str,
    session_summary: Optional[str],
    lifetime_summary: Optional[str],
    short_window: List[Dict[str, Any]],
    user_message: str,
    episodic_line: str,
) -> List[Dict[str, str]]:
    sections: List[str] = []
    if lifetime_summary:
        sections.append("Lifetime summary:\n" + lifetime_summary.strip())
    if session_summary:
        sections.append("Session summary:\n" + session_summary.strip())
    if short_window:
        lines = []
        for msg in short_window[-settings.short_term_n :]:
            role = msg.get("role", "user")
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            lines.append(f"{role}: {content}")
        if lines:
            sections.append("Recent messages:\n" + "\n".join(lines))
    sections.append("Current user message:\n" + user_message.strip())
    if episodic_line:
        sections.append(episodic_line)
    user_prompt = "\n\n".join(sections).strip()
    return [
        {"role": "system", "content": primer.strip()},
        {"role": "user", "content": user_prompt},
    ]
