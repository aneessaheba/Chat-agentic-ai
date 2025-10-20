import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo.errors import PyMongoError

from .config import settings
from .models import ChatRequest, ChatResponse, EpisodicFact, MemoryUse
from .memory import (
    assemble_prompt,
    condense_lifetime,
    embed_text,
    extract_episodic_facts,
    format_episode_line,
    generate_text,
    get_latest_summaries,
    get_recent_episodes,
    iter_fallback_summaries,
    retrieve_top_episodes,
    store_episode_locally,
    summarize_messages,
    upsert_summary,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="AI Memory FastAPI + MongoDB + Ollama")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_SESSION = "default"
PRIMER = (
    "You are a helpful assistant that keeps track of user preferences, goals, and context. "
    "Use the provided summaries and episodic facts to answer concisely while acknowledging prior details."
)

try:
    mongo_client = AsyncIOMotorClient(
        settings.mongodb_uri,
        serverSelectionTimeoutMS=2_000,
    )
    db: Optional[AsyncIOMotorDatabase] = mongo_client[settings.mongodb_dbname]
except Exception:
    logger.exception("MongoDB client initialization failed")
    mongo_client = None
    db = None

_fallback_messages: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)


def _store_message_fallback(doc: Dict[str, Any]) -> None:
    key = (doc["user_id"], doc["session_id"])
    copy = dict(doc)
    if "_id" in copy:
        copy["_id"] = str(copy["_id"])
    _fallback_messages[key].append(copy)


async def _store_message(doc: Dict[str, Any]) -> None:
    if db is not None:
        try:
            await db.messages.insert_one(doc)
            _store_message_fallback(doc)
            return
        except PyMongoError:
            logger.exception("MongoDB message insert failed")
    _store_message_fallback(doc)


def _normalize_message(doc: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(doc)
    if "_id" in normalized:
        normalized["_id"] = str(normalized["_id"])
    return normalized


async def _fetch_messages(user_id: str, session_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if db is not None:
        try:
            cursor = (
                db.messages.find({"user_id": user_id, "session_id": session_id})
                .sort("created_at", -1)
            )
            if limit is not None:
                cursor = cursor.limit(limit)
            docs = [_normalize_message(doc) async for doc in cursor]
            if docs:
                docs.reverse()
                return docs if limit is None else docs[-limit:]
        except PyMongoError:
            logger.exception("MongoDB message fetch failed")
    fallback = list(_fallback_messages.get((user_id, session_id), []))
    return fallback if limit is None else fallback[-limit:]


def _user_message_count(messages: List[Dict[str, Any]]) -> int:
    return sum(1 for msg in messages if msg.get("role") == "user")


async def _record_episode(user_id: str, episode: Dict[str, Any]) -> None:
    if db is not None:
        try:
            await db.episodes.insert_one(episode)
            store_episode_locally(user_id, episode)
            return
        except PyMongoError:
            logger.exception("MongoDB episode insert failed")
    store_episode_locally(user_id, episode)


async def _fetch_session_summaries(user_id: str) -> List[str]:
    summaries: List[str] = []
    if db is not None:
        try:
            cursor = (
                db.summaries.find({"user_id": user_id, "scope": "session"})
                .sort("created_at", -1)
            )
            async for doc in cursor:
                text = doc.get("text")
                if text:
                    summaries.append(text)
        except PyMongoError:
            logger.exception("MongoDB session summary fetch failed")
    fallback_docs = iter_fallback_summaries(user_id, scope="session")
    for doc in fallback_docs:
        text = doc.get("text")
        if text:
            summaries.append(text)
    return summaries


def _build_memory_use(
    short_window: List[Dict[str, Any]],
    session_summary: Optional[str],
    lifetime_summary: Optional[str],
    episodes: List[Dict[str, Any]],
) -> MemoryUse:
    episodic_facts = []
    for item in episodes:
        fact_text = str(item.get("fact") or item.get("text") or "").strip()
        if not fact_text:
            continue
        importance = float(item.get("importance", 0.0))
        episodic_facts.append(EpisodicFact(fact=fact_text, importance=importance))
    return MemoryUse(
        short_term_count=len(short_window),
        short_term_window=short_window,
        session_summary=session_summary,
        lifetime_summary=lifetime_summary,
        episodic_retrieved=episodic_facts,
    )


async def _recent_episodes(user_id: str, limit: int) -> List[Dict[str, Any]]:
    episodes = await get_recent_episodes(db, user_id, limit)
    result = []
    for item in episodes:
        normalized = dict(item)
        if "_id" in normalized:
            normalized["_id"] = str(normalized["_id"])
        result.append(normalized)
    return result


async def _daily_counts(user_id: str) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = {}
    if db is not None:
        try:
            pipeline = [
                {"$match": {"user_id": user_id}},
                {
                    "$group": {
                        "_id": {
                            "$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}
                        },
                        "count": {"$sum": 1},
                    }
                },
                {"$sort": {"_id": 1}},
            ]
            cursor = db.messages.aggregate(pipeline)
            async for doc in cursor:
                key = doc.get("_id")
                if isinstance(key, str):
                    counts[key] = int(doc.get("count", 0))
        except PyMongoError:
            logger.exception("MongoDB daily count aggregation failed")
    if not counts:
        for (uid, _session_id), messages in _fallback_messages.items():
            if uid != user_id:
                continue
            for msg in messages:
                created = msg.get("created_at")
                if isinstance(created, datetime):
                    key = created.date().isoformat()
                else:
                    key = datetime.now(timezone.utc).date().isoformat()
                counts[key] = counts.get(key, 0) + 1
    entries = [{"date": key, "count": value} for key, value in counts.items()]
    entries.sort(key=lambda item: item["date"])
    return entries


def _serialize_summary(doc: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "scope": doc.get("scope"),
        "session_id": doc.get("session_id"),
        "text": doc.get("text"),
    }
    created = doc.get("created_at")
    if isinstance(created, datetime):
        payload["created_at"] = created.isoformat()
    else:
        payload["created_at"] = None
    return payload


async def _recent_summaries(user_id: str, limit: int) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    if db is not None:
        try:
            cursor = (
                db.summaries.find({"user_id": user_id})
                .sort("created_at", -1)
                .limit(limit)
            )
            summaries.extend([_serialize_summary(doc) async for doc in cursor])
        except PyMongoError:
            logger.exception("MongoDB recent summaries fetch failed")
    if len(summaries) < limit:
        fallback = iter_fallback_summaries(user_id, scope=None)
        fallback.sort(key=lambda d: d.get("created_at") or datetime.min, reverse=True)
        for doc in fallback:
            summaries.append(_serialize_summary(doc))
            if len(summaries) >= limit:
                break
    seen = set()
    unique: List[Dict[str, Any]] = []
    for item in summaries:
        key = (item.get("scope"), item.get("session_id"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= limit:
            break
    return unique


@app.on_event("shutdown")
async def _close_client() -> None:
    if mongo_client is not None:
        mongo_client.close()


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    session_id = request.session_id or DEFAULT_SESSION
    user_doc = {
        "user_id": request.user_id,
        "session_id": session_id,
        "role": "user",
        "content": request.message,
        "created_at": datetime.now(timezone.utc),
    }
    await _store_message(user_doc)
    history = await _fetch_messages(request.user_id, session_id, limit=settings.short_term_n * 4)
    short_window = history[-settings.short_term_n :]
    latest_session, latest_lifetime = await get_latest_summaries(db, request.user_id, session_id)
    facts = await extract_episodic_facts(request.message)
    for fact, importance in facts:
        episode_doc = {
            "user_id": request.user_id,
            "session_id": session_id,
            "fact": fact,
            "importance": importance,
            "embedding": await embed_text(fact),
            "created_at": datetime.now(timezone.utc),
        }
        await _record_episode(request.user_id, episode_doc)
    episodes = await retrieve_top_episodes(
        db,
        request.user_id,
        request.message,
        settings.top_k_episodes,
    )
    episodic_line = format_episode_line(episodes)
    fallback_text = request.message
    prompt_messages = assemble_prompt(
        PRIMER,
        latest_session,
        latest_lifetime,
        short_window,
        request.message,
        episodic_line,
    )
    reply = await generate_text(prompt_messages, fallback_text)
    assistant_doc = {
        "user_id": request.user_id,
        "session_id": session_id,
        "role": "assistant",
        "content": reply,
        "created_at": datetime.now(timezone.utc),
    }
    await _store_message(assistant_doc)
    history.append(_normalize_message(assistant_doc))
    short_window = history[-settings.short_term_n :]
    user_message_total = _user_message_count(history)
    session_summary: Optional[str] = None
    lifetime_summary: Optional[str] = None
    if user_message_total and user_message_total % settings.summarize_every_user_msgs == 0:
        session_summary = await summarize_messages(short_window)
        if session_summary:
            await upsert_summary(db, request.user_id, session_id, "session", session_summary)
        summaries = await _fetch_session_summaries(request.user_id)
        lifetime_text = await condense_lifetime(summaries)
        if lifetime_text:
            lifetime_summary = lifetime_text
            await upsert_summary(db, request.user_id, None, "user", lifetime_text)
    latest_session, latest_lifetime = await get_latest_summaries(db, request.user_id, session_id)
    session_summary = session_summary or latest_session
    lifetime_summary = lifetime_summary or latest_lifetime
    memory_use = _build_memory_use(short_window, session_summary, lifetime_summary, episodes)
    return ChatResponse(reply=reply, used=memory_use)


@app.get("/api/memory/{user_id}")
async def memory_view(user_id: str) -> Dict[str, Any]:
    messages = await _fetch_messages(user_id, DEFAULT_SESSION, limit=16)
    latest_session, latest_lifetime = await get_latest_summaries(db, user_id, DEFAULT_SESSION)
    episodes = await _recent_episodes(user_id, 20)
    return {
        "messages": messages,
        "session_summary": latest_session,
        "lifetime_summary": latest_lifetime,
        "episodes": [item.get("fact") or item.get("text") for item in episodes if item.get("fact") or item.get("text")],
    }


@app.get("/api/aggregate/{user_id}")
async def aggregate_view(user_id: str) -> Dict[str, Any]:
    counts = await _daily_counts(user_id)
    summaries = await _recent_summaries(user_id, limit=4)
    return {"daily_counts": counts, "summaries": summaries}
