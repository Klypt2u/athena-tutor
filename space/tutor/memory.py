"""Conversation memory that survives a reload.

The chat client already keeps its messages in ``localStorage``. This module is the
server-side half: it remembers a conversation by a stable session id, so follow-up
questions can be resolved, and so facts the student states explicitly ("my name is
Sam", "remember the test is on Friday") can be recalled in a later turn.

What is stored is deliberately small and inspectable: the last 200 turns, a handful of
facts, and short notes. No page contents, no screen OCR, no model state. The file for a
session is a plain JSON document under ``data/memory`` (or a temp directory when the
Space's filesystem is read-only). A session id is hashed before it is used as a file
name, so a hostile id cannot escape the directory.

Memory is a convenience, not a hidden personality: everything it knows can be read back
with "what do you remember?", and removed with "forget everything".
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

MAX_TURNS = 200
MAX_TURN_CHARS = 4000
MAX_NOTES = 40


def new_session() -> str:
    return uuid.uuid4().hex


def _memory_dir() -> Path:
    override = os.environ.get("ATHENA_MEMORY_DIR")
    if override:
        path = Path(override)
        path.mkdir(parents=True, exist_ok=True)
        return path

    root = Path(__file__).resolve().parents[2]
    preferred = root / "data" / "memory"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write-test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return preferred
    except OSError:
        # Hugging Face Spaces can mount the repository read-only. Losing memory on a
        # restart is acceptable; crashing the tutor is not.
        fallback = Path(tempfile.gettempdir()) / "athena-memory"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _number_word(text: str) -> str:
    """Trim punctuation a student types around a name or a fact."""
    return text.strip().strip(" \t\r\n.,!?;:\"'“”‘’")


_NAME = re.compile(
    r"\b(?:my name is|call me|you can call me|i(?:'m| am) called)\s+"
    r"([A-Za-z][A-Za-z'’\-]*(?:\s+[A-Z][A-Za-z'’\-]*)?)",
    re.IGNORECASE,
)
_GRADE = re.compile(
    r"\bi(?:'m| am)\s+(?:in\s+)?(?:grade|year)\s+(\d{1,2})\b", re.IGNORECASE
)
_FAVOURITE = re.compile(
    r"\bmy\s+(favourite|favorite)\s+([a-z ]{2,24}?)\s+is\s+(.+?)(?:[.!?](?:\s|$)|$)",
    re.IGNORECASE,
)
_LIVE = re.compile(r"\bi live in\s+([A-Za-z][A-Za-z .'\-]{1,60})", re.IGNORECASE)
_REMEMBER = re.compile(r"^\s*(?:please\s+)?remember(?:\s+that)?\s+(.+)$", re.IGNORECASE)
_NOT_A_NAME = {
    "not", "a", "an", "the", "so", "just", "going", "trying", "sorry", "here",
    "back", "sure", "fine", "good", "bad", "done", "okay", "ok",
}

_RECALL_NAME = re.compile(
    r"\b(?:what(?:'s|s| is) my name|who am i|do you (?:still )?remember me|"
    r"remember my name)\b",
    re.IGNORECASE,
)
_RECALL_ALL = re.compile(
    r"\b(?:what do you remember|what have i told you|what do you know about me|"
    r"what have you remembered)\b",
    re.IGNORECASE,
)
_RECALL_LAST_Q = re.compile(
    r"\b(?:what did i (?:just )?ask|what was my (?:last|previous) question|"
    r"repeat my question)\b",
    re.IGNORECASE,
)
_RECALL_LAST_A = re.compile(
    r"\b(?:what did you (?:just )?say|repeat that|say that again|what was your answer)\b",
    re.IGNORECASE,
)
_FORGET_ALL = re.compile(
    r"\b(?:forget everything|forget all of (?:this|it)|clear (?:your|the) memory|"
    r"forget me|wipe (?:your|the) memory)\b",
    re.IGNORECASE,
)
_FORGET_NAME = re.compile(r"\bforget my name\b", re.IGNORECASE)

_FOLLOW_UP = re.compile(
    r"^(?:and|also|then|so|but|why|how|what about|how about|what if|tell me more|"
    r"more|again|explain that|explain it|does it|do they|is that|are they|really|"
    r"eli5)\b",
    re.IGNORECASE,
)
_PRONOUN = re.compile(r"\b(?:it|that|this|they|them|those|these)\b", re.IGNORECASE)


class MemoryStore:
    """A tiny JSON-backed store, one file per session."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = Path(directory) if directory is not None else _memory_dir()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: dict[str, dict] = {}

    def _path(self, session: str) -> Path:
        digest = hashlib.sha256(session.encode("utf-8")).hexdigest()[:32]
        return self.directory / f"{digest}.json"

    def _blank(self, session: str) -> dict:
        return {
            "session": session,
            "turns": [],
            "facts": {},
            "notes": [],
            "updated": time.time(),
        }

    def load(self, session: str) -> dict:
        if not session:
            return self._blank("")
        with self._lock:
            if session in self._cache:
                return self._cache[session]
            if len(self._cache) >= 512:
                # A public Space must not grow without bound just because someone
                # invents session ids.
                self._cache.pop(next(iter(self._cache)))
            path = self._path(session)
            record = self._blank(session)
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                saved = None
            if isinstance(saved, dict):
                record["turns"] = saved.get("turns", [])[-MAX_TURNS:]
                record["facts"] = {
                    str(key): str(value) for key, value in saved.get("facts", {}).items()
                }
                record["notes"] = [str(note) for note in saved.get("notes", [])][-MAX_NOTES:]
            self._cache[session] = record
            return record

    def _save(self, session: str, record: dict) -> None:
        if not session:
            return
        record["updated"] = time.time()
        record["turns"] = record["turns"][-MAX_TURNS:]
        record["notes"] = record["notes"][-MAX_NOTES:]
        path = self._path(session)
        temporary = path.with_suffix(".tmp")
        with self._lock:
            try:
                temporary.write_text(
                    json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                os.replace(temporary, path)
            except OSError:
                # A full or read-only disk must not take the tutor down.
                temporary.unlink(missing_ok=True)

    def add_turn(self, session: str, role: str, content: str) -> None:
        if not session or role not in {"user", "assistant"}:
            return
        text = (content or "").strip()
        if not text:
            return
        with self._lock:
            record = self.load(session)
            record["turns"].append(
                {
                    "role": role,
                    "content": text[:MAX_TURN_CHARS],
                    "at": time.time(),
                }
            )
            self._save(session, record)

    def remember_exchange(
        self, session: str, question: str, answer: str, topic: str = ""
    ) -> None:
        if not session:
            return
        self.add_turn(session, "user", question)
        self.add_turn(session, "assistant", answer)
        if topic:
            with self._lock:
                record = self.load(session)
                record["facts"]["__last_topic"] = topic[:160]
                self._save(session, record)

    def history(self, session: str, limit: int = 8) -> list[dict]:
        return self.load(session)["turns"][-limit:]

    def last_user(self, session: str) -> str:
        for turn in reversed(self.load(session)["turns"]):
            if turn["role"] == "user":
                return turn["content"]
        return ""

    def last_assistant(self, session: str) -> str:
        for turn in reversed(self.load(session)["turns"]):
            if turn["role"] == "assistant":
                return turn["content"]
        return ""

    def last_topic(self, session: str) -> str:
        return self.load(session)["facts"].get("__last_topic", "")

    def facts(self, session: str) -> dict[str, str]:
        return {
            key: value
            for key, value in self.load(session)["facts"].items()
            if not key.startswith("__")
        }

    def notes(self, session: str) -> list[str]:
        return list(self.load(session)["notes"])

    def clear(self, session: str) -> None:
        if not session:
            return
        with self._lock:
            self._cache.pop(session, None)
            try:
                self._path(session).unlink(missing_ok=True)
            except OSError:
                pass

    # ------------------------------------------------------------- statements

    def remember_statement(self, session: str, text: str) -> str | None:
        """Notice a fact the student wants remembered, and confirm it."""
        if not session:
            return None
        question = (text or "").strip()
        if not question:
            return None

        # "Do you remember my name?" is a question, not an instruction.
        if re.match(r"^(?:do|did|can|could|would|will)\b", question, re.IGNORECASE):
            return None

        name_match = _NAME.search(question)
        if name_match:
            name = _number_word(name_match.group(1))
            if name and name.lower() not in _NOT_A_NAME and len(name) <= 60:
                with self._lock:
                    record = self.load(session)
                    record["facts"]["name"] = name
                    self._save(session, record)
                return f"Got it — I'll remember your name is **{name}**."

        grade_match = _GRADE.search(question)
        if grade_match:
            grade = grade_match.group(1)
            with self._lock:
                record = self.load(session)
                record["facts"]["grade"] = grade
                self._save(session, record)
            return f"Got it — I'll remember you're in **grade {grade}**."

        favourite = _FAVOURITE.search(question)
        if favourite:
            key = f"{favourite.group(1).lower()} {favourite.group(2).strip()}"
            value = _number_word(favourite.group(3))
            if value:
                with self._lock:
                    record = self.load(session)
                    record["facts"][key] = value[:120]
                    self._save(session, record)
                return f"Got it — I'll remember your {key} is **{value[:120]}**."

        live = _LIVE.search(question)
        if live:
            place = _number_word(live.group(1))
            # "I live in London and I am 12" should store London, not the rest.
            place = re.split(r"\b(?:and|but|because)\b|[,.;]", place)[0].strip()
            if place:
                with self._lock:
                    record = self.load(session)
                    record["facts"]["location"] = place[:100]
                    self._save(session, record)
                return f"Got it — I'll remember you live in **{place[:100]}**."

        note = _REMEMBER.match(question)
        if note:
            content = _number_word(note.group(1))
            if not content:
                return None
            with self._lock:
                record = self.load(session)
                record["notes"].append(content[:300])
                self._save(session, record)
            return f"Noted — I'll remember: _{content[:300]}_"

        return None

    def recall_statement(self, session: str, text: str) -> str | None:
        """Answer a question about the conversation itself, or return None."""
        question = (text or "").strip()
        if not question:
            return None

        if _FORGET_ALL.search(question):
            if not session:
                return "There is no saved conversation to forget."
            self.clear(session)
            return "Done — I've forgotten this conversation. A new chat starts clean."

        if _FORGET_NAME.search(question):
            if not session:
                return "There is no saved conversation to change."
            with self._lock:
                record = self.load(session)
                record["facts"].pop("name", None)
                self._save(session, record)
            return "Done — I've forgotten your name."

        if not session and (
            _RECALL_NAME.search(question)
            or _RECALL_ALL.search(question)
            or _RECALL_LAST_Q.search(question)
            or _RECALL_LAST_A.search(question)
        ):
            return (
                "This request did not include a session id, so I have no saved "
                "conversation to look in. The local web app sends one automatically; "
                "API clients should send the same `session` on each request."
            )

        if _RECALL_NAME.search(question):
            if not session:
                return (
                    "This request did not include a session id, so I have no saved "
                    "conversation to look in. The local web app sends one automatically."
                )
            name = self.load(session)["facts"].get("name")
            if name:
                return f"Your name is **{name}**. You told me earlier in this conversation."
            return "You haven't told me your name yet. Say **my name is …** and I'll remember it."

        if _RECALL_ALL.search(question):
            if not session:
                return (
                    "This request did not include a session id, so I have no saved "
                    "conversation to look in."
                )
            record = self.load(session)
            facts = self.facts(session)
            lines = ["### What I remember", ""]
            if facts:
                for key, value in facts.items():
                    label = key if key != "location" else "where you live"
                    lines.append(f"- **{label}:** {value}")
            if record["notes"]:
                lines += ["", "**Notes you asked me to keep:**"]
                lines += [f"- {note}" for note in record["notes"][-8:]]
            if not facts and not record["notes"]:
                lines.append(
                    "You haven't asked me to remember any facts yet. I do keep the "
                    "conversation itself, so follow-up questions like **what about…** work."
                )
            topic = self.last_topic(session)
            if topic:
                lines += ["", f"The last thing we looked at was **{topic}**."]
            return "\n".join(lines)

        if _RECALL_LAST_Q.search(question):
            last = self.last_user(session)
            if last:
                return f"Your last question was: _{last}_"
            return "This is the first question in this conversation."

        if _RECALL_LAST_A.search(question):
            last = self.last_assistant(session)
            if last:
                return f"Here is what I said:\n\n{last}"
            return "I haven't answered anything in this conversation yet."

        return None

    def followup_query(self, session: str, question: str) -> str:
        """Add the previous question when the new one only makes sense in context."""
        if not session:
            return question
        previous = self.last_user(session)
        if not previous:
            return question
        text = (question or "").strip()
        words = re.findall(r"[A-Za-z0-9'’]+", text)
        if not words:
            return question
        starts_followup = bool(_FOLLOW_UP.match(text))
        pronoun_only = len(words) <= 5 and bool(_PRONOUN.search(text))
        if starts_followup or pronoun_only:
            return f"{previous} {text}"
        return question


_STORE: MemoryStore | None = None


def get_memory() -> MemoryStore:
    global _STORE
    if _STORE is None:
        _STORE = MemoryStore()
    return _STORE
