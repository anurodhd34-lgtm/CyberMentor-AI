"""
Learner model for CyberMentor AI (overlay + performance history).

Stores only pseudonymous, session-scoped interaction data needed for adaptation
(data minimisation): no names, emails or other personal data are collected.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

LEVELS = ["Beginner", "Intermediate", "Advanced"]


@dataclass
class Attempt:
    question_id: str
    topic: str
    difficulty: str
    correct: bool
    misconceptions: list[str]
    timestamp: str


@dataclass
class LearnerModel:
    current_level: str = "Beginner"
    attempts: list[Attempt] = field(default_factory=list)
    completed_topics: list[str] = field(default_factory=list)
    viewed_topics: list[str] = field(default_factory=list)
    consecutive_correct: int = 0
    consecutive_incorrect: int = 0
    misconception_counts: dict[str, int] = field(default_factory=dict)
    level_history: list[str] = field(default_factory=lambda: ["Beginner"])

    # ------------------------------------------------------------ updates
    def record(self, question_id: str, topic: str, difficulty: str, correct: bool,
               misconceptions: list[str] | None = None) -> Attempt:
        if difficulty not in LEVELS:
            raise ValueError(f"Unknown difficulty: {difficulty}")
        if not question_id or not topic:
            raise ValueError("question_id and topic are required")
        attempt = Attempt(question_id, topic, difficulty, bool(correct),
                          list(misconceptions or []) if not correct else [],
                          datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.attempts.append(attempt)
        if correct:
            self.consecutive_correct += 1
            self.consecutive_incorrect = 0
        else:
            self.consecutive_incorrect += 1
            self.consecutive_correct = 0
            for m in attempt.misconceptions:
                self.misconception_counts[m] = self.misconception_counts.get(m, 0) + 1
        return attempt

    def mark_viewed(self, topic: str) -> None:
        if topic not in self.viewed_topics:
            self.viewed_topics.append(topic)

    def set_level(self, level: str) -> None:
        if level not in LEVELS:
            raise ValueError(level)
        if level != self.current_level:
            self.current_level = level
            self.level_history.append(level)

    # ------------------------------------------------------------ queries
    @property
    def total(self) -> int:
        return len(self.attempts)

    @property
    def correct_count(self) -> int:
        return sum(a.correct for a in self.attempts)

    @property
    def accuracy(self) -> float:
        return round(100 * self.correct_count / self.total, 1) if self.total else 0.0

    def topic_stats(self) -> dict[str, dict]:
        stats: dict[str, dict] = {}
        for a in self.attempts:
            s = stats.setdefault(a.topic, {"attempted": 0, "correct": 0})
            s["attempted"] += 1
            s["correct"] += int(a.correct)
        for s in stats.values():
            s["accuracy"] = round(100 * s["correct"] / s["attempted"], 1)
        return stats

    def recent_topic_errors(self, topic: str, window: int = 3) -> int:
        recent = [a for a in self.attempts if a.topic == topic][-window:]
        return sum(not a.correct for a in recent)

    def answered_ids(self) -> set[str]:
        return {a.question_id for a in self.attempts}

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "LearnerModel":
        data = json.loads(text)
        data["attempts"] = [Attempt(**a) for a in data.get("attempts", [])]
        return cls(**data)
