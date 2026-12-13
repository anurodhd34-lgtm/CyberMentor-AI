"""
Adaptive tutoring engine (pedagogical model) for CyberMentor AI.

Implements transparent, rule-based adaptation. Thresholds are PROTOTYPE DESIGN
CHOICES taken from mastery-learning practice, not empirically validated values.

Decision table
--------------
R1  >= 3 consecutive correct and level < Advanced  -> increase difficulty, reset streak
R2  >= 3 consecutive correct and level == Advanced -> retain (maximum level reached)
R3  >= 2 consecutive incorrect                      -> recommend additional explanation of the topic
R4  >= 2 errors in the last 3 attempts on a topic   -> recommend the topic's direct prerequisite(s)
R5  same misconception observed >= 2 times          -> recommend the misconception's resource
R6  otherwise                                       -> retain difficulty
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from learner_model import LEVELS, LearnerModel
from ontology_manager import OntologyManager, Question

PROMOTE_AFTER = 3
EXPLAIN_AFTER = 2
PREREQ_ERRORS, PREREQ_WINDOW = 2, 3
MISCONCEPTION_REPEAT = 2


@dataclass
class Recommendation:
    kind: str          # "explanation" | "prerequisite" | "resource" | "question" | "topic"
    target: str
    reason: str
    rule: str


@dataclass
class AdaptationResult:
    previous_level: str
    new_level: str
    rules_fired: list[str] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)
    message: str = ""


class TutoringEngine:
    def __init__(self, ontology: OntologyManager, seed: int | None = None) -> None:
        self.ontology = ontology
        self.rng = random.Random(seed)

    # ----------------------------------------------------------- answers
    def check_mcq(self, q: Question, chosen: str) -> dict:
        if not chosen:
            raise ValueError("No answer selected")
        letter = chosen.strip()[0].upper()
        valid = [o.split(")")[0] for o in q.options]
        if letter not in valid:
            raise ValueError(f"Answer must be one of {valid}")
        correct = letter == q.correct
        correct_text = next(o for o in q.options if o.startswith(q.correct + ")"))
        feedback = [] if correct else [(self.ontology.label(m), self.ontology.misconception_feedback(m))
                                       for m in q.misconceptions]
        return {"correct": correct, "correct_option": correct_text, "explanation": q.explanation,
                "misconception_feedback": feedback}

    # --------------------------------------------------------- adaptation
    def adapt(self, learner: LearnerModel, last_topic: str) -> AdaptationResult:
        prev = learner.current_level
        res = AdaptationResult(prev, prev)
        idx = LEVELS.index(prev)
        if learner.consecutive_correct >= PROMOTE_AFTER:
            if idx < len(LEVELS) - 1:
                learner.set_level(LEVELS[idx + 1])
                learner.consecutive_correct = 0
                res.rules_fired.append("R1")
                res.message = (f"{PROMOTE_AFTER} correct answers in a row: difficulty increased from {prev} "
                               f"to {learner.current_level}.")
            else:
                res.rules_fired.append("R2")
                res.message = "You are already at the highest difficulty level. Keep practising to consolidate."
        if learner.consecutive_incorrect >= EXPLAIN_AFTER:
            res.rules_fired.append("R3")
            res.recommendations.append(Recommendation(
                "explanation", last_topic,
                f"{learner.consecutive_incorrect} incorrect answers in a row: revisit the explanation of "
                f"'{self.ontology.label(last_topic)}'.", "R3"))
        if learner.recent_topic_errors(last_topic, PREREQ_WINDOW) >= PREREQ_ERRORS:
            prereqs = self.ontology.direct_prerequisites(last_topic)
            res.rules_fired.append("R4")
            if prereqs:
                for p in prereqs:
                    res.recommendations.append(Recommendation(
                        "prerequisite", p,
                        f"Repeated errors in '{self.ontology.label(last_topic)}': the ontology lists "
                        f"'{self.ontology.label(p)}' as a prerequisite.", "R4"))
            else:
                res.recommendations.append(Recommendation(
                    "explanation", last_topic,
                    f"Repeated errors in '{self.ontology.label(last_topic)}', which has no prerequisite: review this module.",
                    "R4"))
        for m, count in sorted(learner.misconception_counts.items()):
            if count >= MISCONCEPTION_REPEAT:
                for r in self.ontology.resources_for(m):
                    rec = Recommendation("resource", r.name,
                                         f"The misconception '{self.ontology.label(m)}' has appeared {count} times.", "R5")
                    if all(x.target != rec.target for x in res.recommendations):
                        res.recommendations.append(rec)
                if "R5" not in res.rules_fired:
                    res.rules_fired.append("R5")
        if not res.rules_fired or res.rules_fired == ["R5"]:
            res.rules_fired.insert(0, "R6")
            if not res.message:
                res.message = f"Difficulty retained at {learner.current_level}."
        res.new_level = learner.current_level
        return res

    # ----------------------------------------------------- recommendation
    def next_question(self, learner: LearnerModel, topic: str | None = None) -> tuple[Question | None, str]:
        """Select the next multiple-choice question and explain why it was chosen."""
        answered = learner.answered_ids()
        stats = learner.topic_stats()
        level = learner.current_level
        pool = [q for q in self.ontology.questions(topic=topic, difficulty=level) if q.id not in answered]
        reason_level = f"matches your current level ({level})"
        if not pool:
            pool = [q for q in self.ontology.questions(topic=topic) if q.id not in answered]
            pool.sort(key=lambda q: abs(LEVELS.index(q.difficulty) - LEVELS.index(level)))
            reason_level = "is the closest available level (no unanswered questions remain at your level)"
            if pool:
                nearest = pool[0].difficulty
                pool = [q for q in pool if q.difficulty == nearest]
        if not pool:
            return None, "All questions for this selection have been answered. Reset the session to practise again."

        def priority(q: Question) -> tuple[int, str]:
            s = stats.get(q.topic)
            if s and s["attempted"] >= 2 and s["accuracy"] < 60:
                return 3, f"you are finding '{self.ontology.label(q.topic)}' difficult ({s['accuracy']}% correct)"
            if not s:
                return 2, f"you have not yet practised '{self.ontology.label(q.topic)}'"
            return 1, f"it consolidates '{self.ontology.label(q.topic)}'"

        scored = [(priority(q), q) for q in pool]
        best = max(p[0] for p, _ in scored)
        candidates = [(p, q) for p, q in scored if p[0] == best]
        (_, why), choice = self.rng.choice(candidates)
        return choice, f"Selected because it {reason_level} and {why}."

    def next_scenario(self, learner: LearnerModel):
        answered = learner.answered_ids()
        pool = [s for s in self.ontology.scenarios(difficulty=learner.current_level) if s.id not in answered]
        if not pool:
            pool = [s for s in self.ontology.scenarios() if s.id not in answered]
        return self.rng.choice(pool) if pool else None

    def recommend_activities(self, learner: LearnerModel, limit: int = 5) -> list[Recommendation]:
        recs: list[Recommendation] = []
        stats = learner.topic_stats()
        topics = self.ontology.topics()
        for t in topics:
            s = stats.get(t.name)
            if s and s["attempted"] >= 2 and s["accuracy"] < 60:
                for p in self.ontology.direct_prerequisites(t.name):
                    ps = stats.get(p)
                    if not ps or ps["accuracy"] < 80:
                        recs.append(Recommendation("prerequisite", p,
                                                   f"Strengthen '{self.ontology.label(p)}' before retrying "
                                                   f"'{self.ontology.label(t.name)}'.", "R4"))
                recs.append(Recommendation("topic", t.name, f"Accuracy in '{self.ontology.label(t.name)}' is "
                                           f"{s['accuracy']}%. Review the module and retry.", "weak-topic"))
        for m, c in sorted(learner.misconception_counts.items(), key=lambda kv: -kv[1]):
            if c >= MISCONCEPTION_REPEAT:
                for r in self.ontology.resources_for(m):
                    recs.append(Recommendation("resource", r.name, f"Addresses the misconception "
                                               f"'{self.ontology.label(m)}' ({c} times).", "R5"))
        for t in topics:
            prereqs_ok = all(p in learner.viewed_topics or p in stats for p in self.ontology.direct_prerequisites(t.name))
            if t.name not in stats and t.name not in learner.viewed_topics and prereqs_ok:
                recs.append(Recommendation("topic", t.name, f"Next unexplored module whose prerequisites you have "
                                           f"covered: '{self.ontology.label(t.name)}'.", "sequencing"))
                break
        seen, unique = set(), []
        for r in recs:
            if (r.kind, r.target) not in seen:
                seen.add((r.kind, r.target))
                unique.append(r)
        return unique[:limit]
