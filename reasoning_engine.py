"""
Transparent rule-based reasoning engine for CyberMentor AI.

The engine applies indicator definitions retrieved from the ontology (cue
keywords, detection method, weight and recommended defensive actions) to a
fictional training scenario, then produces an explainable educational
classification.

IMPORTANT LIMITATION: this is an educational demonstrator operating on
structured, fictional scenarios. It is NOT a production phishing filter and
its outputs must not be used to judge real messages.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ontology_manager import Indicator, OntologyManager, Scenario

PHISHING_THRESHOLD = 0.60     # prototype design choice, not an empirically validated cut-off
SUSPICIOUS_THRESHOLD = 0.25
LABELS = ("phishing", "suspicious", "legitimate")


def registered_domain(value: str) -> str:
    """Return the last two DNS labels (sufficient for the reserved .example test domains)."""
    if not value:
        return ""
    host = value.strip().lower()
    if "@" in host:
        host = host.split("@", 1)[1]
    host = host.split("//")[-1].split("/")[0].split(":")[0]
    if "." not in host or " " in host:
        return ""
    parts = [p for p in host.split(".") if p]
    return ".".join(parts[-2:])


@dataclass
class Evidence:
    indicator: str
    label: str
    weight: float
    reason: str


@dataclass
class Assessment:
    scenario_id: str
    score: float
    classification: str
    evidence: list[Evidence] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    uncertainty_note: str = ""
    trace: list[str] = field(default_factory=list)

    @property
    def detected(self) -> set[str]:
        return {e.indicator for e in self.evidence}


class ReasoningEngine:
    def __init__(self, ontology: OntologyManager) -> None:
        self.ontology = ontology
        self.indicators: list[Indicator] = ontology.indicators()   # knowledge comes from OWL, not Python

    # ------------------------------------------------------------- detection
    def _detect(self, ind: Indicator, s: Scenario) -> str | None:
        text = f"{s.subject} {s.body}".lower()
        method = ind.method
        if method == "structural:sender_domain":
            if s.channel != "email" or not s.claimed_domain:
                return None   # SMS sender IDs cannot be checked structurally (they can be spoofed)
            sender = registered_domain(s.sender_address)
            claimed = registered_domain(s.claimed_domain)
            if sender and claimed and sender != claimed:
                return f"sender domain '{sender}' differs from the claimed organisation's domain '{claimed}'"
            return None
        if method == "structural:link_domain":
            if not s.link_target:
                return None
            target = registered_domain(s.link_target)
            shown = registered_domain(s.link_text)
            claimed = registered_domain(s.claimed_domain)
            if shown and shown != target:
                return f"link text shows '{shown}' but points to '{target}'"
            if claimed and target != claimed:
                return f"link points to '{target}', not the claimed organisation's domain '{claimed}'"
            return None
        if method == "structural:shortener":
            target = registered_domain(s.link_target)
            if target and target in ind.keywords:
                return f"link uses the shortening service '{target}'"
            return None
        if method == "structural:attachment":
            name = (s.attachment or "").lower()
            for ext in ind.keywords:
                if name.endswith(ext):
                    return f"attachment '{s.attachment}' has the risky file type '{ext}'"
            return None
        # keyword method
        for kw in ind.keywords:
            if kw in text:
                return f"message contains the cue '{kw}'"
        return None

    # ------------------------------------------------------------ assessment
    def assess(self, s: Scenario) -> Assessment:
        evidence, trace = [], []
        for ind in self.indicators:
            reason = self._detect(ind, s)
            trace.append(f"{ind.id} [{ind.method}] -> {'FIRED: ' + reason if reason else 'not fired'}")
            if reason:
                evidence.append(Evidence(ind.id, ind.label, ind.weight, reason))
        score = round(min(1.0, sum(e.weight for e in evidence)), 2)
        if score >= PHISHING_THRESHOLD:
            label = "phishing"
            note = "Several independent indicators combine. This is strong evidence of phishing, but not proof."
        elif score >= SUSPICIOUS_THRESHOLD:
            label = "suspicious"
            note = "Some indicators are present. Verify through a trusted channel before acting."
        else:
            label = "legitimate"
            note = ("No strong indicators were detected. Under the open-world assumption, the absence of evidence "
                    "is not evidence of safety: if the request is unexpected, still verify it.")
        trace.append(f"score = min(1, sum of weights) = {score}; thresholds: phishing >= {PHISHING_THRESHOLD}, "
                     f"suspicious >= {SUSPICIOUS_THRESHOLD} -> {label}")
        actions: list[str] = []
        for e in sorted(evidence, key=lambda e: -e.weight):
            for a in self.ontology.individual(e.indicator).all("recommendsDefensiveAction"):
                if a not in actions:
                    actions.append(a)
        if not actions:
            actions = ["Act_ProceedWithCaution"]
        return Assessment(s.id, score, label, evidence, actions, note, trace)

    # --------------------------------------------------------------- grading
    def grade_scenario_response(self, s: Scenario, chosen_label: str, chosen_action: str,
                                chosen_indicators: list[str]) -> dict:
        """Compare a learner's response with the expert-labelled ground truth stored in the ontology."""
        if chosen_label not in LABELS:
            raise ValueError(f"Classification must be one of {LABELS}")
        truth = set(s.indicators)
        chosen = set(chosen_indicators or [])
        tp = len(truth & chosen)
        precision = tp / len(chosen) if chosen else (1.0 if not truth else 0.0)
        recall = tp / len(truth) if truth else 1.0
        label_ok = chosen_label == s.expected_classification
        action_ok = chosen_action in s.actions
        return {
            "label_correct": label_ok, "action_correct": action_ok, "correct": label_ok and action_ok,
            "indicator_precision": round(precision, 2), "indicator_recall": round(recall, 2),
            "missed_indicators": sorted(truth - chosen), "extra_indicators": sorted(chosen - truth),
        }

    def explain(self, s: Scenario) -> dict:
        """Explanation shown to the learner: expert indicators + engine evidence + ontology concepts."""
        a = self.assess(s)
        concepts = []
        if s.threat:
            concepts.append(self.ontology.label(s.threat))
        for i in s.indicators:
            concepts.append(self.ontology.label(i))
        return {
            "expected": s.expected_classification,
            "engine": a.classification,
            "score": a.score,
            "evidence": [(e.label, e.reason) for e in a.evidence],
            "expert_indicators": [self.ontology.label(i) for i in s.indicators],
            "recommended_actions": [self.ontology.label(x) for x in s.actions],
            "action_detail": [self.ontology.individual(x).get("conceptDescription", "") for x in s.actions],
            "concepts": concepts,
            "uncertainty": a.uncertainty_note,
            "explanation": s.explanation,
            "trace": a.trace,
        }
