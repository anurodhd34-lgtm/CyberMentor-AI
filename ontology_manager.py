"""
Ontology access layer for CyberMentor AI.

The OWL file is the single source of educational knowledge. This module loads it
and exposes typed, read-only views (topics, questions, scenarios, indicators ...)
to the rest of the application.

Two interchangeable back-ends are provided:

* ``Owlready2Backend`` (preferred) - loads the ontology with Owlready2 and can
  optionally run the HermiT reasoner (requires Java) to materialise inferred
  facts such as transitive prerequisites and inverse properties.
* ``RdfXmlBackend`` (fallback) - a small standard-library RDF/XML reader used when
  Owlready2 is not installed. It performs NO description-logic reasoning; the
  manager instead computes the transitive closure of ``hasPrerequisite`` and the
  inverse properties procedurally, and this is clearly distinguished from DL
  inference in the report.
"""
from __future__ import annotations

import logging
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Iterable

LOG = logging.getLogger("cybermentor.ontology")

NS = "http://www.semanticweb.org/cybermentor/ontology#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cybermentor_ontology.owl")
DIFFICULTY_ORDER = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}


class OntologyLoadError(RuntimeError):
    """Raised when the ontology cannot be found or parsed."""


# ---------------------------------------------------------------------------
# Neutral in-memory graph produced by either back-end
# ---------------------------------------------------------------------------
@dataclass
class Individual:
    name: str
    types: list[str] = field(default_factory=list)
    props: dict[str, list] = field(default_factory=dict)
    label: str | None = None

    def get(self, prop: str, default=None):
        values = self.props.get(prop, [])
        return values[0] if values else default

    def all(self, prop: str) -> list:
        return list(self.props.get(prop, []))


@dataclass
class Graph:
    classes: dict[str, list[str]]               # class -> direct parents
    individuals: dict[str, Individual]
    object_properties: dict[str, dict]          # name -> {characteristics, inverse, super}
    data_properties: set[str]
    backend: str
    reasoned: bool = False


def _local(uri: str | None) -> str | None:
    if uri is None:
        return None
    if uri.startswith("{"):          # ElementTree tag form: {namespace}local
        return uri.split("}", 1)[1]
    return uri.split("#")[-1] if "#" in uri else uri.rsplit("/", 1)[-1]


# ---------------------------------------------------------------------------
# Back-end 1: standard-library RDF/XML reader
# ---------------------------------------------------------------------------
class RdfXmlBackend:
    name = "rdfxml-stdlib"

    def load(self, path: str) -> Graph:
        try:
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError) as exc:
            raise OntologyLoadError(f"Cannot parse ontology '{path}': {exc}") from exc
        classes: dict[str, list[str]] = {}
        inds: dict[str, Individual] = {}
        oprops: dict[str, dict] = {}
        dprops: set[str] = set()
        about = f"{{{RDF}}}about"
        resource = f"{{{RDF}}}resource"
        for el in root:
            tag = el.tag
            subject = _local(el.get(about))
            if tag == f"{{{OWL}}}Class" and subject:
                parents = classes.setdefault(subject, [])
                for child in el.findall(f"{{{RDFS}}}subClassOf"):
                    if child.get(resource):
                        parents.append(_local(child.get(resource)))
            elif tag == f"{{{OWL}}}ObjectProperty" and subject:
                spec = oprops.setdefault(subject, {"characteristics": [], "inverse": None, "super": None})
                for child in el:
                    if child.tag == f"{{{RDF}}}type":
                        spec["characteristics"].append(_local(child.get(resource)).replace("Property", ""))
                    elif child.tag == f"{{{OWL}}}inverseOf":
                        spec["inverse"] = _local(child.get(resource))
                    elif child.tag == f"{{{RDFS}}}subPropertyOf":
                        spec["super"] = _local(child.get(resource))
            elif tag == f"{{{OWL}}}DatatypeProperty" and subject:
                dprops.add(subject)
            elif tag in (f"{{{OWL}}}NamedIndividual", f"{{{RDF}}}Description") and subject:
                ind = inds.get(subject)
                is_named = tag == f"{{{OWL}}}NamedIndividual"
                if ind is None and not is_named:
                    # rdf:Description blocks only add facts to individuals declared elsewhere
                    ind = Individual(subject)
                    inds[subject] = ind
                elif ind is None:
                    ind = Individual(subject)
                    inds[subject] = ind
                for child in el:
                    pname = _local(child.tag)
                    if child.tag == f"{{{RDF}}}type":
                        ind.types.append(_local(child.get(resource)))
                    elif child.tag == f"{{{RDFS}}}label":
                        ind.label = child.text
                    elif child.get(resource):
                        ind.props.setdefault(pname, []).append(_local(child.get(resource)))
                    else:
                        ind.props.setdefault(pname, []).append(self._cast(child))
        # drop non-individual Description blocks (e.g. disjointness axioms)
        inds = {k: v for k, v in inds.items() if k not in classes}
        return Graph(classes, inds, oprops, dprops, self.name)

    @staticmethod
    def _cast(el: ET.Element):
        dtype = _local(el.get(f"{{{RDF}}}datatype") or "string")
        text = el.text or ""
        if dtype == "integer":
            return int(text)
        if dtype == "decimal":
            return float(text)
        return text


# ---------------------------------------------------------------------------
# Back-end 2: Owlready2 (preferred)
# ---------------------------------------------------------------------------
class Owlready2Backend:
    name = "owlready2"

    def __init__(self, use_reasoner: bool = False) -> None:
        import owlready2  # noqa: F401  (raises ImportError if unavailable)
        self.use_reasoner = use_reasoner

    def load(self, path: str) -> Graph:
        import owlready2
        try:
            world = owlready2.World()
            onto = world.get_ontology("file://" + os.path.abspath(path)).load()
        except Exception as exc:  # Owlready2 raises several exception types
            raise OntologyLoadError(f"Owlready2 could not load '{path}': {exc}") from exc
        reasoned = False
        if self.use_reasoner:
            try:
                with onto:
                    owlready2.sync_reasoner_hermit(world, infer_property_values=True, debug=0)
                reasoned = True
            except Exception as exc:  # Java missing or inconsistency
                LOG.warning("HermiT reasoning skipped: %s", exc)
        classes = {c.name: [p.name for p in c.is_a if isinstance(p, owlready2.ThingClass)] for c in onto.classes()}
        oprops = {}
        for p in onto.object_properties():
            chars = [c.__name__.replace("Property", "") for c in p.is_a
                     if c in (owlready2.TransitiveProperty, owlready2.FunctionalProperty, owlready2.SymmetricProperty)]
            supers = [s.name for s in p.is_a if isinstance(s, owlready2.ObjectPropertyClass)]
            oprops[p.name] = {"characteristics": chars, "inverse": p.inverse_property.name if p.inverse_property else None,
                              "super": supers[0] if supers else None}
        dprops = {p.name for p in onto.data_properties()}
        inds: dict[str, Individual] = {}
        for i in onto.individuals():
            ind = Individual(i.name, [c.name for c in i.is_a if isinstance(c, owlready2.ThingClass)])
            ind.label = i.label.first() if i.label else None
            for prop in i.get_properties():
                if prop.name == "label":
                    continue
                values = prop[i]
                ind.props[prop.name] = [v.name if hasattr(v, "name") else (str(v) if isinstance(v, owlready2.locstr) else v)
                                        for v in values]
            inds[i.name] = ind
        return Graph(classes, inds, oprops, dprops, self.name, reasoned)


# ---------------------------------------------------------------------------
# Typed views used by the application
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Question:
    id: str
    topic: str
    difficulty: str
    text: str
    options: tuple[str, ...]
    correct: str
    explanation: str
    hint: str
    misconceptions: tuple[str, ...]
    is_scenario: bool = False


@dataclass(frozen=True)
class Scenario:
    id: str
    topic: str
    difficulty: str
    channel: str
    display_sender: str
    sender_address: str
    claimed_domain: str
    subject: str
    body: str
    link_text: str
    link_target: str
    attachment: str
    expected_classification: str
    indicators: tuple[str, ...]
    actions: tuple[str, ...]
    threat: str | None
    explanation: str
    hint: str
    misconceptions: tuple[str, ...]


@dataclass(frozen=True)
class Indicator:
    id: str
    label: str
    description: str
    weight: float
    method: str
    keywords: tuple[str, ...]
    actions: tuple[str, ...]
    category: str


class OntologyManager:
    """Loads the ontology once and answers knowledge-retrieval queries."""

    def __init__(self, path: str = DEFAULT_PATH, prefer_owlready: bool = True, use_reasoner: bool = False) -> None:
        if not os.path.exists(path):
            raise OntologyLoadError(f"Ontology file not found: {path}")
        self.path = path
        start = time.perf_counter()
        backend = None
        if prefer_owlready:
            try:
                backend = Owlready2Backend(use_reasoner=use_reasoner)
            except ImportError:
                LOG.info("Owlready2 not installed; using standard-library RDF/XML reader")
        backend = backend or RdfXmlBackend()
        self.graph = backend.load(path)
        self._materialise_procedural_inferences()
        self.load_seconds = time.perf_counter() - start
        self._validate_minimum_content()

    # ------------------------------------------------------------------ setup
    @property
    def backend_name(self) -> str:
        return self.graph.backend + (" + HermiT" if self.graph.reasoned else "")

    def _materialise_procedural_inferences(self) -> None:
        """Application-level closure for when no DL reasoner ran (NOT OWL inference)."""
        inds = self.graph.individuals
        # sub-property: hasDirectPrerequisite -> hasPrerequisite, then transitive closure
        for ind in inds.values():
            direct = ind.all("hasDirectPrerequisite")
            if direct:
                merged = ind.props.setdefault("hasPrerequisite", [])
                for d in direct:
                    if d not in merged:
                        merged.append(d)
        changed = True
        while changed:
            changed = False
            for ind in inds.values():
                current = ind.props.get("hasPrerequisite", [])
                for p in list(current):
                    for pp in inds[p].all("hasPrerequisite") if p in inds else []:
                        if pp not in current:
                            current.append(pp)
                            changed = True
        # inverse properties
        for prop, spec in self.graph.object_properties.items():
            inv = spec.get("inverse")
            if not inv:
                continue
            for ind in list(inds.values()):
                for target in ind.all(inv):
                    if target in inds:
                        vals = inds[target].props.setdefault(prop, [])
                        if ind.name not in vals:
                            vals.append(ind.name)

    def _validate_minimum_content(self) -> None:
        if not self.topics():
            raise OntologyLoadError("Ontology contains no LearningTopic individuals")
        if not self.questions():
            raise OntologyLoadError("Ontology contains no PracticeQuestion individuals")

    # ------------------------------------------------------- class utilities
    def superclasses(self, cls: str) -> set[str]:
        seen, stack = set(), [cls]
        while stack:
            c = stack.pop()
            for p in self.graph.classes.get(c, []):
                if p and p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def is_instance(self, ind_name: str, cls: str) -> bool:
        ind = self.graph.individuals.get(ind_name)
        if not ind:
            return False
        return any(t == cls or cls in self.superclasses(t) for t in ind.types)

    def instances_of(self, cls: str) -> list[Individual]:
        return [i for i in self.graph.individuals.values() if self.is_instance(i.name, cls)]

    def individual(self, name: str) -> Individual:
        try:
            return self.graph.individuals[name]
        except KeyError as exc:
            raise KeyError(f"Unknown ontology individual: {name}") from exc

    def label(self, name: str) -> str:
        ind = self.graph.individuals.get(name)
        if not ind:
            return name
        return ind.get("conceptName") or ind.get("resourceTitle") or ind.label or name

    # -------------------------------------------------------------- topics
    def topics(self) -> list[Individual]:
        return sorted(self.instances_of("LearningTopic"), key=lambda t: t.get("topicOrder", 99))

    def direct_prerequisites(self, topic: str) -> list[str]:
        return self.individual(topic).all("hasDirectPrerequisite")

    def all_prerequisites(self, topic: str) -> list[str]:
        return self.individual(topic).all("hasPrerequisite")

    def topic_concepts(self, topic: str) -> list[Individual]:
        return [self.individual(c) for c in self.individual(topic).all("coversConcept")]

    def resources_for(self, name: str) -> list[Individual]:
        return [self.individual(r) for r in self.individual(name).all("recommendsResource")]

    # ----------------------------------------------------------- questions
    def questions(self, topic: str | None = None, difficulty: str | None = None,
                  include_scenarios: bool = False) -> list[Question]:
        out = []
        for ind in self.instances_of("PracticeQuestion"):
            scenario = self.is_instance(ind.name, "TrainingScenario")
            if scenario and not include_scenarios:
                continue
            q = Question(
                id=ind.name, topic=ind.get("assessesTopic"), difficulty=ind.get("hasDifficulty"),
                text=ind.get("questionText", ""),
                options=tuple(sorted(ind.all("optionText"))) if not scenario
                else ("phishing", "suspicious", "legitimate"),
                correct=ind.get("correctAnswer", ""), explanation=ind.get("explanationText", ""),
                hint=ind.get("hintText", ""), misconceptions=tuple(ind.all("hasMisconception")), is_scenario=scenario)
            if topic and q.topic != topic:
                continue
            if difficulty and q.difficulty != difficulty:
                continue
            out.append(q)
        return sorted(out, key=lambda q: q.id)

    def scenarios(self, difficulty: str | None = None) -> list[Scenario]:
        out = []
        for ind in self.instances_of("TrainingScenario"):
            s = Scenario(
                id=ind.name, topic=ind.get("assessesTopic"), difficulty=ind.get("hasDifficulty"),
                channel=ind.get("scenarioChannel", ""), display_sender=ind.get("displaySender", ""),
                sender_address=ind.get("senderAddress", ""), claimed_domain=ind.get("claimedDomain", ""),
                subject=ind.get("subjectText", ""), body=ind.get("scenarioText", ""),
                link_text=ind.get("linkText", ""), link_target=ind.get("linkTarget", ""),
                attachment=ind.get("attachmentName", ""),
                expected_classification=ind.get("expectedClassification", ""),
                indicators=tuple(ind.all("hasThreatIndicator")), actions=tuple(ind.all("recommendsDefensiveAction")),
                threat=ind.get("representsThreat"), explanation=ind.get("explanationText", ""),
                hint=ind.get("hintText", ""), misconceptions=tuple(ind.all("hasMisconception")))
            if difficulty and s.difficulty != difficulty:
                continue
            out.append(s)
        return sorted(out, key=lambda s: s.id)

    # ---------------------------------------------------------- indicators
    def indicators(self) -> list[Indicator]:
        out = []
        for ind in self.instances_of("SuspiciousIndicator"):
            out.append(Indicator(
                id=ind.name, label=ind.get("conceptName", ind.name), description=ind.get("conceptDescription", ""),
                weight=float(ind.get("indicatorWeight", 0.0)), method=ind.get("detectionMethod", "keyword"),
                keywords=tuple(k.lower() for k in ind.all("cueKeyword")),
                actions=tuple(ind.all("recommendsDefensiveAction")), category=ind.types[0] if ind.types else ""))
        return sorted(out, key=lambda i: i.id)

    def misconception_feedback(self, misconception: str) -> str:
        fb = self.individual(misconception).get("providesFeedback")
        return self.individual(fb).get("feedbackMessage", "") if fb else ""

    def glossary(self) -> list[tuple[str, str]]:
        items = []
        for cls in ("CyberThreat", "SecurityMeasure", "SuspiciousIndicator", "DefensiveAction"):
            for ind in self.instances_of(cls):
                if ind.get("conceptName"):
                    items.append((ind.get("conceptName"), ind.get("conceptDescription", "")))
        return sorted(set(items))

    # ------------------------------------------------- competency questions
    def cq1_indicators_for_scenario(self, scenario: str) -> list[str]:
        """CQ1: Which indicators suggest that a fictional message could be suspicious?"""
        return sorted(self.individual(scenario).all("hasThreatIndicator"))

    def cq2_actions_for_indicator(self, indicator: str = "Ind_CredentialRequest") -> list[str]:
        """CQ2: Which defensive action is appropriate when a message requests credentials?"""
        return sorted(self.individual(indicator).all("recommendsDefensiveAction"))

    def cq3_prerequisites(self, topic: str = "Topic_EmailPhishing") -> list[str]:
        """CQ3: Which topics are (direct or inferred) prerequisites for phishing identification?"""
        return sorted(self.all_prerequisites(topic))

    def cq4_questions_for_level(self, level: str = "Beginner") -> list[str]:
        """CQ4: Which questions are suitable for beginner-level learners?"""
        return [q.id for q in self.questions(difficulty=level, include_scenarios=True)]

    def cq5_feedback_for_question(self, question: str) -> list[str]:
        """CQ5: Which feedback should follow an incorrect decision on a question?"""
        return [self.misconception_feedback(m) for m in self.individual(question).all("hasMisconception")]

    def cq6_resource_for_misconception(self, misconception: str) -> list[str]:
        """CQ6: Which resource should be recommended after repeated similar mistakes?"""
        return [r.name for r in self.resources_for(misconception)]

    def summary(self) -> dict:
        return {
            "backend": self.backend_name,
            "classes": len(self.graph.classes),
            "object_properties": len(self.graph.object_properties),
            "data_properties": len(self.graph.data_properties),
            "individuals": len(self.graph.individuals),
            "topics": len(self.topics()),
            "mcq_questions": len(self.questions()),
            "scenarios": len(self.scenarios()),
            "indicators": len(self.indicators()),
            "load_seconds": round(self.load_seconds, 4),
        }


def iter_names(items: Iterable) -> list[str]:
    return [getattr(i, "id", getattr(i, "name", str(i))) for i in items]
