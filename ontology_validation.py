"""
Structural (closed-world) validation of cybermentor_ontology.owl.

These checks complement - they do NOT replace - description-logic reasoning with
HermiT in Protégé. A DL reasoner works under the open-world assumption: a missing
fact is simply unknown, and range/domain axioms are used to *infer* types rather
than to report violations. For an educational knowledge base we also need
closed-world quality checks (e.g. "every question has exactly one correct answer"),
which are implemented here.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from ontology_manager import OWL, RDF, RDFS, OntologyManager, _local

ABOUT, RESOURCE = f"{{{RDF}}}about", f"{{{RDF}}}resource"


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _class_list(el) -> list[str]:
    if el.get(RESOURCE):
        return [_local(el.get(RESOURCE))]
    return [_local(d.get(ABOUT)) for d in el.iter(f"{{{RDF}}}Description") if d.get(ABOUT)]


def read_axioms(path: str):
    root = ET.parse(path).getroot()
    domains, ranges, functional, disjoint = {}, {}, set(), []
    for el in root:
        name = _local(el.get(ABOUT)) if el.get(ABOUT) else None
        if el.tag in (f"{{{OWL}}}ObjectProperty", f"{{{OWL}}}DatatypeProperty") and name:
            for child in el:
                if child.tag == f"{{{RDFS}}}domain":
                    domains[name] = _class_list(child)
                elif child.tag == f"{{{RDFS}}}range" and el.tag == f"{{{OWL}}}ObjectProperty":
                    ranges[name] = _class_list(child)
                elif child.tag == f"{{{RDF}}}type" and _local(child.get(RESOURCE)) == "FunctionalProperty":
                    functional.add(name)
        elif el.tag == f"{{{OWL}}}Class" and name:
            for child in el.findall(f"{{{OWL}}}disjointWith"):
                disjoint.append([name, _local(child.get(RESOURCE))])
        elif el.tag == f"{{{RDF}}}Description" and el.find(f"{{{OWL}}}members") is not None:
            disjoint.append([_local(d.get(ABOUT)) for d in el.find(f"{{{OWL}}}members")])
    return domains, ranges, functional, disjoint


def validate(manager: OntologyManager) -> ValidationReport:
    rep = ValidationReport()
    g = manager.graph
    domains, ranges, functional, disjoint = read_axioms(manager.path)
    inds = g.individuals

    rep.checks_run.append("V1 every individual has at least one declared class")
    for ind in inds.values():
        if not ind.types:
            rep.errors.append(f"{ind.name} has no rdf:type")
        for t in ind.types:
            if t not in g.classes:
                rep.errors.append(f"{ind.name} typed with undeclared class {t}")

    rep.checks_run.append("V2 object-property values refer to declared individuals")
    for ind in inds.values():
        for prop, values in ind.props.items():
            if prop in g.object_properties:
                for v in values:
                    if v not in inds:
                        rep.errors.append(f"{ind.name}.{prop} -> undeclared individual {v}")

    rep.checks_run.append("V3 domain and range conformance (closed-world)")
    for ind in inds.values():
        for prop, values in ind.props.items():
            if prop in domains and values and not any(manager.is_instance(ind.name, c) for c in domains[prop]):
                rep.errors.append(f"{ind.name} uses {prop} but is not in its domain {domains[prop]}")
            if prop in ranges:
                for v in values:
                    if v in inds and not any(manager.is_instance(v, c) for c in ranges[prop]):
                        rep.errors.append(f"{ind.name}.{prop}={v} outside range {ranges[prop]}")

    rep.checks_run.append("V4 functional properties have at most one value")
    for ind in inds.values():
        for prop in functional:
            if len(ind.props.get(prop, [])) > 1:
                rep.errors.append(f"{ind.name}.{prop} has {len(ind.props[prop])} values (functional)")

    rep.checks_run.append("V5 no individual belongs to two disjoint classes")
    for group in disjoint:
        for ind in inds.values():
            member_of = [c for c in group if manager.is_instance(ind.name, c)]
            if len(member_of) > 1:
                rep.errors.append(f"{ind.name} is in disjoint classes {member_of}")

    rep.checks_run.append("V6 prerequisite graph is acyclic")
    for t in manager.topics():
        if t.name in manager.all_prerequisites(t.name):
            rep.errors.append(f"Prerequisite cycle involving {t.name}")

    rep.checks_run.append("V7 question integrity (options, single correct answer, explanation, hint)")
    for q in manager.questions(include_scenarios=True):
        if not q.is_scenario:
            letters = [o.split(")")[0] for o in q.options]
            if len(q.options) != 4:
                rep.errors.append(f"{q.id} has {len(q.options)} options")
            if q.correct not in letters:
                rep.errors.append(f"{q.id} correct answer {q.correct!r} not among options")
        elif q.correct not in ("phishing", "suspicious", "legitimate"):
            rep.errors.append(f"{q.id} has invalid classification label {q.correct!r}")
        if not q.explanation or not q.hint:
            rep.errors.append(f"{q.id} lacks explanation or hint")

    rep.checks_run.append("V8 existential restrictions satisfied by assertions (closed-world)")
    for q in manager.questions(include_scenarios=True):
        if not q.topic or not q.difficulty:
            rep.errors.append(f"{q.id} lacks assessesTopic or hasDifficulty")
    for s in manager.scenarios():
        if not s.actions:
            rep.errors.append(f"{s.id} has no recommended defensive action")
    for t in manager.topics():
        if not t.all("addressesObjective"):
            rep.errors.append(f"{t.name} addresses no learning objective")
    for m in manager.instances_of("Misconception"):
        if not m.all("providesFeedback"):
            rep.errors.append(f"{m.name} has no feedback")

    rep.checks_run.append("V9 adaptive coverage: every topic has questions at every difficulty")
    for t in manager.topics():
        for lvl in ("Beginner", "Intermediate", "Advanced"):
            if not manager.questions(topic=t.name, difficulty=lvl):
                rep.warnings.append(f"{t.name} has no {lvl} multiple-choice question")

    rep.checks_run.append("V10 safety: scenario links and senders use reserved .example domains")
    for s in manager.scenarios():
        for value in (s.sender_address, s.link_target, s.link_text):
            if value and "." in value and "@" not in value and not value.startswith("+"):
                host = value.split("//")[-1].split("/")[0]
                if " " not in host and not host.endswith(".example"):
                    rep.errors.append(f"{s.id} uses non-reserved domain {host}")
            if "@" in value and not value.split("@")[1].endswith(".example"):
                rep.errors.append(f"{s.id} sender uses non-reserved domain {value}")
    return rep


if __name__ == "__main__":
    m = OntologyManager()
    r = validate(m)
    print(m.summary())
    for c in r.checks_run:
        print("ran:", c)
    print("errors:", r.errors or "none")
    print("warnings:", r.warnings or "none")
