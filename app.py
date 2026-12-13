"""
CyberMentor AI - ontology-based adaptive Intelligent Tutoring System for
cybersecurity awareness and phishing identification.

Run:  streamlit run app.py

All scenarios are fictional. Links are displayed as plain text and are never
clickable; no credentials or personal data are collected.
"""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from learner_model import LEVELS, LearnerModel
from ontology_manager import OntologyLoadError, OntologyManager
from reasoning_engine import ReasoningEngine
from security_utils import escape_html, sanitise_query
from tutoring_engine import TutoringEngine

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="CyberMentor AI", page_icon="🛡️", layout="wide")

PAGES = ["Welcome Dashboard", "Learning Modules", "Interactive Learning", "Phishing Exercises",
         "Intelligent Feedback", "Adaptive Quiz", "Performance Dashboard", "Resources & Settings"]
LABEL_TEXT = {"phishing": "Phishing", "suspicious": "Suspicious – verify first", "legitimate": "Likely legitimate"}

CSS = """
<style>
:root { --navy:#0B1630; --panel:#13224A; --blue:#2F7CF6; --cyan:#22D3EE; --text:#E8EEF8;
        --muted:#AFC0DA; --ok:#22C55E; --warn:#F59E0B; --bad:#EF4444; }
.stApp { background: var(--navy); color: var(--text); }
section[data-testid="stSidebar"] { background: #0F1D3D; }
h1, h2, h3 { color: var(--text); letter-spacing: .2px; }
.cm-hero { background: linear-gradient(135deg,#13224A 0%,#0B1630 60%); border:1px solid #2F7CF655;
           border-radius:16px; padding:24px 28px; margin-bottom:16px; }
.cm-hero h1 { margin:0; font-size:2.1rem; } .cm-hero p { color:var(--muted); margin:.4rem 0 0 0; }
.cm-card { background:var(--panel); border:1px solid #22D3EE33; border-radius:12px; padding:16px 18px; margin:8px 0; }
.cm-msg { background:#F4F7FB; color:#0B1630; border-radius:10px; padding:14px 18px; font-size:.97rem;
          border-left:6px solid var(--cyan); }
.cm-msg .hdr { font-family:ui-monospace,Menlo,Consolas,monospace; font-size:.86rem; color:#33415C; }
.cm-badge { display:inline-block; padding:3px 10px; border-radius:999px; font-weight:600; font-size:.85rem; margin:2px 4px 2px 0; }
.ok { background:#22C55E22; color:#86EFAC; border:1px solid var(--ok); }
.warn { background:#F59E0B22; color:#FCD34D; border:1px solid var(--warn); }
.bad { background:#EF444422; color:#FCA5A5; border:1px solid var(--bad); }
.info { background:#2F7CF622; color:#BFD7FF; border:1px solid var(--blue); }
.cm-large, .cm-large p, .cm-large li { font-size:1.12rem !important; }
</style>
"""


# ----------------------------------------------------------------- services
@st.cache_resource(show_spinner="Loading the CyberMentor ontology…")
def load_services():
    onto = OntologyManager()
    return onto, ReasoningEngine(onto), TutoringEngine(onto)


def init_state() -> None:
    defaults = {"page": PAGES[0], "learner": LearnerModel(), "quiz_q": None, "quiz_reason": "", "quiz_feedback": None,
                "scenario": None, "scenario_feedback": None, "show_hint": False, "quiz_hint": False,
                "large_text": False, "show_trace": False, "selected_topic": None,
                "quiz_topic": None}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def go(page: str) -> None:
    st.session_state["page"] = page


def esc(text) -> str:
    """Escape ontology text before it is placed inside HTML (prevents markup injection)."""
    return escape_html(text)


def badge(text: str, kind: str) -> str:
    return f'<span class="cm-badge {kind}">{esc(text)}</span>'


# --------------------------------------------------------------- screens
def screen_welcome(onto, tutor, learner: LearnerModel) -> None:
    st.markdown('<div class="cm-hero"><h1>🛡️ CyberMentor AI</h1><p>An explainable, adaptive tutor for '
                'recognising phishing and choosing safe responses. Every scenario is fictional.</p></div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Learning objectives")
        for t in onto.topics():
            obj = onto.individual(t.get("addressesObjective"))
            st.markdown(f"- **{esc(t.get('conceptName'))}** – {esc(obj.get('conceptDescription'))}")
        st.button("▶ Start learning", type="primary", on_click=go, args=("Learning Modules",))
    with c2:
        st.subheader("Your progress")
        a, b, c = st.columns(3)
        with a:
            st.metric("Attempted", learner.total)
        with b:
            st.metric("Accuracy", f"{learner.accuracy}%")
        with c:
            st.metric("Level", learner.current_level)
        st.progress(min(1.0, learner.total / 20), text=f"{learner.total} of 20 suggested practice items")
        st.subheader("Recommended next")
        recs = tutor.recommend_activities(learner, limit=3)
        if not recs:
            st.info("Start with **Cybersecurity fundamentals**, then try the Adaptive Quiz.")
        for r in recs:
            st.markdown(f'<div class="cm-card">{badge(r.kind.title(), "info")} {esc(onto.label(r.target))}<br>'
                        f'<small>{esc(r.reason)}</small></div>', unsafe_allow_html=True)


def screen_modules(onto, learner: LearnerModel) -> None:
    st.title("📚 Learning modules")
    st.caption("Content, prerequisites and resources are retrieved from the OWL ontology at run time.")
    stats = learner.topic_stats()
    for t in onto.topics():
        prereqs = [onto.label(p) for p in onto.direct_prerequisites(t.name)]
        inferred = [onto.label(p) for p in onto.all_prerequisites(t.name) if p not in onto.direct_prerequisites(t.name)]
        s = stats.get(t.name)
        status = badge(f"{s['accuracy']}% correct", "ok" if s["accuracy"] >= 70 else "warn") if s else badge("Not started", "info")
        with st.container(border=True):
            st.markdown(f"### {t.get('topicOrder')}. {esc(t.get('conceptName'))} {status}", unsafe_allow_html=True)
            st.write(t.get("conceptDescription"))
            st.caption("Prerequisites: " + (", ".join(prereqs) or "none")
                       + (f" · inferred indirect prerequisites: {', '.join(inferred)}" if inferred else ""))
            st.button("Open module", key=f"open_{t.name}", on_click=open_topic, args=(t.name,))


def open_topic(topic: str) -> None:
    st.session_state["selected_topic"] = topic
    st.session_state["page"] = "Interactive Learning"


def screen_interactive(onto, learner: LearnerModel) -> None:
    st.title("🧠 Interactive learning")
    topics = onto.topics()
    names = [t.name for t in topics]
    current = st.session_state.get("selected_topic") or names[0]
    topic = st.selectbox("Topic", names, index=names.index(current), format_func=onto.label)
    st.session_state["selected_topic"] = topic
    learner.mark_viewed(topic)
    t = onto.individual(topic)
    st.markdown(f'<div class="cm-card"><b>Learning objective:</b> '
                f'{esc(onto.individual(t.get("addressesObjective")).get("conceptDescription"))}</div>',
                unsafe_allow_html=True)
    st.subheader("Key concepts")
    for c in onto.topic_concepts(topic):
        with st.expander(f"{c.get('conceptName')}  ·  {c.types[0]}"):
            st.write(c.get("conceptDescription"))
            related = [onto.label(r) for r in c.all("relatedConcept")]
            if related:
                st.caption("Related concepts: " + ", ".join(related))
            if c.all("hasThreatIndicator"):
                st.markdown("**Typical indicators**")
                for i in c.all("hasThreatIndicator"):
                    st.markdown(f"- ⚠ {esc(onto.label(i))}: {esc(onto.individual(i).get('conceptDescription'))}")
            if c.all("hasSecurityMeasure"):
                st.markdown("**Mitigating measures:** " + ", ".join(onto.label(x) for x in c.all("hasSecurityMeasure")))
    if topic in ("Topic_EmailPhishing", "Topic_SMSPhishing", "Topic_SocialEngineering", "Topic_IncidentReporting"):
        st.subheader("Indicators and defensive actions")
        rows = [{"Indicator": i.label, "Category": i.category, "Weight": i.weight,
                 "Recommended actions": ", ".join(onto.label(a) for a in i.actions)} for i in onto.indicators()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Learning resources")
    for r in onto.resources_for(topic):
        st.markdown(f"- [{r.get('resourceTitle')}]({r.get('resourceURL')}) – {r.get('resourceProvider')}")
    st.button("Practise this topic in the Adaptive Quiz", on_click=start_topic_quiz, args=(topic,))


def start_topic_quiz(topic: str) -> None:
    st.session_state["quiz_topic"] = topic
    st.session_state["quiz_q"] = None
    st.session_state["page"] = "Adaptive Quiz"


def render_message(s) -> None:
    hdr = [f"From: {esc(s.display_sender)}" + (f" &lt;{esc(s.sender_address)}&gt;" if s.sender_address != s.display_sender else "")]
    if s.subject:
        hdr.append(f"Subject: {esc(s.subject)}")
    if s.attachment:
        hdr.append(f"Attachment: 📎 {esc(s.attachment)}")
    link = ""
    if s.link_text:
        link = (f"<br><br><u>{esc(s.link_text)}</u><br><span class='hdr'>(link destination shown for inspection only, "
                f"not clickable: {esc(s.link_target)})</span>")
    icon = "✉️ Email" if s.channel == "email" else "💬 SMS"
    st.markdown(f'<div class="cm-msg"><div class="hdr">{icon} · fictional training message<br>{"<br>".join(hdr)}</div>'
                f'<hr style="margin:8px 0">{esc(s.body)}{link}</div>', unsafe_allow_html=True)


def screen_exercises(onto, reasoner, tutor, learner: LearnerModel) -> None:
    st.title("🎣 Phishing identification exercises")
    st.caption("Inspect the fictional message, identify indicators, classify it and choose a response.")
    if st.session_state["scenario"] is None:
        st.session_state["scenario"] = tutor.next_scenario(learner)
        st.session_state["show_hint"] = False
    s = st.session_state["scenario"]
    if s is None:
        st.success("You have completed every scenario. Reset the session in Resources & Settings to practise again.")
        return
    st.markdown(badge(s.difficulty, "info") + badge(onto.label(s.topic), "info"), unsafe_allow_html=True)
    render_message(s)
    if st.button("💡 Show hint"):
        st.session_state["show_hint"] = True
    if st.session_state["show_hint"]:
        st.info(s.hint)
    indicators = onto.indicators()
    actions = [a.name for a in onto.instances_of("DefensiveAction")]
    with st.form(f"scenario_form_{s.id}"):
        chosen_ind = st.multiselect("Which indicators can you see? (choose none if you see none)",
                                    [i.id for i in indicators], format_func=onto.label)
        label = st.radio("How would you classify this message?", ["phishing", "suspicious", "legitimate"],
                         format_func=LABEL_TEXT.get, index=None)
        action = st.radio("What is the most appropriate response?", sorted(actions), format_func=onto.label, index=None)
        submitted = st.form_submit_button("Submit answer", type="primary")
    if submitted:
        if label is None or action is None:
            st.warning("⚠ Please choose a classification and a response before submitting.")
            return
        result = reasoner.grade_scenario_response(s, label, action, chosen_ind)
        learner.record(s.id, s.topic, s.difficulty, result["correct"], list(s.misconceptions))
        adaptation = tutor.adapt(learner, s.topic)
        st.session_state["scenario_feedback"] = {"scenario": s, "result": result, "chosen_label": label,
                                                 "chosen_action": action, "adaptation": adaptation,
                                                 "explain": reasoner.explain(s)}
        st.session_state["scenario"] = None
        st.session_state["_goto"] = "Intelligent Feedback"   # applied before the nav widget is drawn
        st.rerun()


def screen_feedback(onto, learner: LearnerModel) -> None:
    st.title("🔍 Intelligent feedback")
    fb = st.session_state.get("scenario_feedback")
    if not fb:
        st.info("Complete a phishing exercise to receive explainable feedback.")
        st.button("Go to exercises", on_click=go, args=("Phishing Exercises",))
        return
    s, r, ex = fb["scenario"], fb["result"], fb["explain"]
    if r["correct"]:
        st.markdown(badge("✔ Correct", "ok") + " Your classification and response were appropriate.", unsafe_allow_html=True)
    else:
        parts = []
        if not r["label_correct"]:
            parts.append(f"classification (you chose “{LABEL_TEXT[fb['chosen_label']]}”, expected “{LABEL_TEXT[s.expected_classification]}”)")
        if not r["action_correct"]:
            parts.append(f"response (you chose “{onto.label(fb['chosen_action'])}”)")
        st.markdown(badge("✖ Not quite", "bad") + " Review your " + esc(" and ".join(parts)) + ".", unsafe_allow_html=True)
    render_message(s)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Why")
        st.write(ex["explanation"])
        st.markdown("**Indicators identified by the expert labelling**")
        if ex["expert_indicators"]:
            for i in ex["expert_indicators"]:
                st.markdown(f"- ⚠ {esc(i)}")
        else:
            st.markdown("- None. " + esc(ex["uncertainty"]) if ex["expected"] == "legitimate" else "- None")
        st.markdown(f"Your indicator selection: precision {r['indicator_precision']:.0%}, recall {r['indicator_recall']:.0%}.")
        if r["missed_indicators"]:
            st.caption("Missed: " + ", ".join(onto.label(i) for i in r["missed_indicators"]))
        if r["extra_indicators"]:
            st.caption("Selected but not present: " + ", ".join(onto.label(i) for i in r["extra_indicators"]))
    with c2:
        st.subheader("Recommended response")
        for name, detail in zip(ex["recommended_actions"], ex["action_detail"]):
            st.markdown(f"- ✅ **{esc(name)}** – {esc(detail)}")
        st.subheader("Rule-engine reasoning")
        st.markdown(f"Risk score **{ex['score']}** → {badge(LABEL_TEXT[ex['engine']], 'warn' if ex['engine'] != 'legitimate' else 'ok')}",
                    unsafe_allow_html=True)
        for label, reason in ex["evidence"]:
            st.markdown(f"- {esc(label)}: {esc(reason)}")
        st.caption(ex["uncertainty"])
        if ex["engine"] != ex["expected"]:
            st.warning("⚠ The automatic rule engine disagrees with the expert label here. This shows the limits of "
                       "rule-based detection: always apply your own judgement and verify.")
        if ex["concepts"]:
            st.caption("Ontology concepts: " + ", ".join(ex["concepts"]))
    if not r["correct"]:
        for m in s.misconceptions:
            st.markdown(f'<div class="cm-card">{badge("Common misconception", "warn")} <b>{esc(onto.label(m))}</b><br>'
                        f'{esc(onto.misconception_feedback(m))}</div>', unsafe_allow_html=True)
    show_adaptation(onto, fb["adaptation"])
    with st.expander("Show full reasoning trace (explainability)"):
        st.code("\n".join(ex["trace"]))
    st.button("Next scenario ▶", type="primary", on_click=go, args=("Phishing Exercises",))


def show_adaptation(onto, adaptation) -> None:
    if adaptation is None:
        return
    st.subheader("Personalised next steps")
    st.caption(f"Adaptive rules fired: {', '.join(adaptation.rules_fired)} · {adaptation.message}")
    for rec in adaptation.recommendations:
        st.markdown(f"- {badge(rec.rule, 'info')} {esc(rec.reason)}", unsafe_allow_html=True)


def screen_quiz(onto, tutor, learner: LearnerModel) -> None:
    st.title("🎯 Adaptive quiz")
    topic_names = [None] + [t.name for t in onto.topics()]
    topic = st.selectbox("Focus", topic_names,
                         format_func=lambda t: "All topics (adaptive)" if t is None else onto.label(t), key="quiz_topic")
    level_idx = LEVELS.index(learner.current_level)
    st.progress((level_idx + 1) / len(LEVELS), text=f"Current difficulty: {learner.current_level} "
                f"· streak {learner.consecutive_correct} correct")
    q = st.session_state["quiz_q"]
    if q is None or (topic and q.topic != topic):
        q, reason = tutor.next_question(learner, topic)
        st.session_state.update(quiz_q=q, quiz_reason=reason, quiz_feedback=None, quiz_hint=False)
    if q is None:
        st.success(st.session_state["quiz_reason"])
        return
    st.caption("🤖 " + st.session_state["quiz_reason"])
    st.markdown(badge(q.difficulty, "info") + badge(onto.label(q.topic), "info"), unsafe_allow_html=True)
    st.markdown(f"#### {esc(q.text)}")
    fb = st.session_state["quiz_feedback"]
    choice = st.radio("Choose one answer", q.options, index=None, key=f"ans_{q.id}", disabled=fb is not None)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("💡 Hint", disabled=fb is not None):
            st.session_state["quiz_hint"] = True
    with c2:
        submit = st.button("Submit", type="primary", disabled=fb is not None)
    with c3:
        if fb is not None and st.button("Next question ▶"):
            st.session_state.update(quiz_q=None, quiz_feedback=None)
            st.rerun()
    if st.session_state["quiz_hint"] and fb is None:
        st.info(q.hint)
    if submit:
        if choice is None:
            st.warning("⚠ Please select an answer first.")
        else:
            result = tutor.check_mcq(q, choice)
            learner.record(q.id, q.topic, q.difficulty, result["correct"], list(q.misconceptions))
            result["adaptation"] = tutor.adapt(learner, q.topic)
            st.session_state["quiz_feedback"] = result
            st.rerun()
    if fb is not None:
        if fb["correct"]:
            st.markdown(badge("✔ Correct", "ok"), unsafe_allow_html=True)
        else:
            st.markdown(badge("✖ Incorrect", "bad") + f" The correct answer is <b>{esc(fb['correct_option'])}</b>",
                        unsafe_allow_html=True)
        st.write(fb["explanation"])
        for label, msg in fb["misconception_feedback"]:
            st.markdown(f'<div class="cm-card">{badge("Misconception", "warn")} <b>{esc(label)}</b><br>{esc(msg)}</div>',
                        unsafe_allow_html=True)
        show_adaptation(onto, fb["adaptation"])


def screen_dashboard(onto, tutor, learner: LearnerModel) -> None:
    st.title("📈 Performance dashboard")
    st.caption("All figures are calculated from your activity in this session.")
    a, b, c, d, e = st.columns(5)
    with a:
        st.metric("Attempted", learner.total)
    with b:
        st.metric("Correct", learner.correct_count)
    with c:
        st.metric("Incorrect", learner.total - learner.correct_count)
    with d:
        st.metric("Accuracy", f"{learner.accuracy}%")
    with e:
        st.metric("Difficulty", learner.current_level)
    if not learner.total:
        st.info("No activity yet. Try the Adaptive Quiz or a Phishing Exercise.")
        return
    stats = learner.topic_stats()
    df = pd.DataFrame([{"Topic": onto.label(k), "Attempted": v["attempted"], "Correct": v["correct"],
                        "Accuracy (%)": v["accuracy"]} for k, v in stats.items()])
    hist = pd.DataFrame([{"Attempt": i + 1, "Cumulative accuracy (%)": round(100 * sum(x.correct for x in learner.attempts[:i + 1]) / (i + 1), 1),
                          "Level": a_.difficulty} for i, a_ in enumerate(learner.attempts)])
    left, right = st.columns(2)
    try:
        import plotly.express as px
        with left:
            fig = px.bar(df, x="Accuracy (%)", y="Topic", orientation="h", text="Accuracy (%)", range_x=[0, 100],
                         title="Accuracy by topic", color_discrete_sequence=["#22D3EE"])
            fig.update_layout(paper_bgcolor="#0B1630", plot_bgcolor="#13224A", font_color="#E8EEF8")
            st.plotly_chart(fig)
        with right:
            fig2 = px.line(hist, x="Attempt", y="Cumulative accuracy (%)", markers=True, title="Learning progress",
                           hover_data=["Level"], range_y=[0, 100], color_discrete_sequence=["#2F7CF6"])
            fig2.update_layout(paper_bgcolor="#0B1630", plot_bgcolor="#13224A", font_color="#E8EEF8")
            st.plotly_chart(fig2)
    except ImportError:
        with left:
            st.bar_chart(df.set_index("Topic")["Accuracy (%)"])
        with right:
            st.line_chart(hist.set_index("Attempt")["Cumulative accuracy (%)"])
    st.dataframe(df, hide_index=True)
    st.subheader("Recommended learning activities")
    for r in tutor.recommend_activities(learner):
        st.markdown(f"- {badge(r.kind.title(), 'info')} **{esc(onto.label(r.target))}** – {esc(r.reason)}",
                    unsafe_allow_html=True)
    st.caption("Difficulty history: " + " → ".join(learner.level_history))


def screen_settings(onto, learner: LearnerModel) -> None:
    st.title("⚙️ Resources & settings")
    tab1, tab2, tab3, tab4 = st.tabs(["Glossary", "Resources", "Accessibility & session", "Privacy & about"])
    with tab1:
        query = sanitise_query(st.text_input("Search the glossary", max_chars=60))
        for term, desc in onto.glossary():
            if not query or query.lower() in term.lower() or query.lower() in desc.lower():
                st.markdown(f"**{esc(term)}** – {esc(desc)}")
    with tab2:
        for r in onto.instances_of("LearningResource"):
            st.markdown(f"- [{r.get('resourceTitle')}]({r.get('resourceURL')}) – {r.get('resourceProvider')}")
    with tab3:
        st.toggle("Larger text", key="large_text")
        st.caption("Correctness is always shown with text and symbols (✔ ✖ ⚠), never by colour alone.")
        st.download_button("Download my progress (JSON)", learner.to_json(), file_name="cybermentor_progress.json",
                           mime="application/json")
        if st.button("Reset session", type="secondary"):
            for k in ("learner", "quiz_q", "quiz_feedback", "scenario", "scenario_feedback"):
                st.session_state.pop(k, None)
            st.rerun()
    with tab4:
        st.markdown("""
**Privacy.** CyberMentor AI does not ask for your name, email address or any credentials. Progress is held only in
this browser session and disappears when the session ends unless you download it yourself.

**Safety.** All messages are fictional. Domains use the reserved `.example` top-level domain and phone numbers use
the Ofcom drama range. Links are never clickable.

**Limitations.** The rule engine is an educational demonstrator, not a phishing filter. Its classifications are
for learning only and must not be used to judge real messages.
""")
        summary = onto.summary()
        st.json(summary)


# ------------------------------------------------------------------ main
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    try:
        onto, reasoner, tutor = load_services()
    except OntologyLoadError as exc:
        st.error(f"✖ The knowledge base could not be loaded: {exc}")
        st.stop()
        return
    if st.session_state.get("large_text"):
        st.markdown('<style>.stApp p, .stApp li, .stApp label {font-size:1.15rem !important;}</style>',
                    unsafe_allow_html=True)
    if "_goto" in st.session_state:
        st.session_state["page"] = st.session_state.pop("_goto")
    learner: LearnerModel = st.session_state["learner"]
    with st.sidebar:
        st.markdown("## 🛡️ CyberMentor AI")
        st.radio("Navigate", PAGES, key="page")
        st.divider()
        st.caption(f"Level: **{learner.current_level}** · Accuracy: **{learner.accuracy}%**")
        st.caption(f"Knowledge base: {onto.summary()['individuals']} ontology individuals ({onto.backend_name})")
    page = st.session_state["page"]
    if page == "Welcome Dashboard":
        screen_welcome(onto, tutor, learner)
    elif page == "Learning Modules":
        screen_modules(onto, learner)
    elif page == "Interactive Learning":
        screen_interactive(onto, learner)
    elif page == "Phishing Exercises":
        screen_exercises(onto, reasoner, tutor, learner)
    elif page == "Intelligent Feedback":
        screen_feedback(onto, learner)
    elif page == "Adaptive Quiz":
        screen_quiz(onto, tutor, learner)
    elif page == "Performance Dashboard":
        screen_dashboard(onto, tutor, learner)
    else:
        screen_settings(onto, learner)


main()
