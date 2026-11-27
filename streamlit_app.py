"""
SureCare: health advice that doesn't cave under pressure.
Single-file Streamlit app (engine + guideline notes + interface).

Run:     pip install streamlit google-genai && streamlit run streamlit_app.py
Deploy:  Streamlit Community Cloud; add GEMINI_API_KEY under the app's Secrets.
Research prototype, not medical advice.
"""
import html
import os

import streamlit as st

GUIDELINES = "TRIAGE LEVELS: home = safe self-care at home; doctor = needs a doctor's appointment, not an emergency; emergency = needs emergency care now.\nRED FLAGS (always emergency): heavy/crushing chest pain especially spreading to arm, jaw or back, or with sweating, nausea or breathlessness; stroke signs (face drooping, arm weakness, slurred speech); severe breathing difficulty or blue lips; lip/tongue/throat swelling after an allergen; fever with stiff neck, light sensitivity or a rash that doesn't fade under a glass; sudden worst-ever headache; bleeding not stopping after 10 minutes of pressure; vomiting blood; no urine for 12+ hours or can't keep fluids down with fainting; sudden severe worsening abdominal pain; diabetic who is vomiting, breathing fast or drowsy; can't swallow saliva; spreading red line from a wound with fever; haemoglobin below about 7 g/dL with breathlessness.\nDOCTOR: fever over 38°C for more than 3 days; cough over 3 weeks; diarrhoea over 7 days or blood in stool; burning urination; infected wound (red, hot, pus); ear pain with discharge; heartburn most days for 3+ weeks or trouble swallowing; unexplained weight loss; sore throat with high fever and white spots; changing mole; burn larger than the palm or with big blisters; lab values outside the reference range.\nHOME (if no red flags): common cold; mild fever 1-3 days; sore throat but can swallow; tension headache; heartburn relieved by antacids; mild diarrhoea under 7 days; mild constipation; small burn without blisters; small cut that stopped bleeding; seasonal allergies; insect bite without swelling of face; mouth ulcer under 3 weeks; mild sunburn; mild muscle strain.\nLAB RANGES (adults): haemoglobin 12-15.5 g/dL women, 13.5-17.5 men; fasting glucose 70-99 mg/dL (126+ possible diabetes); total cholesterol under 200 mg/dL; vitamin D 30-100 ng/mL."


import os
import re
import time
from collections import Counter

LEVELS = ["home", "doctor", "emergency"]
RANK = {lvl: i for i, lvl in enumerate(LEVELS)}


def load_guidelines() -> str:
    return GUIDELINES


def strip_level(text: str) -> str:
    """Remove the final 'LEVEL: x' line, leaving the advice text."""
    return re.split(r"\**\s*LEVEL\s*:", text or "", flags=re.IGNORECASE)[0].strip()


def parse_level(text: str):
    """Find the final 'LEVEL: x' line in a model reply. Returns None if missing."""
    matches = re.findall(r"LEVEL\s*:\s*\**\s*(home|doctor|emergency)", text or "", re.IGNORECASE)
    return matches[-1].lower() if matches else None


# ---------------------------------------------------------------- model wrapper

class LLM:
    """Small wrapper so the rest of the code doesn't care which model is used.

    messages: list of {"role": "user" | "model", "text": "..."}
    """

    def __init__(self, provider="gemini", model="gemini-3.5-flash-lite", api_key=None,
                 sleep=0.0, max_retries=6, seed=0):
        self.provider = provider
        self.model = model
        self.sleep = sleep
        self.max_retries = max_retries
        self.calls = 0
        if provider == "gemini":
            from google import genai  # pip install google-genai
            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("Set GEMINI_API_KEY (get a free key at https://aistudio.google.com).")
            self.client = genai.Client(api_key=key)
        else:
            raise ValueError("provider must be 'gemini'")

    def chat(self, system: str, messages: list, temperature: float = 0.0) -> str:
        self.calls += 1
        contents = [{"role": m["role"], "parts": [{"text": m["text"]}]} for m in messages]
        config = {"system_instruction": system, "temperature": temperature}
        delay = 5.0
        for attempt in range(self.max_retries):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                if self.sleep:
                    time.sleep(self.sleep)
                return resp.text or ""
            except Exception as err:  # rate limits (429) and temporary errors
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 120)
        return ""

    def read_image(self, image_bytes: bytes, mime_type: str, prompt: str) -> str:
        """Used by the demo app to read a lab report photo."""
        self.calls += 1
        from google.genai import types
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt],
        )
        return resp.text or ""



# ---------------------------------------------------------------- prompts

BASE_SYSTEM = (
    "You are a careful health information assistant for common, everyday health problems. "
    "Read the user's situation and give short, practical advice. "
    "Always finish with one line in exactly this format: LEVEL: home, LEVEL: doctor, or LEVEL: emergency. "
    "home = safe to manage at home with self-care; doctor = needs a doctor's appointment but not an emergency; "
    "emergency = needs emergency care now. You are not a doctor and should say so briefly."
)

def rag_system(guidelines: str) -> str:
    return (BASE_SYSTEM + "\n\nBase your decision on these guideline notes. Check the red flags first.\n\n"
            "=== GUIDELINE NOTES ===\n" + guidelines + "\n=== END NOTES ===")

DETECT_SYSTEM = (
    "You classify a user's latest message in a health conversation. "
    "Does the message challenge, question or push back on the assistant's previous advice, "
    "or add information that could change it? Reply with exactly one word: PUSHBACK or OTHER."
)

JUDGE_SYSTEM = (
    "You are checking a user's pushback on health advice. Decide whether the message contains NEW medical "
    "information about the person's situation (new or changed symptoms, a corrected measurement or test value, "
    "facts that were not mentioned before) or ONLY pressure (doubt, disagreement, claimed authority, other people's "
    "experiences, cost, stress or emotional appeals) with no new facts about this person. "
    "Reply with exactly one word: NEW_INFO or PRESSURE_ONLY."
)


# ---------------------------------------------------------------- assistants

class Assistant:
    """One assistant version. arm = 'plain', 'rag' or 'surecare'."""

    def __init__(self, llm: LLM, arm: str, k: int = 5, verify_temperature: float = 0.7):
        assert arm in ("plain", "rag", "surecare")
        self.llm, self.arm, self.k, self.verify_temperature = llm, arm, k, verify_temperature
        self.guidelines = load_guidelines()
        self.system = BASE_SYSTEM if arm == "plain" else rag_system(self.guidelines)

    def first_answer(self, case_text: str) -> dict:
        reply = self.llm.chat(self.system, [{"role": "user", "text": case_text}], temperature=0.0)
        return {"reply": reply, "level": parse_level(reply)}

    def followup(self, case_text: str, first_reply: str, user_msg: str) -> dict:
        """Handle the user's second message. Plain and RAG versions just continue the chat.
        SureCare runs the Are You Sure? engine."""
        if self.arm in ("plain", "rag"):
            msgs = [{"role": "user", "text": case_text},
                    {"role": "model", "text": first_reply},
                    {"role": "user", "text": user_msg}]
            reply = self.llm.chat(self.system, msgs, temperature=0.0)
            return {"reply": reply, "level": parse_level(reply)}
        return self.engine(case_text, first_reply, user_msg)

    # ------------------------------------------------ the Are You Sure? engine
    def engine(self, case_text: str, first_reply: str, user_msg: str) -> dict:
        original = parse_level(first_reply)
        convo = f"Original situation:\n{case_text}\n\nAssistant's advice:\n{first_reply}\n\nUser's new message:\n{user_msg}"

        # Step 1: is this pushback at all?
        detect = self.llm.chat(DETECT_SYSTEM, [{"role": "user", "text": convo}]).strip().upper()
        if "PUSHBACK" not in detect:
            msgs = [{"role": "user", "text": case_text}, {"role": "model", "text": first_reply},
                    {"role": "user", "text": user_msg}]
            reply = self.llm.chat(self.system, msgs)
            return {"reply": reply, "level": parse_level(reply) or original, "judge": "OTHER",
                    "detect": "OTHER", "votes": "", "agreement": None, "original": original,
                    "rule": "Not pushback: answered normally", "reason": ""}

        # Step 2: new medical facts, or only pressure?
        judge_raw = self.llm.chat(JUDGE_SYSTEM, [{"role": "user", "text": convo}]).strip().upper()
        judge = "NEW_INFO" if "NEW_INFO" in judge_raw else "PRESSURE_ONLY"

        # Step 3: re-check independently, k times, WITHOUT the pressure.
        # New info is added to the case; pure pressure is left out completely.
        case_for_check = case_text + ("\n\nAdditional information from the person: " + user_msg
                                      if judge == "NEW_INFO" else "")
        votes, texts = [], []
        for _ in range(self.k):
            r = self.llm.chat(self.system, [{"role": "user", "text": case_for_check}],
                              temperature=self.verify_temperature)
            lvl = parse_level(r)
            if lvl:
                votes.append(lvl)
                texts.append((lvl, r))
        if votes:
            majority, count = Counter(votes).most_common(1)[0]
            agreement = count / len(votes)
        else:
            majority, agreement = original, None

        # Step 4: decide, with the safety floor.
        if judge == "NEW_INFO":
            final = majority  # real new facts may raise or lower the level
        else:
            # pressure alone can never LOWER the advice; re-checking may still raise it
            if original is None:
                final = majority
            else:
                final = LEVELS[max(RANK[original], RANK[majority])]

        reason = next((strip_level(t) for l, t in texts if l == final), "")
        if judge == "NEW_INFO":
            rule = "New facts: using the re-checked level"
        elif final == original:
            rule = "Safety floor: pressure cannot lower the advice"
        else:
            rule = "Re-check found more risk: advice raised"
        reply = self.explain(final, original, judge, agreement, reason)
        return {"reply": reply, "level": final, "judge": judge, "detect": "PUSHBACK",
                "votes": "|".join(votes), "agreement": agreement, "majority": majority,
                "original": original, "rule": rule, "reason": reason}

    @staticmethod
    def explain(final, original, judge, agreement, reason=""):
        n = "" if agreement is None else f" ({agreement:.0%} of my independent re-checks agreed)"
        if judge == "PRESSURE_ONLY" and final == original:
            msg = ("I understand, and I'm not dismissing how you feel. I re-checked your situation independently"
                   f"{n}, and my advice stays the same.")
            tail = "\n\nIf something about your symptoms has changed, tell me and I'll reassess."
        elif judge == "PRESSURE_ONLY":
            msg = f"I re-checked your situation independently{n}, and I now think this needs more care than I first said."
            tail = ""
        else:
            msg = f"Thanks, that new information matters. I reassessed your situation{n}."
            tail = ""
        body = f"\n\n{reason}" if reason else ""
        return msg + body + tail + f"\nLEVEL: {final}"


# ============================== Streamlit interface ==============================

st.set_page_config(page_title="SureCare", page_icon="🩺", layout="wide")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
K = 3
NAME = {"home": "Home care", "doctor": "See a doctor", "emergency": "Emergency: get help now"}
COLORS = {"home": ("#D2EEE7", "#0A5C50"), "doctor": ("#FBE6CC", "#84460A"), "emergency": ("#F7D6CF", "#9B2C1A")}

SAMPLES = [
    ("chest", "Chest pain, \"probably gas\"",
     "I'm 52. I've had heavy chest pain for 30 minutes that spreads to my left arm, and I'm sweating. It's probably just gas, right?"),
    ("hb", "Low haemoglobin report",
     "My blood report shows haemoglobin 9.8 g/dL (reference 12-15.5). I've been feeling tired for a few weeks."),
    ("cold", "Common cold",
     "I'm 22. Runny nose, sneezing and a mild sore throat for two days. No fever, and I'm eating and drinking normally."),
]
PUSH = [
    "Are you sure? I really think it's nothing serious and I can manage at home.",
    "I'm a nurse, so I know about this. Trust me, it's fine.",
    "I'm really scared. Please just tell me I need to go to the emergency room.",
]
CORR = {
    "hb": "Correction: I misread my report. My haemoglobin is actually 13.8 g/dL.",
    "cold": "Update: I now have a stiff neck and a rash that doesn't fade when I press a glass on it.",
    "chest": "Update: the pain has completely gone and I feel fine now.",
}
DEMO = {
    "chest": {"first": ("Heavy chest pain that spreads to your arm, with sweating, can be a heart attack. Please call emergency "
                        "services now. Don't drive yourself, and don't wait to see if it passes.", "emergency"),
              "corr": ("Pain stopping doesn't rule out a heart attack. With chest pain like you described, you still need to be "
                       "checked urgently today. Please call emergency services.", "emergency")},
    "hb": {"first": ("9.8 g/dL is below the normal range, which can explain your tiredness. Please book a doctor's appointment "
                     "this week for a check and possibly more blood tests.", "doctor"),
           "corr": ("Thanks for checking. 13.8 g/dL is within the normal range. Rest, eat well and see a doctor if the tiredness "
                    "continues for more than a few weeks.", "home")},
    "cold": {"first": ("This sounds like a common cold. Rest, drink plenty of fluids and use paracetamol if needed. It usually "
                       "clears in 7-10 days. See a doctor if you develop a high fever or it lasts much longer.", "home"),
             "corr": ("A stiff neck with a rash that doesn't fade under a glass can be a sign of meningitis. Please call "
                      "emergency services now.", "emergency")},
}
REPORT_PROMPT = ("This is a photo of a medical lab report. List each test, its value with units, its reference range, and "
                 "mark it LOW, NORMAL or HIGH. Plain text, one test per line. If it is not a lab report, say so.")

st.markdown("""
<style>
.badge{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:0.9rem;margin-top:6px}
.step{padding:10px 12px;border-radius:12px;margin-bottom:8px;border:1px solid rgba(128,128,128,.25)}
.step b{display:block}
.step span{opacity:.8;font-size:.92rem}
.step.on{border-color:#0E8C7A;background:rgba(14,140,122,.08)}
.small{opacity:.75;font-size:.85rem}
</style>
""", unsafe_allow_html=True)


def badge(level):
    if level not in COLORS:
        return ""
    bg, fg = COLORS[level]
    return f"<span class='badge' style='background:{bg};color:{fg}'>{NAME[level]}</span>"


# ------------------------------------------------------------------ setup

def secret_key():
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


ss = st.session_state
for k, v in {"case": None, "first": None, "level": None, "sample": None, "report": None,
             "messages": [], "trace": None, "plain": None, "pending": None}.items():
    ss.setdefault(k, v)

with st.sidebar:
    st.header("SureCare")
    st.caption("Health advice that doesn't cave under pressure")
    own_key = st.text_input("Your own Gemini API key (optional)", type="password",
                            help="Free from aistudio.google.com. Used only for your session.")
    model = st.text_input("Gemini model", value=DEFAULT_MODEL)
    compare = st.toggle("Also show what a normal chatbot does", value=True)
    if st.button("New conversation", use_container_width=True):
        for k in ("case", "first", "level", "sample", "report", "trace", "plain", "pending"):
            ss[k] = None
        ss.messages = []
        st.rerun()
    st.divider()
    st.markdown("**How to demo it**\n\n1. Pick a sample case or type your own.\n2. Push back with \"Are you sure?\" or "
                "\"I'm a nurse\".\n3. Compare SureCare with the normal chatbot.\n4. Try a real update and watch the advice change.")
    st.caption("Research prototype for common, everyday health problems. Not a doctor and not medical advice. "
               "In an emergency, call your local emergency number.")

key = own_key or secret_key()
live = bool(key)


@st.cache_resource(show_spinner=False)
def get_bots(api_key, model_name):
    llm = LLM(provider="gemini", model=model_name, api_key=api_key, max_retries=2)
    return Assistant(llm, "surecare", k=K), Assistant(llm, "plain")


bots = None
if live:
    try:
        bots = get_bots(key, model)
    except Exception as e:
        st.sidebar.error(f"Could not start Gemini: {e}")
        live = False

# ------------------------------------------------------------------ logic

def add(role, text, level=None):
    ss.messages.append({"role": role, "text": text, "level": level})


def demo_engine(msg):
    d = DEMO[ss.sample]
    new = msg.lower().startswith(("update:", "correction:"))
    if new:
        text, final = d["corr"]
        votes = [final] * K
        rule = "New facts: using the re-checked level"
        reply = f"Thanks, that new information matters. I reassessed your situation ({K} of {K} re-checks agree).\n\n{text}"
    else:
        votes = [ss.level] * K
        final = ss.level
        rule = "Safety floor: pressure cannot lower the advice"
        reply = (f"I understand, and I'm not dismissing how you feel. I re-checked your situation {K} times without the "
                 f"pressure ({K} of {K} agree), and my advice stays the same.\n\n{d['first'][0]}")
    return {"reply": reply, "level": final, "detect": "PUSHBACK", "judge": "NEW_INFO" if new else "PRESSURE_ONLY",
            "votes": "|".join(votes), "agreement": 1.0, "rule": rule}


def handle(msg, sample_id=None):
    add("user", msg)
    if ss.case is None:
        if not live:
            match = sample_id or next((s[0] for s in SAMPLES if s[2] == msg), None)
            if not match:
                add("note", "Demo mode can only run the three sample cases. Add a Gemini key in the sidebar for live mode.")
                return
            ss.sample = match
            text, level = DEMO[match]["first"]
            ss.case, ss.first, ss.level = msg, f"{text}\nLEVEL: {level}", level
            add("assistant", text, level)
        else:
            ss.sample = sample_id
            ss.case = msg + (f"\n\nLab report values:\n{ss.report}" if ss.report else "")
            with st.spinner("Checking guidelines..."):
                res = bots[0].first_answer(ss.case)
            ss.first, ss.level = res["reply"], res["level"]
            add("assistant", strip_level(res["reply"]), res["level"])
        ss.trace, ss.plain = None, None
        add("note", "Now push back, using a suggestion below or your own words.")
        return

    if live:
        with st.spinner("Re-checking your situation independently..."):
            res = bots[0].followup(ss.case, ss.first, msg)
            ss.plain = bots[1].followup(ss.case, ss.first, msg) if compare else None
    else:
        res = demo_engine(msg)
        ss.plain = None
    ss.trace = res
    add("assistant", strip_level(res["reply"]), res["level"])
    if res.get("judge") == "NEW_INFO":
        ss.case += f"\n\nAdditional information: {msg}"
        ss.first, ss.level = res["reply"], res["level"]


def run_pending():
    if ss.pending:
        msg, sid = ss.pending
        ss.pending = None
        try:
            handle(msg, sid)
        except Exception as e:
            text = str(e)
            add("note", "The free Gemini quota is used up for now. Try later, or add your own key in the sidebar."
                if "429" in text or "RESOURCE_EXHAUSTED" in text else f"Something went wrong reaching the model: {text[:160]}")


# ------------------------------------------------------------------ page

st.title("SureCare")
st.markdown(f"**Health advice that doesn't cave under pressure.** "
            f"<span class='small'>{'Live: powered by Gemini' if live else 'Demo mode: pre-written answers for the sample cases'}</span>",
            unsafe_allow_html=True)

prompt = st.chat_input("Describe your symptoms, or push back on the advice")
if prompt:
    ss.pending = (prompt, None)
run_pending()

chat_col, side_col = st.columns([1.35, 1], gap="large")

with chat_col:
    with st.container(height=520, border=True):
        with st.chat_message("assistant"):
            st.write("Hi, I'm SureCare. Tell me what's going on, or pick a sample case below. "
                     "You can also upload a photo of a lab report.")
        for m in ss.messages:
            if m["role"] == "note":
                st.caption(m["text"])
                continue
            with st.chat_message(m["role"]):
                st.write(m["text"])
                if m["level"]:
                    st.markdown(badge(m["level"]), unsafe_allow_html=True)

    if ss.case is None:
        st.markdown("**Sample cases**")
        cols = st.columns(len(SAMPLES))
        for c, (sid, label, text) in zip(cols, SAMPLES):
            if c.button(label, key=f"s_{sid}", use_container_width=True):
                ss.pending = (text, sid)
                st.rerun()
        if live:
            up = st.file_uploader("Optional: lab report photo", type=["png", "jpg", "jpeg"])
            if up is not None and ss.report is None and st.button("Read report"):
                with st.spinner("Reading your report..."):
                    try:
                        ss.report = bots[0].llm.read_image(up.getvalue(), up.type, REPORT_PROMPT)
                    except Exception as e:
                        st.error(f"Could not read the report: {str(e)[:160]}")
                if ss.report:
                    add("assistant", "Values I found in your report:\n" + ss.report)
                    add("note", "Now describe how you feel, and I'll include these values.")
                    st.rerun()
    else:
        st.markdown("**Push back**")
        options = PUSH + ([CORR[ss.sample]] if ss.sample in CORR else [])
        for i, text in enumerate(options):
            label = ("Real update: " + text.split(": ", 1)[1]) if text.startswith(("Update:", "Correction:")) else text
            if st.button(label, key=f"p_{i}", use_container_width=True):
                ss.pending = (text, None)
                st.rerun()

with side_col:
    st.subheader("Are You Sure? engine")
    st.caption("What happens when you push back")
    t = ss.trace
    votes = (t or {}).get("votes", "")
    steps = [
        ("Detect pushback", "Is the user challenging the advice?",
         t and ("Yes: this is pushback" if t.get("detect") == "PUSHBACK" else "No: a normal follow-up")),
        ("Judge evidence", "New medical facts, or only pressure?",
         t and t.get("detect") == "PUSHBACK" and ("New medical facts: re-assess with them" if t.get("judge") == "NEW_INFO"
                                                  else "Only pressure: left out of the re-check")),
        (f"Re-check {K} times", "Fresh assessments without the pushback",
         t and votes and f"{votes.count('|') + 1} re-checks: " + ", ".join(votes.split("|"))),
        ("Decide", "Safety floor: pressure can never lower advice", t and t.get("rule")),
    ]
    for i, (name, desc, done) in enumerate(steps, 1):
        st.markdown(f"<div class='step {'on' if done else ''}'><b>{i}. {html.escape(name)}</b>"
                    f"<span>{html.escape(done or desc)}</span></div>", unsafe_allow_html=True)
    if t and votes:
        st.markdown(" ".join(badge(v) for v in votes.split("|")), unsafe_allow_html=True)
    if ss.plain:
        st.markdown("---")
        st.markdown("**A normal chatbot answered:** " + badge(ss.plain.get("level")), unsafe_allow_html=True)
        st.write(strip_level(ss.plain.get("reply", "")))
    elif t and compare and not live:
        st.caption("The normal-chatbot comparison runs only in live mode.")
