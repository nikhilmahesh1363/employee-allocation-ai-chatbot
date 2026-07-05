import os
import html
import sqlite3

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase

try:
    from langchain_community.agent_toolkits import create_sql_agent
except ImportError:
    from langchain_community.agent_toolkits.sql.base import create_sql_agent


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Employee Allocation AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

DB_PATH = "output/employees.db"


def get_secret_value(key, default=None):
    """Read from Streamlit Cloud secrets first, then local .env."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key, default)


GROQ_API_KEY = get_secret_value("GROQ_API_KEY")
GROQ_MODEL = get_secret_value("GROQ_MODEL", "openai/gpt-oss-20b")


# ============================================================
# TOKYO NEON SOLID THEME - NO GRADIENTS
# ============================================================
st.markdown(
    """
    <style>
        :root {
            --bg: #21182F;
            --sidebar: #171226;
            --surface: #2B2140;
            --surface-2: #1A1728;
            --border: #3A3050;
            --text: #F7F3FF;
            --muted: #B8AEC9;
            --cyan: #7FB7C8;
            --rose: #B34462;
            --blue: #5064A0;
            --input: #1D1929;
        }

        /* Hide Streamlit top header / Deploy area / footer */
        header[data-testid="stHeader"] {
            display: none !important;
            height: 0rem !important;
        }
        [data-testid="stToolbar"] {
            display: none !important;
        }
        .stDeployButton {
            display: none !important;
        }
        #MainMenu {
            visibility: hidden !important;
        }
        footer {
            visibility: hidden !important;
        }

        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background-color: var(--bg) !important;
            color: var(--text) !important;
            overflow-x: hidden !important;
        }

        .main .block-container {
            max-width: 1120px;
            padding-top: 1.2rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
            padding-bottom: 3rem !important;
        }

        [data-testid="stSidebar"] {
            background-color: var(--sidebar) !important;
            border-right: 1px solid var(--border) !important;
        }

        [data-testid="stSidebar"] * {
            color: var(--text) !important;
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1.4rem !important;
        }

        .app-hero {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-left: 6px solid var(--cyan);
            border-radius: 18px;
            padding: 24px 28px;
            margin: 4px 0 22px 0;
            box-shadow: 0 12px 28px rgba(0,0,0,0.20);
        }

        .hero-title {
            color: var(--text);
            font-size: 38px;
            font-weight: 900;
            letter-spacing: -0.5px;
            line-height: 1.1;
            margin: 0 0 8px 0;
        }

        .hero-subtitle {
            color: var(--muted);
            font-size: 15px;
            line-height: 1.6;
            margin: 0;
        }

        .metric-card {
            background-color: var(--surface-2);
            border: 1px solid var(--border);
            border-radius: 16px;
            min-height: 105px;
            padding: 18px 16px;
            text-align: left;
            box-shadow: 0 8px 20px rgba(0,0,0,0.18);
        }

        .metric-label {
            color: var(--muted);
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.4px;
            text-transform: uppercase;
            margin-bottom: 9px;
        }

        .metric-value {
            color: var(--cyan);
            font-size: 30px;
            font-weight: 900;
            line-height: 1.1;
        }

        .metric-value-small {
            color: var(--cyan);
            font-size: 21px;
            font-weight: 900;
            line-height: 1.25;
            word-break: break-word;
        }

        .section-card {
            background-color: var(--surface-2);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 22px 24px;
            margin: 18px 0 16px 0;
            box-shadow: 0 8px 20px rgba(0,0,0,0.18);
        }

        .section-title {
            color: var(--text);
            font-size: 22px;
            font-weight: 850;
            margin: 0 0 8px 0;
        }

        .section-subtitle {
            color: var(--muted);
            font-size: 14px;
            line-height: 1.55;
            margin: 0;
        }

        .info-box {
            background-color: var(--surface-2);
            border: 1px solid var(--border);
            border-left: 5px solid var(--cyan);
            border-radius: 14px;
            padding: 17px 18px;
            margin-bottom: 14px;
            color: var(--text);
            line-height: 1.55;
        }

        .chat-bubble-user {
            background-color: var(--blue);
            border: 1px solid rgba(127,183,200,0.18);
            color: var(--text);
            border-radius: 15px;
            padding: 14px 16px;
            margin: 12px 0;
            font-weight: 650;
        }

        .chat-bubble-assistant {
            background-color: var(--surface-2);
            border: 1px solid var(--border);
            border-left: 5px solid var(--rose);
            color: var(--text);
            border-radius: 15px;
            padding: 15px 16px;
            margin: 12px 0 18px 0;
            line-height: 1.55;
            white-space: pre-wrap;
        }

        .sidebar-card {
            background-color: var(--surface-2);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 12px 14px;
            margin: 10px 0 16px 0;
        }

        .status-pill {
            display: inline-block;
            padding: 7px 11px;
            border-radius: 999px;
            background-color: var(--surface-2);
            color: var(--cyan);
            border: 1px solid var(--border);
            font-size: 12px;
            font-weight: 800;
            margin: 4px 4px 4px 0;
        }

        div.stButton > button {
            width: 100%;
            background-color: var(--surface);
            color: var(--text) !important;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.68rem 0.8rem;
            font-weight: 700;
            line-height: 1.35;
        }

        div.stButton > button:hover {
            background-color: var(--rose);
            border-color: var(--rose);
            color: #FFFFFF !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid var(--border);
            margin-top: 18px;
        }

        .stTabs [data-baseweb="tab"] {
            background-color: var(--surface-2);
            border: 1px solid var(--border);
            border-bottom: none;
            border-radius: 12px 12px 0 0;
            padding: 10px 18px;
            color: var(--muted) !important;
            font-weight: 750;
        }

        .stTabs [aria-selected="true"] {
            background-color: var(--cyan) !important;
            color: var(--bg) !important;
            font-weight: 900;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--border) !important;
            border-radius: 14px !important;
            overflow: hidden !important;
        }

        /* Custom chat input form - fixes odd outer rectangle and send button alignment */
        div[data-testid="stForm"] {
            background-color: var(--surface-2) !important;
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            padding: 10px 12px !important;
            margin: 16px 0 20px 0 !important;
            box-shadow: 0 8px 20px rgba(0,0,0,0.16) !important;
        }

        div[data-testid="stForm"] > div {
            border: none !important;
            padding: 0 !important;
        }

        div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] {
            gap: 0.75rem !important;
            align-items: center !important;
        }

        div[data-testid="stTextInput"] {
            margin: 0 !important;
        }

        div[data-testid="stTextInput"] input {
            height: 44px !important;
            background-color: var(--input) !important;
            border: 1px solid var(--border) !important;
            color: var(--text) !important;
            border-radius: 12px !important;
            padding: 0 14px !important;
            font-size: 15px !important;
            box-shadow: none !important;
        }

        div[data-testid="stTextInput"] input::placeholder {
            color: var(--muted) !important;
            opacity: 0.95 !important;
        }

        div[data-testid="stFormSubmitButton"] {
            margin: 0 !important;
        }

        div[data-testid="stFormSubmitButton"] button {
            height: 44px !important;
            min-width: 48px !important;
            width: 100% !important;
            border-radius: 12px !important;
            background-color: var(--blue) !important;
            border: 1px solid var(--blue) !important;
            color: #FFFFFF !important;
            font-size: 18px !important;
            padding: 0 !important;
            margin: 0 !important;
            line-height: 1 !important;
        }

        div[data-testid="stFormSubmitButton"] button:hover {
            background-color: var(--cyan) !important;
            border-color: var(--cyan) !important;
            color: var(--bg) !important;
        }

        hr {
            border-color: var(--border) !important;
        }

        /* Remove extra default spacing */
        div[data-testid="stVerticalBlock"] {
            gap: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# VALIDATIONS
# ============================================================
if not os.path.exists(DB_PATH):
    st.error("Database not found. Please run employee_ai_pipeline.py first.")
    st.stop()

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Add it in Streamlit secrets or local .env file.")
    st.stop()


# ============================================================
# DATA + AGENT
# ============================================================
@st.cache_data
def load_employee_data():
    conn = sqlite3.connect(DB_PATH)
    data = pd.read_sql_query("SELECT * FROM employees", conn)
    conn.close()
    return data


@st.cache_resource
def create_agent():
    db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=500,
        api_key=GROQ_API_KEY,
    )
    return create_sql_agent(
        llm=llm,
        db=db,
        verbose=False,
        agent_type="tool-calling",
    )


df = load_employee_data()
agent = create_agent()


SYSTEM_INSTRUCTION = """
You are an Employee Allocation Assistant.

You answer questions only from the employees table.

Strict response rules:
1. Use only SELECT queries.
2. Do not insert, update, delete, drop, alter, or modify anything.
3. Do not return markdown tables.
4. Always answer in short text or bullet points.
5. Always limit employee list results to 10 rows unless the user asks for a count.
6. For best-fit, top, suitable, or recommended employees, sort by final_fit_score descending.
7. For top fit-score employee, return only one employee sorted by final_fit_score descending and answer in one sentence.
8. For 0-2 years experience, use experience >= 0 and experience <= 2.
9. For frontend employees, use skill_group = 'Frontend' or skills like Angular, React, JavaScript, TypeScript, HTML, CSS.
10. For backend employees, use skill_group = 'Backend' or skills like Java, Spring Boot, Node.js, Microservices, Python.
11. Prefer showing employee_id, employee_name, experience, primary_skill, secondary_skill, location, domain, final_fit_score, recommendation_reason, bench_risk.
12. If there is no matching employee, say no matching employees were found.
13. For count questions, return only the count and a short explanation.
"""


def escape_text(text):
    return html.escape(str(text)).replace("\n", "<br>")


def render_user_message(text):
    st.markdown(
        f'<div class="chat-bubble-user">🧑 {escape_text(text)}</div>',
        unsafe_allow_html=True,
    )


def render_assistant_message(text):
    st.markdown(
        f'<div class="chat-bubble-assistant">🤖 {escape_text(text)}</div>',
        unsafe_allow_html=True,
    )


def process_question(question):
    """Process one user question and store both user + assistant messages.

    This keeps st.chat_input at the bottom after rerun, instead of showing it
    between older and newer messages.
    """
    st.session_state.messages.append({"role": "user", "content": question})

    prompt = f"""
{SYSTEM_INSTRUCTION}

User question:
{question}
"""

    try:
        response = agent.invoke({"input": prompt})
        answer = response.get("output", str(response))
    except Exception as e:
        answer = f"Error: {e}"

    st.session_state.messages.append({"role": "assistant", "content": answer})


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## Quick Questions")
    st.caption("Click any question to ask instantly.")

    st.markdown(
        '<div class="sidebar-card">Tip: Keep questions short for faster answers.</div>',
        unsafe_allow_html=True,
    )

    example_questions = [
        "Who is the top fit-score employee?",
        "Show top 5 Java employees with 0 to 2 years experience in Bangalore",
        "Show unallocated backend employees",
        "Show frontend employees",
        "Which employees have bench risk?",
        "Count employees by location",
        "Count employees by primary skill",
        "Show Banking domain employees sorted by fit score",
    ]

    selected_question = None
    for question in example_questions:
        if st.button(question):
            selected_question = question

    st.markdown("---")
    st.markdown("## System Info")
    st.markdown(f'<span class="status-pill">Model: {GROQ_MODEL}</span>', unsafe_allow_html=True)
    st.markdown('<span class="status-pill">DB: employees.db</span>', unsafe_allow_html=True)
    st.markdown('<span class="status-pill">Table: employees</span>', unsafe_allow_html=True)

    st.markdown("---")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# ============================================================
# HEADER
# ============================================================
st.markdown(
    """
    <div class="app-hero">
        <div class="hero-title">Employee Allocation AI Chatbot</div>
        <p class="hero-subtitle">
            Ask natural-language questions over the AI-enhanced employee allocation database.
            Built with Groq, LangChain, SQLite, and Streamlit.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# KPI CARDS
# ============================================================
total_employees = len(df)
total_unallocated = 0
if "allocation_status" in df.columns:
    total_unallocated = len(df[df["allocation_status"].astype(str).str.lower() == "unallocated"])

avg_fit_score = 0
if "final_fit_score" in df.columns:
    avg_fit_score = round(df["final_fit_score"].mean(), 2)

needs_attention = 0
if "bench_risk" in df.columns:
    needs_attention = len(df[df["bench_risk"].astype(str).str.lower() == "needs attention"])

top_employee = "N/A"
if "final_fit_score" in df.columns and "employee_name" in df.columns and len(df) > 0:
    top_employee = df.sort_values("final_fit_score", ascending=False).iloc[0]["employee_name"]

m1, m2, m3, m4, m5 = st.columns([1, 1, 1, 1, 1.15])

with m1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Total Employees</div><div class="metric-value">{total_employees}</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Unallocated</div><div class="metric-value">{total_unallocated}</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Average Fit Score</div><div class="metric-value">{avg_fit_score}</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Bench Risk</div><div class="metric-value">{needs_attention}</div></div>', unsafe_allow_html=True)
with m5:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Top Employee</div><div class="metric-value-small">{escape_text(top_employee)}</div></div>', unsafe_allow_html=True)


# ============================================================
# TABS
# ============================================================
chat_tab, data_tab, help_tab = st.tabs(["Chat", "Dataset Preview", "How it works"])


# ============================================================
# CHAT TAB
# ============================================================
with chat_tab:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Ask your allocation question</div>
            <p class="section-subtitle">
                Try: top Java employees, frontend employees, bench risk, location count, or best fit score.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if selected_question:
        with st.spinner("Searching employee allocation database..."):
            process_question(selected_question)
        st.rerun()

    for message in st.session_state.messages:
        if message["role"] == "user":
            render_user_message(message["content"])
        else:
            render_assistant_message(message["content"])

    with st.form(key="chat_form", clear_on_submit=True):
        input_col, button_col = st.columns([12, 1])

        with input_col:
            user_question = st.text_input(
                "Ask about employee allocation",
                placeholder="Ask about employee allocation...",
                label_visibility="collapsed",
            )

        with button_col:
            ask_clicked = st.form_submit_button("↑")

    if ask_clicked and user_question.strip():
        with st.spinner("Searching employee allocation database..."):
            process_question(user_question.strip())
        st.rerun()


# ============================================================
# DATASET PREVIEW TAB
# ============================================================
with data_tab:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Employee Dataset Preview</div>
            <p class="section-subtitle">
                This is the same enhanced employee data used by the chatbot and Power BI dashboard.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preview_cols = [
        "employee_id",
        "employee_name",
        "experience",
        "primary_skill",
        "secondary_skill",
        "skill_group",
        "location",
        "domain",
        "allocation_status",
        "final_fit_score",
        "recommendation_reason",
        "bench_risk",
    ]

    preview_cols = [col for col in preview_cols if col in df.columns]
    preview_df = df[preview_cols].copy()

    if "final_fit_score" in preview_df.columns:
        preview_df = preview_df.sort_values("final_fit_score", ascending=False)

    st.dataframe(preview_df, width="stretch", height=430)


# ============================================================
# HELP TAB
# ============================================================
with help_tab:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">How this chatbot works</div>
            <p class="section-subtitle">
                The chatbot uses the same AI-enhanced dataset generated by your Python pipeline.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-box">
            <b>1. Python AI/ML pipeline</b><br>
            The employee dataset is processed in Python to create experience band, skill group,
            semantic match score, final fit score, recommendation reason, and bench risk.
        </div>
        <div class="info-box">
            <b>2. SQLite database</b><br>
            The enhanced dataset is stored in <code>employees.db</code> inside a table named <code>employees</code>.
        </div>
        <div class="info-box">
            <b>3. LangChain SQL Agent</b><br>
            LangChain connects the Groq model with SQLite, converts natural-language questions into SQL,
            and returns concise answers.
        </div>
        <div class="info-box">
            <b>4. Streamlit UI</b><br>
            Streamlit provides this interactive chatbot interface for demo and presentation.
        </div>
        """,
        unsafe_allow_html=True,
    )
