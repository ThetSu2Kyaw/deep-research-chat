import asyncio
import os
import smtplib
from email.message import EmailMessage

import gradio as gr
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from agents import Agent, Runner, WebSearchTool, function_tool, trace
from agents.model_settings import ModelSettings

load_dotenv(override=True)

MODEL_NAME = "gpt-5.4-mini"

INSTRUCTIONS = (
    "You are a research assistant. Given a search term, you search the web for that term "
    "and produce a concise summary of the results. The summary must be 2-3 paragraphs and "
    "less than 300 words. Capture the main points. Always use the web search tool; "
    "never answer from memory."
)

search_agent = Agent(
    name="Search Agent",
    instructions=INSTRUCTIONS,
    tools=[WebSearchTool(search_context_size="low")],
    model=MODEL_NAME,
    model_settings=ModelSettings(tool_choice="required"),
)


# ---------- Planner Agent ----------

HOW_MANY_SEARCHES = 3


class WebSearchItem(BaseModel):
    reason: str = Field(description="Your reasoning for why this search is important to the query.")
    query: str = Field(description="The search term to use for the web search.")


class WebSearchPlan(BaseModel):
    searches: list[WebSearchItem] = Field(description="A list of web searches to perform to best answer the query.")


PLANNER_INSTRUCTIONS = (
    "You are a helpful research assistant. Given a query, come up with a set of web searches "
    f"to perform to best answer the query. Output {HOW_MANY_SEARCHES} terms to query for."
)

planner_agent = Agent(
    name="Planner Agent",
    instructions=PLANNER_INSTRUCTIONS,
    model=MODEL_NAME,
    output_type=WebSearchPlan,
)


# ---------- Writer Agent ----------


class ReportData(BaseModel):
    short_summary: str = Field(description="A short 2-3 sentence summary of the findings.")
    markdown_report: str = Field(description="The final report, in markdown.")
    follow_up_questions: list[str] = Field(description="Suggested topics to research further.")


WRITER_INSTRUCTIONS = (
    "You are a senior researcher tasked with writing a cohesive report for a research query. "
    "You will be provided with the original query and the summarized search results. "
    "First, plan the structure of the report. Then write the report in markdown. "
    "It should be detailed, with a clear conclusion, around 500-800 words."
)

writer_agent = Agent(
    name="Writer Agent",
    instructions=WRITER_INSTRUCTIONS,
    model=MODEL_NAME,
    output_type=ReportData,
)


# ---------- Email Agent ----------

EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
EMAIL_SMTP_SERVER = os.getenv("EMAIL_SMTP_SERVER")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")


def send_email(subject: str, text_body: str, html_body: str) -> None:
    """Send an email to yourself through SMTP."""
    msg = EmailMessage()
    msg["From"] = EMAIL_ADDRESS
    msg["To"] = EMAIL_ADDRESS
    msg["Subject"] = subject
    msg.set_content(text_body)                     # plain-text version
    msg.add_alternative(html_body, subtype="html")  # HTML version

    with smtplib.SMTP(EMAIL_SMTP_SERVER, 587) as server:
        server.starttls()
        server.login(EMAIL_ADDRESS, EMAIL_APP_PASSWORD)
        server.send_message(msg)


@function_tool
def send_email_tool(subject: str, text_body: str, html_body: str) -> str:
    """Send an email to the user with the given subject and body.

    Args:
        subject: The subject line of the email.
        text_body: The body of the email as plain text.
        html_body: The body of the email as HTML.
    """
    send_email(subject, text_body, html_body)
    return "Email sent successfully"


EMAIL_INSTRUCTIONS = (
    "You are provided with a detailed report. Use your tool to send one email, "
    "converting the report into a clean, well presented HTML email with an appropriate subject line."
)

email_agent = Agent(
    name="Email Agent",
    instructions=EMAIL_INSTRUCTIONS,
    tools=[send_email_tool],
    model=MODEL_NAME,
    model_settings=ModelSettings(tool_choice="required"),
)


# ---------- Run the pipeline ----------


async def plan_searches(query: str) -> WebSearchPlan:
    result = await Runner.run(planner_agent, f"Query: {query}")
    return result.final_output


async def search(item: WebSearchItem) -> str:
    input_message = f"Search term: {item.query}\nReason for searching: {item.reason}"
    result = await Runner.run(search_agent, input_message)
    return result.final_output


async def write_report(query: str, search_results: list[str]) -> ReportData:
    input_message = f"Original query: {query}\nSummarized search results: {search_results}"
    result = await Runner.run(writer_agent, input_message)
    return result.final_output


async def main(query: str):
    """Run the research and yield a status update after each step."""
    with trace("Research"):
        yield "Planning searches..."
        plan = await plan_searches(query)

        yield f"Running {len(plan.searches)} searches in parallel..."
        search_results = await asyncio.gather(*(search(item) for item in plan.searches))

        yield "Writing report..."
        report = await write_report(query, search_results)

        yield "Sending email..."
        await Runner.run(email_agent, report.markdown_report)

    yield "=== SUMMARY ===\n" + report.short_summary
    yield "=== REPORT ===\n" + report.markdown_report
    yield "=== FOLLOW-UP QUESTIONS ===\n" + "\n".join(f"- {q}" for q in report.follow_up_questions)


async def run(query: str):
    """Get each update from main() and pass it on (like simple.py does)."""
    async for update in main(query):
        yield update


# ---------- Chat UI ----------


async def chat(message: str, history: list):
    """Get each update from run() and show it in the chat bubble.

    Every yield replaces the text in the assistant's bubble, so we rebuild
    the whole message each time: a progress list first, then the report.
    """
    steps: list[str] = []
    sections: list[str] = []

    async for update in run(message):
        if update.startswith("==="):
            # A final section, for example "=== SUMMARY ===\n<text>".
            title, body = update.split("\n", 1)
            sections.append(f"### {title.strip('= ').title()}\n\n{body}")
            yield "\n\n".join(sections)
        else:
            # A progress step: tick the earlier steps, show the current one as working.
            steps.append(update)
            lines = [f"✅ {s}" for s in steps[:-1]] + [f"⏳ {steps[-1]}"]
            yield "\n\n".join(lines)


# --- Design tokens: one palette for light mode, one for dark mode ---
# Light: slate-50 page, white surfaces, sky-600 accent.
# Dark:  near-black page, raised navy surfaces, sky-400 accent.
THEME = gr.themes.Base(
    primary_hue="sky",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size="lg",
).set(
    # Page and surfaces
    body_background_fill="#f8fafc",
    body_background_fill_dark="#0a0f1a",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#111827",
    background_fill_secondary="#f1f5f9",
    background_fill_secondary_dark="#1a2234",
    block_background_fill="#ffffff",
    block_background_fill_dark="#111827",
    block_border_color="#e2e8f0",
    block_border_color_dark="#1f2a3d",
    border_color_primary="#e2e8f0",
    border_color_primary_dark="#1f2a3d",
    # Text
    body_text_color="#0f172a",
    body_text_color_dark="#e2e8f0",
    body_text_color_subdued="#64748b",
    body_text_color_subdued_dark="#94a3b8",
    # Input
    input_background_fill="#ffffff",
    input_background_fill_dark="#1a2234",
    input_border_color="#e2e8f0",
    input_border_color_dark="#2a3650",
    input_border_color_focus="#0284c7",
    input_border_color_focus_dark="#38bdf8",
    # Primary button (send)
    button_primary_background_fill="#0284c7",
    button_primary_background_fill_dark="#38bdf8",
    button_primary_background_fill_hover="#0369a1",
    button_primary_background_fill_hover_dark="#7dd3fc",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#0a0f1a",
)

CSS = """
/* ---- Layout: fixed laptop layout, centred column ---- */
/* Fixed width: without "width", the column shrinks to fit its content,
   so it jumped from 860px to ~650px when the example cards went away. */
.gradio-container { width: 860px !important; max-width: 860px !important; margin: 0 auto !important; padding: 1rem 1.25rem !important; }
footer { display: none !important; }

/* ---- Header ---- */
#header { align-items: center; gap: 0.75rem; padding: 0.25rem 0 0.5rem; }
#header .title h1 { margin: 0; font-size: 1.25rem; font-weight: 700; letter-spacing: -0.01em; }
#header .title p  { margin: 0.15rem 0 0; font-size: 0.85rem; color: var(--body-text-color-subdued); }
#theme-btn {
    min-width: 2.5rem !important; max-width: 2.5rem !important; height: 2.5rem;
    padding: 0 !important; border-radius: 999px !important; font-size: 1.1rem;
    background: transparent !important; border: 1px solid var(--border-color-primary) !important;
    box-shadow: none !important;
}
#theme-btn:hover { background: var(--background-fill-secondary) !important; }

/* ---- Chat panel ---- */
#chatbot {
    background: var(--background-fill-primary) !important;
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 16px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.05);
}

#chatbot .wrapper, #chatbot .bubble-wrap, #chatbot .placeholder-content { background: transparent !important; }

/* ---- Empty state ---- */
.empty-state { text-align: center; max-width: 480px; margin: 0 auto; padding: 1rem; }
.empty-state .icon {
    width: 56px; height: 56px; margin: 0 auto 1rem; border-radius: 16px;
    display: flex; align-items: center; justify-content: center; font-size: 1.75rem;
    background: rgba(2, 132, 199, 0.10);
}
.empty-state h2 { margin: 0 0 0.4rem; font-size: 1.35rem; font-weight: 700; }
.empty-state p  { margin: 0; color: var(--body-text-color-subdued); line-height: 1.55; }

/* ---- Example cards ---- */
#chatbot .examples { display: grid !important; grid-template-columns: repeat(3, 1fr) !important; gap: 0.75rem !important; }
#chatbot .example {
    border: 1px solid var(--border-color-primary) !important;
    background: var(--background-fill-secondary) !important;
    color: var(--body-text-color) !important;
    transition: border-color 0.15s, transform 0.15s;
}
#chatbot .example:hover { border-color: var(--color-accent) !important; transform: translateY(-1px); }

/* ---- Input bar: one surface, accent send button ---- */
.form:has(#input-row) { border: none !important; background: transparent !important; box-shadow: none !important; }
#input-row {
    background: var(--input-background-fill) !important;
    border: 1px solid var(--input-border-color) !important;
    border-radius: 16px !important;
    transition: border-color 0.15s, box-shadow 0.15s;
}
#input-row:focus-within {
    border-color: var(--input-border-color-focus) !important;
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18);
}
#input-row textarea { background: transparent !important; border: none !important; box-shadow: none !important; }
/* Same height whether the send button or the stop button is showing */
#input-row .input-container { min-height: 44px; align-items: center; }
#input-row .submit-button, #input-row .stop-button {
    background: var(--button-primary-background-fill) !important;
    color: var(--button-primary-text-color) !important;
    border-radius: 999px !important;
}
#input-row .submit-button:hover, #input-row .stop-button:hover { background: var(--button-primary-background-fill-hover) !important; }
"""

EMPTY_STATE = """
<div class="empty-state">
  <div class="icon">🔎</div>
  <h2>What should I research?</h2>
  <p>I plan the searches, read the web, write a full report, and email it to you.</p>
</div>
"""

# Apply the saved theme when the page opens, and save it each time the user toggles.
LOAD_THEME_JS = """
() => {
  const saved = localStorage.getItem('theme');
  if (saved === 'dark') document.body.classList.add('dark');
  if (saved === 'light') document.body.classList.remove('dark');
}
"""
TOGGLE_THEME_JS = """
() => {
  const dark = document.body.classList.toggle('dark');
  localStorage.setItem('theme', dark ? 'dark' : 'light');
}
"""

with gr.Blocks(fill_height=True, title="Deep Research Chat") as ui:
    with gr.Row(elem_id="header"):
        gr.HTML(
            '<div class="title"><h1>Deep Research Chat</h1>'
            "<p>Multi-agent research with live web search</p></div>"
        )
        theme_btn = gr.Button("🌓", elem_id="theme-btn", scale=0)

    gr.ChatInterface(
        fn=chat,
        chatbot=gr.Chatbot(
            elem_id="chatbot",
            placeholder=EMPTY_STATE,
            avatar_images=(None, "https://em-content.zobj.net/source/apple/391/robot_1f916.png"),
            show_label=False,
            scale=1,
        ),
        textbox=gr.Textbox(placeholder="Ask a research question…", submit_btn=True, stop_btn=True, elem_id="input-row"),
        examples=[
            "How can a backend developer become an AI engineer in 2026?",
            "Latest news about AI agent frameworks",
            "What are the best practices for RAG in production?",
        ],
        fill_height=True,
    )

    theme_btn.click(fn=None, js=TOGGLE_THEME_JS)


if __name__ == "__main__":
    # Login: set APP_USERNAME and APP_PASSWORD as environment variables.
    # On Render (RENDER is set automatically), the app refuses to start without them,
    # so a public URL is never left open to strangers who could spend your API credits.
    username = os.getenv("APP_USERNAME")
    password = os.getenv("APP_PASSWORD")
    if os.getenv("RENDER") and not (username and password):
        raise SystemExit("APP_USERNAME and APP_PASSWORD must be set on Render.")
    auth = (username, password) if username and password else None

    ui.launch(
        theme=THEME,
        css=CSS,
        js=LOAD_THEME_JS,
        auth=auth,
        auth_message="Deep Research Chat — please log in.",
        server_name="0.0.0.0",                          # listen on all interfaces (needed on Render)
        server_port=int(os.getenv("PORT", "7860")),     # Render gives the port in $PORT
    )
