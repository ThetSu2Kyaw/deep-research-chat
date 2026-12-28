# Deep Research Chat

A multi-agent research assistant built with the OpenAI Agents SDK and Gradio.

1. **Planner agent** plans 3 web searches (structured output).
2. **Search agent** runs them in parallel with OpenAI's hosted `WebSearchTool`.
3. **Writer agent** writes a markdown report with a summary and follow-up questions.
4. **Email agent** emails the report to you through a `@function_tool`.

Progress is streamed to a chat UI with `yield`. Light and dark mode are included.

## Run locally

```bash
cp .env.example .env    # then fill in your values
pip install -r requirements.txt
python app.py           # open http://127.0.0.1:7860
```

If `APP_USERNAME` and `APP_PASSWORD` are empty, the local app runs without a login.

## Deploy on Render

`render.yaml` defines the service. Set every variable in `.env.example` in the Render dashboard.
The app does not start on Render without `APP_USERNAME` and `APP_PASSWORD`.
