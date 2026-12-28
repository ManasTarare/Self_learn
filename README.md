# Pxplore

Pxplore recommends a Microsoft Learn module, then asks an LLM to generate an original, structured course grounded in that module and personalized with your saved learning history. The app uses FastAPI (server-rendered pages, served by uvicorn).

## Setup (Windows PowerShell)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
# Add a provider key to .env. For NVIDIA, set NVIDIA_API_KEY and keep the
# NVIDIA_BASE_URL and NVIDIA_MODEL defaults from .env.example.
```

Provider priority for automatic selection is Gemini, NVIDIA, Anthropic, then OpenAI. The provider and model can also be selected in the app. NVIDIA uses its OpenAI-compatible endpoint; configure `NVIDIA_API_KEY`, `NVIDIA_BASE_URL` (default `https://integrate.api.nvidia.com/v1`), and `NVIDIA_MODEL` (default `nvidia/nemotron-3.5-lightning-30b-a3b`).

## Prepare course data

```
python convert_mslearn.py data/mslearn_course_structures.json data/snippets.jsonl
```

The repository includes prepared data/snippets.jsonl and data/snippets_full.jsonl. The full file includes lesson text where available. The optional lesson fetch workflow is described in fetch_content.py.

## Run

```
python server.py
```

or, with auto-reload while developing:

```
uvicorn server:app --host 127.0.0.1 --port 5000 --reload
```

Then open http://localhost:5000. Interactive API docs (Swagger UI) are at http://localhost:5000/docs and ReDoc at http://localhost:5000/redoc.

Environment variables: `HOST` (default 0.0.0.0), `PORT` (default 5000), `SECRET_KEY` (session signing key; generated into `.secret_key` if not set), `PX_MODEL` (global model override), provider-specific model variables such as `NVIDIA_MODEL`, and `PX_RELOAD=1` (auto-reload when using `python server.py`).

On first launch, create a local Me profile with a name, username, password, long-term goal, short-term goal, and starting level. The app stores the account and learning data in data/student_memory.db. Passwords are salted and hashed; they are never stored as plain text. The app supports one local learner account. Use Me → Profile → Erase your profile and all learning data to remove it and its learning history.

## Course size

The app chooses the number of lessons (3 to 10) and quiz questions (5 to 15) by itself. From what you type under "What have you studied recently", the LLM works out the subject, chapters and hours, and the trained model in the separate `course-recommendation-api` app predicts the counts. Lessons are the predicted videos plus readings, and each predicted quiz counts as 5 questions. Each course has one assignment.

Start that app first. Set `RECOMMENDER_URL` in `.env` if it is not at `http://127.0.0.1:8002`. If it is not running, courses have 4 to 6 lessons and 5 questions.

## API endpoints

| Method | Endpoint | Login needed | Purpose |
| --- | --- | --- | --- |
| GET | `/` | No | Landing page |
| GET | `/health` | No | Health check, returns `{"status": "ok"}` |
| GET, POST | `/setup` | No | Create the local learner account and profile |
| GET, POST | `/login` | No | Login page / log in |
| GET | `/logout` | No | Log out |
| GET | `/learn` | Yes | Main learning page |
| POST | `/learn/generate` | Yes | Recommend a module and generate a course |
| GET | `/course/{cid}` | Yes | Show a generated course |
| POST | `/course/{cid}/quiz` | Yes | Submit quiz answers (`q0`, `q1`, ...) |
| POST | `/course/{cid}/assignment` | Yes | Submit an assignment for LLM grading |
| POST | `/course/{cid}/complete` | Yes | Mark a course complete |
| GET | `/me` | Yes | Profile, learning record, assessments |
| POST | `/me/profile` | Yes | Update name, goals and level |
| POST | `/me/password` | Yes | Change password |
| POST | `/me/erase` | Yes | Erase the profile and all learning data |
| GET | `/graph` | Yes | Knowledge graph page |

Login uses a signed session cookie. In Swagger UI, call `/login` first (the browser keeps the cookie), then try the other endpoints. Invalid or missing form fields return HTTP 422.

## What the app remembers

- Goals, current level, generated courses and each course's level.
- Quiz answers and scores, assignment submissions and LLM feedback.
- Concept mastery estimates and prerequisite links derived from course content and assessment evidence.
- Recent study notes and a tentative preferred teaching approach inferred from repeated learning results.

The knowledge graph is an evolving estimate. Mastery values are updated as new assessment evidence arrives; they are not permanent labels. The inferred teaching approach is a hypothesis, with evidence and confidence shown in the profile. The current level is user-editable; each generated course separately stores its inferred difficulty level.

The SQLite database stays on the machine running the server. For personalization, the app sends relevant goals, study notes, course/assessment summaries, the latest quiz answers/results for preference inference, and (for assignment grading) the submitted assignment to the LLM provider selected in the sidebar. The username, password, and display name are not sent to the model. The SQLite file itself is not encrypted at rest, so keep the project folder on a machine and account you trust.

## Main flow

1. The app retrieves likely Microsoft Learn modules using BM25 keyword ranking and semantic embeddings.
2. An LLM chooses a next module using your profile and saved learning record.
3. A second LLM call creates a course with objectives, lessons, activities, quiz, and assignment.
4. Quiz results and assignment evaluations are saved and update concept mastery estimates.
5. The Me profile shows your learning record and a small course/concept knowledge graph.

Generated courses are original learning material grounded in the catalog module; they aren't official Microsoft Learn courses. Keep attribution for any Microsoft Learn source text you publish. Microsoft Learn content is licensed CC BY 4.0.

## Project files

| File                | Purpose                                                                               |
| ------------------- | ------------------------------------------------------------------------------------- |
| server.py           | FastAPI app: routes, login session, Learn page, Me profile, course display and assessments |
| learner_store.py    | SQLite schema, account hashing, profile, course history and learner graph             |
| pipeline.py         | Retrieval planning, course generation, assignment evaluation and preference inference |
| retriever.py        | BM25 + sentence-transformer hybrid retrieval                                          |
| llm.py              | Gemini / NVIDIA / Anthropic / OpenAI calls, retries and disk cache                    |
| convert_mslearn.py  | Microsoft Learn catalog JSON to JSONL snippets                                        |
| fetch_content.py    | Adds lesson text from a Microsoft Learn repository clone                              |
| templates/, static/ | Jinja HTML pages and static files                                                     |
| prompts/            | Recommendation, course-generation and assessment prompts                              |
