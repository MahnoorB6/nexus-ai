# Where to create and open Nexus AI

## Project location

The project has already been created here:

```text
C:\Users\user\Documents\Codex\nexus-ai
```

That `nexus-ai` folder is the project root. Open **that folder** in VS Code with **File → Open Folder**. Do not open only `nexus_ai` or `backend`; the root contains the whole project.

## Workspace layout

```text
nexus-ai/                    project root; open this folder in VS Code
├── backend/                 HTTP API and application services
│   └── app/
│       ├── __init__.py
│       └── main.py          FastAPI app and graph API endpoints
├── frontend/                completed browser interface (HTML, CSS, JavaScript)
├── nexus_ai/                graph algorithms and workflow engine
├── README.md                install/run instructions and project overview
├── ARCHITECTURE.md          how the components fit together
└── WORKSPACE_GUIDE.md       this guide
```

The `nexus_ai/` package contains graph algorithms and workflow execution. The `backend/app/` API calls that engine instead of duplicating graph logic. `frontend/` contains the browser interface.

## Backend setup

Use Python 3.10 or newer. In VS Code, open **Terminal → New Terminal**. The terminal should start in the `nexus-ai` project root. Create and activate a virtual environment there:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the free FastAPI backend tools into that environment:

```powershell
python -m pip install -r backend\requirements.txt
```

Start the API from the project root:

```powershell
python -m uvicorn app.main:app --reload --app-dir backend
```

Open `http://127.0.0.1:8000` to use the frontend. The API reference is at `http://127.0.0.1:8000/docs`. This runs on your computer; it does not require paid hosting, external fonts, or an AI API key.

In the **DAG Analyzer** section, edit the node and dependency JSON and select **Analyze DAG**. The dashboard displays a topological order and dependency layers. If the graph has a cycle, the API returns a concrete cycle path.

## Phase 3: local Ollama model

The **Local Model · Ollama** panel lists models installed on this computer. Choose a model, enter a question, and select **Generate local answer**. The backend connects only to a loopback Ollama server; prompts do not go to a hosted AI API and no API key is needed. If Ollama is already running, use **Refresh models** after opening the page.

If Ollama has no installed model, download a free local model from its terminal, for example:

```powershell
ollama pull llama3.2:1b
```

Model files take disk space. Nexus AI does not download a model automatically; you choose when to do that.

## Phase 4: generate a task plan

In the **AI Planning · Local Ollama** section, enter a goal and select **Generate task plan**. Nexus asks the selected local model for task titles, descriptions, and prerequisite IDs. It validates the generated dependency graph and shows a topological order plus layers of tasks that have no dependency on one another. Use **Load dependencies into DAG analyzer** to inspect the generated graph in the analyzer above. The generated plan is a preview; this phase does not run the tasks.

The API endpoint is `POST /planning/generate` with a JSON body such as:

```json
{
  "model": "llama3.2:1b",
  "goal": "Prepare a short presentation about renewable energy"
}
```

## Phase 5: execute a plan with local agents

After generating a plan, choose **Execute plan with local agents**. Nexus assigns each task to a researcher, analyst, creator, or reviewer role, then calls your selected Ollama model with that role's instructions. Tasks in a dependency layer can run at the same time; later tasks receive the outputs from their prerequisites. If one task fails, tasks that depend on it are skipped and other independent tasks continue. The dashboard shows the agent, status, duration, and output for each task. All calls stay on the local Ollama server.

The API endpoint is `POST /agents/execute`; submit the `goal`, `model`, and the `tasks` array returned by `POST /planning/generate`.

## Phase 6: optimize specialist assignments

After generating a plan, choose **Optimize agent assignments with Dijkstra** to preview the selected specialist for every task. Nexus builds a weighted graph and chooses the least-cost route using skill mismatch, estimated task effort, and the role's estimated workload. These are relative work units, not actual time or money. Selecting **Execute plan with local agents** uses the same Dijkstra assignments before running tasks.

The API endpoint is `POST /execution/optimize` with a JSON body containing the `tasks` array from `POST /planning/generate`.

## Phase 7: handle failures and verify agent results

Agent tasks get at most two attempts by default. Temporary local Ollama connection failures and retryable server responses get one retry. After each task output, an independent local verifier checks whether it addresses the task and uses prerequisite results consistently. If it finds issues, the agent receives the review notes and gets one chance to revise. The dashboard shows attempt count, verification state, review notes, and any error. A task is marked succeeded only when verification passes; failed tasks are reported, dependent tasks are skipped, and independent work continues.

Verification is a model-based quality review. It does not prove factual accuracy or confirm work outside Nexus AI.
