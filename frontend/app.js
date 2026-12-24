const graphField = document.querySelector("#graph");
const startField = document.querySelector("#start");
const goalField = document.querySelector("#goal");
const runButton = document.querySelector("#run");
const errorBox = document.querySelector("#error");
const statusBadge = document.querySelector("#status");
const resultPanel = document.querySelector("#result");
const emptyState = document.querySelector("#empty");

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
  statusBadge.textContent = "ERROR";
}

function renderRoute(nodes) {
  const route = document.querySelector("#route");
  route.replaceChildren();
  nodes.forEach((node, index) => {
    if (index > 0) {
      const arrow = document.createElement("span");
      arrow.className = "route-arrow";
      arrow.setAttribute("aria-hidden", "true");
      arrow.textContent = "→";
      route.append(arrow);
    }
    const item = document.createElement("span");
    item.className = "route-node";
    item.setAttribute("role", "listitem");
    item.textContent = node;
    route.append(item);
  });
}

runButton.addEventListener("click", async () => {
  errorBox.hidden = true;
  statusBadge.textContent = "RUNNING";
  runButton.disabled = true;
  try {
    let graph;
    try {
      graph = JSON.parse(graphField.value);
    } catch {
      throw new Error("The graph is not valid JSON. Check commas, quotes, and braces.");
    }
    const response = await fetch("/graph/shortest-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ graph, start: startField.value.trim(), goal: goalField.value.trim() }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "The backend could not calculate this route.");
    if (!payload.found) throw new Error("No route connects those nodes in this graph.");
    document.querySelector("#cost").textContent = Number(payload.cost).toLocaleString(undefined, { maximumFractionDigits: 3 });
    document.querySelector("#count").textContent = payload.nodes.length;
    renderRoute(payload.nodes);
    emptyState.hidden = true;
    resultPanel.hidden = false;
    statusBadge.textContent = "COMPLETE";
  } catch (error) {
    showError(error instanceof TypeError ? "Cannot reach the local backend. Start the API using the command in WORKSPACE_GUIDE.md." : error.message);
  } finally {
    runButton.disabled = false;
  }
});

const workflowButton = document.querySelector("#run-workflow");
workflowButton.addEventListener("click", async () => {
  const workflowError = document.querySelector("#workflow-error");
  const workflowResult = document.querySelector("#workflow-result");
  const workflowStatus = document.querySelector("#workflow-status");
  workflowError.hidden = true;
  workflowResult.hidden = true;
  workflowStatus.textContent = "RUNNING";
  workflowButton.disabled = true;
  try {
    const response = await fetch("/workflow/demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: document.querySelector("#question").value.trim() }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "The workflow could not run.");
    const output = payload.results.find((item) => item.task === "review")?.output;
    if (!output) throw new Error("The workflow finished without a reviewed answer.");

    const list = document.createElement("div");
    list.className = "task-results";
    for (const item of payload.results) {
      const row = document.createElement("div");
      row.className = "task-result";
      const name = document.createElement("code");
      name.textContent = item.task;
      const state = document.createElement("span");
      state.className = "task-state";
      state.textContent = `${item.status} · ${item.duration_ms} ms`;
      row.append(name, state);
      list.append(row);
    }
    const answer = document.createElement("p");
    answer.className = "workflow-answer";
    answer.textContent = output.answer;
    workflowResult.replaceChildren(list, answer);
    workflowResult.hidden = false;
    workflowStatus.textContent = "COMPLETE";
  } catch (error) {
    workflowError.textContent = error instanceof TypeError
      ? "Cannot reach the local backend. Start it using the command in WORKSPACE_GUIDE.md."
      : error.message;
    workflowError.hidden = false;
    workflowStatus.textContent = "ERROR";
  } finally {
    workflowButton.disabled = false;
  }
});

document.querySelector("#analyze-dag").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const error = document.querySelector("#dag-error");
  const result = document.querySelector("#dag-result");
  const status = document.querySelector("#dag-status");
  error.hidden = true;
  result.hidden = true;
  status.textContent = "RUNNING";
  button.disabled = true;
  try {
    let specification;
    try {
      specification = JSON.parse(document.querySelector("#dag-spec").value);
    } catch {
      throw new Error("The DAG definition is not valid JSON.");
    }
    const response = await fetch("/graph/dag/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(specification),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "The DAG could not be analyzed.");

    const order = document.createElement("p");
    order.className = "dag-order";
    order.textContent = `Topological order: ${payload.order.join(" → ") || "(empty graph)"}`;
    const layerHeading = document.createElement("div");
    layerHeading.className = "route-label";
    layerHeading.textContent = "DEPENDENCY LAYERS · TASKS IN A LAYER HAVE NO DEPENDENCY ON EACH OTHER";
    const layers = document.createElement("div");
    layers.className = "dag-layers";
    payload.layers.forEach((layer, index) => {
      const group = document.createElement("div");
      group.className = "dag-layer";
      const label = document.createElement("span");
      label.className = "layer-label";
      label.textContent = `L${index + 1}`;
      const nodes = document.createElement("div");
      nodes.className = "layer-nodes";
      layer.forEach((node) => {
        const chip = document.createElement("span");
        chip.className = "route-node";
        chip.textContent = node;
        nodes.append(chip);
      });
      group.append(label, nodes);
      layers.append(group);
    });
    result.replaceChildren(order, layerHeading, layers);
    result.hidden = false;
    status.textContent = "VALID DAG";
  } catch (exception) {
    error.textContent = exception instanceof TypeError
      ? "Cannot reach the local backend. Start it using the command in WORKSPACE_GUIDE.md."
      : exception.message;
    error.hidden = false;
    status.textContent = "ERROR";
  } finally {
    button.disabled = false;
  }
});

const modelSelect = document.querySelector("#ollama-model");
const askOllamaButton = document.querySelector("#ask-ollama");
const generatePlanButton = document.querySelector("#generate-plan");
const ollamaStatus = document.querySelector("#ollama-status");

async function refreshOllamaModels() {
  const ollamaError = document.querySelector("#ollama-error");
  ollamaError.hidden = true;
  ollamaStatus.textContent = "CHECKING";
  modelSelect.disabled = true;
  askOllamaButton.disabled = true;
  generatePlanButton.disabled = true;
  try {
    const response = await fetch("/ollama/models");
    const payload = await response.json();
    modelSelect.replaceChildren();
    if (!payload.available) {
      modelSelect.add(new Option("Ollama is not running", ""));
      ollamaStatus.textContent = "OFFLINE";
      ollamaError.textContent = "Start Ollama on this computer, then refresh models.";
      ollamaError.hidden = false;
      return;
    }
    if (!payload.models.length) {
      modelSelect.add(new Option("No local models installed", ""));
      ollamaStatus.textContent = "NO MODEL";
      ollamaError.textContent = "Install a free local model with Ollama, then refresh this list.";
      ollamaError.hidden = false;
      return;
    }
    for (const model of payload.models) modelSelect.add(new Option(model.name, model.name));
    modelSelect.disabled = false;
    askOllamaButton.disabled = false;
    generatePlanButton.disabled = false;
    ollamaStatus.textContent = "LOCAL READY";
  } catch {
    modelSelect.replaceChildren(new Option("Backend unavailable", ""));
    ollamaStatus.textContent = "OFFLINE";
    ollamaError.textContent = "Cannot reach the local backend. Start it using WORKSPACE_GUIDE.md.";
    ollamaError.hidden = false;
  }
}

document.querySelector("#refresh-models").addEventListener("click", refreshOllamaModels);
askOllamaButton.addEventListener("click", async () => {
  const error = document.querySelector("#ollama-error");
  const answer = document.querySelector("#ollama-answer");
  error.hidden = true;
  answer.hidden = true;
  ollamaStatus.textContent = "GENERATING";
  askOllamaButton.disabled = true;
  try {
    const response = await fetch("/ollama/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: modelSelect.value,
        question: document.querySelector("#ollama-question").value.trim(),
      }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Ollama could not generate an answer.");
    const modelLabel = document.createElement("div");
    modelLabel.className = "route-label";
    modelLabel.textContent = `GENERATED LOCALLY · ${payload.model}`;
    const text = document.createElement("p");
    text.className = "workflow-answer";
    text.textContent = payload.answer;
    answer.replaceChildren(modelLabel, text);
    answer.hidden = false;
    ollamaStatus.textContent = "COMPLETE";
  } catch (exception) {
    error.textContent = exception instanceof TypeError
      ? "Cannot reach the local backend. Start it using WORKSPACE_GUIDE.md."
      : exception.message;
    error.hidden = false;
    ollamaStatus.textContent = "ERROR";
  } finally {
    askOllamaButton.disabled = modelSelect.options.length === 0 || !modelSelect.value;
  }
});

generatePlanButton.addEventListener("click", async () => {
  const error = document.querySelector("#planner-error");
  const result = document.querySelector("#planner-result");
  const status = document.querySelector("#planner-status");
  const goal = document.querySelector("#planning-goal").value.trim();
  error.hidden = true;
  result.hidden = true;
  status.textContent = "PLANNING";
  generatePlanButton.disabled = true;
  try {
    const response = await fetch("/planning/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelSelect.value, goal }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "The local model could not create a plan.");

    const model = document.createElement("div");
    model.className = "route-label";
    model.textContent = `VALIDATED PLAN · ${payload.model} · ${payload.tasks.length} TASKS`;
    const list = document.createElement("div");
    list.className = "planned-tasks";
    for (const task of payload.tasks) {
      const card = document.createElement("article");
      card.className = "planned-task";
      const heading = document.createElement("div");
      heading.className = "planned-task-heading";
      const name = document.createElement("strong");
      name.textContent = task.title;
      const id = document.createElement("code");
      id.textContent = task.id;
      heading.append(name, id);
      const description = document.createElement("p");
      description.textContent = task.description;
      const dependencies = document.createElement("small");
      dependencies.textContent = task.depends_on.length
        ? `Depends on: ${task.depends_on.join(", ")}`
        : "No prerequisites";
      card.append(heading, description, dependencies);
      list.append(card);
    }
    const schedule = document.createElement("div");
    schedule.className = "plan-schedule";
    const scheduleTitle = document.createElement("div");
    scheduleTitle.className = "route-label";
    scheduleTitle.textContent = `TOPOLOGICAL ORDER · ${payload.order.join(" → ")}`;
    const layers = document.createElement("div");
    layers.className = "dag-layers";
    payload.layers.forEach((layer, index) => {
      const row = document.createElement("div");
      row.className = "dag-layer";
      const label = document.createElement("span");
      label.className = "layer-label";
      label.textContent = `L${index + 1}`;
      const nodes = document.createElement("div");
      nodes.className = "layer-nodes";
      layer.forEach((taskId) => {
        const chip = document.createElement("span");
        chip.className = "route-node";
        chip.textContent = taskId;
        nodes.append(chip);
      });
      row.append(label, nodes);
      layers.append(row);
    });
    const loadButton = document.createElement("button");
    loadButton.type = "button";
    loadButton.className = "secondary-button load-plan-button";
    loadButton.textContent = "Load dependencies into DAG analyzer";
    loadButton.addEventListener("click", () => {
      const dependencies = Object.fromEntries(payload.tasks.map((task) => [task.id, task.depends_on]));
      document.querySelector("#dag-spec").value = JSON.stringify({ nodes: payload.tasks.map((task) => task.id), dependencies }, null, 2);
      document.querySelector("#dag-title").scrollIntoView({ behavior: "smooth", block: "center" });
    });
    const optimizeButton = document.createElement("button");
    optimizeButton.type = "button";
    optimizeButton.className = "secondary-button optimize-agents-button";
    optimizeButton.textContent = "Optimize agent assignments with Dijkstra";
    optimizeButton.addEventListener("click", async () => {
      optimizeButton.disabled = true;
      status.textContent = "OPTIMIZING";
      let optimization = result.querySelector(".execution-optimization");
      if (!optimization) {
        optimization = document.createElement("section");
        optimization.className = "execution-optimization";
        result.append(optimization);
      }
      optimization.replaceChildren();
      try {
        const response = await fetch("/execution/optimize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tasks: payload.tasks }),
        });
        const optimized = await response.json();
        if (!response.ok) throw new Error(optimized.detail || "Dijkstra could not optimize these assignments.");
        const title = document.createElement("div");
        title.className = "route-label";
        title.textContent = `DIJKSTRA ASSIGNMENTS · TOTAL ESTIMATED COST ${optimized.total_cost} WORK UNITS`;
        optimization.append(title);
        const assignmentList = document.createElement("div");
        assignmentList.className = "agent-task-results";
        for (const assignment of optimized.assignments) {
          const row = document.createElement("article");
          row.className = "planned-task agent-task-result";
          const heading = document.createElement("div");
          heading.className = "planned-task-heading";
          const taskName = document.createElement("strong");
          taskName.textContent = assignment.task_title;
          const agent = document.createElement("code");
          agent.textContent = assignment.agent_name;
          heading.append(taskName, agent);
          const route = document.createElement("small");
          route.textContent = `${assignment.route.join(" → ")} · ${assignment.total_cost} units (skill ${assignment.skill_cost}, effort ${assignment.effort_cost}, workload ${assignment.workload_cost})`;
          row.append(heading, route);
          assignmentList.append(row);
        }
        optimization.append(assignmentList);
        status.textContent = "OPTIMIZED";
      } catch (exception) {
        const message = document.createElement("p");
        message.className = "error";
        message.textContent = exception instanceof TypeError
          ? "Cannot reach the local backend. Start it using WORKSPACE_GUIDE.md."
          : exception.message;
        optimization.append(message);
        status.textContent = "ERROR";
      } finally {
        optimizeButton.disabled = false;
      }
    });
    const executeButton = document.createElement("button");
    executeButton.type = "button";
    executeButton.className = "run-button execute-agents-button";
    executeButton.textContent = "Execute plan with local agents";
    executeButton.addEventListener("click", async () => {
      const execution = document.createElement("section");
      execution.className = "agent-execution";
      execution.setAttribute("aria-live", "polite");
      const executionTitle = document.createElement("div");
      executionTitle.className = "route-label";
      executionTitle.textContent = "LOCAL AGENTS EXECUTING · INDEPENDENT TASKS RUN IN PARALLEL";
      const executionStatus = document.createElement("p");
      executionStatus.className = "agent-run-status";
      executionStatus.textContent = "Waiting for local agents…";
      execution.append(executionTitle, executionStatus);
      result.append(execution);
      executeButton.disabled = true;
      status.textContent = "EXECUTING";
      try {
        const response = await fetch("/agents/execute", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: payload.model, goal: payload.goal, tasks: payload.tasks }),
        });
        const run = await response.json();
        if (!response.ok) throw new Error(run.detail || "The local agents could not start.");

        executionStatus.textContent = `Run ${run.run_id} · ${run.status.toUpperCase()} · ${run.verification.verified_tasks}/${run.results.length} tasks verified · ${run.model}`;
        const outputs = document.createElement("div");
        outputs.className = "agent-task-results";
        for (const item of run.results) {
          const card = document.createElement("article");
          card.className = "planned-task agent-task-result";
          const heading = document.createElement("div");
          heading.className = "planned-task-heading";
          const taskName = document.createElement("strong");
          taskName.textContent = item.title;
          const agent = document.createElement("code");
          agent.textContent = item.agent_name;
          heading.append(taskName, agent);
          const outcome = document.createElement("small");
          outcome.textContent = `${item.status.toUpperCase()} · ${item.attempts} attempt(s) · ${item.duration_ms} ms · estimated assignment cost ${item.assignment_cost}`;
          const verification = document.createElement("small");
          verification.textContent = `Verification: ${item.verification_status.replaceAll("_", " ")}`;
          const route = document.createElement("small");
          route.textContent = item.assignment_route.length ? item.assignment_route.join(" → ") : "";
          const output = document.createElement("p");
          output.textContent = item.output || item.error || "No output returned.";
          card.append(heading, outcome, verification, route, output);
          if (item.error && item.output) {
            const failure = document.createElement("p");
            failure.className = "error";
            failure.textContent = item.error;
            card.append(failure);
          }
          if (item.verification_notes.length) {
            const notes = document.createElement("p");
            notes.className = "verification-notes";
            notes.textContent = `Verifier notes: ${item.verification_notes.join("; ")}`;
            card.append(notes);
          }
          outputs.append(card);
        }
        execution.append(outputs);
        status.textContent = run.status === "succeeded" ? "COMPLETE" : run.status.toUpperCase();
      } catch (exception) {
        executionStatus.textContent = exception instanceof TypeError
          ? "Cannot reach the local backend. Start it using WORKSPACE_GUIDE.md."
          : exception.message;
        executionStatus.classList.add("error");
        status.textContent = "ERROR";
      } finally {
        executeButton.disabled = false;
      }
    });
    schedule.append(scheduleTitle, layers, optimizeButton, executeButton, loadButton);
    result.replaceChildren(model, list, schedule);
    result.hidden = false;
    status.textContent = "VALIDATED";
  } catch (exception) {
    error.textContent = exception instanceof TypeError
      ? "Cannot reach the local backend. Start it using WORKSPACE_GUIDE.md."
      : exception.message;
    error.hidden = false;
    status.textContent = "ERROR";
  } finally {
    generatePlanButton.disabled = modelSelect.disabled || !modelSelect.value;
  }
});

refreshOllamaModels();
