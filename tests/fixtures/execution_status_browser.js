// Opt-in DevTools helper for the isolated installed-host acceptance fixture.
// Run through Playwright MCP browser_evaluate, never against a user profile.
(async () => {
    const { app } = await import("/scripts/app.js");
    const { api } = await import("/scripts/api.js");
    const bytes = value => new TextEncoder().encode(value).length;
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const assert = (value, message) => { if (!value) throw new Error(message); };
    const state = globalThis.statusAcceptance = { app, api, events: [], measurements: [], dirty: 0, frames: {} };
    const finished = new Map();
    for (const name of ["execution_success", "execution_error", "execution_interrupted"])
        api.addEventListener(name, event => finished.set(event.detail.prompt_id, name));
    api.addEventListener("llmclient-execution", event => {
        state.events.push({ received: performance.now(), ...event.detail });
        if (state.capture && String(event.detail.node_id) === String(state.generate?.id)) {
            // Capture the actual native canvas synchronously: brief application stages
            // can finish before a separate DevTools screenshot command reaches Chrome.
            app.canvas.draw(true, true);
            const { stage } = event.detail;
            state.frames[stage] = { event: event.detail, zoom: app.canvas.ds.scale,
                size: Array.from(state.generate.size), renderingSize: Array.from(state.generate.renderingSize),
                image: app.canvas.canvas.toDataURL("image/png") };
            if (["reasoning", "response"].includes(stage) && ["repair", "compaction", "finalization"].includes(event.detail.request_kind))
                state.frames[event.detail.request_kind] = state.frames[stage];
        }
    });
    const drafts = () => Object.entries(localStorage).filter(([key]) => /draft/i.test(key))
        .map(([key, value]) => ({ key, bytes: bytes(value), value }));
    state.measure = async label => {
        const workflow = JSON.stringify(app.graph.serialize());
        const prompt = JSON.stringify((await app.graphToPrompt()).output);
        const saved = drafts();
        const persistent = [workflow, prompt, ...saved.map(item => item.value)].join("\n");
        for (const field of ["execution_id", "elapsed_ms", "generation_speed", "final_generation_speed", "generated_characters",
            "token_count_source", "request_index", "input_tokens", "input_token_source",
            "prefill_speed", "context_tokens", "context_capacity", "context_count_source", "context_label",
            "current_request_generated_tokens", "generated_tokens"]) assert(!persistent.includes(`"${field}"`), `${label}: ${field} leaked`);
        for (const event of state.events) {
            assert(!persistent.includes(event.execution_id), `${label}: execution identity leaked`);
            assert(!persistent.includes(event.prompt_id), `${label}: prompt identity leaked`);
        }
        const result = { label, workflow, prompt, drafts: saved,
            workflowBytes: bytes(workflow), promptBytes: bytes(prompt),
            nodeSize: Array.from(state.generate.size), dirty: state.dirty };
        state.measurements.push(result);
        return { label, workflowBytes: result.workflowBytes, promptBytes: result.promptBytes,
            draftSizes: saved.map(({ key, bytes }) => ({ key, bytes })), dirty: state.dirty,
            nodeSize: result.nodeSize };
    };
    state.create = async () => {
        await app.loadGraphData({
            last_node_id: 0, last_link_id: 0, nodes: [], links: [],
            groups: [], config: {}, extra: {}, version: 0.4,
        }, true, true, "Execution Status Acceptance");
        app.canvas.emitBeforeChange();
        const provider = LiteGraph.createNode("LLMProvider");
        const generate = LiteGraph.createNode("LLMGenerate");
        const preview = LiteGraph.createNode("LLMTextPreview");
        assert(provider && generate && preview, "Registration missing");
        for (const node of [provider, generate, preview]) app.graph.add(node);
        provider.pos = [30, 100];
        generate.pos = [360, 100];
        preview.pos = [900, 100];
        generate.size[0] = 460;
        provider.widgets.find(w => w.name === "base_url").value = location.origin + "/acceptance/v1";
        provider.widgets.find(w => w.name === "model").value = "acceptance-llm";
        generate.widgets.find(w => w.name === "prompt").value = "STATUS_CASE:" + JSON.stringify({
            case: "success", id: "browser-synthetic", wait: 2, delay: 0.25, chunks: 32 });
        generate.widgets.find(w => w.name === "seed").value = -1;
        const control = generate.widgets.find(w => w.name === "control_after_generate");
        if (control) control.value = "fixed";
        provider.connect(0, generate, 0);
        generate.connect(0, preview, 0);
        app.canvas.emitAfterChange();
        state.generate = generate;
        state.preview = preview;
        app.canvas.ds.scale = 0.9;
        app.canvas.ds.offset = [30, 45];
        app.canvas.setDirty(true, true);
        await pause(900);
        for (const key of ["emitBeforeChange", "emitAfterChange"]) {
            const original = app.canvas[key];
            app.canvas[key] = function (...args) { state.dirty++; return original.apply(this, args); };
        }
        return state.measure("before");
    };
    state.submit = async (options = {}, agent = false) => {
        const prompt = await app.graphToPrompt();
        const input = prompt.output[String(state.generate.id)].inputs;
        input.prompt = "STATUS_CASE:" + JSON.stringify({
            case: "success", id: crypto.randomUUID(), wait: 0.15, delay: 0.01, chunks: 12, ...options });
        if (agent) input.agent_config = {
            assets_tool: false, web_tool: false, inspect_workflow_tool: true,
            tool_registration: "discovery", tool_mode: "native", max_iterations: 6 };
        if (options.capacity) input.context_management = {
            max_context: options.capacity, auto_compaction: false, include_workflow_context: false };
        if (options.case === "compaction") Object.assign(input, {
            memory: true, sessions: state.compactionSession ||= crypto.randomUUID().replaceAll("-", "")
                + ":" + crypto.randomUUID().replaceAll("-", ""),
            model_config: { max_output_tokens: 128 },
            context_management: { max_context: 4096, auto_compaction: true, buffer: "50%",
                keep_recent_tokens: 256, include_workflow_context: false },
        });
        if (options.case === "finalization") Object.assign(input, {
            output_format: "json", json_enforcement: "native", json_retries: 1 });
        if (options.case === "repair") Object.assign(input, {
            output_format: "json", json_enforcement: "local", json_retries: 1 });
        const queued = await api.queuePrompt(0, prompt);
        return queued.prompt_id;
    };
    state.wait = (id, cancel = false) => new Promise((resolve, reject) => {
        if (finished.has(id)) { resolve(finished.get(id)); return; }
        let interrupted = false;
        const timeout = setTimeout(() => { cleanup(); reject(Error("Acceptance timeout")); }, 45000);
        const cleanup = () => {
            clearTimeout(timeout);
            for (const name of ["execution_success", "execution_error", "execution_interrupted"])
                api.removeEventListener(name, finish);
            api.removeEventListener("llmclient-execution", status);
        };
        const finish = event => {
            if (event.detail.prompt_id !== id) return;
            cleanup();
            resolve(event.type);
        };
        const status = event => {
            if (cancel && !interrupted && event.detail.prompt_id === id && event.detail.stage === "reasoning") {
                interrupted = true;
                api.interrupt();
            }
        };
        for (const name of ["execution_success", "execution_error", "execution_interrupted"])
            api.addEventListener(name, finish);
        api.addEventListener("llmclient-execution", status);
    });
    state.matrix = async count => {
        const before = await state.measure(`before-${count}`);
        const starting = state.measurements.at(-1);
        for (let index = 0; index < count; index++) {
            const choice = state.executions || 0;
            const kind = ["success", "success", "repair", "failure", "success"][choice % 5];
            const cancel = choice % 5 === 4;
            const id = await state.submit({ case: kind, header_wait: state.preGenerationDelay || 0,
                ...(cancel ? { chunks: 50, delay: 0.04 } : {}) }, choice % 5 === 1);
            const completion = state.wait(id, cancel);
            await pause(80);
            const during = await state.measure(`during-${choice + 1}`);
            assert(state.measurements.at(-1).workflow === starting.workflow, "Workflow changed during execution");
            await completion;
            state.executions = choice + 1;
            await pause(30);
            await state.measure(`after-${choice + 1}`);
            const after = state.measurements.at(-1);
            assert(after.workflow === starting.workflow, "Execution changed workflow serialization");
            assert(after.prompt === starting.prompt, "Execution changed API serialization");
            assert(state.dirty === starting.dirty, "Execution emitted dirty notifications");
        }
        await pause(650);
        return { executions: state.executions, before, after: await state.measure(`checkpoint-${state.executions}`) };
    };
    return { installed: true };
})();
