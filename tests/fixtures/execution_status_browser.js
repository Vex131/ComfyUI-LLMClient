// Opt-in DevTools helper for an isolated installed-host acceptance profile.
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
            // Run after every listener has applied this event, but before the next
            // WebSocket task. The helper can be installed before renderer listeners.
            queueMicrotask(() => {
            app.canvas.draw(true, true);
            const { stage } = event.detail;
            const ink = document.createElement("canvas").getContext("2d"), panelText = [];
            const fillText = ink.fillText.bind(ink);
            ink.fillText = (text, x, y, ...args) => {
                panelText.push({ text, x, y, font: ink.font, align: ink.textAlign });
                return fillText(text, x, y, ...args);
            };
            const live = state.generate.widgets.find(widget => widget.name === "live_stats");
            state.generate.widgets.find(widget => widget.name === "llm_execution_status")
                ?.draw(ink, state.generate, state.generate.size[0], 0);
            state.frames[stage] = { event: event.detail, zoom: app.canvas.ds.scale,
                size: Array.from(state.generate.size), renderingSize: Array.from(state.generate.renderingSize),
                toggleY: live?.last_y, position: Array.from(state.generate.pos), panelText,
                image: app.canvas.canvas.toDataURL("image/png") };
            const first = `${stage}:first-request-${event.detail.request_index}`;
            state.frames[first] ||= state.frames[stage];
            if (["reasoning", "response"].includes(stage) && ["repair", "compaction", "finalization"].includes(event.detail.request_kind))
                state.frames[event.detail.request_kind] = state.frames[stage];
            });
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
    // Presentation-only qualification when the opt-in provider fixture is absent.
    // This stubs the queue response, NOT rendering or execution-status routing.
    // No provider request is made; screenshots must be labeled deterministic.
    state.visual = async (initialEvent = {}) => {
        await app.loadGraphData({ last_node_id: 0, last_link_id: 0, nodes: [],
            links: [], groups: [], config: {}, extra: {}, version: 0.4 },
        true, true, "Live stats deterministic visual fixture");
        const node = LiteGraph.createNode("LLMGenerate");
        assert(node, "Generate registration missing");
        app.graph.add(node);
        node.pos = [240, 130];
        node.size[0] = 360;
        node.widgets.find(w => w.name === "prompt").value =
            "Deterministic visual fixture — no provider request";
        state.generate = node;
        const originalFetch = api.fetchApi;
        api.fetchApi = function (route, ...args) {
            if (route === "/prompt") return Promise.resolve(new Response(JSON.stringify({
                prompt_id: "ui-redesign-fixture", number: 1, node_errors: {},
            }), { status: 200, headers: { "Content-Type": "application/json" } }));
            return originalFetch.call(this, route, ...args);
        };
        try {
            const prompt = await app.graphToPrompt();
            prompt.output[String(node.id)] = { class_type: "LLMGenerate", inputs: {} };
            await api.queuePrompt(0, prompt);
        } finally {
            api.fetchApi = originalFetch;
        }
        let sequence = 0;
        const initial = JSON.stringify(node.serialize());
        state.visualEvent = (extra = {}) => {
            const event = { version: 1, prompt_id: "ui-redesign-fixture", node_id: String(node.id),
                execution_id: "ui-fixture-execution", execution_started_ms: 1, sequence: ++sequence,
                stage: "response", elapsed_ms: 3300, generated_tokens: 612, generated_characters: 2448,
                token_count_source: "estimated", generation_speed: 222.2, speed_source: "estimated",
                context_tokens: 103521, context_capacity: 262144, context_count_source: "estimated",
                context_label: "context", cache_status: "pending", request_index: 1, ...extra };
            api.dispatchEvent(new CustomEvent("llmclient-execution", { detail: event }));
            app.canvas.draw(true, true);
            const live = node.widgets.find(w => w.name === "live_stats");
            return { stage: event.stage, toggleY: live.last_y, size: Array.from(node.size),
                renderingSize: Array.from(node.renderingSize),
                serializedUnchanged: JSON.stringify(node.serialize()) === initial };
        };
        app.canvas.ds.scale = 1;
        app.canvas.ds.offset = [0, 0];
        return state.visualEvent(initialEvent);
    };
    // Real Chrome glyph-ink acceptance, not baseline-only or mock-font geometry.
    // Call for each deterministic stage/width after state.visual().
    state.verifyClearance = async (snapshot, width = state.generate.size[0], now = snapshot.received) => {
        const resource = performance.getEntriesByType("resource")
            .find(entry => new URL(entry.name).pathname.endsWith("/modules/execution-status.mjs"));
        assert(resource, "Installed status renderer missing");
        const { statusLayout, drawStatus } = await import(resource.name);
        const canvas = document.createElement("canvas");
        const ctx = canvas.getContext("2d"), text = [], bars = [], separators = [];
        const layout = statusLayout(snapshot, width, now);
        canvas.width = width; canvas.height = Math.ceil(layout.height);
        const fillText = ctx.fillText.bind(ctx), fillRect = ctx.fillRect.bind(ctx);
        const beginPath = ctx.beginPath.bind(ctx), moveTo = ctx.moveTo.bind(ctx);
        const lineTo = ctx.lineTo.bind(ctx), stroke = ctx.stroke.bind(ctx);
        let path = [];
        ctx.fillText = (value, x, baseline, ...args) => {
            if (value) {
                const ink = ctx.measureText(value);
                text.push({ text: value, font: ctx.font, color: ctx.fillStyle,
                    x: x - ink.actualBoundingBoxLeft, right: x + ink.actualBoundingBoxRight,
                    y: baseline - ink.actualBoundingBoxAscent, bottom: baseline + ink.actualBoundingBoxDescent,
                    ascent: ink.actualBoundingBoxAscent, descent: ink.actualBoundingBoxDescent, baseline });
            }
            return fillText(value, x, baseline, ...args);
        };
        ctx.fillRect = (x, y, w, h) => {
            if (w > 0 && h > 0) bars.push({ x, y, right: x + w, bottom: y + h, alpha: ctx.globalAlpha });
            return fillRect(x, y, w, h);
        };
        ctx.beginPath = () => { path = []; return beginPath(); };
        ctx.moveTo = (x, y) => { path.push([x, y]); return moveTo(x, y); };
        ctx.lineTo = (x, y) => { path.push([x, y]); return lineTo(x, y); };
        ctx.stroke = () => {
            if (path.length === 2 && path[0][1] === path[1][1] &&
                Math.abs(path[1][0] - path[0][0]) === layout.available)
                separators.push({ x: path[0][0], right: path[1][0],
                    y: path[0][1] - ctx.lineWidth / 2, bottom: path[0][1] + ctx.lineWidth / 2 });
            return stroke();
        };
        drawStatus(ctx, snapshot, width, 0, now);
        const minimum = (first, second) => {
            const gaps = [];
            for (const a of first) for (const b of second)
                if (a !== b && Math.min(a.right, b.right) > Math.max(a.x, b.x))
                    gaps.push(Math.max(a.y - b.bottom, b.y - a.bottom));
            return gaps.length ? Math.min(...gaps) : null;
        };
        const clearance = { textText: minimum(text, text), textBar: minimum(text, bars),
            textSeparator: minimum(text, separators), barSeparator: minimum(bars, separators) };
        for (const item of text)
            assert(item.x >= layout.left - 1 && item.right <= layout.right + 1 &&
                item.y >= 0 && item.bottom <= layout.height, `Out-of-panel glyphs: ${item.text}`);
        for (const [kind, threshold] of Object.entries({ textText: 3, textBar: 4, textSeparator: 6, barSeparator: 6 }))
            assert(clearance[kind] == null || clearance[kind] >= threshold,
                `${width}px ${snapshot.event.stage} ${kind}: ${clearance[kind]} < ${threshold}`);
        assert(separators.every(line => line.bottom < layout.generation.top),
            "Unexpected final-section separator");
        return { width, stage: snapshot.event.stage, layout, text, bars, separators, clearance };
    };
    return { installed: true };
})();
