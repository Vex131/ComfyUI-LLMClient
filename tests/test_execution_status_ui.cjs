const { test } = require("node:test");
const assert = require("node:assert/strict");
const { register, statusText, drawStatus, statusLayout } = require("../web/modules/execution-status.mjs");

test("every live stage has an accurate label without exposing internal counting", () => {
    const stages = {
        preparing: "Preparing request", loading_session: "Opening session", saving_session: "Saving session",
        images: "Processing images", video: "Preparing video", documents: "Preparing documents",
        compacting: "Compacting context", waiting: "Waiting for provider", prefill: "Processing input",
        reasoning: "Generating reasoning", response: "Generating response", tool_call: "Generating tool call",
        tool: "Running safe_tool", retrieving: "Retrieving documents", finalizing: "Finalizing response",
        validating: "Validating JSON", repairing: "Repairing JSON", completed: "Completed",
        cancelled: "Cancelled", failed: "Execution failed",
        counting: "Preparing request", waiting_prompt: "Waiting for provider",
    };
    for (const [stage, label] of Object.entries(stages)) {
        const state = { received: 0, running: true, event: {
            stage, elapsed_ms: 0, tool_name: "safe_tool", context_tokens: 500670,
            context_capacity: 262144, context_count_source: "estimated", context_label: "input",
            input_tokens: 500670, input_token_source: "estimated",
        } };
        assert.equal(statusText(state, 0)[0], label, stage);
        for (const width of [180, 360]) {
            const text = [], fills = [];
            drawStatus(canvas(text, [], fills), state, width, 0, 0);
            assert.ok(!text.some(t => /Counting context|500,670|191%|Waiting \/ reading/.test(t.text)), stage);
            assert.equal(fills.length, 1, stage);
        }
    }
});

test("empty generation reserves stable geometry and iteration stays in the header", () => {
    const state = { received: 0, running: true, event: {
        stage: "waiting", elapsed_ms: 0, generated_tokens: null, generated_characters: 0,
        iteration: 2, max_iterations: 4,
    } };
    const layout = statusLayout(state, 400, 0);
    assert.ok(layout.generation);
    assert.ok(layout.detail.top < layout.cache.top);
    state.event.generated_tokens = 1024;
    state.event.token_count_source = "reported";
    const generating = statusLayout(state, 400, 0);
    assert.equal(generating.height, layout.height);
    assert.ok(generating.detail.top < generating.generation.top);
    assert.equal(generating.height, generating.generation.top + generating.generation.height + 8);
});

function canvas(text = [], boxes = [], fills = []) {
    return { globalAlpha: 1, save() {}, restore() {}, beginPath() {}, clip() {}, stroke() {},
        moveTo() {}, lineTo() {}, arc() {},
        rect(x, y, w, h) { boxes.push([x, y, w, h]); },
        fillRect(x, y, w, h) { fills.push({ x, y, w, h, color: this.fillStyle }); },
        measureText(s) { return { width: s.length * (this.font?.includes("17px") ? 10 : 7) }; },
        fillText(s, x, y) { if (s) text.push({ text: s, x, y, font: this.font, color: this.fillStyle,
            align: this.textAlign }); } };
}

test("speed keeps its column when token measurements first arrive", () => {
    for (const width of [180, 240, 300, 360, 400, 440, 600]) {
        const state = { running: true, received: 0, event: {
            stage: "response", elapsed_ms: 0, generation_speed: 87.5,
            generated_tokens: null, generated_characters: 0,
        } };
        const before = [], after = [];
        drawStatus(canvas(before), state, width, 0, 0);
        state.event.generated_tokens = 1024;
        state.event.token_count_source = "reported";
        drawStatus(canvas(after), state, width, 0, 0);
        for (const value of ["Decode speed", "87.5"]) {
            const a = before.find(item => item.text === value);
            const b = after.find(item => item.text === value);
            assert.ok(a && b);
            assert.deepEqual([a.x, a.y], [b.x, b.y], `${width}: ${value}`);
        }
    }
});

test("missing metrics and zero values keep the same envelope and separated ink bounds", () => {
    for (const width of [180, 240, 400]) {
        const states = [
            { stage: "preparing", elapsed_ms: 0, context_capacity: 262144 },
            { stage: "prefill", elapsed_ms: 0, context_tokens: 0, context_capacity: 262144,
                context_count_source: "reported", context_label: "context", cached_input_tokens: 0,
                generated_tokens: 0, token_count_source: "reported", prefill_speed: 0 },
            { stage: "completed", elapsed_ms: 0, context_tokens: 100, context_capacity: 262144,
                context_count_source: "estimated", context_label: "context", cached_input_tokens: 75,
                new_input_tokens: 25, generated_tokens: 10, token_count_source: "estimated", final_generation_speed: 3 },
        ];
        const layouts = states.map(event => statusLayout({ event, received: 0 }, width));
        assert.ok(layouts.every(layout => layout.height === layouts[0].height));
        if (width === 400) assert.ok(layouts[0].height >= 160 && layouts[0].height <= 260);
        for (const [index, event] of states.entries()) {
            const text = [], fills = [], lines = [], ctx = canvas(text, [], fills);
            ctx.moveTo = (x, y) => lines.push({ x, y });
            drawStatus(ctx, { event, received: 0, running: index < 2, terminal: index === 2 }, width, 0, 0);
            const layout = layouts[index];
            const inSection = section => text.filter(t => t.y >= section.top && t.y < section.top + section.height);
            if (!index) {
                assert.ok(text.some(t => t.text === "/ 262,144 tokens"));
                assert.ok(text.some(t => t.text === "—"));
                assert.ok(text.filter(t => t.text === "—").length >= 5);
                assert.equal(fills.length, 1);
            }
            if (index === 1) {
                assert.ok(text.some(t => t.text === "0%"));
                assert.ok(inSection(layout.cache).some(t => t.text === "0"));
                assert.ok(!text.some(t => /^\d.*% hit$/.test(t.text)));
                assert.ok(inSection(layout.generation).some(t => t.text === "0"));
            }
            // Conservative representative ink extents; browser verification uses actual font metrics.
            const ink = text.map(t => ({ ...t, left: t.align === "right" ? t.x - t.text.length * (t.font.includes("17px") ? 10 : 7) : t.x,
                right: t.align === "right" ? t.x : t.x + t.text.length * (t.font.includes("17px") ? 10 : 7),
                top: t.y - (t.font.includes("17px") ? 12 : 9), bottom: t.y + 3 }));
            for (const a of ink) {
                assert.ok(a.top >= 6 && layout.height - a.bottom >= 6, a.text);
                for (const b of ink) {
                    if (a === b || a.y >= b.y || a.right <= b.left || b.right <= a.left) continue;
                    assert.ok(b.top - a.bottom >= 4, `${width}: ${a.text} / ${b.text}`);
                }
                for (const bar of fills) {
                    if (a.right <= bar.x || bar.x + bar.w <= a.left) continue;
                    const gap = bar.y >= a.bottom ? bar.y - a.bottom : a.top - (bar.y + bar.h);
                    assert.ok(gap >= 4, `${width}: ${a.text} / bar`);
                }
            }
            assert.ok(!lines.some(line => line.y === layout.height - 1), "no bottom separator");
            for (const line of lines.filter(line => line.x === 14 && line.y > 1)) {
                for (const a of ink) assert.ok(a.top - (line.y + 0.5) >= 6 || line.y - 0.5 - a.bottom >= 6);
                for (const bar of fills)
                    assert.ok(bar.y - (line.y + 0.5) >= 6 || line.y - 0.5 - (bar.y + bar.h) >= 6);
            }
            assert.ok(!text.some(t => /Pending|Unavailable|Invalid|— hit/.test(t.text)));
        }
    }
});

test("character fallback keeps its label and distinguishes valid zero from missing", () => {
    for (const source of ["characters", "partial"]) for (const value of [0, null]) {
        const state = { event: { stage: "response", elapsed_ms: 0,
            token_count_source: source, generated_tokens: 12, generated_characters: value }, received: 0 };
        const text = [], layout = statusLayout(state, 400);
        drawStatus(canvas(text), state, 400, 0, 0);
        assert.ok(text.some(t => t.text === (value === 0 ? "Generated chars" : "Generated")));
        const counts = text.filter(t => t.y === layout.generation.top + 34);
        assert.equal(counts[0].text, value === 0 ? "0" : "—");
    }
});

test("video preparation has a bounded lifecycle label and stays invisible with Live stats OFF", () => {
    const event = { stage: "video", elapsed_ms: 0, live_stats: false };
    assert.equal(statusText({ running: true, received: 0, event }, 0)[0], "Preparing video");
    const text = [], boxes = [], fills = [];
    drawStatus(canvas(text, boxes, fills), { running: true, received: 0, event }, 400, 0, 0);
    assert.deepEqual([text, boxes, fills], [[], [], []]);
});

test("agent iteration does not leak right alignment into cache labels", () => {
    const text = [];
    drawStatus(canvas(text), { running: true, received: 0, event: {
        stage: "tool", elapsed_ms: 0, iteration: 1, max_iterations: 3,
        cache_status: "available",
    } }, 400, 0, 0);
    assert.equal(text.find(item => item.text === "Cached")?.align, "left");
});

test("compact canvas sections isolate state for all execution phases and widths", () => {
    for (const stage of ["reasoning", "response", "tool_call", "tool", "compacting",
        "finalizing", "cancelled", "failed"]) for (const width of [180, 280, 460]) {
        const text = [], ctx = canvas(text), stack = [];
        Object.assign(ctx, { textAlign: "right", textBaseline: "middle", globalAlpha: 0.4,
            font: "italic 20px serif", fillStyle: "red", strokeStyle: "blue" });
        const keys = ["textAlign", "textBaseline", "globalAlpha", "font", "fillStyle", "strokeStyle"];
        ctx.save = () => stack.push(Object.fromEntries(keys.map(key => [key, ctx[key]])));
        ctx.restore = () => Object.assign(ctx, stack.pop());
        const before = Object.fromEntries(keys.map(key => [key, ctx[key]]));
        const done = ["cancelled", "failed"].includes(stage);
        drawStatus(ctx, { running: !done, terminal: done, received: 0, event: {
            stage, elapsed_ms: 2000, context_tokens: 1000, context_capacity: 2000,
            context_count_source: "reported", context_label: "context",
            cached_input_tokens: 80, new_input_tokens: 20, request_index: 2,
            generated_tokens: 30, token_count_source: "reported", iteration: 1, max_iterations: 4,
        } }, width, 0, 0);
        assert.equal(stack.length, 0);
        assert.deepEqual(Object.fromEntries(keys.map(key => [key, ctx[key]])), before);
        const columns = text.filter(item => item.text === "Cached" || item.text === "New");
        assert.equal(columns.length, 2);
        assert.equal(columns[0].align, "left");
        assert.equal(columns[1].align, "right");
        assert.ok(columns[0].x < columns[1].x);
        assert.ok(!text.some(item => item.text.includes("Request 2")));
        assert.ok(text.every(item => item.x >= 14 && item.x <= width - 14));
    }
});

test("narrow nodes retain large reported generated counts without approximation", () => {
    const text = [];
    drawStatus(canvas(text), { running: true, received: 0, event: {
        stage: "response", elapsed_ms: 2000, generated_tokens: 123456789,
        token_count_source: "reported", context_tokens: 10,
        context_count_source: "reported", context_label: "context",
        cached_input_tokens: 5, new_input_tokens: 5,
    } }, 180, 0, 0);
    assert.ok(text.some(item => item.text === "123,456,789"));
    assert.ok(text.some(item => item.text.startsWith("Generated")));
});

test("reported fractional metrics and very large counts remain exact across narrow layouts", () => {
    for (const width of [180, 240]) {
        const state = { running: true, received: 0, event: {
            stage: "response", elapsed_ms: 0, context_tokens: 3333333333333333,
            context_capacity: 9000000000000000, context_count_source: "reported", context_label: "context",
            cached_input_tokens: 8000000000000000, new_input_tokens: 1000000000000000,
            generated_tokens: 8765432109876543, token_count_source: "reported",
            generation_speed: 78.234, speed_source: "reported",
        } };
        const text = [], fills = [], layout = statusLayout(state, width);
        drawStatus(canvas(text, [], fills), state, width, 0, 0);
        const inSection = section => text.filter(t => t.y >= section.top && t.y < section.top + section.height);
        const context = inSection(layout.context).map(t => t.text).join("");
        const cache = inSection(layout.cache).map(t => t.text).join("");
        const generation = inSection(layout.generation).map(t => t.text).join("");
        assert.ok(context.includes("3,333,333,333,333,333"));
        assert.ok(context.includes("/ 9,000,000,000,000,000 tokens"));
        assert.ok(context.includes("37%"));
        assert.ok(cache.includes("8,000,000,000,000,000"));
        assert.ok(cache.includes("1,000,000,000,000,000"));
        assert.ok(cache.includes("88.9%"));
        assert.ok(generation.includes("8,765,432,109,876,543"));
        assert.ok(generation.includes("78.2"));
        assert.ok(![context, cache, generation].some(value => /[≈~]/.test(value)));
        assert.ok(text.every(t => t.y <= layout.height && parseInt(t.font.match(/(\d+)px/)[1]) >= 12));
        assert.equal(fills.at(-1).color, "#8da2b6");
    }
});

function fixture() {
    const listeners = new Map(), requests = [], intervals = new Set();
    let clock = 1000, feature, redraws = 0;
    const api = {
        addEventListener(name, fn) { listeners.set(name, fn); },
        removeEventListener(name, fn) { if (listeners.get(name) === fn) listeners.delete(name); },
        queuePrompt(...args) { return new Promise((resolve, reject) => requests.push({ args, resolve, reject, receiver: this })); },
    };
    const original = api.queuePrompt;
    const app = { canvas: { setDirty() { redraws++; } }, graphToPrompt() {
        return Promise.resolve({ workflow: { id: this.graph.id, nodes: [{ id: 7 }] },
            output: { 7: { class_type: "LLMGenerate" } } });
    } };
    register({ app, api, registerFeature: f => feature = f, now: () => clock,
        setInterval: fn => (intervals.add(fn), fn), clearInterval: fn => intervals.delete(fn) });
    function makeGraph(prepare) {
        const node = { id: 7, comfyClass: "LLMGenerate", size: [300, 200], widgets: [{ value: "saved" }],
            properties: { saved: true }, addCustomWidget(widget) { this.widgets.push(widget); return widget; } };
        Object.defineProperty(node, "renderingSize", { configurable: true, get() { return this.size; } });
        const graph = { id: `graph-${Math.random()}`, _nodes: [node], getNodeById: id => String(id) === "7" ? node : null };
        node.graph = graph;
        prepare?.(node);
        feature.nodeCreated(node);
        return { graph, node };
    }
    function emit(type, detail) { listeners.get(type)?.({ type, detail }); }
    function draw(node) {
        const text = [];
        const ctx = canvas(text);
        node.widgets.find(w => w.name === "llm_execution_status").draw(ctx, node, node.size[0], node.size[1]);
        // Preserve the five logical fields while checking the actual drawing.
        const heading = text.find(t => t.font === "600 14px sans-serif")?.text;
        const elapsed = text.find(t => t.font === "12px monospace")?.text || "";
        const metrics = text.map(t => t.text);
        const countLabel = text.find(t => ["Generated", "Generated chars"].includes(t.text));
        const count = countLabel && text.find(t => t.x === countLabel.x && t.y === countLabel.y + 22 &&
            t.font === "600 17px monospace" && t.text !== "—")?.text;
        const countUnit = countLabel?.text === "Generated chars" ? "characters" : "tokens";
        const speedLabel = text.find(t => t.text === "Decode speed");
        const speedValue = speedLabel && text.find(t => t.x === speedLabel.x && t.y === speedLabel.y + 22 &&
            t.font === "600 17px monospace" && t.text !== "—");
        return [heading, elapsed, metrics.find(t => /Iteration|Request/.test(t)) || "",
            count ? `${count} ${countUnit}` : "",
            speedValue ? speedValue.text + " tok/s" : ""];
    }
    const submit = () => api.queuePrompt(0, { workflow: { id: app.graph.id, nodes: [{ id: 7 }] },
        output: { 7: { class_type: "LLMGenerate" } } });
    const event = (prompt, sequence, stage = "waiting", extra = {}) => ({
        version: 1, prompt_id: prompt, node_id: "7", execution_id: `exec-${prompt}`, sequence,
        stage, elapsed_ms: 1000, generated_characters: 12, generated_tokens: null,
        token_count_source: "characters", generation_speed: null, ...extra,
    });
    return { api, app, listeners, requests, intervals, makeGraph, emit, draw, submit, event,
        registerNode: node => feature.nodeCreated(node),
        tick: ms => { clock += ms; }, get redraws() { return redraws; }, original };
}

test("execution projection retains complete metric groups without crossing request or execution ownership", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "retention" }); await p;
    const emit = (sequence, stage, extra) => f.emit("llmclient-execution", {
        version: 1, prompt_id: "retention", node_id: "7", execution_id: "one",
        execution_started_ms: 1, sequence, stage, elapsed_ms: 1000, ...extra,
    });
    const draw = () => {
        const text = [];
        a.node.widgets.at(-1).draw(canvas(text), a.node, 300, 200);
        return text.map(item => item.text);
    };
    emit(1, "response", { request_index: 1, context_tokens: 100, context_count_source: "reported",
        context_label: "context", context_capacity: 1000, cached_input_tokens: 80,
        new_input_tokens: 20, generated_tokens: 42, token_count_source: "reported",
        prefill_speed: 15, prefill_speed_source: "estimated", generation_speed: 5,
        speed_source: "reported", iteration: 2, max_iterations: 6 });
    emit(2, "tool", { request_index: 2, generated_tokens: null, generated_characters: 9,
        token_count_source: "reported", context_tokens: null, context_count_source: "reported",
        context_label: "context", iteration: null, max_iterations: 6 });
    for (const value of ["100", "/ 1,000 tokens", "80", "20", "80%", "42", "≈15", "5", "Iteration 2/6"])
        assert.ok(draw().includes(value), value);
    emit(3, "waiting_prompt", { request_index: 2, cached_input_tokens: 7 });
    assert.ok(draw().includes("7"));
    assert.ok(!draw().includes("80%"));
    assert.ok(!draw().includes("20"));
    emit(4, "completed", { request_index: 2, final_generation_speed: 9 });
    assert.ok(draw().includes("Iteration 2/6"));
    assert.ok(draw().includes("≈15"));
    assert.ok(draw().includes("9"), "valid final throughput supersedes the retained sample");
    assert.ok(!draw().includes("5"));
    emit(5, "response", { request_index: 2, cached_input_tokens: 999 });
    assert.ok(!draw().includes("999"));
    f.emit("llmclient-execution", { version: 1, prompt_id: "retention", node_id: "7", execution_id: "two",
        execution_started_ms: 2, sequence: 1, stage: "response", elapsed_ms: 0 });
    assert.ok(!draw().includes("42"));
    assert.ok(!draw().includes("7"));
    a.node.onRemoved();
});

test("request-scoped cache and PP invalidations clear only their owning retained group", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "invalidations" }); await p;
    const emit = (sequence, extra) => f.emit("llmclient-execution", {
        version: 1, prompt_id: "invalidations", node_id: "7", execution_id: "one",
        execution_started_ms: 1, sequence, stage: "response", elapsed_ms: 0, ...extra,
    });
    const text = () => {
        const items = [];
        a.node.widgets.at(-1).draw(canvas(items), a.node, 300, 0);
        return items.map(item => item.text);
    };
    emit(1, { request_index: 1, cached_input_tokens: 80, new_input_tokens: 20,
        cache_request_index: 1, prefill_speed: 23, prefill_speed_source: "estimated",
        prefill_request_index: 1 });
    emit(2, { request_index: 2, cache_invalidated_request_index: 2, prefill_invalidated_request_index: 2 });
    for (const value of ["80", "20", "80%", "≈23"]) assert.ok(text().includes(value), value);
    emit(3, { request_index: 2, cache_invalidated_request_index: 1, prefill_invalidated_request_index: 1 });
    for (const value of ["80", "20", "80%", "≈23"]) assert.ok(!text().includes(value), value);
    emit(4, { request_index: 2 });
    for (const value of ["80", "20", "80%", "≈23"]) assert.ok(!text().includes(value), value);
    emit(5, { request_index: 2, cached_input_tokens: 6, new_input_tokens: 4, cache_request_index: 2,
        prefill_speed: 8, prefill_speed_source: "reported", prefill_request_index: 2 });
    for (const value of ["6", "4", "60%", "8"]) assert.ok(text().includes(value), value);
    emit(6, { request_index: 2, cached_input_tokens: -1, new_input_tokens: 4 });
    assert.ok(!text().includes("60%"));
    assert.ok(!text().includes("6"));
    a.node.onRemoved();
});

test("three columns show both rates and a green cache hit without a cache track", () => {
    const state = { running: true, received: 0, event: { stage: "tool", elapsed_ms: 0,
        cached_input_tokens: 80, new_input_tokens: 20, generated_tokens: 42,
        token_count_source: "reported", prefill_speed: 50, prefill_speed_source: "estimated",
        generation_speed: 7, speed_source: "reported" } };
    const text = [], fills = [], layout = statusLayout(state, 460);
    drawStatus(canvas(text, [], fills), state, 460, 0, 0);
    const item = name => text.find(entry => entry.text === name);
    for (const name of ["Cached", "Cache hit", "New", "Generated", "PP speed", "Decode speed", "≈50", "7"])
        assert.ok(item(name), name);
    assert.ok(item("Cached").x < item("Cache hit").x && item("Cache hit").x < item("New").x);
    assert.ok(item("Generated").x < item("PP speed").x && item("PP speed").x < item("Decode speed").x);
    assert.equal(item("80%").color, "#8baa97");
    assert.equal(fills.length, 1);
    assert.equal(text.filter(t => t.text === "tok/s").length, 2);
    for (const rate of ["≈50", "7"])
        assert.ok(text.some(t => t.text === "tok/s" && t.y === item(rate).y && t.x > item(rate).x));
    assert.ok(!text.some(t => t.text === "Input cache"));
    assert.equal(layout.cache.height, 40);
});

test("measurement groups reflow whole and cache hit is centered", () => {
    const state = { received: 0, running: true, event: {
        stage: "response", elapsed_ms: 0, cached_input_tokens: 12410, new_input_tokens: 1282,
        generated_tokens: 1484, token_count_source: "estimated",
        prefill_speed: 2775.5, prefill_speed_source: "estimated",
        generation_speed: 172.3, speed_source: "estimated",
    } };
    for (const width of [240, 300, 360, 400, 600]) {
        const text = [], layout = statusLayout(state, width);
        drawStatus(canvas(text), state, width, 0, 0);
        for (const number of ["≈2,775.5", "≈172.3"]) {
            const value = text.find(t => t.text === number);
            assert.ok(value, `${width}: full number ${number}`);
            assert.ok(text.some(t => t.text === "tok/s" && t.y === value.y && t.x > value.x));
        }
        if (!layout.cacheStacked) for (const value of ["Cache hit", "90.6%"]) {
            const item = text.find(t => t.text === value);
            const pixels = value.length * (item.font.includes("17px") ? 10 : 7);
            assert.equal(item.x + pixels / 2, width / 2);
        }
    }
});

test("malformed metrics do not claim valid generation or iteration", () => {
    const event = { stage: "response", elapsed_ms: 0, generated_tokens: -1, generated_characters: 9,
        token_count_source: "reported", generation_speed: -1, prefill_speed: 3, prefill_speed_source: "invalid",
        iteration: -1, max_iterations: 3 };
    const state = { event, received: 0, running: true };
    assert.equal(statusText(state, 0)[2], "");
    assert.equal(statusText(state, 0)[3], "");
    assert.equal(statusText(state, 0)[4], "");
    assert.equal(statusLayout(state, 460).prefill, "");
});

test("speed persists across elapsed time, stages and disconnect", () => {
    for (const interval of [0.1, 0.5, 1, 2, 5, 10]) {
        const state = { running: true, received: 0, event: {
            stage: "response", elapsed_ms: 0, generation_speed: 42,
            speed_source: "estimated", live_stats_interval: interval,
        } };
        assert.equal(statusText(state, interval * 1000)[4], "≈42 tok/s");
        assert.equal(statusText(state, interval * 1000 + 1001)[4], "≈42 tok/s");
        for (const stage of ["waiting_prompt", "tool", "compacting", "failed", "cancelled"])
            assert.equal(statusText({ ...state, event: { ...state.event, stage } }, 0)[4], "≈42 tok/s");
        assert.equal(statusText({ ...state, unavailable: true }, 0)[4], "≈42 tok/s");
    }
    for (const interval of [undefined, null, true, "5", NaN, Infinity, 0, 10.1]) {
        assert.equal(statusText({ running: true, received: 0, event: {
            stage: "response", elapsed_ms: 0, generation_speed: 42,
            live_stats_interval: interval,
        } }, 1001)[4], "42 tok/s");
    }
});

test("backend terminal snapshots stay hidden while live stats is off", async () => {
    for (const stage of ["completed", "failed", "cancelled"]) {
        const f = fixture(), a = f.makeGraph(node => node.widgets.push({ name: "live_stats", value: false }));
        f.app.graph = a.graph;
        const queued = f.submit();
        f.requests[0].resolve({ prompt_id: "compact" });
        await queued;
        // Exact backend live-off contract, deliberately not f.event defaults.
        f.emit("llmclient-execution", { version: 1, prompt_id: "compact", node_id: "7",
            execution_id: "compact-execution", sequence: 1, stage, execution_started_ms: 1,
            elapsed_ms: 20, live_stats: false, console_logs: false });
        const text = [], boxes = [];
        a.node.widgets.find(w => w.name === "llm_execution_status").draw(canvas(text, boxes), a.node, 300, 200);
        assert.equal(text.length, 0, stage);
        assert.deepEqual(boxes, [], stage);
        assert.deepEqual(a.node.renderingSize, [300, 200], stage);
        assert.equal(f.intervals.size, 0);
    }
});

test("idle and locally disabled controls draw no optional divider", () => {
    const f = fixture(), a = f.makeGraph(node => node.widgets.push(
        { name: "live_stats", value: false }, { name: "console_logs", value: true }));
    const lines = [], ctx = canvas();
    ctx.moveTo = (x, y) => lines.push([x, y]);
    ctx.lineTo = (x, y) => lines.push([x, y]);
    a.node.widgets.find(w => w.name === "llm_execution_status").draw(ctx, a.node, 280, 200);
    assert.deepEqual(lines, []);
    assert.deepEqual(a.node.size, [300, 200]);
});

test("live stats off hides idle, active, completion, cancellation and failure with zero reserved height", async () => {
    const f = fixture(), a = f.makeGraph(node => node.widgets.push({ name: "live_stats", value: false }));
    f.app.graph = a.graph;
    const status = a.node.widgets.find(w => w.name === "llm_execution_status");
    const live = a.node.widgets.find(w => w.name === "live_stats");
    assert.ok(live, "the Live stats switch remains visible");
    assert.equal(status.serialize, false);
    const drawn = () => {
        const text = [], boxes = [];
        status.draw(canvas(text, boxes), a.node, 300, 200);
        return { text, boxes };
    };
    // Idle: divider only, no reserved status height.
    assert.deepEqual(status.computeSize(300), [300, -4]);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    assert.equal(drawn().text.length, 0);
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "hidden" }); await p;
    // Active direct generation.
    f.emit("llmclient-execution", f.event("hidden", 1, "response", { generated_characters: null }));
    assert.equal(drawn().text.length, 0);
    // Active agent generation with tools and iterations.
    f.emit("llmclient-execution", f.event("hidden", 2, "tool",
        { tool_name: "search", iteration: 1, max_iterations: 3, tool_call_id: "t1" }));
    assert.equal(f.intervals.size, 0, "no monitoring work while hidden");
    assert.equal(drawn().text.length, 0);
    // Cancellation through the native lifecycle event.
    f.emit("execution_interrupted", { prompt_id: "hidden" });
    assert.equal(drawn().text.length, 0);
    // Failure and completion snapshots cannot restore the hidden area.
    f.emit("llmclient-execution", f.event("hidden", 3, "failed"));
    f.emit("llmclient-execution", f.event("hidden", 4, "completed", { live_stats: false }));
    f.emit("execution_error", { prompt_id: "hidden" });
    assert.equal(drawn().text.length, 0);
    assert.deepEqual(drawn().boxes, []);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    assert.deepEqual(status.computeSize(300), [300, -4]);
    // Re-enabling presents no stale measurements: the area stays hidden until
    // the next live execution emits fresh events.
    live.value = true;
    assert.equal(drawn().text.length, 0);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    const q = f.submit(); f.requests[1].resolve({ prompt_id: "fresh" }); await q;
    f.emit("llmclient-execution", f.event("fresh", 1, "response", { generated_characters: null }));
    assert.equal(f.intervals.size, 1);
    assert.match(drawn().text.find(t => t.font === "600 14px sans-serif")?.text ?? "", /Generating response/);
    assert.ok(a.node.renderingSize[1] > 200);
    a.node.onRemoved();
});

test("native configure before graph attachment never arranges a detached node", () => {
    const f = fixture(), a = f.makeGraph();
    a.node.graph = null;
    a.node.arrange = () => { throw new Error("detached layout is invalid"); };
    assert.doesNotThrow(() => a.node.onConfigure({}));
    a.node.graph = a.graph;
});

test("transient clipboard clones do not own global subscriptions", () => {
    const f = fixture(), a = f.makeGraph(node => { node.graph = null; });
    assert.equal(f.listeners.size, 0);
    assert.equal(a.node.widgets.filter(w => w.name === "llm_execution_status").length, 1);
    assert.doesNotThrow(() => a.node.onConfigure({}));
    a.node.graph = a.graph;
    a.node.onAdded();
    assert.ok(f.listeners.has("llmclient-execution"));
    a.node.onRemoved();
    assert.equal(f.listeners.size, 0);
});

test("near-boundary cache rounding never invents a full hit or miss", () => {
    for (const [cached, fresh, expected] of [[13543, 5, ">99.9%"], [1, 99999, "<0.1%"]]) {
        const text = [];
        drawStatus(canvas(text), { terminal: true, running: false, received: 0, event: {
            stage: "completed", elapsed_ms: 1, cache_status: "unavailable",
            cached_input_tokens: cached, new_input_tokens: fresh,
            cache_hit_percent: 100 * cached / (cached + fresh),
        } }, 460, 0, 0);
        assert.ok(text.some(item => item.text.includes(expected)));
    }
});

test("flexible schema cannot consume the rendering-only execution footer", async () => {
    const f = fixture(), a = f.makeGraph(node => {
        node.size = [400, 616];
        node.widgets = [{ name: "fixed", computeSize: () => [0, 454] },
            { name: "json_schema", computeLayoutSize: () => ({ minHeight: 20, maxHeight: 1000 }) },
            ...["json_enforcement", "json_retries", "memory", "session_menu"]
                .map(name => ({ name, computeSize: () => [0, 20] }))];
        // Mirrors the installed canvas: fixed computeSize rows are deducted
        // before renderingSize's remaining space is allocated to flex rows.
        node._arrangeWidgets = function () {
            const fixed = this.widgets.filter(w => w.computeSize);
            const used = fixed.reduce((sum, w) => sum + w.computeSize(this.size[0])[1] + 4, 0);
            const flex = this.widgets.find(w => w.name === "json_schema");
            flex.computedHeight = Math.max(20, this.renderingSize[1] - 2 - used);
            let y = 2;
            for (const w of this.widgets) {
                w.y = y;
                if (w.computeSize) w.computedHeight = w.computeSize(this.size[0])[1] + 4;
                y += w.computedHeight;
            }
        };
        node.arrange = function () { this._arrangeWidgets(); };
    });
    f.app.graph = a.graph;
    a.node.arrange();
    const status = a.node.widgets.at(-1), schema = a.node.widgets[1];
    const initialHeight = schema.computedHeight;
    const before = JSON.stringify({ size: a.node.size, properties: a.node.properties });
    const submission = f.submit();
    f.requests[0].resolve({ prompt_id: "flex" });
    await submission;
    f.emit("llmclient-execution", f.event("flex", 1));
    assert.equal(schema.computedHeight, initialHeight);
    assert.equal(a.node.widgets.find(w => w.name === "session_menu").y + 24, 616);
    assert.equal(status.y, 616);
    const height = statusLayout({ event: f.event("flex", 1), running: true, received: 1000 }, 400).height;
    assert.equal(status.computedHeight, height);
    assert.deepEqual(status.computeSize(400), [400, -4]);
    assert.deepEqual(a.node.renderingSize, [400, 616 + height]);
    const boxes = [];
    status.draw(canvas([], boxes), a.node, 400, status.y);
    assert.deepEqual(boxes[0], [0, 616, 400, height]);
    assert.equal(JSON.stringify({ size: a.node.size, properties: a.node.properties }), before);
    a.node.onConfigure({});
    assert.equal(schema.computedHeight, initialHeight);
    assert.equal(status.computedHeight, 0);
    assert.deepEqual(a.node.renderingSize, [400, 616]);
    a.node.onRemoved();
});

test("routes early events to captured node only; never changes serialized node data or geometry", async () => {
    const f = fixture(), a = f.makeGraph(), b = f.makeGraph();
    f.app.graph = a.graph;
    const before = JSON.stringify({ size: a.node.size, widgets: a.node.widgets, properties: a.node.properties });
    const result = f.submit();
    assert.equal(f.requests[0].receiver, f.api);
    f.app.graph = b.graph;
    f.emit("llmclient-execution", f.event("p", 1));
    assert.equal(f.draw(a.node)[0], undefined);
    f.requests[0].resolve({ prompt_id: "p", extra: 42 });
    assert.deepEqual(await result, { prompt_id: "p", extra: 42 });
    assert.match(f.draw(a.node)[0], /Waiting/);
    assert.equal(f.draw(b.node)[0], undefined);
    assert.equal(f.intervals.size, 1);
    f.tick(2500);
    assert.match(f.draw(a.node)[1], /3\.5s/);
    assert.equal(JSON.stringify({ size: a.node.size, widgets: a.node.widgets, properties: a.node.properties }), before);
    f.emit("llmclient-execution", f.event("p", 0, "reasoning"));
    assert.match(f.draw(a.node)[0], /Waiting/);
    f.emit("llmclient-execution", f.event("p", 2, "completed"));
    f.emit("llmclient-execution", f.event("p", 3, "response"));
    assert.match(f.draw(a.node)[0], /Completed/);
    assert.equal(f.intervals.size, 0);
    assert.equal(JSON.stringify({ size: a.node.size, widgets: a.node.widgets, properties: a.node.properties }), before);
    a.node.onRemoved(); b.node.onRemoved();
    assert.equal(f.listeners.size, 0);
    assert.equal(f.api.queuePrompt, f.original);
});

test("isolates prompts, reconciles lifecycle, cache and disconnect, and removes routes", async () => {
    const f = fixture(), a = f.makeGraph(), b = f.makeGraph();
    f.app.graph = a.graph;
    const p = f.submit();
    f.app.graph = b.graph;
    const q = f.submit();
    f.requests[0].resolve({ prompt_id: "a" });
    f.requests[1].resolve({ prompt_id: "b" });
    await Promise.all([p, q]);
    f.emit("llmclient-execution", f.event("foreign", 1));
    f.emit("llmclient-execution", f.event("a", 1, "reasoning"));
    f.emit("llmclient-execution", f.event("b", 1, "tool"));
    assert.match(f.draw(a.node)[0], /reasoning/);
    assert.match(f.draw(b.node)[0], /Running tool/);
    f.tick(1000); f.emit("reconnecting");
    assert.match(f.draw(a.node)[0], /Disconnected/);
    assert.equal(f.intervals.size, 0);
    f.tick(10000);
    assert.equal(f.draw(a.node)[1], "");
    f.emit("execution_error", { prompt_id: "a" });
    assert.match(f.draw(a.node)[0], /failed/);
    f.app.graph = a.graph;
    const next = f.submit();
    f.emit("execution_cached", { prompt_id: "c", nodes: ["7"] });
    f.requests[2].resolve({ prompt_id: "c" });
    await next;
    assert.equal(f.draw(a.node)[0], undefined);
    b.node.onRemoved();
    f.emit("llmclient-execution", f.event("b", 2, "response"));
    assert.equal(f.draw(b.node)[0], undefined);
    a.node.onRemoved();
});

test("labels partial tokens honestly while retaining decode speed", () => {
    const state = { running: false, event: { stage: "tool", elapsed_ms: 500,
        generated_characters: 200, generated_tokens: 3, token_count_source: "partial",
        generation_speed: 9, tool_name: "search" } };
    assert.equal(statusText(state, 0)[3], "200 characters");
    assert.equal(statusText(state, 0)[4], "9 tok/s");
});

test("submission rejection is preserved and terminal lifecycle before HTTP resolution is replayed", async () => {
    const f = fixture(), a = f.makeGraph();
    f.app.graph = a.graph;
    const rejected = f.submit(), error = new Error("queue failed");
    f.requests[0].reject(error);
    await assert.rejects(rejected, e => e === error);
    const pending = f.submit();
    f.emit("llmclient-execution", f.event("p", 1));
    f.emit("execution_interrupted", { prompt_id: "p" });
    f.requests[1].resolve({ prompt_id: "p" });
    await pending;
    assert.match(f.draw(a.node)[0], /Cancelled/);
    assert.equal(f.intervals.size, 0);
    a.node.onRemoved();
});

test("graphToPrompt captures graph identity before tab change; unknown identity is rejected", async () => {
    const f = fixture(), a = f.makeGraph(), b = f.makeGraph();
    f.app.graph = a.graph;
    const serialized = f.app.graphToPrompt();
    f.app.graph = b.graph;
    const prompt = await serialized;
    const queued = f.api.queuePrompt(0, prompt);
    f.emit("execution_start", { prompt_id: "captured" });
    f.emit("llmclient-execution", f.event("captured", 1));
    f.requests[0].resolve({ prompt_id: "captured" });
    await queued;
    assert.match(f.draw(a.node)[0], /Waiting/);
    assert.equal(f.draw(b.node)[0], undefined);
    const unknown = f.api.queuePrompt(0, { workflow: { nodes: [{ id: 7 }] }, output: prompt.output });
    f.requests[1].resolve({ prompt_id: "associated" }); await unknown;
    f.emit("llmclient-execution", f.event("associated", 1, "response"));
    assert.match(f.draw(a.node)[0], /Waiting/);
    const trulyUnknown = f.api.queuePrompt(0, { workflow: { nodes: [{ id: 7 }] },
        output: { 7: { class_type: "LLMGenerate" } } });
    f.requests[2].resolve({ prompt_id: "unknown" }); await trulyUnknown;
    f.emit("llmclient-execution", f.event("unknown", 1));
    assert.equal(f.draw(b.node)[0], undefined);
    a.node.onRemoved(); b.node.onRemoved();
});

test("actual execution start order permits front-queued runs and ignores delayed older events", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const first = f.submit(), front = f.submit();
    f.emit("execution_start", { prompt_id: "front" });
    f.emit("llmclient-execution", f.event("front", 1, "response"));
    f.requests[1].resolve({ prompt_id: "front" }); await front;
    f.emit("execution_start", { prompt_id: "first" });
    f.emit("llmclient-execution", f.event("first", 1, "reasoning"));
    f.requests[0].resolve({ prompt_id: "first" }); await first;
    assert.match(f.draw(a.node)[0], /reasoning/);
    f.emit("llmclient-execution", f.event("front", 2, "completed"));
    f.emit("execution_success", { prompt_id: "front" });
    assert.match(f.draw(a.node)[0], /reasoning/);
    a.node.onRemoved();
});

test("same prompt accepts new list execution only after terminal and rejects retired IDs", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "p" }); await p;
    f.emit("execution_start", { prompt_id: "p" });
    f.emit("llmclient-execution", f.event("p", 1, "preparing", { execution_id: "one", execution_started_ms: 10 }));
    f.emit("llmclient-execution", f.event("p", 2, "completed", { execution_id: "one", execution_started_ms: 10 }));
    f.emit("llmclient-execution", f.event("p", 9, "response", { execution_id: "two", execution_started_ms: 20 }));
    f.emit("llmclient-execution", f.event("p", 100, "failed", { execution_id: "one", execution_started_ms: 10 }));
    assert.match(f.draw(a.node)[0], /Generating response/);
    a.node.onRemoved();
});

test("stale timeout and socket close stop clock; configure invalidates pending and current routes", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "p" }); await p;
    f.emit("llmclient-execution", f.event("p", 1));
    f.tick(600000); [...f.intervals][0]();
    assert.match(f.draw(a.node)[0], /Disconnected/);
    assert.equal(f.intervals.size, 0);
    f.emit("llmclient-execution", f.event("p", 2, "response"));
    assert.equal(f.intervals.size, 1);
    f.api.socket = { readyState: 3 }; [...f.intervals][0]();
    assert.match(f.draw(a.node)[0], /Disconnected/);
    const q = f.submit(); a.node.onConfigure();
    f.requests[1].resolve({ prompt_id: "q" }); await q;
    f.emit("llmclient-execution", f.event("q", 1));
    assert.equal(f.draw(a.node)[0], undefined);
    assert.equal(f.intervals.size, 0);
    a.node.onRemoved();
});

test("metrics label request, agent iteration, estimates and terminal speed accurately", () => {
    const state = { running: true, received: 0, event: { stage: "response", elapsed_ms: 0, request_index: 2,
        iteration: 3, max_iterations: 8, request_kind: "repair", token_count_source: "reported",
        generated_tokens: 20, generation_speed: 2, speed_source: "reported" } };
    assert.equal(statusText(state, 0)[0], "Repairing JSON");
    assert.equal(statusText(state, 0)[2], "Iteration 3/8");
    assert.equal(statusText(state, 0)[3], "20 tokens");
    state.event.token_count_source = "estimated"; state.event.speed_source = "estimated";
    assert.match(statusText(state, 0)[3], /^≈20/);
    assert.equal(statusText(state, 0)[4], "≈2 tok/s");
    state.terminal = true;
    assert.equal(statusText(state, 0)[4], "≈2 tok/s");
});

test("runtime drawing bounds never change persistent size, widget values or properties", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const widget = a.node.widgets.at(-1), boxes = [];
    const serialize = () => JSON.stringify({ size: a.node.size, properties: a.node.properties,
        widgets_values: a.node.widgets.filter(w => w.serialize !== false).map(w => w.value) });
    const before = serialize();
    assert.deepEqual(widget.computeSize(300), [300, -4]);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    assert.equal(widget.serialize, false);
    assert.equal(widget.options.serialize, false);
    assert.equal(widget.mouse, undefined);
    assert.equal(a.node.onDrawForeground, undefined);
    const text = [], ctx = canvas(text, boxes);
    widget.draw(ctx, a.node, 300, 140);
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "p" }); await p;
    f.emit("llmclient-execution", f.event("p", 1, "response"));
    widget.draw(ctx, a.node, 300, 140);
    assert.deepEqual(widget.computeSize(300), [300, -4]);
    const height = statusLayout({ event: f.event("p", 1, "response"), running: true, received: 1000 }, 300).height;
    assert.deepEqual(a.node.renderingSize, [300, 200 + height]);
    assert.deepEqual(boxes, [[0, 200, 300, height]]);
    assert.ok(text.every(t => t.y >= 200 && t.y <= 200 + height));
    assert.equal(serialize(), before);
    f.emit("execution_success", { prompt_id: "p" });
    assert.equal(serialize(), before);
    a.node.flags = { collapsed: true };
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    const length = text.length;
    widget.draw(ctx, a.node, 300, 140);
    assert.equal(text.length, length);
    a.node.onConfigure();
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    a.node.onRemoved();
});

test("new execution requires trustworthy newer start and rejects late old events", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "p" }); await p;
    f.emit("llmclient-execution", f.event("p", 1, "response",
        { execution_id: "legacy" }));
    f.emit("llmclient-execution", f.event("p", 1, "preparing",
        { execution_id: "untrusted", execution_started_ms: 20 }));
    assert.match(f.draw(a.node)[0], /Generating response/);
    a.node.onRemoved();
});

test("speed survives time and terminal lifecycle while repair metadata is shown", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "p" }); await p;
    f.emit("llmclient-execution", f.event("p", 1, "response", {
        generation_speed: 3, speed_source: "measured", request_kind: "repair",
        repair_attempt: 1, repair_limit: 1 }));
    assert.match(f.draw(a.node)[0], /Repairing JSON · 1\/1/);
    assert.equal(f.draw(a.node)[4], "3 tok/s");
    f.tick(1001); [...f.intervals][0]();
    assert.equal(f.draw(a.node)[4], "3 tok/s");
    f.emit("llmclient-execution", f.event("p", 2, "response", {
        generation_speed: 4, speed_source: "measured" }));
    assert.equal(f.draw(a.node)[4], "4 tok/s");
    f.emit("execution_interrupted", { prompt_id: "p" });
    assert.equal(f.draw(a.node)[4], "4 tok/s");
    a.node.onRemoved();
});

test("host without custom widget support is left untouched", () => {
    let feature, subscribed = false;
    register({ app: {}, api: { queuePrompt() {}, addEventListener() { subscribed = true; } },
        registerFeature: f => { feature = f; } });
    const node = { comfyClass: "LLMGenerate", size: [200, 100] };
    feature.nodeCreated(node);
    assert.equal(subscribed, false);
    assert.equal(node.onDrawForeground, undefined);
    assert.deepEqual(node.size, [200, 100]);
});

test("presentation formats reported, estimated and fallback measurements without changing precision", () => {
    const state = { running: true, received: 0, event: { stage: "response", elapsed_ms: 18600,
        generated_tokens: 103521, generated_characters: 5202, token_count_source: "reported",
        generation_speed: 78.23456, speed_source: "measured", request_index: 1, request_kind: "generation" } };
    const original = JSON.stringify(state);
    assert.deepEqual(statusText(state, 0), ["Generating response", "18.6s", "", "103,521 tokens", "78.2 tok/s"]);
    assert.equal(JSON.stringify(state), original);
    state.event.token_count_source = state.event.speed_source = "estimated";
    assert.equal(statusText(state, 0)[3], "≈103,521 tokens");
    assert.equal(statusText(state, 0)[4], "≈78.2 tok/s");
    state.event.token_count_source = "characters";
    state.event.generated_tokens = null;
    assert.equal(statusText(state, 0)[3], "5,202 characters");
    state.event.stage = "tool"; state.event.tool_name = "inspect_workflow";
    state.event.iteration = 2; state.event.max_iterations = 18;
    assert.deepEqual(statusText(state, 0), ["Running inspect_workflow", "18.6s", "Iteration 2/18", "5,202 characters", "≈78.2 tok/s"]);
    for (const stage of ["compacting", "retrieving", "validating", "waiting", "repairing", "finalizing"]) {
        state.event.stage = stage;
        assert.equal(statusText(state, 0)[4], "≈78.2 tok/s", stage);
    }
    state.event.generated_characters = 0; state.event.stage = "waiting";
    assert.equal(statusText(state, 0)[3], "0 characters");
});

test("terminal summaries retain iteration and decode speed without duplicate elapsed time", () => {
    const state = { terminal: true, running: false, received: 0, event: { stage: "completed",
        elapsed_ms: 999999, generated_tokens: 3421, token_count_source: "reported", generation_speed: 99,
        request_kind: "repair", repair_attempt: 1, repair_limit: 1, iteration: 2, max_iterations: 18 } };
    assert.deepEqual(statusText(state, 2000), ["Completed", "", "Iteration 2/18", "3,421 tokens", "99 tok/s"]);
    state.event.final_generation_speed = 77.12345;
    assert.equal(statusText(state, 2000)[4], "99 tok/s");
    for (const stage of ["failed", "cancelled"]) {
        state.event.stage = stage;
        const result = statusText(state, 2000);
        assert.equal(result[1], ""); assert.equal(result[3], "3,421 tokens"); assert.equal(result[4], "99 tok/s");
    }
});

test("prompt stages retain generated output and independent speed measurements", () => {
    const state = { running: true, received: 0, event: { stage: "waiting_prompt",
        elapsed_ms: 24800, generated_tokens: 1284, token_count_source: "reported",
        generation_speed: 78.2, iteration: 2, max_iterations: 6 } };
    assert.deepEqual(statusText(state, 0),
        ["Waiting for provider", "24.8s", "Iteration 2/6", "1,284 tokens", "78.2 tok/s"]);
    state.event.input_tokens = 103521;
    state.event.input_token_source = "estimated";
    assert.equal(statusText(state, 0)[3], "1,284 tokens");
    state.event.stage = "prefill";
    state.event.input_token_source = "reported";
    assert.equal(statusText(state, 0)[0], "Processing input");
    assert.equal(statusText(state, 0)[3], "1,284 tokens");
    assert.equal(statusText(state, 0)[4], "78.2 tok/s");
    state.event.prefill_speed = 2200;
    assert.equal(statusLayout(state, 400).prefill, "2,200 tok/s");
    assert.equal(statusText(state, 1001)[4], "78.2 tok/s");
    state.event.stage = "waiting_prompt";
    assert.equal(statusText(state, 0)[4], "78.2 tok/s");
    state.event.stage = "prefill";
    for (const kind of ["repair", "finalization", "compaction"]) {
        state.event.request_kind = kind;
        assert.equal(statusText(state, 0)[0], "Processing input");
    }
    state.event.request_kind = "generation";
    for (const stage of ["reasoning", "response", "tool_call"]) {
        state.event.stage = stage;
        assert.equal(statusText(state, 0)[3], "1,284 tokens");
        assert.equal(statusText(state, 0)[4], "78.2 tok/s");
    }
    state.event.stage = "completed"; state.terminal = true; state.running = false;
    assert.equal(statusText(state, 0)[3], "1,284 tokens");
});

test("prompt input does not replace generated output and routing stays runtime-only", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const before = JSON.stringify(a.node.size);
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "p" }); await p;
    f.emit("llmclient-execution", f.event("p", 1, "waiting_prompt", {
        input_tokens: 103521, input_token_source: "estimated" }));
    assert.equal(f.draw(a.node)[3], "12 characters");
    const rendered = [];
    a.node.widgets.at(-1).draw(canvas(rendered), a.node, 300, 200);
    assert.ok(!rendered.some(item => item.text.includes("estimated")));
    assert.equal(f.intervals.size, 1);
    const redraws = f.redraws;
    f.emit("llmclient-execution", f.event("p", 0, "prefill"));
    assert.equal(f.redraws, redraws);
    assert.equal(JSON.stringify(a.node.size), before);
    assert.equal(a.node.widgets.at(-1).serialize, false);
    f.emit("execution_interrupted", { prompt_id: "p" });
    assert.equal(f.draw(a.node)[0], "Cancelled");
    assert.equal(f.intervals.size, 0);
    a.node.onRemoved();
});

test("measured layout prioritizes stage and count and truncates long tools", () => {
    const state = { running: true, received: 0, event: { stage: "tool", elapsed_ms: 12345,
        tool_name: "inspect_very_long_workflow_name_".repeat(8), generated_tokens: 103521,
        token_count_source: "estimated", iteration: 123456, max_iterations: 987654 } };
    for (const width of [240, 280, 460, 700]) {
        const text = [];
        drawStatus(canvas(text), state, width, 20, 0);
        assert.match(text[0].text, /^Running/);
        assert.ok(text[0].text.endsWith("…"));
        assert.ok(text.some(t => t.text === "≈103,521" || t.text === "≈103.5k"));
        assert.ok(text.every(t => parseInt(t.font.match(/(\d+)px/)[1]) >= 12));
        for (const t of text) {
            assert.ok(t.x >= 14 && t.x <= width - 14);
            assert.ok(t.y >= 20 && t.y <= 20 + statusLayout(state, width).height);
        }
    }
    state.event.stage = "response"; state.event.generation_speed = 1234.56;
    const narrow = [], wide = [];
    drawStatus(canvas(narrow), state, 240, 0, 0);
    drawStatus(canvas(wide), state, 460, 0, 0);
    assert.ok(narrow.some(t => t.text === "tok/s"));
    assert.ok(wide.some(t => t.text === "tok/s"));
    assert.ok(wide.some(t => t.text.startsWith("Iteration")));
});

test("drawing uses current light and dark native theme colors with no background fill", () => {
    const previousDocument = globalThis.document, previousStyle = globalThis.getComputedStyle;
    try {
        globalThis.document = { documentElement: {} };
        for (const [foreground, muted] of [["#ddd", "#aaa"], ["#222", "#555"]]) {
            globalThis.getComputedStyle = () => ({ getPropertyValue: key =>
                key === "--input-text" ? foreground : key === "--descrip-text" ? muted : "" });
            const text = [], ctx = canvas(text);
            ctx.fillRect = (x, y, w, h) => assert.equal(h, 5, "only tracks are filled");
            ctx.fill = () => assert.fail("nested background fill");
            drawStatus(ctx, { running: true, received: 0, event: {
                stage: "response", elapsed_ms: 0, generated_tokens: 7, token_count_source: "reported" } }, 460, 0, 0);
            assert.equal(text[0].color, foreground);
            assert.ok(text.some(t => t.color === muted));
            assert.ok(text.some(t => t.text === "7" && t.font.includes("17px monospace")));
        }
    } finally {
        globalThis.document = previousDocument; globalThis.getComputedStyle = previousStyle;
    }
});

test("context display distinguishes provenance, capacity, thresholds and compact widths", () => {
    const state = { running: true, received: 0, event: { stage: "response", elapsed_ms: 0,
        generated_tokens: 1234, token_count_source: "reported", context_tokens: 750000,
        context_count_source: "reported", context_capacity: 1000000, context_label: "context" } };
    const draw = (width = 460) => {
        const text = [], fills = [];
        drawStatus(canvas(text, [], fills), state, width, 0, 0);
        return { text, fills };
    };
    let result = draw();
    assert.ok(result.text.some(t => t.text === "Context usage"));
    assert.ok(result.text.some(t => t.text === "750,000"));
    assert.ok(result.text.some(t => t.text === "75%"));
    assert.ok(result.text.some(t => t.text === "/ 1,000,000 tokens"));
    assert.equal(result.fills[1].color, "#d69a24");
    assert.equal(result.fills[1].w, result.fills[0].w * 0.75);
    assert.ok(result.text.some(t => t.text === "1,234"));
    assert.ok(result.text.some(t => t.text === "Generated"));
    state.event.stage = "waiting_prompt";
    result = draw();
    assert.ok(result.text.some(t => t.text === "1,234"));
    assert.ok(result.text.some(t => t.text === "Waiting for provider"));
    state.event.stage = "response";
    state.event.context_tokens = 900000;
    assert.equal(draw().fills[1].color, "#d69a24");
    state.event.context_tokens = 1200000;
    result = draw();
    assert.ok(result.text.some(t => t.text === "1,200,000"));
    assert.ok(result.text.some(t => t.text === "120%"));
    assert.equal(result.fills[1].color, "#e05b55");
    assert.equal(result.fills[1].w, result.fills[0].w);
    result = draw(240);
    assert.ok(result.text.some(t => t.text === "1,200,000" || t.text === "1.2M"));
    state.event.context_tokens = 500000;
    state.event.context_count_source = "reported";
    state.event.context_label = "input";
    result = draw();
    assert.ok(result.text.some(t => t.text === "Input usage"));
    assert.ok(result.text.some(t => t.text === "500,000"));
    assert.ok(result.text.some(t => t.text === "50%"));
    assert.ok(!result.text.some(t => t.text.startsWith("≈50%")));
    assert.notEqual(result.fills[1].color, "#d69a24");
    state.event.context_label = "last_known";
    state.event.context_capacity = null;
    result = draw();
    assert.ok(result.text.some(t => t.text === "Last known context"));
    assert.ok(!result.text.some(t => t.text.includes("%")));
    assert.equal(result.fills.length, 1);
    state.event.context_tokens = null;
    result = draw();
    assert.ok(result.text.some(t => t.text === "Last known context"));
    assert.ok(result.text.some(t => t.text === "—"));
});

test("cache display validates status and measured evidence without claiming estimated reuse", () => {
    const render = (extra, width = 1000) => {
        const text = [];
        drawStatus(canvas(text), { running: true, received: 0, event: {
            stage: "prefill", elapsed_ms: 0, context_tokens: 500,
            context_count_source: "estimated", context_label: "context", context_capacity: 1000,
            ...extra,
        } }, width, 0, 0);
        return text;
    };
    const texts = extra => render(extra).map(t => t.text);
    assert.ok(texts({}).includes("Cache hit") && texts({}).includes("—"));
    assert.ok(texts({ cache_status: "reused" }).includes("—"));
    assert.ok(texts({ cache_status: "reused" }).includes("Cached"));
    const measured = texts({ cache_status: "invalidated", cached_input_tokens: 150,
        new_input_tokens: 50, cache_hit_percent: 75, request_index: 2 });
    assert.ok(measured.includes("75%"));
    assert.ok(!measured.includes("Request 2") && !measured.includes("Reported"));
    assert.ok(measured.includes("Cached") && measured.includes("New") && measured.includes("150") && measured.includes("50"));
    assert.ok(!measured.some(t => t.startsWith("Active continuation:")));
    for (const extra of [
        { cached_input_tokens: -1, cache_hit_percent: Infinity },
        { cached_input_tokens: 0, new_input_tokens: 200, cache_hit_percent: 50 },
        { cached_input_tokens: 150, new_input_tokens: 50, cache_hit_percent: 30 },
    ]) {
        const result = texts(extra);
        assert.ok(result.includes("Cached") && result.includes("New"));
        assert.ok(result.includes("—"));
    }
    assert.ok(texts({ cached_input_tokens: 1, new_input_tokens: 2, cache_hit_percent: 33.3 }).includes("33.3%"));
    assert.ok(texts({ cache_status: "reused", cache_hit_percent: 100 }).includes("—"));
    assert.ok(texts({ cached_input_tokens: 99999, new_input_tokens: 1, cache_hit_percent: 100 })
        .includes(">99.9%"));
    const narrow = render({ cache_status: "reused", cached_input_tokens: 10 }, 180);
    assert.ok(narrow.some(t => t.text.startsWith("Context")));
    assert.ok(narrow.some(t => t.text === "Cache hit"));
    assert.ok(narrow.every(t => t.x >= 14 && t.x <= 166));
});

test("terminal unavailable cache uses dashes while malformed active measurements stay unknown", () => {
    const render = (stage, extra) => {
        const text = [];
        drawStatus(canvas(text), { running: stage === "response", terminal: stage !== "response",
            received: 0, event: { stage, elapsed_ms: 0, cache_status: "unavailable", ...extra } }, 460, 0, 0);
        return text.map(item => item.text);
    };
    for (const stage of ["completed", "failed", "cancelled"]) {
        const result = render(stage, {});
        assert.ok(result.includes("Cached") && result.includes("New"));
        assert.ok(result.includes("—"));
    }
    const malformed = render("response", { cached_input_tokens: -1, new_input_tokens: 3 });
    assert.ok(malformed.includes("—"));
    assert.ok(!malformed.some(value => value.includes("0%")));
});

test("compact columns show current counts and hit without a cache bar", () => {
    for (const width of [280, 460]) {
        const text = [], fills = [], lines = [], ctx = canvas(text, [], fills);
        ctx.moveTo = (x, y) => lines.push(["move", x, y]);
        ctx.lineTo = (x, y) => lines.push(["line", x, y]);
        drawStatus(ctx, { running: true, received: 0, event: {
            stage: "response", elapsed_ms: 0, context_tokens: 15000, context_capacity: 20000,
            context_count_source: "reported", context_label: "context", generated_tokens: 500,
            token_count_source: "reported", generation_speed: 10, cache_status: "unavailable",
            cached_input_tokens: 13500, new_input_tokens: 54, cache_hit_percent: 99.6, request_index: 2,
        } }, width, 0, 0);
        const layout = statusLayout({ event: {} }, width);
        assert.ok(text.some(t => t.text === "99.6%"));
        const values = text.filter(t => t.text === "Cached" || t.text === "New");
        assert.equal(values.length, 2);
        assert.ok(values[0].x < values[1].x);
        assert.equal(values[0].align, "left");
        assert.equal(values[1].align, "right");
        assert.ok(!text.some(t => t.text.startsWith("Active continuation:")));
        assert.equal(fills.length, 2);
        assert.ok(text.some(t => t.text === "500"));
        assert.ok(text.some(t => t.text === "tok/s"));
    }
    const text = [];
    drawStatus(canvas(text), { terminal: true, received: 0, event: {
        stage: "completed", elapsed_ms: 0, cached_input_tokens: 8000000000000000,
        new_input_tokens: 1000000000000000,
    } }, 280, 0, 0);
    assert.ok(text.some(t => t.text === "Cached"));
});

test("disabled terminal status draws nothing even when metrics are supplied", () => {
    const text = [], boxes = [], lines = [], ctx = canvas(text, boxes);
    ctx.moveTo = (x, y) => lines.push(["move", x, y]);
    drawStatus(ctx, { terminal: true, received: 0, event: {
        stage: "completed", elapsed_ms: 0, live_stats: false,
        cached_input_tokens: 10, new_input_tokens: 5, generated_tokens: 99, token_count_source: "reported",
    } }, 460, 0, 0);
    assert.deepEqual(boxes, []);
    assert.equal(text.length, 0);
    assert.equal(lines.length, 0);
});

test("cache events update the existing panel without geometry or timer growth", async () => {
    const f = fixture(), a = f.makeGraph();
    f.app.graph = a.graph;
    const before = JSON.stringify({ size: a.node.size, widgets: a.node.widgets, properties: a.node.properties });
    const submission = f.submit();
    f.requests[0].resolve({ prompt_id: "cache-panel" }); await submission;
    const draw = () => {
        const text = [];
        a.node.widgets.at(-1).draw(canvas(text), a.node, 300, 140);
        return text.map(t => t.text);
    };
    f.emit("llmclient-execution", f.event("cache-panel", 1, "prefill", {
        context_tokens: 100, context_count_source: "reported", context_label: "input",
        cache_status: "reused", cached_input_tokens: 80,
    }));
    assert.ok(draw().includes("Cached") && draw().includes("80"));
    assert.ok(draw().some(t => t.startsWith("Input")));
    assert.equal(f.intervals.size, 1);
    const reportedHeight = a.node.renderingSize[1];
    f.emit("llmclient-execution", f.event("cache-panel", 2, "prefill", {
        context_tokens: 90, context_count_source: "reported", context_label: "input",
        cache_status: "invalidated", cache_reason: "prefix changed", request_index: 2,
    }));
    assert.ok(draw().includes("—"));
    assert.ok(draw().includes("80"), "missing next-request cache retains the last group");
    assert.equal(f.intervals.size, 1);
    assert.equal(reportedHeight, a.node.renderingSize[1]);
    assert.equal(JSON.stringify({ size: a.node.size, widgets: a.node.widgets, properties: a.node.properties }), before);
    a.node.onRemoved();
});

test("context and cache colors adapt to light and dark themes", () => {
    const previousDocument = globalThis.document, previousStyle = globalThis.getComputedStyle;
    try {
        globalThis.document = { documentElement: {} };
        for (const foreground of ["#ddd", "#222"]) {
            globalThis.getComputedStyle = () => ({ getPropertyValue: key =>
                key === "--input-text" ? foreground : "" });
            const fills = [], text = [];
            drawStatus(canvas(text, [], fills), { running: true, received: 0, event: {
                stage: "response", elapsed_ms: 0, context_tokens: 10, context_capacity: 100,
                context_count_source: "reported", context_label: "context",
                cached_input_tokens: 75, new_input_tokens: 25 } }, 300, 0, 0);
            assert.equal(fills[1].color, foreground === "#ddd" ? "#8da2b6" : "#5681af");
            assert.equal(fills.length, 2);
            assert.equal(text.find(t => t.text === "75%").color, foreground === "#ddd" ? "#8baa97" : "#438a69");
        }
    } finally {
        globalThis.document = previousDocument; globalThis.getComputedStyle = previousStyle;
    }
});

test("reported default sections match reference baseline spacing", () => {
    const state = { running: true, received: 0, event: {
        stage: "response", elapsed_ms: 0, context_tokens: 103521, context_capacity: 262144,
        context_count_source: "reported", context_label: "context",
        cached_input_tokens: 98400, new_input_tokens: 1600,
        generated_tokens: 1024, token_count_source: "reported", generation_speed: 87.5,
    } };
    const text = [], fills = [], lines = [], ctx = canvas(text, [], fills);
    ctx.moveTo = (x, y) => lines.push(y);
    drawStatus(ctx, state, 400, 0, 0);
    const at = value => text.find(t => t.text === value)?.y;
    assert.ok(statusLayout(state, 400).height <= 216);
    assert.ok(at("Generating response") < at("Context usage") && at("103,521") < at("Cached"));
    assert.ok(at("98,400") < at("Generated") && at("1,024") < statusLayout(state, 400).height);
    assert.equal(text.find(t => t.text === "Generating response").font, "600 14px sans-serif");
});

test("layout reserves stable sections and preserves low context utilization exactly", () => {
    for (const width of [180, 340, 460]) {
        const base = { running: true, received: 0, event: { stage: "response", elapsed_ms: 0,
            context_tokens: 1, context_capacity: 10000, context_count_source: "reported", context_label: "context" } };
        const layout = statusLayout(base, width), fills = [], boxes = [], text = [];
        drawStatus(canvas(text, boxes, fills), base, width, 30, 0);
        assert.deepEqual(boxes[0], [0, 30, width, layout.height]);
        assert.equal(fills[0].h, 5);
        assert.equal(fills[1].h, 5);
        assert.ok(Math.abs(fills[1].w - fills[0].w / 10000) < 1e-10);
        assert.ok(text.some(item => item.text === "<0.1%"));
        assert.equal(statusLayout({ ...base, event: { ...base.event, cache_status: "reused" } }, width).height, layout.height);
        assert.equal(statusLayout({ ...base, terminal: true, event: { ...base.event, stage: "completed" } }, width).height, layout.height);
        assert.ok(text.every(item => item.y >= 30 && item.y <= 30 + layout.height));
    }
});

test("context estimates are hidden while streamed output estimates retain approximation marks", () => {
    const state = { running: true, received: 0, event: { stage: "response", elapsed_ms: 0,
        context_tokens: 500, context_capacity: 1000, context_count_source: "estimated", context_label: "context",
        generated_tokens: 42, token_count_source: "estimated", generation_speed: 3, speed_source: "estimated" } };
    const render = () => { const text = []; drawStatus(canvas(text), state, 460, 0, 0); return text.map(t => t.text); };
    let text = render();
    assert.ok(!text.includes("≈500") && !text.includes("≈50%"));
    assert.ok(text.includes("—") && text.includes("≈42") && text.includes("≈3"));
    assert.ok(!text.some(t => t.includes("estimated") || t.includes("~")));
    state.event.token_count_source = "reported";
    text = render();
    assert.ok(!text.includes("Live values are estimated"));
    assert.ok(!text.includes("≈500") && text.includes("42") && text.includes("≈3"));
    state.event.token_count_source = "estimated";
    state.event.cached_input_tokens = 10;
    text = render();
    assert.ok(!text.includes("Live values are estimated"));
    assert.ok(!text.includes("≈500") && text.includes("≈42"));
});

test("video heuristic never fills context bar and measured input replaces estimated context", () => {
    const state = { running: true, received: 0, event: {
        stage: "waiting_prompt", elapsed_ms: 0, context_tokens: 286295,
        context_count_source: "estimated", context_capacity: 262144, context_label: "input",
        input_tokens: 286295, input_token_source: "estimated" } };
    for (const width of [180, 360, 460]) {
        const text = [], fills = [];
        drawStatus(canvas(text, [], fills), state, width, 0, 0);
        assert.equal(statusLayout(state, width).hasContext, false);
        assert.ok(!text.some(t => /286,295|109.2%/.test(t.text)));
        assert.ok(text.some(t => t.text === "—"));
        assert.equal(fills.length, 1);
    }
    Object.assign(state.event, { stage: "completed", context_tokens: 133747,
        context_label: "context", input_tokens: 131439, input_token_source: "reported" });
    const text = [], fills = [];
    drawStatus(canvas(text, [], fills), state, 360, 0, 0);
    assert.ok(text.some(t => t.text === "Input usage"));
    assert.ok(text.some(t => t.text === "131,439"));
    assert.ok(text.some(t => t.text === "50.1%"));
    assert.ok(!text.some(t => /133,747|≈/.test(t.text)));
    assert.equal(fills.length, 2);
    assert.equal(fills[1].w, fills[0].w * 131439 / 262144);
});

test("narrow cache attribution and both generation values remain visible", () => {
    const state = { running: true, received: 0, event: { stage: "response", elapsed_ms: 0,
        cached_input_tokens: 75, new_input_tokens: 25, request_index: 2,
        generated_tokens: 20, token_count_source: "reported", generation_speed: 3 } };
    const text = [], layout = statusLayout(state, 180);
    drawStatus(canvas(text), state, 180, 0, 0);
    for (const expected of ["75%", "Cached", "New", "Generated",
        "Decode speed", "20", "3", "tok/s"])
        assert.ok(text.some(item => item.text === expected), expected);
    assert.ok(!text.some(item => item.text === "Reported" || item.text.startsWith("Request ")));
    assert.ok(text.find(item => item.text === "3").y >= text.find(item => item.text === "20").y);
    assert.ok(text.find(item => item.text === "3").y < layout.height);
});

test("context updates can decrease, reject stale events and survive terminal events", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "p" }); await p;
    const widget = a.node.widgets.at(-1);
    const texts = () => { const text = []; widget.draw(canvas(text), a.node, 300, 0); return text.map(t => t.text); };
    const context = { context_tokens: 900, context_count_source: "reported", context_capacity: 1000,
        context_label: "context" };
    f.emit("llmclient-execution", f.event("p", 1, "response", context));
    assert.ok(texts().includes("900"));
    const contextHeight = a.node.renderingSize[1];
    f.emit("llmclient-execution", f.event("p", 2, "compacting", { ...context, context_tokens: 400 }));
    f.emit("llmclient-execution", f.event("p", 1, "response", context));
    assert.ok(texts().includes("400"));
    f.emit("llmclient-execution", f.event("p", 3, "completed", { context_tokens: null }));
    assert.ok(texts().includes("400"));
    assert.equal(a.node.renderingSize[1], contextHeight);
    a.node.onRemoved();
});

test("host without runtime drawing geometry does not reserve idle space or mutate size", () => {
    let feature;
    register({ app: {}, api: {}, registerFeature: value => feature = value });
    const node = { comfyClass: "LLMGenerate", size: [300, 200],
        addCustomWidget() { assert.fail("unsafe geometry host"); } };
    feature.nodeCreated(node);
    assert.deepEqual(node.size, [300, 200]);
});

test("removal and reattachment reuse a single widget, geometry getter and lifecycle installation", async () => {
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const widget = a.node.widgets.at(-1), getter = Object.getOwnPropertyDescriptor(a.node, "renderingSize").get;
    for (let index = 0; index < 3; index++) {
        const p = f.submit(); f.requests[index].resolve({ prompt_id: `p-${index}` }); await p;
        f.emit("llmclient-execution", f.event(`p-${index}`, 1, "response"));
        assert.deepEqual(a.node.renderingSize, [300, 200 + statusLayout({ event: f.event(`p-${index}`, 1, "response"),
            running: true, received: 1000 }, 300).height]);
        assert.equal(f.intervals.size, 1);
        a.node.onRemoved();
        assert.deepEqual(a.node.renderingSize, [300, 200]);
        assert.equal(f.listeners.size, 0);
        assert.equal(f.intervals.size, 0);
        if (index % 2) a.node.onAdded();
        else f.registerNode(a.node);
        f.registerNode(a.node);
        assert.equal(a.node.widgets.filter(w => w.name === widget.name).length, 1);
        assert.equal(Object.getOwnPropertyDescriptor(a.node, "renderingSize").get, getter);
        f.emit("llmclient-execution", f.event(`p-${index}`, 2));
        assert.equal(f.draw(a.node)[0], undefined);
    }
    a.node.onRemoved();
});

test("live toggle hides the whole status area and only live executions render", async () => {
    const f = fixture(), a = f.makeGraph(node => node.widgets.push({ name: "live_stats", value: false }));
    f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "off" }); await p;
    const redraws = f.redraws;
    f.emit("llmclient-execution", f.event("off", 1, "response"));
    assert.equal(f.redraws, redraws);
    assert.equal(f.intervals.size, 0);
    assert.equal(f.draw(a.node)[0], undefined);
    // Terminal events must not restore the hidden area, with or without the
    // queued live-off flag, and neither may the native lifecycle fallback.
    f.emit("llmclient-execution", f.event("off", 2, "completed", { live_stats: false,
        generated_characters: null }));
    f.emit("llmclient-execution", f.event("off", 3, "completed", { generated_characters: null }));
    f.emit("execution_success", { prompt_id: "off" });
    assert.equal(f.redraws, redraws);
    assert.equal(f.draw(a.node)[0], undefined);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    const control = a.node.widgets.find(w => w.name === "live_stats");
    control.value = true;
    const q = f.submit(); f.requests[1].resolve({ prompt_id: "on" }); await q;
    f.emit("llmclient-execution", f.event("on", 1, "response"));
    assert.equal(f.intervals.size, 1);
    control.value = false; control.callback();
    assert.equal(f.intervals.size, 0);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    const after = f.redraws;
    f.emit("llmclient-execution", f.event("on", 2, "response"));
    assert.equal(f.redraws, after);
    assert.equal(f.draw(a.node)[0], undefined);
    f.emit("llmclient-execution", f.event("on", 3, "completed", { live_stats: true }));
    assert.equal(f.draw(a.node)[0], undefined);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    a.node.onRemoved();
});

test("native controls remain stationary above runtime status and keep their hit rows and serialized values", async () => {
    for (const width of [180, 460]) {
        const f = fixture(), a = f.makeGraph(node => {
            node.size = [width, 200];
            const control = name => ({ name, value: true, computeSize: () => [0, 20],
                mouse(event, position) {
                    if (position[1] < this.y || position[1] >= this.y + 24) return false;
                    this.value = !this.value;
                    this.callback?.(this.value);
                    return true;
                } });
            node.widgets = [{ name: "body", value: "draft", computeSize: () => [0, 170] },
                control("live_stats")];
            node._arrangeWidgets = function () {
                let y = 2;
                for (const widget of this.widgets) {
                    widget.y = y;
                    widget.computedHeight = widget.computeSize(width)[1] + 4;
                    y += widget.computedHeight;
                }
            };
            node.arrange = function () { this._arrangeWidgets(); };
        });
        f.app.graph = a.graph;
        const node = a.node, status = node.widgets.find(w => w.name === "llm_execution_status");
        const live = node.widgets.find(w => w.name === "live_stats");
        const serialized = () => JSON.stringify({ size: node.size, properties: node.properties,
            widgets_values: node.widgets.filter(w => w.serialize !== false).map(w => w.value) });
        node.arrange();
        assert.ok(live.y < status.y);
        const liveY = live.y;
        const baseline = serialized();
        const submit = f.submit(); f.requests[0].resolve({ prompt_id: "bottom" }); await submit;
        f.emit("llmclient-execution", f.event("bottom", 1, "response", {
            cache_status: "partial", cached_input_tokens: 3, new_input_tokens: 1, cache_hit_percent: 75,
        }));
        const height = statusLayout({ event: f.event("bottom", 1, "response", { cache_status: "partial",
            cached_input_tokens: 3, new_input_tokens: 1, cache_hit_percent: 75 }), running: true, received: 1000 }, width).height;
        assert.equal(status.computedHeight, height);
        assert.equal(live.y, liveY);
        assert.equal(live.y + live.computedHeight, status.y);
        assert.equal(node.renderingSize[1], 200 + height);
        const boxes = [];
        status.draw(canvas([], boxes), node, width, status.y);
        assert.deepEqual(boxes[0], [0, status.y, width, height]);
        assert.equal(serialized(), baseline);
        assert.equal(live.mouse({}, [10, live.y + 2]), true);
        assert.equal(live.value, false);
        assert.equal(f.intervals.size, 0);
        assert.equal(node.renderingSize[1], 200);
        const prompt = { workflow: { id: a.graph.id, nodes: [{ id: 7 }] },
            output: { 7: { class_type: "LLMGenerate",
                inputs: { live_stats: live.value } } } };
        const queued = f.api.queuePrompt(0, prompt);
        assert.deepEqual(f.requests[1].args[1].output[7].inputs, { live_stats: false });
        f.requests[1].resolve({ prompt_id: "off-bottom" }); await queued;
        f.emit("llmclient-execution", f.event("off-bottom", 1, "completed", {
            live_stats: false, generated_characters: null,
        }));
        assert.equal(status.computedHeight, 0);
        assert.equal(node.renderingSize[1], 200);
        assert.equal(live.y, liveY);
        assert.equal(live.y + live.computedHeight, status.y);
        assert.deepEqual(node.size, [width, 200]);
        node.onRemoved();
    }
});

test("resizing across layout breakpoint reserves matching height without moving native control", async () => {
    const f = fixture(), a = f.makeGraph(node => {
        node.widgets = [{ name: "live_stats", value: true, computeSize: () => [0, 20] }];
        node._arrangeWidgets = function () {
            let y = 2;
            for (const widget of this.widgets) {
                widget.y = y;
                widget.computedHeight = widget.computeSize(this.size[0])[1] + 4;
                y += widget.computedHeight;
            }
        };
        node.arrange = function () { this._arrangeWidgets(); };
    });
    f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "resize" }); await p;
    f.emit("llmclient-execution", f.event("resize", 1, "response"));
    const live = a.node.widgets[0], footer = a.node.widgets[1], liveY = live.y;
    for (const width of [460, 180, 340]) {
        a.node.size[0] = width;
        a.node.arrange();
        const height = statusLayout({ event: f.event("resize", 1, "response"), running: true, received: 1000 }, width).height, boxes = [];
        assert.equal(live.y, liveY);
        assert.equal(footer.computedHeight, height);
        assert.deepEqual(a.node.renderingSize, [width, 200 + height]);
        footer.draw(canvas([], boxes), a.node, width, footer.y);
        assert.deepEqual(boxes[0], [0, footer.y, width, height]);
    }
    a.node.onRemoved();
});

test("turning live stats off retires the running route until a fresh submission", async () => {
    const f = fixture(), a = f.makeGraph(node => node.widgets.push({ name: "live_stats", value: true }));
    f.app.graph = a.graph;
    const live = a.node.widgets.find(w => w.name === "live_stats");
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "old" }); await p;
    f.emit("llmclient-execution", f.event("old", 1, "response"));
    assert.match(f.draw(a.node)[0], /Generating response/);
    live.value = false; live.callback();
    live.value = true; live.callback();
    f.emit("llmclient-execution", f.event("old", 2, "response"));
    assert.equal(f.draw(a.node)[0], undefined);
    assert.deepEqual(a.node.renderingSize, [300, 200]);
    const fresh = f.submit(); f.requests[1].resolve({ prompt_id: "fresh-after-toggle" }); await fresh;
    f.emit("llmclient-execution", f.event("fresh-after-toggle", 1, "response"));
    assert.match(f.draw(a.node)[0], /Generating response/);
    a.node.onRemoved();
});

test("host arrangement without computeSize width cannot persist a responsive overflow resize", async () => {
    const f = fixture(), a = f.makeGraph(node => {
        node.widgets = [{ name: "live_stats", value: true }];
        node._arrangeWidgets = function () {
            // Installed LiteGraph uses computeSize() with no arguments.
            const footer = this.widgets.find(w => w.name === "llm_execution_status");
            const [width, height] = footer.computeSize();
            this.reserved = [width, height + 4];
            const bottom = 200 + height + 4;
            if (bottom > this.renderingSize[1]) this.size[1] = bottom;
        };
        node.arrange = function () { this._arrangeWidgets(); };
    });
    f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "host-width" }); await p;
    for (const [sequence, width] of [[1, 400], [2, 240], [3, 600]]) {
        a.node.size[0] = width;
        const event = f.event("host-width", sequence, "response", { generation_speed: 10 });
        f.emit("llmclient-execution", event);
        const height = statusLayout({ event, running: true, received: 1000 }, width).height;
        assert.deepEqual(a.node.reserved, [width, height]);
        assert.deepEqual(a.node.size, [width, 200]);
        assert.deepEqual(a.node.renderingSize, [width, 200 + height]);
    }
    a.node.onRemoved();
});

test("structured sections distinguish context cache and prompt metrics with placeholders", () => {
    const state = { running: true, received: 0, event: { stage: "prefill", elapsed_ms: 0,
        context_tokens: 500, context_capacity: 1000, context_label: "context",
        context_count_source: "reported", prefill_speed: 25, iteration: 1, max_iterations: 3 } };
    const draw = () => { const text = []; drawStatus(canvas(text), state, 360, 0, 0); return text; };
    let text = draw();
    for (const label of ["Context usage", "50%", "Cache hit", "—", "PP speed", "Iteration 1/3"])
        assert.ok(text.some(item => item.text === label), label);
    assert.ok(text.some(item => item.text === "Cached") && text.some(item => item.text === "New"));
    const layout = statusLayout(state, 360);
    assert.ok(layout.height > 0);
    assert.ok(text.find(item => item.text === "50%").x > text.find(item => item.text === "Context usage").x);
    state.event.cached_input_tokens = 300; state.event.new_input_tokens = 200;
    text = draw();
    assert.ok(text.some(item => item.text === "Cached") && text.some(item => item.text === "New"));
    assert.equal(statusLayout(state, 360).height, layout.height);
    state.event.context_tokens = null;
    text = draw();
    assert.ok(text.some(item => item.text === "Context usage") && text.some(item => item.text === "—"));
    assert.equal(statusLayout(state, 360).hasContext, false);
    assert.equal(statusLayout(state, 360).height, layout.height);
});

test("capacity remains complete on narrow nodes and cache never adds a bar", () => {
    for (const width of [180, 240, 460]) {
        const state = { running: true, received: 0, event: { stage: "response", elapsed_ms: 0,
            context_tokens: 12345, context_capacity: 1000000, context_count_source: "reported",
            context_label: "context", cached_input_tokens: 75, new_input_tokens: 25, request_index: 9 } };
        const text = [], fills = [], layout = statusLayout(state, width);
        drawStatus(canvas(text, [], fills), state, width, 0, 0);
        assert.ok(text.some(t => t.text === "/ 1,000,000 tokens"));
        assert.equal(layout.capacitySeparate, width <= 240);
        assert.equal(fills.length, 2);
        assert.ok(text.some(t => t.text === "75%"));
        assert.ok(!text.some(t => /Request \d|Reported|estimated|~/.test(t.text)));
        assert.equal(text.find(t => t.text === "New").align, "right");
        delete state.event.new_input_tokens;
        const partial = [], partialText = [];
        drawStatus(canvas(partialText, [], partial), state, width, 0, 0);
        assert.equal(partial.length, 2);
        assert.ok(partialText.some(t => t.text === "New") && partialText.some(t => t.text === "—"));
    }
});

test("retained speed preserves the reserved generation geometry", () => {
    const state = { running: true, received: 0, event: { stage: "response", elapsed_ms: 0,
        generation_speed: 20, speed_source: "reported" } };
    const fresh = statusLayout(state, 360, 0), stale = statusLayout(state, 360, 1001);
    assert.ok(fresh.generation);
    assert.deepEqual(stale.generation, fresh.generation);
    assert.equal(fresh.height, stale.height);
    const text = [];
    drawStatus(canvas(text), state, 360, 0, 1001);
    assert.ok(text.some(t => t.text === "Decode speed") && text.some(t => t.text === "Generated"));
    assert.ok(text.some(t => t.text === "20"));
});

test("compact geometry and content stay bounded through normal metric transitions", () => {
    for (const width of [240, 300, 360, 400, 440, 600]) {
        const event = { stage: "response", elapsed_ms: 0, context_tokens: 103521,
            context_capacity: 262144, context_count_source: "reported", context_label: "context",
            generated_tokens: 1024, token_count_source: "reported", generation_speed: 87.5 };
        const states = [
            { ...event },
            { ...event, cached_input_tokens: 98400, new_input_tokens: 1600 },
            { ...event, cached_input_tokens: 98400, new_input_tokens: 1600, generation_speed: null },
            { ...event, cached_input_tokens: 98400, new_input_tokens: 1600,
                context_count_source: "estimated", token_count_source: "estimated", speed_source: "estimated" },
            { ...event, stage: "finalizing", cached_input_tokens: 98400, new_input_tokens: 1600 },
            { ...event, stage: "completed", cached_input_tokens: 98000, new_input_tokens: 2000,
                final_generation_speed: 80 },
        ];
        const layouts = states.map(e => statusLayout({ event: e, received: 0, running: e.stage !== "completed",
            terminal: e.stage === "completed" }, width, 0));
        for (let i = 0; i < states.length; i++) {
            const state = { event: states[i], received: 0, running: states[i].stage !== "completed",
                terminal: states[i].stage === "completed" };
            const text = [], fills = [], layout = layouts[i];
            drawStatus(canvas(text, [], fills), state, width, 0, 0);
            assert.equal(layout.height, layouts[0].height, `${width} state ${i}`);
            for (const name of ["context", "cache", "generation"])
                assert.equal(layout[name].top, layouts[0][name].top, `${width} ${name}`);
            assert.ok(layout.height <= (width >= 400 ? 220 : width >= 360 ? 280 : 380));
            for (const item of text) {
                const w = item.text.length * (item.font.includes("17px") ? 10 : 7);
                assert.ok((item.align === "right" ? item.x - w : item.x) >= 14, item.text);
                assert.ok((item.align === "right" ? item.x : item.x + w) <= width - 14, item.text);
                assert.ok(item.y <= layout.height && item.y >= 0, item.text);
            }
            assert.ok(fills.every(fill => fill.y >= 0 && fill.y + fill.h <= layout.height));
        }
    }
    const prefill = { received: 0, running: true, event: { stage: "prefill", elapsed_ms: 0,
        prefill_speed: 12.5, prefill_speed_source: "estimated" } };
    assert.equal(statusLayout(prefill, 400).prefill, "≈12.5 tok/s");
});

test("ordinary envelope remains stable as values arrive and grow", async () => {
    for (const width of [180, 240, 300, 360, 400, 440, 600]) {
        const base = { stage: "response", elapsed_ms: 0, context_tokens: 9,
            context_capacity: 262144, context_count_source: "estimated", context_label: "context",
            generated_tokens: 9, token_count_source: "estimated" };
        const events = [base, { ...base, context_tokens: 103521, context_count_source: "reported",
            generated_tokens: 9999999, token_count_source: "reported" },
        { ...base, stage: "completed", context_tokens: 9999999, context_count_source: "reported",
            generated_tokens: 9999999, token_count_source: "reported", cached_input_tokens: 9999999,
            new_input_tokens: 9999999, final_generation_speed: 9999.9 }];
        const layouts = events.map(event => statusLayout({ event, received: 0,
            running: event.stage !== "completed", terminal: event.stage === "completed" }, width, 0));
        for (const layout of layouts) {
            assert.equal(layout.height, layouts[0].height, `width ${width}`);
            for (const section of ["context", "cache", "generation"])
                assert.equal(layout[section].top, layouts[0][section].top, `${width} ${section}`);
        }
    }
    const f = fixture(), a = f.makeGraph(); f.app.graph = a.graph;
    const p = f.submit(); f.requests[0].resolve({ prompt_id: "iteration-envelope" }); await p;
    f.emit("llmclient-execution", f.event("iteration-envelope", 1, "response", {
        iteration: 1, max_iterations: 3 }));
    const height = a.node.renderingSize[1];
    f.emit("llmclient-execution", f.event("iteration-envelope", 2, "completed"));
    assert.equal(a.node.renderingSize[1], height);
    a.node.onRemoved();
    const noIteration = statusLayout({ event: { elapsed_ms: 0, stage: "response" } }, 400);
    assert.equal(noIteration.detail, null);
});

test("layout caches text measurements across repeated draws", () => {
    const oldDocument = globalThis.document;
    let calls = 0;
    try {
        globalThis.document = { createElement: () => ({ getContext: () => ({
            measureText(value) { calls++; return { width: value.length * (this.font.includes("17px") ? 10 : 7) }; },
        }) }) };
        const state = { received: 0, running: true, event: { stage: "response", elapsed_ms: 0,
            context_tokens: 7654321, context_capacity: 8765432,
            context_count_source: "reported", context_label: "context", generated_tokens: 7654321,
            token_count_source: "reported", generation_speed: 2345.6 } };
        drawStatus(canvas(), state, 253, 0, 0);
        const first = calls;
        assert.ok(first > 0);
        for (let i = 0; i < 20; i++) drawStatus(canvas(), state, 253, 0, 0);
        assert.equal(calls, first);
    } finally { globalThis.document = oldDocument; }
});

test("preparing through completion reserves context and iteration before measurements arrive", async () => {
    for (const width of [240, 300, 360, 400, 440]) {
        const f = fixture(), a = f.makeGraph(node => { node.size[0] = width; });
        f.app.graph = a.graph;
        const p = f.submit(); f.requests[0].resolve({ prompt_id: "initial-envelope" }); await p;
        const context = { context_tokens: 103521, context_count_source: "reported", context_label: "context" };
        const events = [
            f.event("initial-envelope", 1, "preparing", { generated_characters: 0 }),
            f.event("initial-envelope", 2, "prefill", { ...context, iteration: 1, max_iterations: 3 }),
            f.event("initial-envelope", 3, "response", { ...context, context_capacity: 262144,
                generated_tokens: 20, token_count_source: "reported" }),
            f.event("initial-envelope", 4, "completed", { ...context, context_capacity: 262144,
                generated_tokens: 20, token_count_source: "reported", cached_input_tokens: 10,
                new_input_tokens: 5, final_generation_speed: 7 }),
        ];
        let height;
        for (const [index, event] of events.entries()) {
            f.emit("llmclient-execution", event);
            height ??= a.node.renderingSize[1];
            assert.equal(a.node.renderingSize[1], height, `width ${width}, event ${index}`);
            const text = [];
            a.node.widgets.at(-1).draw(canvas(text), a.node, width, 0);
            if (index === 0) assert.ok(text.some(item => item.text === "Context usage") && !text.some(item => /262,144/.test(item.text)));
            if (index === 1) assert.ok(text.some(item => item.text === "Iteration 1/3"));
            if (index >= 2) assert.ok(text.some(item => item.text === "/ 262,144 tokens"));
        }
        assert.equal(height - 200, { 240: 361, 300: 343, 360: 263, 400: 183, 440: 183 }[width], `${width}px`);
        a.node.onRemoved();
    }
});
