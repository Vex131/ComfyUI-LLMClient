const { test } = require("node:test");
const assert = require("node:assert/strict");
const loadUI = require("./ui_modules.cjs");

function extensions() {
    const result = [];
    loadUI({ app: { registerExtension: extension => result.push(extension) },
        api: {}, console, setTimeout });
    return Object.fromEntries(result.map(extension => [extension.name, extension]));
}
const widget = (name, value) => ({ name, value, type: "text",
    element: { style: { display: "" } }, computeSize: () => [100, 20] });

test("Generate current socket list and links survive configuration", () => {
    const ext = extensions()["LLMClient.GenerateLayout"];
    const inputs = ["model", "image", "system_prompt_input", "prompt_input", "session", "debug", "video"]
        .map((name, i) => ({ name, link: i + 10 }));
    const node = { comfyClass: "LLMGenerate", widgets: [widget("prompt", "draft"), widget("seed", 42)], inputs };
    ext.nodeCreated(node);
    const saved = structuredClone(inputs);
    node.onConfigure({ inputs: saved });
    assert.deepEqual(node.inputs, saved);
    assert.deepEqual(node.widgets.map(w => w.value), ["draft", 42]);
});

test("Generate text drafts and inactive linked schema survive connection and serialization", () => {
    const ext = extensions();
    const widgets = [widget("system_prompt", ""), widget("prompt", "draft"),
        widget("output_format", "text"), widget("json_schema", ""),
        widget("json_enforcement", "auto"), widget("json_retries", 1)];
    const inputs = ["system_prompt", "prompt", "json_schema"].map(name =>
        ({ name, widget: { name }, link: null }));
    const node = { comfyClass: "LLMGenerate", widgets, inputs, setDirtyCanvas() {} };
    ext["LLMClient.ConnectedText"].nodeCreated(node);
    ext["LLMClient.JsonControls"].nodeCreated(node);
    for (let i = 0; i < inputs.length; i++) {
        inputs[i].link = i + 10;
        node.onConnectionsChange(1, i, true);
    }
    assert.equal(widgets[0].type, "hidden");
    assert.equal(widgets[1].type, "hidden");
    assert.equal(widgets[3].type, "hidden");
    assert.deepEqual(widgets.map(w => w.value), ["", "draft", "text", "", "auto", 1]);
    assert.deepEqual(inputs.map(i => i.link), [10, 11, 12]);
    widgets[2].value = "json"; widgets[2].callback();
    assert.equal(widgets[3].type, "hidden");
    for (let i = 0; i < inputs.length; i++) {
        inputs[i].link = null;
        node.onConnectionsChange(1, i, false);
    }
    assert.equal(widgets[0].value, "");
    assert.equal(widgets[1].value, "draft");
    assert.equal(widgets[3].value, "");
    assert.equal(widgets[3].type, "text");
});





test("model config reorders required-before-optional host widgets canonically", () => {
    const ext = extensions();
    const host = ["temperature", "top_p", "top_k", "timeout_seconds", "max_output_tokens"];
    const canonical = ["temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds"];
    const node = { comfyClass: "LLMModelConfig", widgets: host.map(name => widget(name, name)), properties: {} };
    ext["LLMClient.ModelConfigLayout"].nodeCreated(node);
    assert.deepEqual(node.widgets.map(w => w.name), canonical);
});

test("current context config hides compaction fields without losing their values", () => {
    const ext = extensions();
    const names = ["max_context", "auto_compaction", "buffer", "keep_recent_tokens", "include_workflow_context"];
    const defaults = [-1, false, "15%", 2048, false];
    const node = { comfyClass: "LLMContextManagement", widgets: names.map((n,i)=>widget(n,defaults[i])),
        properties:{}, inputs:[], setDirtyCanvas() {} };
    ext["LLMClient.ConfigLayout"].nodeCreated(node);
    const get = n => node.widgets.find(w => w.name === n);
    assert.equal(get("buffer").type, "hidden");
    assert.equal(get("buffer").hidden, true);
    assert.equal(get("buffer").options.hidden, true);
    assert.equal(get("keep_recent_tokens").type, "hidden");
    for (const [name, value] of Object.entries({max_context:4096,include_workflow_context:true,auto_compaction:true,buffer:"20%",keep_recent_tokens:1024})) get(name).value=value;
    node.onConfigure({});
    assert.deepEqual(node.widgets.map(w=>w.name),["max_context","include_workflow_context","auto_compaction","buffer","keep_recent_tokens"]);
    assert.deepEqual(node.widgets.map(w=>w.value),[4096,true,true,"20%",1024]);
    assert.equal(get("buffer").type,"text");
    get("auto_compaction").value=false; get("auto_compaction").callback();
    assert.equal(get("buffer").type,"hidden");
    assert.equal(get("keep_recent_tokens").type,"hidden");
    assert.equal(get("keep_recent_tokens").value,1024);
    assert.equal(get("buffer").value,"20%");
});





test("upstream runtime sentinels never overwrite or serialize Generate local drafts", () => {
    const ext = extensions();
    const widgets = [widget("system_prompt", ""), widget("prompt", "local prompt"),
        widget("json_schema", '{"local":true}'), widget("output_format", "json")];
    const inputs = ["system_prompt", "prompt", "json_schema"].map((name, i) =>
        ({ name, widget: { name }, link: i + 10 }));
    const upstream = ["SENTINEL_SYSTEM", "SENTINEL_PROMPT", "SENTINEL_SCHEMA"];
    const node = { comfyClass: "LLMGenerate", widgets, inputs, graph: { upstream }, setDirtyCanvas() {} };
    ext["LLMClient.ConnectedText"].nodeCreated(node);
    ext["LLMClient.JsonControls"].nodeCreated(node);
    for (let i = 0; i < 3; i++) node.onConnectionsChange(1, i, true);
    const workflow = JSON.stringify({ inputs: node.inputs, widgets_values: node.widgets.map(w => w.value) });
    for (const sentinel of upstream) assert.equal(workflow.includes(sentinel), false);
    assert.deepEqual(node.widgets.slice(0, 3).map(w => w.value), ["", "local prompt", '{"local":true}']);
    for (let i = 0; i < 3; i++) { inputs[i].link = null; node.onConnectionsChange(1, i, false); }
    assert.deepEqual(node.widgets.slice(0, 3).map(w => w.value), ["", "local prompt", '{"local":true}']);
    assert.ok(node.widgets.slice(0, 3).every(w => w.type === "text"));
});

test("Generate sessions are global and duplicate nodes preserve selection with distinct owners", async () => {
    const registered = [];
    let random = 0;
    const owner = "a".repeat(32), saved = owner + ":" + "b".repeat(32);
    const sibling = owner + ":" + "c".repeat(32);
    const foreign = "d".repeat(32) + ":" + "e".repeat(32);
    const requests = [];
    const api = { fetchApi: async (path, request) => {
        requests.push({ path, ...JSON.parse(request.body) });
        return { ok: true, json: async () => ({ sessions: [
            { id: saved, created_at: 1700000000, updated_at: 3 },
            { id: sibling, created_at: 1700000001, updated_at: 2 },
            { id: foreign, created_at: 1700000002, updated_at: 1 },
        ] }) };
    } };
    loadUI({ app: { registerExtension: e => registered.push(e) }, api, console, setTimeout,
        crypto: { getRandomValues: array => { array.fill(++random); return array; } } });
    const sessionExtension = registered.find(e => e.name === "LLMClient.Sessions");
    function make(graph) {
        const node = { comfyClass: "LLMGenerate", graph,
            widgets: [{ name: "memory", value: true }, { name: "sessions", value: saved },
                { name: "session_owner", value: "f".repeat(32) }],
            setDirtyCanvas() {}, addWidget(type, name, value, callback, options) {
                const w = { type, name, value, callback, options }; this.widgets.push(w); return w;
            }, addCustomWidget(w) { this.widgets.push(w); } };
        graph._nodes.push(node);
        sessionExtension.nodeCreated(node);
        return node;
    }
    const graph = { _nodes: [] }, first = make(graph), secondTab = make({ _nodes: [] });
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(first.widgets[1].value, saved);
    assert.equal(secondTab.widgets[1].value, saved);
    assert.ok(requests.every(request => request.kind === "generate"));
    assert.equal(first.widgets.find(w => w.name === "session_menu").options.values.length, 4);
    first.onConfigure({});
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(first.widgets[1].value, saved);
    const duplicate = make(graph);
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(duplicate.widgets[1].value, saved);
    assert.notEqual(duplicate.widgets[2].value, first.widgets[2].value);
    const picker = duplicate.widgets.find(w => w.name === "session_menu");
    picker.callback(picker.options.values[3]);
    assert.equal(duplicate.widgets[1].value, foreign);
    picker.callback("New Session");
    assert.equal(duplicate.widgets[1].value.split(":")[0], duplicate.widgets[2].value);
    assert.equal(first.widgets[1].value, saved);
    assert.ok(requests.every(request => request.kind === "generate"));
    first.onRemoved(); secondTab.onRemoved(); duplicate.onRemoved();
});

test("distinct native workflow tabs fork copied owners and notify the change tracker", async () => {
    const registered = [], calls = [];
    let random = 0;
    const owner = "a".repeat(32), id = owner + ":" + "b".repeat(32);
    const snapshot = { nodes: [{ type: "LLMGenerate", widgets_values_named: { sessions: id, session_owner: owner } }] };
    const original = { path: "workflows/original.json", activeState: snapshot };
    const copy = { path: "workflows/copy.json", activeState: snapshot };
    const manager = { activeWorkflow: copy, openWorkflows: [original, copy] };
    const graph = { _nodes: [] };
    const app = { graph, extensionManager: { workflow: manager },
        canvas: { emitBeforeChange() { calls.push("before"); }, emitAfterChange() { calls.push("after"); } },
        registerExtension: e => registered.push(e) };
    loadUI({ app, api: { fetchApi: async () => ({ ok: true, json: async () => ({ sessions: [] }) }) },
        crypto: { getRandomValues: arr => { arr.fill(++random); return arr; } }, console, setTimeout });
    const ext = registered.find(e => e.name === "LLMClient.Sessions");
    function make() {
        const node = { comfyClass: "LLMGenerate", graph,
            widgets: [{ name: "memory", value: true }, { name: "sessions", value: id },
                { name: "session_owner", value: owner }],
            setDirtyCanvas() {}, addWidget(type, name, value, callback, options) {
                const w = { type, name, value, callback, options }; this.widgets.push(w); return w;
            }, addCustomWidget(w) { this.widgets.push(w); } };
        graph._nodes.push(node); ext.nodeCreated(node); return node;
    }
    const node = make();
    await new Promise(resolve => setTimeout(resolve, 10));
    const forked = node.widgets[2].value;
    assert.notEqual(forked, owner);
    assert.equal(node.widgets[1].value, id);
    assert.deepEqual(calls, ["before", "after"]);
    // Reloading the copy uses its own persisted reference and does not fork again.
    copy.activeState = { nodes: [{ type: "LLMGenerate", widgets_values_named: { sessions: id, session_owner: forked } }] };
    node.onConfigure({});
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(node.widgets[1].value, id);
    assert.equal(node.widgets[2].value, forked);
    assert.deepEqual(calls, ["before", "after"]);
    node.onRemoved();
    // The first-open workflow keeps its existing reference even if a later snapshot is stale.
    graph._nodes = []; manager.activeWorkflow = original;
    const originalNode = make();
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(originalNode.widgets[1].value, id);
    originalNode.onRemoved();
    // Two instances of the same path represent the same workflow, not a copy.
    graph._nodes = []; manager.activeWorkflow = { path: original.path, activeState: snapshot };
    manager.openWorkflows = [original, manager.activeWorkflow];
    const samePath = make();
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(samePath.widgets[1].value, id);
    samePath.onRemoved();
});

test("blank Generate owner initializes independently while memory is disabled and survives configure", async () => {
    const registered = [];
    let random = 0;
    loadUI({ app: { registerExtension: e => registered.push(e) },
        api: { fetchApi: async () => ({ ok: true, json: async () => ({ sessions: [] }) }) }, console, setTimeout,
        crypto: { getRandomValues: array => { array.fill(++random); return array; } } });
    const graph = { _nodes: [] };
    const owner = { name: "session_owner", value: "", type: "text" };
    const session = { name: "sessions", value: "" };
    const node = { comfyClass: "LLMGenerate", graph,
        widgets: [{ name: "memory", value: false }, session, owner],
        setDirtyCanvas() {}, addWidget(type, name, value, callback, options) {
            const w = { type, name, value, callback, options }; this.widgets.push(w); return w;
        } };
    graph._nodes.push(node);
    registered.find(e => e.name === "LLMClient.Sessions").nodeCreated(node);
    await new Promise(resolve => setTimeout(resolve, 10));
    const savedOwner = owner.value;
    assert.match(savedOwner, /^[0-9a-f]{32}$/);
    assert.equal(owner.type, "hidden");
    const savedSession = session.value;
    assert.equal(savedSession.split(":")[0], savedOwner);
    assert.notEqual(savedSession.split(":")[1], savedOwner);
    node.onConfigure({});
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(owner.value, savedOwner);
    assert.equal(session.value, savedSession);
    node.widgets[0].value = true;
    node.widgets[0].callback();
    assert.equal(session.value.split(":")[0], savedOwner);
    assert.notEqual(session.value.split(":")[1], savedOwner);
    node.onRemoved();
});

// Metadata from a previously migrated workflow must not recreate UI notices.




test("connected session hints and runtime confirmation preserve independent local owners", async () => {
    const registered = [];
    let random = 0;
    const graph = { _nodes: [], links: {}, getNodeById(id) { return this._nodes.find(n => n.id === id); } };
    const listeners = new Map();
    const emit = (type, detail) => { for (const fn of listeners.get(type) || []) fn({ type, detail }); };
    const app = { graph, registerExtension: e => registered.push(e),
        graphToPrompt: () => ({ workflow: {}, output: {} }) };
    const api = { fetchApi: async () => ({ ok: true, json: async () => ({ sessions: [] }) }),
        queuePrompt: async (_, prompt) => ({ prompt_id: prompt.id }),
        addEventListener(type, fn) { if (!listeners.has(type)) listeners.set(type, new Set()); listeners.get(type).add(fn); },
        removeEventListener(type, fn) { listeners.get(type)?.delete(fn); } };
    loadUI({ app, api,
        crypto: { getRandomValues: a => { a.fill(++random); return a; } }, console, setTimeout });
    const ext = registered.find(e => e.name === "LLMClient.Sessions");
    const make = (id, memory) => {
        const node = { id, comfyClass: "LLMGenerate", graph, inputs: [{ name: "session", link: null }],
            outputs: [{ name: "session" }], widgets: [{ name: "memory", value: memory },
                { name: "sessions", value: `${String(id).repeat(32)}:${String(id + 3).repeat(32)}` }],
            setDirtyCanvas() {}, addWidget(type, name, value, callback, options) {
                const w = { type, name, value, callback, options }; this.widgets.push(w); return w;
            } };
        graph._nodes.push(node); ext.nodeCreated(node); return node;
    };
    const a = make(1, true), b = make(2, false), c = make(3, false);
    await new Promise(resolve => setTimeout(resolve, 10));
    const menu = n => n.widgets.find(w => w.name === "session_menu");
    const local = b.widgets[1].value;
    graph.links[1] = { origin_id: 1, origin_slot: 0 };
    graph.links[2] = { origin_id: 2, origin_slot: 0 };
    b.inputs[0].link = 1; b.onConnectionsChange(1, 0, true);
    c.inputs[0].link = 2; c.onConnectionsChange(1, 0, true);
    assert.match(menu(b).value, /Inherited: New Session \(pending, read-only\)/);
    assert.match(menu(c).value, /pending, read-only/);
    assert.equal(menu(b).onPointerDown({}), false);
    menu(b).callback("New Session");
    assert.equal(b.widgets[1].value, local);
    const submit = async id => { const prompt = app.graphToPrompt(); prompt.id = id; await api.queuePrompt(0, prompt); };
    const result = id => emit("executed", { prompt_id: id, node: "2",
        output: { llm_session: [{ version: 1, persistent: true, inherited: true, created_at: 1700000000 }] } });
    await submit("first"); emit("execution_start", { prompt_id: "first" }); result("first");
    assert.match(menu(b).value, /2023-11-14T22:13:20.000Z \(read-only\)/);
    assert.doesNotMatch(menu(b).value, /pending/);
    emit("execution_error", { prompt_id: "first" });
    assert.match(menu(b).value, /pending/);
    await submit("second"); emit("execution_start", { prompt_id: "second" }); result("second");
    assert.doesNotMatch(menu(b).value, /pending/);
    emit("execution_interrupted", { prompt_id: "second" });
    assert.match(menu(b).value, /pending/);
    await submit("stale"); emit("execution_start", { prompt_id: "stale" });
    a.widgets[1].value = `${"1".repeat(32)}:${"a".repeat(32)}`;
    a.widgets[1].callback(a.widgets[1].value);
    result("stale");
    assert.match(menu(b).value, /pending/);
    await submit("silent"); emit("execution_start", { prompt_id: "silent" });
    a.widgets[1].value = `${"1".repeat(32)}:${"b".repeat(32)}`;
    result("silent");
    assert.match(menu(b).value, /pending/);
    await submit("edited"); emit("execution_start", { prompt_id: "edited" });
    a.widgets[0].value = false; a.widgets[0].callback();
    a.widgets[0].value = true; a.widgets[0].callback();
    result("edited");
    assert.match(menu(b).value, /pending/);
    await submit("rewired"); emit("execution_start", { prompt_id: "rewired" });
    b.inputs[0].link = null; b.onConnectionsChange(1, 0, false);
    b.inputs[0].link = 1; b.onConnectionsChange(1, 0, true);
    result("rewired");
    assert.match(menu(b).value, /pending/);
    await submit("configured"); emit("execution_start", { prompt_id: "configured" });
    b.onConfigure({}); result("configured");
    assert.match(menu(b).value, /pending/);
    await new Promise(resolve => setTimeout(resolve, 10));
    a.widgets[0].value = false; a.widgets[0].callback();
    assert.match(menu(b).value, /Temporary session \(pending\)/);
    assert.match(menu(c).value, /Temporary session \(pending\)/);
    b.widgets[0].value = true; b.widgets[0].callback();
    assert.equal(menu(b).value, "New Session");
    assert.match(menu(c).value, /pending, read-only/);
    await submit("promotion"); emit("execution_start", { prompt_id: "promotion" });
    emit("executed", { prompt_id: "promotion", node: "2", output: { llm_session: [
        { version: 1, persistent: true, inherited: false, created_at: 1700000000 }] } });
    assert.equal(menu(b).value, "New Session");
    assert.equal(menu(b).onPointerDown({}), true);
    assert.equal(b.widgets[1].value, local);
    assert.equal(JSON.stringify(b.widgets.map(w => w.value)).includes("2023-11-14"), false);
    b.inputs[0].link = null; b.onConnectionsChange(1, 0, false);
    assert.equal(b.widgets[1].value, local);
    b.onRemoved(); graph._nodes = graph._nodes.filter(n => n !== b);
    graph._nodes.push(b); b.onAdded();
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(b.widgets[1].value, local);
    for (const node of [a, b, c]) node.onRemoved();
    assert.equal(listeners.get("executed").size, 0);
});

test("unknown session sources retain an editable independent fallback; reroutes resolve safely", async () => {
    const registered = [], listeners = new Map();
    let random = 0;
    const graph = { _nodes: [], links: {}, getNodeById(id) { return this._nodes.find(n => n.id === id); } };
    const app = { graph, registerExtension: e => registered.push(e),
        graphToPrompt: () => ({ workflow: {}, output: {} }) };
    const api = { fetchApi: async () => ({ ok: true, json: async () => ({ sessions: [] }) }),
        queuePrompt: async (_, prompt) => ({ prompt_id: prompt.id }),
        addEventListener(type, fn) { if (!listeners.has(type)) listeners.set(type, new Set()); listeners.get(type).add(fn); },
        removeEventListener(type, fn) { listeners.get(type)?.delete(fn); } };
    const emit = (type, detail) => { for (const fn of listeners.get(type) || []) fn({ type, detail }); };
    loadUI({ app, api, crypto: { getRandomValues: a => { a.fill(++random); return a; } }, console, setTimeout });
    const ext = registered.find(e => e.name === "LLMClient.Sessions");
    const make = (id, value) => {
        const n = { id, comfyClass: "LLMGenerate", graph, inputs: [{ name: "session", link: null }],
            outputs: [{ name: "session" }], widgets: [{ name: "memory", value: true }, { name: "sessions", value }],
            setDirtyCanvas() {}, addWidget(type, name, value, callback, options) {
                const w = { type, name, value, callback, options }; this.widgets.push(w); return w;
            } };
        graph._nodes.push(n); ext.nodeCreated(n); return n;
    };
    const a = make(1, ""), b = make(2, "");
    const unknown = { id: 3, comfyClass: "StringProducer", outputs: [{ name: "session" }] };
    const reroute = { id: 4, type: "Reroute", inputs: [{ link: 2 }], outputs: [{ name: "*" }] };
    const reroute2 = { id: 5, type: "Reroute", inputs: [{ link: 3 }], outputs: [{ name: "*" }] };
    graph._nodes.push(unknown, reroute, reroute2);
    graph.links[1] = { origin_id: 3, origin_slot: 0 };
    b.inputs[0].link = 1; b.onConnectionsChange(1, 0, true);
    await new Promise(resolve => setTimeout(resolve, 10));
    const menu = b.widgets.find(w => w.name === "session_menu");
    assert.match(b.widgets[1].value, /^[0-9a-f]{32}:[0-9a-f]{32}$/);
    assert.match(menu.value, /^Fallback: New Session \(source pending\)$/);
    assert.equal(menu.onPointerDown({}), true);
    const before = b.widgets[1].value;
    menu.callback("New Session");
    const fallback = b.widgets[1].value;
    assert.notEqual(fallback, before);
    assert.match(menu.value, /source pending/);
    b.onConfigure({});
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(b.widgets[1].value, fallback);
    graph.links[2] = { origin_id: 1, origin_slot: 0 };
    graph.links[3] = { origin_id: 4, origin_slot: 0 };
    graph.links[4] = { origin_id: 5, origin_slot: 0 };
    b.inputs[0].link = 4; b.onConnectionsChange(1, 0, true);
    assert.match(menu.value, /Inherited: New Session \(pending, read-only\)/);
    a.widgets[0].value = false; a.widgets[0].callback();
    assert.equal(menu.value, "New Session");
    const prompt = app.graphToPrompt(); prompt.id = "routed"; await api.queuePrompt(0, prompt);
    emit("execution_start", { prompt_id: "routed" });
    emit("executed", { prompt_id: "routed", node: "2", output: { llm_session: [
        { version: 1, persistent: true, inherited: true, created_at: 1700000000 }] } });
    assert.match(menu.value, /2023-11-14T22:13:20.000Z \(read-only\)/);
    assert.equal(b.widgets[1].value, fallback);
    const stale = app.graphToPrompt(); stale.id = "stale-route"; await api.queuePrompt(0, stale);
    emit("execution_start", { prompt_id: "stale-route" });
    graph.links[2] = { origin_id: 3, origin_slot: 0 };
    reroute.onConnectionsChange(1, 0, true);
    assert.match(menu.value, /^Fallback: New Session \(source pending\)$/);
    assert.equal(menu.onPointerDown({}), true);
    emit("executed", { prompt_id: "stale-route", node: "2", output: { llm_session: [
        { version: 1, persistent: true, inherited: true, created_at: 1700000000 }] } });
    assert.match(menu.value, /source pending/);
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.match(menu.value, /source pending/);
    graph.links[2] = { origin_id: 1, origin_slot: 0 };
    reroute.onConnectionsChange(1, 0, true);
    assert.equal(menu.value, "New Session");
    await new Promise(resolve => setTimeout(resolve, 10));
    const passthrough = { id: 6, comfyClass: "LLMTextPreview", graph,
        inputs: [{ name: "text", link: 5 }], outputs: [{ name: "text" }] };
    graph._nodes.push(passthrough);
    graph.links[5] = { origin_id: 5, origin_slot: 0 };
    graph.links[6] = { origin_id: 6, origin_slot: 0 };
    b.inputs[0].link = 6; b.onConnectionsChange(1, 0, true);
    a.widgets[0].value = true; a.widgets[0].callback();
    assert.match(menu.value, /Inherited: New Session \(pending, read-only\)/);
    a.widgets[0].value = false; a.widgets[0].callback();
    assert.equal(menu.value, "New Session");
    b.inputs[0].link = null; b.onConnectionsChange(1, 0, false);
    assert.equal(b.widgets[1].value, fallback);
    assert.equal(menu.value, "New Session");
    for (const n of [a, b]) n.onRemoved();
});
