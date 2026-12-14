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

test("VIDEO appends after saved sockets without changing widgets or links on repeated reload", () => {
    const ext = extensions()["LLMClient.GenerateLayout"];
    const saved = [
        { name: "model", type: "LLM_PROVIDER", link: 10 },
        { name: "image", type: "IMAGE", link: 11 },
        { name: "system_prompt_input", type: "STRING", link: null },
        { name: "prompt_input", type: "STRING", link: 12 },
        { name: "session", type: "STRING", link: 13 },
        { name: "seed", type: "INT", widget: { name: "seed" }, link: 14 },
        { name: "debug", type: "LLM_DEBUG_CONFIG", link: 15 },
    ];
    const widgets = [widget("prompt", "kept"), widget("seed", 42)];
    const node = { comfyClass: "LLMGenerate", properties: {}, widgets,
        inputs: saved.filter(i => i.name !== "seed").map(i => ({ ...i, link: null })),
        setDirtyCanvas() {},
        addInput(name, type) { this.inputs.push({ name, type, link: null }); } };
    ext.nodeCreated(node);
    for (let i = 0; i < 3; i++) {
        node.onConfigure({ inputs: saved, widgets_values_named: { prompt: "kept", seed: 42 } });
        assert.deepEqual(node.inputs.slice(0, saved.length).map(i => [i.name, i.link]),
            saved.map(i => [i.name, i.link]));
        assert.deepEqual(node.inputs.slice(saved.length).map(i => [i.name, i.type]), [["video", "VIDEO"]]);
        assert.equal(node.inputs.filter(i => i.name === "video").length, 1);
        assert.deepEqual(node.widgets.map(w => w.name), ["prompt", "seed"]);
        assert.deepEqual(node.widgets.map(w => w.value), ["kept", 42]);
    }
});

test("native configure in-place schema insertion cannot renumber a saved converted-widget prefix", () => {
    const saved = [
        { name: "model", link: 1 }, { name: "system_prompt_input", link: null },
        { name: "prompt_input", link: 2 }, { name: "session", link: null },
        { name: "debug", type: "LLM_DEBUG_CONFIG", link: null },
        { name: "seed", type: "INT", widget: { name: "seed" }, link: 3 },
    ];
    const node = { comfyClass: "LLMGenerate", widgets: [widget("seed", 47)], properties: {},
        inputs: structuredClone(saved), setDirtyCanvas() {},
        addInput(name, type) { this.inputs.push({ name, type, link: null }); },
        configure(info) {
            // Actual host configure mutates the caller's saved array before
            // the extension's onConfigure callback, using current schema order.
            const savedByName = new Map(info.inputs.map(input => [input.name, input]));
            info.inputs = this.inputs.map(input => ({ ...input, ...savedByName.get(input.name) }));
            this.inputs = info.inputs;
            this.onConfigure(info);
        } };
    extensions()["LLMClient.GenerateLayout"].nodeCreated(node);
    node.configure({ inputs: structuredClone(saved), widgets_values_named: { seed: 47 } });
    assert.deepEqual(node.inputs.slice(0, saved.length).map(i => [i.name, i.link]),
        saved.map(i => [i.name, i.link]));
    assert.equal(node.inputs[5].widget.name, "seed");
    assert.equal(node.inputs.at(-1).name, "video");
    assert.equal(node.widgets[0].value, 47);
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

test("legacy agent v5 saves moved settings and links without shifting current tools", () => {
    const ext = extensions();
    const names = ["tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool",
        "web_tool", "allow_local_web", "max_iterations"];
    const defaults = ["dynamic", "auto", true, true, false, false, 5];
    const node = { comfyClass: "LLMAgentConfig", widgets: names.map((n, i) => widget(n, defaults[i])),
        properties: {}, inputs: [], setDirtyCanvas() {},
        addWidget(type, name, value) { const w = { type, name, value }; this.widgets.push(w); return w; } };
    ext["LLMClient.WorkflowMigration"].nodeCreated(node);
    const info = { properties: { llmclient_agent_config_layout: 5 },
        widgets_values: ["system", "json", "schema", "local", 3, true,
            "static", "native", false, true, true, false, 12],
        widgets_values_named: { system_prompt: "system", output_format: "json", json_schema: "schema",
            json_enforcement: "local", json_retries: 3, include_workflow_context: true,
            tool_registration: "static", tool_mode: "native", assets_tool: false,
            inspect_workflow_tool: true, web_tool: true, allow_local_web: false, max_iterations: 12 },
        inputs: [{ name: "system_prompt", widget: { name: "system_prompt" }, link: 77 }] };
    info.widgets_values.forEach((value, i) => { if (node.widgets[i]) node.widgets[i].value = value; });
    node.onConfigure(info);
    assert.deepEqual(node.widgets.map(w => w.name), names);
    assert.deepEqual(node.widgets.map(w => w.value), ["static", "native", false, true, true, false, 12]);
    assert.equal(node.properties.llmclient_legacy_agent_config.values.json_schema, "schema");
    assert.equal(node.properties.llmclient_legacy_agent_config.values.system_prompt, "system");
    assert.equal(node.properties.llmclient_legacy_agent_config.inputs[0].link, 77);
    assert.equal(node.properties.llmclient_agent_config_layout, 6);
});

test("legacy model positional context and timeout are preserved without shifting fields", () => {
    const ext = extensions();
    const names = ["temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds"];
    const node = { comfyClass: "LLMModelConfig", widgets: names.map(n => widget(n, -1)), properties: {} };
    ext["LLMClient.ModelConfigLayout"].nodeCreated(node);
    node.onConfigure({ properties: { llmclient_model_config_layout: 4 },
        widgets_values: [0.7, 0.9, 30, 8192, 512, -1, 8, 0, true, 900], inputs: [{name:"max_context", link:44}] });
    assert.deepEqual(node.widgets.map(w => w.value), [0.7, 0.9, 30, 512, 900]);
    assert.equal(node.properties.llmclient_legacy_model_config.values.max_context, 8192);
    assert.equal(node.properties.llmclient_legacy_model_config.inputs[0].link, 44);
});

test("model config reorders required-before-optional host widgets canonically", () => {
    const ext = extensions();
    const host = ["temperature", "top_p", "top_k", "timeout_seconds", "max_output_tokens"];
    const canonical = ["temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds"];
    const node = { comfyClass: "LLMModelConfig", widgets: host.map(name => widget(name, name)), properties: {} };
    ext["LLMClient.ModelConfigLayout"].nodeCreated(node);
    assert.deepEqual(node.widgets.map(w => w.name), canonical);
    assert.equal(node.properties.llmclient_model_config_layout, 6);
});

test("context v1 migrates by name and both compaction fields hide without losing their values", () => {
    const ext = extensions();
    const names = ["max_context", "auto_compaction", "buffer", "keep_recent_tokens", "include_workflow_context"];
    const defaults = [-1, false, "15%", 2048, false];
    const node = { comfyClass: "LLMContextManagement", widgets: names.map((n,i)=>widget(n,defaults[i])),
        properties:{}, inputs:[], setDirtyCanvas() {} };
    ext["LLMClient.WorkflowMigration"].nodeCreated(node);
    const get = n => node.widgets.find(w => w.name === n);
    assert.equal(get("buffer").type, "hidden");
    assert.equal(get("buffer").hidden, true);
    assert.equal(get("buffer").options.hidden, true);
    assert.equal(get("keep_recent_tokens").type, "hidden");
    node.onConfigure({properties:{llmclient_context_layout:1},widgets_values:[4096,true,"20%",1024,true]});
    assert.deepEqual(node.widgets.map(w=>w.name),["max_context","include_workflow_context","auto_compaction","buffer","keep_recent_tokens"]);
    assert.deepEqual(node.widgets.map(w=>w.value),[4096,true,true,"20%",1024]);
    assert.equal(get("buffer").type,"text");
    get("auto_compaction").value=false; get("auto_compaction").callback();
    assert.equal(get("buffer").type,"hidden");
    assert.equal(get("keep_recent_tokens").type,"hidden");
    assert.equal(get("keep_recent_tokens").value,1024);
    assert.equal(get("buffer").value,"20%");
});

test("v5 model values migrate into each old Generate without overwriting explicit new fields", async () => {
    const ext = extensions();
    const config = { comfyClass:"LLMModelConfig", properties:{}, widgets:["temperature","top_p","top_k","max_output_tokens","timeout_seconds"].map(n=>widget(n,-1)) };
    ext["LLMClient.ModelConfigLayout"].nodeCreated(config);
    config.onConfigure({properties:{llmclient_model_config_layout:5},widgets_values:[0.7,0.9,30,512,"high",900,"auto",8,1024,false]});
    assert.deepEqual(config.widgets.map(w=>w.value),[0.7,0.9,30,512,900]);
    assert.equal(config.properties.llmclient_moved_model_settings.values.image_max_size,1024);
    const fields = {system_prompt:"",prompt:"",reasoning_effort:"default",seed:-1,control_after_generate:"randomize",image_labels:true,output_format:"text",json_schema:"",json_enforcement:"auto",json_retries:1,memory:false,sessions:""};
    const make = named => {
        const node = { comfyClass:"LLMGenerate",properties:{},widgets:Object.entries(fields).map(([n,v])=>widget(n,v)),inputs:[{name:"model_config",link:1},{name:"image",link:null}],graph:{links:{1:{origin_id:2}},getNodeById:()=>config},setDirtyCanvas(){} };
        ext["LLMClient.GenerateLayout"].nodeCreated(node);
        node.onConfigure({properties:{llmclient_generate_layout:1},widgets_values:["sys","user","json","schema","local",3,7,"fixed",true,"saved"],widgets_values_named:named});
        return node;
    };
    const a=make({}), b=make({reasoning_effort:"low",image_labels:true});
    await new Promise(resolve=>setTimeout(resolve,10));
    const get=(n,k)=>n.widgets.find(w=>w.name===k);
    assert.equal(get(a,"reasoning_effort").value,"high");
    assert.equal(get(a,"image_labels").value,false);
    assert.equal(get(a,"seed").value,7);
    assert.equal(get(a,"output_format").value,"json");
    assert.equal(get(a,"sessions").value,"saved");
    assert.equal(get(b,"reasoning_effort").value,"low");
    assert.equal(get(b,"image_labels").value,true);
    assert.equal(get(a,"image_labels").type,"hidden");
    a.inputs[1].link=44; a.onConnectionsChange(1,1,true);
    assert.equal(get(a,"image_labels").type,"text");
    a.inputs[1].link=null; a.onConnectionsChange(1,1,false);
    assert.equal(get(a,"image_labels").type,"hidden");
    assert.equal(get(a,"image_labels").value,false);
});

test("linked legacy widget makes positional data ambiguous and retains it without reinterpretation", () => {
    const ext = extensions();
    const names = ["tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool",
        "web_tool", "allow_local_web", "max_iterations"];
    const defaults = ["dynamic", "auto", true, false, false, false, 5];
    const node = { comfyClass: "LLMAgentConfig",
        widgets: names.map((name, i) => widget(name, defaults[i])), properties: {} };
    ext["LLMClient.WorkflowMigration"].nodeCreated(node);
    const raw = ["system", "json", "schema", "local", 3, true,
        "static", "native", false, true, true, false, 12];
    const input = { name: "system_prompt", widget: { name: "system_prompt" }, link: 41 };
    raw.forEach((value, i) => { if (node.widgets[i]) node.widgets[i].value = value; });
    node.onConfigure({ properties: { llmclient_agent_config_layout: 5 },
        widgets_values: raw, inputs: [input] });
    assert.deepEqual(node.widgets.map(w => w.value), defaults);
    assert.deepEqual(node.properties.llmclient_legacy_agent_config.widgets_values, raw);
    assert.deepEqual(node.properties.llmclient_legacy_agent_config.inputs, [input]);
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

test("Generate session requests isolate owners while reload and separate tabs retain identity", async () => {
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
            widgets: [{ name: "memory", value: true }, { name: "sessions", value: saved }],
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
    assert.equal(first.widgets.find(w => w.name === "session_menu").options.values.length, 3);
    first.onConfigure({});
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(first.widgets[1].value, saved);
    const duplicate = make(graph);
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.notEqual(duplicate.widgets[1].value.split(":")[0], owner);
    assert.equal(first.widgets[1].value, saved);
    assert.ok(requests.every(request => request.kind === "generate"));
    first.onRemoved(); secondTab.onRemoved(); duplicate.onRemoved();
});

test("distinct native workflow tabs fork copied owners and notify the change tracker", async () => {
    const registered = [], calls = [];
    let random = 0;
    const owner = "a".repeat(32), id = owner + ":" + "b".repeat(32);
    const snapshot = { nodes: [{ type: "LLMGenerate", widgets_values_named: { sessions: id } }] };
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
            widgets: [{ name: "memory", value: true }, { name: "sessions", value: id }],
            setDirtyCanvas() {}, addWidget(type, name, value, callback, options) {
                const w = { type, name, value, callback, options }; this.widgets.push(w); return w;
            }, addCustomWidget(w) { this.widgets.push(w); } };
        graph._nodes.push(node); ext.nodeCreated(node); return node;
    }
    const node = make();
    await new Promise(resolve => setTimeout(resolve, 10));
    const forked = node.widgets[1].value;
    assert.notEqual(forked.split(":")[0], owner);
    assert.deepEqual(calls, ["before", "after"]);
    // Reloading the copy uses its own persisted reference and does not fork again.
    copy.activeState = { nodes: [{ type: "LLMGenerate", widgets_values_named: { sessions: forked } }] };
    node.onConfigure({});
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(node.widgets[1].value, forked);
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

// Metadata from a previously migrated workflow must not recreate UI notices.
for (const [comfyClass, extension, marker, version, legacyKey, names] of [
    ["LLMModelConfig", "LLMClient.ModelConfigLayout", "llmclient_model_config_layout", 6,
        "llmclient_legacy_model_config", ["temperature", "max_output_tokens"]],
    ["LLMContextManagement", "LLMClient.WorkflowMigration", "llmclient_context_layout", 2,
        "llmclient_legacy_context", ["max_context", "auto_compaction", "keep_recent_tokens"]],
    ["LLMAgentConfig", "LLMClient.WorkflowMigration", "llmclient_agent_config_layout", 6,
        "llmclient_legacy_agent_config", ["tool_registration", "tool_mode"]],
    ["LLMChat", "LLMClient.WorkflowMigration", "llmclient_chat_layout", 3,
        "llmclient_legacy_target_model", ["prompt", "system_prompt"]],
]) test(`${comfyClass} reopens migrated metadata without adding notice widgets`, () => {
    const ext = extensions();
    const legacy = comfyClass === "LLMChat" ? "old preference" : { values: { old: 42 } };
    const info = { properties: { [marker]: version, [legacyKey]: legacy } };
    const node = { comfyClass, widgets: names.map(name => widget(name, false)),
        properties: {}, inputs: [], setDirtyCanvas() {},
        addWidget() { assert.fail("Migration must not inject widgets"); } };
    ext[extension].nodeCreated(node);
    node.properties = structuredClone(info.properties);
    node.onConfigure(info);
    node.onConfigure(info);
    assert.deepEqual(node.widgets.map(w => w.name), names);
    assert.deepEqual(node.properties[legacyKey], legacy);
    assert.equal(node.properties[marker], version);
});

test("Generate restores explicit prompt sockets and keeps connected legacy slots and drafts", () => {
    const ext = extensions();
    const node = { comfyClass: "LLMGenerate", properties: {},
        widgets: [widget("system_prompt", "system draft"), widget("prompt", "user draft")],
        inputs: [{ name: "model", link: 2 }, { name: "system_prompt", widget: { name: "system_prompt" }, link: 41 }],
        addInput(name, type, options) { this.inputs.push({ name, type, link: null, ...options }); },
        setDirtyCanvas() {} };
    ext["LLMClient.ConnectedText"].nodeCreated(node);
    ext["LLMClient.GenerateLayout"].nodeCreated(node);
    assert.deepEqual(node.inputs.map(i => [i.name, i.link]), [["model", 2], ["system_prompt_input", 41], ["prompt_input", null], ["session", null], ["debug", null], ["video", null]]);
    assert.equal(node.widgets[0].options.hidden, true);
    node.inputs[1].link = null; node.onConnectionsChange(1, 1, false);
    assert.equal(node.widgets[0].hidden, false);
    assert.equal(node.widgets[0].value, "system draft");
    node.inputs[2].link = 42; node.onConnectionsChange(1, 2, true);
    assert.equal(node.widgets[1].hidden, true);
    node.onConfigure({ properties: { llmclient_generate_layout: 2 } });
    assert.equal(node.inputs.length, 6);
    assert.equal(node.widgets[1].value, "user draft");
});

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

test("Generate appends missing session socket without shifting restored links", () => {
    const ext = extensions();
    const node = { comfyClass: "LLMGenerate", properties: {}, widgets: [],
        inputs: [{ name: "model_config", link: 7 }, { name: "prompt_input", link: 9 }],
        addInput(name, type, options) { this.inputs.push({ name, type, ...options }); }, setDirtyCanvas() {} };
    ext["LLMClient.GenerateLayout"].nodeCreated(node);
    node.onConfigure({ properties: { llmclient_generate_layout: 2 } });
    assert.deepEqual(node.inputs.slice(0, 2).map(i => i.link), [7, 9]);
    assert.equal(node.inputs.filter(i => i.name === "session").length, 1);
    assert.equal(node.inputs.find(i => i.name === "session").type, "STRING");
    assert.equal(node.inputs.at(-2).type, "LLM_DEBUG_CONFIG");
    assert.equal(node.inputs.at(-1).type, "VIDEO");
});

test("legacy saved widget input slots precede debug even if native schema inserted it earlier", () => {
    const ext = extensions();
    // Literal input slots from installed compact-debug-before-reproduction.json.
    const savedInputs = [
        { localized_name: "model", name: "model", type: "LLM_PROVIDER", link: null },
        { localized_name: "model_config", name: "model_config", shape: 7, type: "LLM_MODEL_CONFIG", link: null },
        { localized_name: "agent_config", name: "agent_config", shape: 7, type: "LLM_AGENT_CONFIG", link: null },
        { localized_name: "context_management", name: "context_management", shape: 7, type: "LLM_CONTEXT_MANAGEMENT", link: null },
        { localized_name: "image", name: "image", shape: 7, type: "IMAGE", link: null },
        { localized_name: "files", name: "files", shape: 7, type: "LLM_DOCUMENTS", link: null },
        { localized_name: "system_prompt", name: "system_prompt_input", shape: 7, type: "STRING", link: null },
        { localized_name: "prompt", name: "prompt_input", shape: 7, type: "STRING", link: null },
        { localized_name: "session", name: "session", shape: 7, type: "STRING", link: null },
        { localized_name: "system_prompt", name: "system_prompt", type: "STRING", widget: { name: "system_prompt" }, link: null },
        { localized_name: "prompt", name: "prompt", type: "STRING", widget: { name: "prompt" }, link: null },
        { localized_name: "reasoning_effort", name: "reasoning_effort", type: "STRING", widget: { name: "reasoning_effort" }, link: null },
        { localized_name: "seed", name: "seed", type: "INT", widget: { name: "seed" }, link: null },
        { localized_name: "image_labels", name: "image_labels", type: "BOOLEAN", widget: { name: "image_labels" }, link: null },
        { localized_name: "output_format", name: "output_format", type: "COMBO", widget: { name: "output_format" }, link: null },
        { localized_name: "json_schema", name: "json_schema", type: "STRING", widget: { name: "json_schema" }, link: null },
        { localized_name: "json_enforcement", name: "json_enforcement", type: "COMBO", widget: { name: "json_enforcement" }, link: null },
        { localized_name: "json_retries", name: "json_retries", type: "INT", widget: { name: "json_retries" }, link: null },
        { localized_name: "memory", name: "memory", type: "BOOLEAN", widget: { name: "memory" }, link: null },
        { localized_name: "sessions", name: "sessions", type: "STRING", widget: { name: "sessions" }, link: null },
        { localized_name: "live_stats", name: "live_stats", shape: 7, type: "BOOLEAN", widget: { name: "live_stats" }, link: null },
        { localized_name: "console_logs", name: "console_logs", shape: 7, type: "BOOLEAN", widget: { name: "console_logs" }, link: null },
    ];
    // Exercise linked positions as well as the captured unlinked structure.
    savedInputs[1].link = 41;
    savedInputs[15].link = 77;
    const canonical = savedInputs.slice(0, 9).map(input => input.name);
    const node = { comfyClass: "LLMGenerate", properties: {}, widgets: [],
        inputs: [...canonical.map(name => ({ name, link: null })), { name: "debug", type: "LLM_DEBUG_CONFIG", link: null }],
        outputs: [{ name: "response", links: [92] }],
        addInput(name, type) { this.inputs.push({ name, type, link: null }); }, setDirtyCanvas() {},
        onConfigure(info) {
            // Model a host that merges saved widget slots after current schema sockets.
            for (const input of info.inputs) if (!this.inputs.some(item => item.name === input.name &&
                item.widget?.name === input.widget?.name)) this.inputs.push(structuredClone(input));
        } };
    ext["LLMClient.GenerateLayout"].nodeCreated(node);
    node.onConfigure({ properties: { llmclient_generate_layout: 3 }, inputs: savedInputs });
    assert.deepEqual(node.inputs.slice(0, savedInputs.length).map(input => [input.name, input.link]),
        savedInputs.map(input => [input.name, input.link]));
    assert.deepEqual(node.inputs.slice(-2).map(input => input.name), ["debug", "video"]);
    assert.deepEqual(node.outputs[0].links, [92]);
    node.onConfigure({ properties: { llmclient_generate_layout: 4 }, inputs: structuredClone(node.inputs) });
    assert.equal(node.inputs.filter(input => input.name === "debug").length, 1);
    assert.equal(node.inputs.findIndex(input => input.link === 77), canonical.length + 6);
});

test("Generate orders image labels before memory and restores optional-last v2 values", () => {
    const ext = extensions();
    const names = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions", "image_labels", "session_menu"];
    const values = ["sys", "user", "high", 77, "fixed", "json", "schema", "local", 2, true, "saved", false];
    const node = { comfyClass: "LLMGenerate", properties: {}, widgets: names.map(name => widget(name, null)),
        inputs: [{ name: "image", link: 1 }], setDirtyCanvas() {} };
    ext["LLMClient.GenerateLayout"].nodeCreated(node);
    node.onConfigure({ properties: { llmclient_generate_layout: 2 }, widgets_values: values });
    const get = name => node.widgets.find(w => w.name === name);
    for (let i = 0; i < values.length; i++) assert.equal(get(names[i]).value, values[i]);
    assert.ok(node.widgets.indexOf(get("image_labels")) < node.widgets.indexOf(get("memory")));
    assert.equal(node.widgets.at(-1).name, "session_menu");
    assert.equal(get("image_labels").options.hidden, false);
    node.inputs[0].link = null; node.onConnectionsChange(1, 0, false);
    assert.equal(get("image_labels").hidden, true);
    assert.equal(get("image_labels").options.hidden, true);
});

test("removed cache policies do not shift Generate values, links or subsequent reloads", () => {
    const ext = extensions();
    const canonical = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
        "image_labels", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions"];
    const data = ["sys", "draft", "high", 77, "fixed", false, "json", "schema", "local", 2, true, "saved"];
    const defaults = ["", "", "default", -1, "randomize", true, "text", "", "auto", 1, false, ""];
    const make = () => {
        const node = { comfyClass: "LLMGenerate", properties: {},
            widgets: canonical.map((name, i) => widget(name, defaults[i])).concat({ name: "session_menu", value: "menu", serialize: false }),
            inputs: [{ name: "image", link: 7 }, { name: "json_schema", widget: { name: "json_schema" }, link: 42 }],
            setDirtyCanvas() {} };
        ext["LLMClient.GenerateLayout"].nodeCreated(node);
        return node;
    };
    const read = node => canonical.map(name => node.widgets.find(w => w.name === name).value);
    for (const policy of ["prefer", "require", "disabled"]) for (const alternate of [false, true]) {
        for (const converted of [false, true]) for (const named of [false, true]) {
            const node = make();
            let names = alternate ? [...canonical.filter(n => n !== "image_labels"), "image_labels"] : canonical;
            if (converted) names = names.filter(n => n !== "json_schema");
            const positional = names.map(n => data[canonical.indexOf(n)]);
            const info = { properties: { llmclient_generate_layout: 2 }, inputs: structuredClone(node.inputs),
                widgets_values: [...positional, policy] };
            if (named) info.widgets_values_named = { cache_policy: policy, json_schema: "schema" };
            // Simulate the host's positional restore before the extension hook.
            info.widgets_values.forEach((v, i) => { if (node.widgets[i]) node.widgets[i].value = v; });
            node.onConfigure(info);
            const expected = [...data];
            if (converted && !named) expected[7] = node.widgets.find(w => w.name === "json_schema").value;
            assert.deepEqual(read(node), expected, `${policy} alternate=${alternate} converted=${converted} named=${named}`);
            assert.deepEqual(node.inputs.map(i => i.link), [7, 42]);
            assert.equal(node.widgets.find(w => w.name === "session_menu").serialize, false);
            for (let i = 0; i < 2; i++) {
                const saved = { properties: structuredClone(node.properties), inputs: structuredClone(node.inputs),
                    widgets_values: read(node) };
                const reopened = make();
                saved.widgets_values.forEach((v, index) => { reopened.widgets[index].value = v; });
                reopened.onConfigure(saved);
                assert.deepEqual(read(reopened), expected);
                assert.deepEqual(reopened.inputs.map(input => input.link), [7, 42]);
            }
        }
    }
    for (const policy of ["prefer", "require", "disabled"]) {
        for (const key of ["widgets_values", "widgets_values_named"]) {
            const node = make();
            const named = Object.fromEntries(canonical.map((name, i) => [name, data[i]]));
            node.onConfigure({ properties: { llmclient_generate_layout: 2 },
                [key]: { ...named, cache_policy: policy } });
            assert.deepEqual(read(node), data);
            assert.deepEqual(node.inputs.map(input => input.link), [7, 42]);
        }
    }
});

test("v2 Generate identifies both layouts with early and multiple converted widgets", () => {
    const ext = extensions();
    const order = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
        "image_labels", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions"];
    const defaults = ["", "", "default", -1, "randomize", true, "text", "", "auto", 1, false, ""];
    const original = ["system", "draft", "high", 77, "fixed", false, "json", "schema", "local", 2, true, "saved"];
    const get = node => Object.fromEntries(node.widgets.map(w => [w.name, w.value]));
    const make = linked => {
        const node = { comfyClass: "LLMGenerate", properties: {},
            widgets: order.map((name, i) => widget(name, defaults[i])),
            inputs: linked.map((name, i) => ({ name, widget: { name }, link: 40 + i })),
            setDirtyCanvas() {} };
        ext["LLMClient.GenerateLayout"].nodeCreated(node);
        return node;
    };
    for (const linked of [["system_prompt"], ["prompt"], ["reasoning_effort"], ["seed"],
        ["control_after_generate"], ["image_labels"], ["system_prompt", "reasoning_effort", "seed"],
        ["prompt", "control_after_generate", "image_labels"]]) {
        for (const alternate of [false, true]) for (const omitted of [false, true]) {
            for (const policy of ["prefer", "require", "disabled"]) {
                const layout = alternate ? [...order.filter(n => n !== "image_labels"), "image_labels"] : order;
                const fields = omitted ? layout.filter(n => !linked.includes(n)) : layout;
                const raw = fields.map(n => original[order.indexOf(n)]).concat(policy);
                const node = make(linked);
                const links = node.inputs.map(input => input.link);
                const named = { ...Object.fromEntries(linked.map(name =>
                    [name, original[order.indexOf(name)]])), prompt: "named override" };
                const info = { properties: { llmclient_generate_layout: 2 },
                    inputs: linked.map((name, i) => ({ name, widget: { name }, link: 40 + i })),
                    widgets_values: raw, widgets_values_named: named };
                raw.forEach((value, i) => { if (node.widgets[i]) node.widgets[i].value = value; });
                node.onConfigure(info);
                const expected = Object.fromEntries(order.map((name, i) => [name, original[i]]));
                expected.prompt = "named override";
                assert.deepEqual(get(node), expected, JSON.stringify({ linked, alternate, omitted, policy }));
                assert.deepEqual(node.inputs.map(input => input.link), links);
                let saved = node;
                for (let i = 0; i < 2; i++) {
                    const reopened = make(linked);
                    const snapshot = { properties: structuredClone(saved.properties),
                        inputs: structuredClone(saved.inputs), widgets_values: order.map(name => get(saved)[name]) };
                    snapshot.widgets_values.forEach((value, j) => { reopened.widgets[j].value = value; });
                    reopened.onConfigure(snapshot);
                    assert.deepEqual(get(reopened), expected);
                    assert.deepEqual(reopened.inputs.map(input => input.link), links);
                    saved = reopened;
                }
            }
        }
    }
});

test("malformed or genuinely ambiguous positional values are retained without guessing", () => {
    const ext = extensions();
    const names = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
        "image_labels", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions"];
    const defaults = ["", "", "default", -1, "randomize", true, "text", "", "auto", 1, false, ""];
    for (const raw of [["bad", 1], ["sys", "prompt", "high", 7, "fixed", true,
        "json", "schema", "local", 2, true, "prefer"]]) {
        const node = { comfyClass: "LLMGenerate", properties: {},
            widgets: names.map((name, i) => widget(name, defaults[i])),
            inputs: [{ name: "sessions", widget: { name: "sessions" }, link: 91 }], setDirtyCanvas() {} };
        ext["LLMClient.GenerateLayout"].nodeCreated(node);
        raw.forEach((value, i) => { if (node.widgets[i]) node.widgets[i].value = value; });
        node.onConfigure({ properties: { llmclient_generate_layout: 2 }, widgets_values: raw,
            widgets_values_named: { prompt: "authoritative" }, inputs: structuredClone(node.inputs) });
        assert.equal(node.widgets.find(w => w.name === "prompt").value, "authoritative");
        assert.deepEqual(node.properties.llmclient_legacy_generate_layout.widgets_values, raw);
        assert.equal(node.inputs[0].link, 91);
        if (raw.length > 2) assert.equal(node.widgets.find(w => w.name === "sessions").value, "");
        else assert.equal(node.widgets.find(w => w.name === "seed").value, -1);
    }
});

test("full converted-widget positional placeholders do not shift following widgets", () => {
    const ext = extensions();
    const names = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
        "image_labels", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions"];
    const defaults = ["", "", "default", -1, "randomize", true, "text", "", "auto", 1, false, ""];
    const raw = ["sys", "draft", null, 7, "fixed", false, "json", "schema", "local", 2, true, "saved", "require"];
    const node = { comfyClass: "LLMGenerate", properties: {},
        widgets: names.map((name, i) => widget(name, defaults[i])),
        inputs: [{ name: "reasoning_effort", widget: { name: "reasoning_effort" }, link: 42 }], setDirtyCanvas() {} };
    ext["LLMClient.GenerateLayout"].nodeCreated(node);
    raw.forEach((value, i) => { if (node.widgets[i]) node.widgets[i].value = value; });
    node.onConfigure({ properties: { llmclient_generate_layout: 2 }, widgets_values: raw, inputs: node.inputs });
    assert.deepEqual(node.widgets.map(w => w.value), ["sys", "draft", "default", 7, "fixed", false,
        "json", "schema", "local", 2, true, "saved"]);
    assert.equal(node.inputs[0].link, 42);
});

test("live stats migrates old controls by name and position across native lifecycle copies", () => {
    const ext = extensions();
    const names = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
        "image_labels", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions"];
    const defaults = ["", "", "default", -1, "randomize", true, "text", "", "auto", 1, false, ""];
    const values = ["sys", "draft", "high", 7, "fixed", false, "json", "schema", "local", 2, true, "saved"];
    const make = () => {
        const node = { comfyClass: "LLMGenerate", properties: {}, inputs: [],
            widgets: [...names.map((n, i) => widget(n, defaults[i])), widget("live_stats", true)], setDirtyCanvas() {} };
        ext["LLMClient.GenerateLayout"].nodeCreated(node);
        return node;
    };
    const original = make(), get = (node, name) => node.widgets.find(w => w.name === name);
    const raw = [...values, "prefer"];
    raw.forEach((v, i) => { if (original.widgets[i]) original.widgets[i].value = v; });
    original.onConfigure({ properties: { llmclient_generate_layout: 2 }, widgets_values: raw });
    assert.equal(get(original, "live_stats").value, true);
    assert.equal(get(original, "live_stats").options.off, "OFF");
    get(original, "live_stats").value = false;
    const snapshot = { properties: structuredClone(original.properties),
        widgets_values: original.widgets.map(w => w.value) };
    original.onSerialize(snapshot);
    assert.equal(snapshot.widgets_values_named.live_stats, false);
    for (const mode of ["reload", "duplicate", "paste", "undo", "redo"]) {
        const copy = make();
        snapshot.widgets_values.forEach((value, i) => { copy.widgets[i].value = value; });
        copy.onConfigure(structuredClone(snapshot));
        assert.equal(get(copy, "live_stats").value, false, mode);
        assert.equal(get(copy, "console_logs"), undefined, mode);
        assert.deepEqual(names.map(name => get(copy, name).value), values, mode);
        assert.ok(!copy.inputs.some(input => ["live_stats", "console_logs"].includes(input.name)));
    }
    for (const named of [false, true]) {
        const copy = make();
        const old = [...values, false, true];
        old.forEach((value, i) => { if (copy.widgets[i]) copy.widgets[i].value = value; });
        copy.onConfigure({ properties: { llmclient_generate_layout: 3 }, widgets_values: old,
            widgets_values_named: named ? { live_stats: true, console_logs: false } : {} });
        assert.equal(get(copy, "live_stats").value, named);
        assert.deepEqual(names.map(name => get(copy, name).value), values);
        const saved = { widgets_values_named: { console_logs: true } };
        copy.onSerialize(saved);
        assert.equal(Object.hasOwn(saved.widgets_values_named, "console_logs"), false);
    }
});
