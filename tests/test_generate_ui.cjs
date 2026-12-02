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
    assert.deepEqual(node.inputs.map(i => [i.name, i.link]), [["model", 2], ["system_prompt_input", 41], ["prompt_input", null]]);
    assert.equal(node.widgets[0].options.hidden, true);
    node.inputs[1].link = null; node.onConnectionsChange(1, 1, false);
    assert.equal(node.widgets[0].hidden, false);
    assert.equal(node.widgets[0].value, "system draft");
    node.inputs[2].link = 42; node.onConnectionsChange(1, 2, true);
    assert.equal(node.widgets[1].hidden, true);
    node.onConfigure({ properties: { llmclient_generate_layout: 2 } });
    assert.equal(node.inputs.length, 3);
    assert.equal(node.widgets[1].value, "user draft");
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
