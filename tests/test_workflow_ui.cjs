const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const loadUI = require("./ui_modules.cjs");
const extensions = [];
loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, console, setTimeout });
const migration = extensions.find(e => e.name === "LLMClient.WorkflowMigration");
const layout = extensions.find(e => e.name === "LLMClient.AgentWebAccess");
const names = ["tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool",
    "web_tool", "allow_local_web", "max_iterations"];
const defaults = ["dynamic", "auto", true, false, false, false, 5];
function createAgent() {
    const widgets = names.map((name, i) => ({ name, value: defaults[i], type: "text",
        computeSize: () => [100, 20] }));
    const node = { comfyClass: "LLMAgentConfig", widgets, properties: {}, inputs: [],
        size: [300, 200], setSize(size) { this.size = size; }, setDirtyCanvas() {},
        addWidget(type, name, value) { const w = { type, name, value }; widgets.push(w); return w; } };
    migration.nodeCreated(node); layout.nodeCreated(node);
    return node;
}
function load(node, info) {
    if (Array.isArray(info.widgets_values)) info.widgets_values.forEach((value, i) => {
        if (node.widgets[i]) node.widgets[i].value = value;
    });
    node.properties = { ...info.properties };
    node.onConfigure(info);
}
function fixture(name) {
    const graph = JSON.parse(fs.readFileSync(`tests/fixtures/${name}.json`, "utf8"));
    const info = graph.nodes.find(n => n.type === "LLMAgentConfig");
    const node = createAgent();
    node.inputs = structuredClone(info.inputs);
    node.outputs = structuredClone(info.outputs);
    load(node, info);
    return { graph, info, node };
}
function values(node) { return Object.fromEntries(node.widgets.map(w => [w.name, w.value])); }

test("Debug Config append-only interval preserves legacy positional and named lifecycle saves", () => {
    const names = ["console_logs", "log_level", "request_diagnostics", "cache_diagnostics",
        "performance_profiling", "effective_prompt_trace", "live_stats_interval"];
    const defaults = [true, "INFO", false, false, false, false, 1];
    const create = () => {
        const node = { comfyClass: "LLMDebugConfig",
            widgets: names.map((name, i) => ({ name, value: defaults[i] })),
            inputs: [{ name: "console_logs", link: 42 }], outputs: [{ name: "debug", type: "LLM_DEBUG_CONFIG" }] };
        migration.nodeCreated(node);
        return node;
    };
    const legacy = [false, "DEBUG", true, false, true, false], old = create();
    load(old, { widgets_values: legacy });
    assert.deepEqual(old.widgets.map(w => w.value), [...legacy, 1]);
    // Reconfiguration on an existing node must reset a missing field to its
    // schema default, not retain a previous workflow's custom value.
    old.widgets.at(-1).value = 5;
    load(old, { widgets_values: legacy });
    assert.equal(old.widgets.at(-1).value, 1);
    const custom = create();
    load(custom, { widgets_values: [...legacy, 2], widgets_values_named: { live_stats_interval: 0.5 } });
    assert.equal(custom.widgets.at(-1).value, 0.5);
    const saved = { widgets_values: custom.widgets.map(w => w.value) };
    custom.onSerialize(saved);
    for (const operation of ["reload", "paste", "duplicate", "undo", "redo"]) {
        const copy = create();
        load(copy, structuredClone(saved));
        assert.deepEqual(values(copy), values(custom), operation);
        assert.deepEqual(copy.inputs, custom.inputs);
        assert.deepEqual(copy.outputs, custom.outputs);
    }
    const named = create();
    load(named, { widgets_values: { console_logs: false, live_stats_interval: 10 } });
    assert.equal(values(named).console_logs, false);
    assert.equal(values(named).live_stats_interval, 10);
});

test("Debug Config hides dependent diagnostics while console logs is off and restores them", () => {
    const names = ["console_logs", "log_level", "request_diagnostics", "cache_diagnostics",
        "performance_profiling", "effective_prompt_trace", "live_stats_interval"];
    const defaults = [true, "INFO", false, false, false, false, 1];
    const dependent = names.slice(1, 6);
    const create = () => {
        const node = { comfyClass: "LLMDebugConfig",
            widgets: names.map((name, i) => ({ name, value: defaults[i],
                type: name === "log_level" ? "combo" : "check",
                element: { style: { display: "" } }, computeSize: () => [120, 20] })),
            inputs: [], outputs: [{ name: "debug", type: "LLM_DEBUG_CONFIG" }],
            size: [320, 240], setSize(size) { this.size = size; }, setDirtyCanvas() {} };
        migration.nodeCreated(node);
        return node;
    };
    const node = create();
    const get = n => node.widgets.find(w => w.name === n);
    assert.ok(dependent.every(name => get(name).type !== "hidden"), "console logs on keeps rows visible");
    get("console_logs").value = false;
    get("console_logs").callback();
    for (const name of dependent) {
        assert.equal(get(name).type, "hidden", name);
        assert.equal(get(name).hidden, true, name);
        assert.equal(get(name).options.hidden, true, name);
        assert.equal(get(name).element.style.display, "none", name);
        assert.deepEqual(get(name).computeSize(120), [0, -4], name);
    }
    assert.deepEqual(node.widgets.map(w => w.value), [false, "INFO", false, false, false, false, 1],
        "hidden rows keep their values");
    assert.notEqual(get("live_stats_interval").type, "hidden", "the interval is independent");
    assert.equal(node.size[1], 240 - dependent.length * 24, "the node shrinks by the hidden rows");
    get("console_logs").value = true;
    get("console_logs").callback();
    for (const name of dependent) {
        assert.notEqual(get(name).type, "hidden", name);
        assert.equal(get(name).element.style.display, "", name);
    }
    assert.equal(node.size[1], 240);
    // A linked dependent row stays hidden even while console logs is on.
    const linked = create();
    linked.inputs.push({ name: "cache_diagnostics", widget: { name: "cache_diagnostics" }, link: 9 });
    const getL = n => linked.widgets.find(w => w.name === n);
    getL("console_logs").value = false; getL("console_logs").callback();
    getL("console_logs").value = true; getL("console_logs").callback();
    assert.equal(getL("cache_diagnostics").type, "hidden");
    assert.notEqual(getL("request_diagnostics").type, "hidden");
    // A saved workflow with console logs off loads hidden without losing values.
    const loaded = create();
    loaded.onConfigure({ widgets_values: [false, "DEBUG", true, true, true, true, 2] });
    const getLoaded = n => loaded.widgets.find(w => w.name === n);
    for (const name of dependent) assert.equal(getLoaded(name).type, "hidden", name);
    assert.deepEqual(loaded.widgets.map(w => w.value), [false, "DEBUG", true, true, true, true, 2]);
    assert.equal(loaded.size[1], 240 - dependent.length * 24);
    const info = {};
    loaded.onSerialize(info);
    assert.equal(info.widgets_values_named.effective_prompt_trace, true,
        "hidden rows still serialize their saved values");
});

test("Agent exposes only seven ordered tool controls, with local web following web", () => {
    const node = createAgent();
    assert.deepEqual(node.widgets.map(w => w.name), names);
    const web = node.widgets.find(w => w.name === "web_tool");
    const local = node.widgets.find(w => w.name === "allow_local_web");
    assert.equal(local.type, "hidden");
    web.value = true; web.callback();
    assert.equal(local.type, "text");
    assert.equal(node.size[1], 224);
    web.value = false; web.callback();
    assert.equal(node.size[1], 200);
});

for (const [file, system, mode, max, context] of [
    ["agent_pre_awareness", "Pre-awareness system prompt", "json", 9, undefined],
    ["agent_layout_v2", "V2 system prompt", "native", 13, true],
    ["agent_initial_context", "Initial context system prompt", "native", 13, undefined],
]) test(`${file} preserves moved fields and links through migration and reopen`, () => {
    const { graph, info, node } = fixture(file);
    assert.deepEqual(node.widgets.map(w => w.name), names);
    const legacy = node.properties.llmclient_legacy_agent_config;
    assert.equal(legacy.values.system_prompt, system);
    assert.equal(legacy.values.output_format, "json");
    assert.equal(legacy.values.include_workflow_context, context);
    assert.equal(values(node).tool_mode, mode);
    assert.equal(values(node).max_iterations, max);
    assert.deepEqual(node.inputs, info.inputs);
    assert.deepEqual(graph.links[0], [1, 1, 0, 2, 0, "LLM_RAG_CONFIG"]);
    assert.equal(node.properties.llmclient_agent_config_layout, 6);
    const reopened = createAgent();
    reopened.inputs = structuredClone(node.inputs);
    const saved = node.widgets.filter(w => w.serialize !== false);
    load(reopened, { properties: structuredClone(node.properties), widgets_values: saved.map(w => w.value) });
    assert.deepEqual(reopened.widgets.map(w => w.name), names);
    assert.deepEqual(reopened.widgets.map(w => w.value), saved.map(w => w.value));
    assert.deepEqual(reopened.properties.llmclient_legacy_agent_config, legacy);
    assert.deepEqual(reopened.inputs, info.inputs);
});

test("v4 legacy key list stays metadata, explicit false named values override positional", () => {
    const node = createAgent();
    load(node, { properties: { llmclient_agent_config_layout: 4 },
        widgets_values: ["system", "json", "answer,seed", true, "static", "native", true, true, true, true, 12],
        widgets_values_named: { web_tool: false, inspect_workflow_tool: false } });
    assert.equal(values(node).web_tool, false);
    assert.equal(values(node).inspect_workflow_tool, false);
    assert.equal(values(node).tool_registration, "static");
    assert.equal(node.properties.llmclient_legacy_agent_config.values.legacy_json_keys, "answer,seed");
    assert.equal(node.properties.llmclient_legacy_agent_config.values.include_workflow_context, true);
    assert.equal(node.widgets.find(w => w.name === "allow_local_web").type, "hidden");
});

test("unknown future Agent layout is not reinterpreted and raw data survives", () => {
    const node = createAgent();
    load(node, { properties: { llmclient_agent_config_layout: 99 },
        widgets_values: ["unsafe", 100, "ambiguous"] });
    assert.deepEqual(node.widgets.slice(0, 7).map(w => w.value), defaults);
    assert.deepEqual(node.properties.llmclient_legacy_agent_config.widgets_values, ["unsafe", 100, "ambiguous"]);
});

test("legacy Chat workflow data remains available without replacing its node", () => {
    const graph = JSON.parse(fs.readFileSync("tests/fixtures/chat_initial_context.json", "utf8"));
    const info = graph.nodes.find(n => n.type === "LLMChat");
    assert.ok(info);
    assert.equal(info.type, "LLMChat");
    assert.ok(info.widgets_values.includes("Chat system prompt"));
    assert.ok(info.widgets_values.includes("Chat user prompt"));
    const names = ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate",
        "system_prompt", "memory", "sessions", "include_workflow_context",
        "output_format", "json_schema", "json_enforcement", "json_retries"];
    const node = { comfyClass: "LLMChat", widgets: names.map(name => ({ name, value: null })),
        properties: {}, inputs: structuredClone(info.inputs), addWidget(type, name, value) {
            const w = { type, name, value }; this.widgets.push(w); return w;
        }, setDirtyCanvas() {} };
    migration.nodeCreated(node); load(node, info);
    assert.equal(values(node).prompt, "Chat user prompt");
    assert.equal(values(node).system_prompt, "Chat system prompt");
    assert.equal(values(node).seed, 12345);
    assert.equal(values(node).control_after_generate, "increment");
    assert.equal(node.properties.llmclient_legacy_target_model, "Flux profile");
    assert.deepEqual(node.widgets.map(w => w.name), names);
    assert.deepEqual(node.inputs, info.inputs);
});

test("file loader migrates alias values and sockets without losing links or custom labels", () => {
    for (const saved of [
        { widgets_values: ["input:old"] },
        { widgets_values: { document_path: "input:old" } },
        { widgets_values_named: { file_path: "input:old", document_path: "input:old" } },
    ]) {
        const node = { comfyClass: "LLMLoadDocuments", title: "My loader",
            widgets: [{ name: "file_path", value: "" }],
            inputs: [{ name: "document_path", localized_name: "My path", link: 17, widget: { name: "document_path" } }],
            outputs: [{ name: "documents", localized_name: "documents", type: "LLM_DOCUMENTS", links: [42] }] };
        migration.nodeCreated(node); node.onConfigure(saved);
        assert.equal(node.widgets[0].value, "input:old");
        assert.deepEqual(node.inputs[0], { name: "file_path", localized_name: "My path", link: 17, widget: { name: "file_path" } });
        assert.deepEqual(node.outputs[0], { name: "files", localized_name: "files", type: "LLM_DOCUMENTS", links: [42] });
        assert.equal(node.title, "My loader");
    }
});

test("file aliases reject conflicting values and duplicate linked sockets", () => {
    const node = { comfyClass: "LLMLoadDocuments", widgets: [{ name: "file_path", value: "" }] };
    migration.nodeCreated(node);
    assert.throws(() => node.onConfigure({ widgets_values: { document_path: "old" },
        widgets_values_named: { file_path: "new" } }), /Conflicting file_path and document_path/);
    for (const [comfyClass, inputs] of [
        ["LLMAgent", [{ name: "documents", link: 1 }, { name: "files", link: 2 }]],
        ["LLMLoadDocuments", [{ name: "document_path", link: 3, widget: { name: "document_path" } },
            { name: "file_path", link: 4, widget: { name: "file_path" } }]],
    ]) {
        const target = { comfyClass, inputs: [], widgets: [{ name: "file_path", value: "" }] };
        migration.nodeCreated(target);
        target.inputs = structuredClone(inputs);
        assert.throws(() => target.onConfigure({}), /Conflicting .* input sockets/);
        assert.deepEqual(target.inputs, inputs);
    }
});

test("API-only file aliases are removed from new UI while old Agent alias keeps its linked slot", () => {
    const canonical = { name: "file_path", value: "input:files", options: {} };
    const alias = { name: "document_path", value: "", options: {} };
    const loader = { comfyClass: "LLMLoadDocuments", widgets: [canonical, alias],
        inputs: [{ name: "file_path", link: 4, widget: { name: "file_path" } },
            { name: "document_path", link: null, widget: { name: "document_path" } }] };
    migration.nodeCreated(loader);
    assert.deepEqual(loader.widgets.map(w => w.name), ["file_path"]);
    assert.equal(alias.serialize, false); assert.equal(alias.options.serialize, false);
    assert.deepEqual(loader.inputs.map(i => i.name), ["file_path"]);
    const agent = { comfyClass: "LLMAgent", inputs: [
        { name: "model", link: 1 }, { name: "documents", localized_name: "My references", link: 42 },
        { name: "image", link: 9 }] };
    migration.nodeCreated(agent); agent.onConfigure({});
    assert.deepEqual(agent.inputs, [{ name: "model", link: 1 },
        { name: "files", localized_name: "My references", link: 42 }, { name: "image", link: 9 }]);
    const newAgent = { comfyClass: "LLMAgent", inputs: [
        { name: "model", link: null }, { name: "files", link: null }, { name: "documents", link: null },
        { name: "prompt", link: null, widget: { name: "prompt" } },
    ] };
    migration.nodeCreated(newAgent);
    assert.deepEqual(newAgent.inputs.map(i => i.name), ["model", "files", "prompt"]);
    newAgent.inputs = [{ name: "files", link: 42 }, { name: "documents", link: null },
        { name: "prompt", link: 43, widget: { name: "prompt" } }];
    assert.throws(() => newAgent.onConfigure({}), /Conflicting .* input sockets/);
    assert.equal(newAgent.inputs[2].link, 43);
});
