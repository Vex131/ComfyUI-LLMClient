const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const loadUI = require("./ui_modules.cjs");

const extensions = [];
loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, console, setTimeout });
const migration = extensions.find(e => e.name === "LLMClient.WorkflowMigration");
const web = extensions.find(e => e.name === "LLMClient.AgentWebAccess");
// Comfy's v1 object-info groups required inputs before optional inputs.
const agentNames = ["system_prompt", "output_format", "json_schema", "json_enforcement", "json_retries", "assets_tool", "web_tool",
    "tool_mode", "max_iterations", "inspect_workflow_tool", "allow_local_web", "tool_registration", "include_workflow_context"];
const chatNames = ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate",
    "system_prompt", "memory", "sessions", "include_workflow_context", "output_format", "json_schema", "json_enforcement", "json_retries"];
function create(comfyClass) {
    const widgets = (comfyClass === "LLMChat" ? chatNames : agentNames).map(name =>
        ({ name, value: null, type: "text", computeSize: () => [100, 20] }));
    const node = { comfyClass, widgets, properties: {}, inputs: [{ name: "rag_config", link: 42 }],
        size: [300, 200], setSize(size) { this.size = size; }, setDirtyCanvas() {},
        addWidget(type, name, value) { const w = { type, name, value }; widgets.push(w); return w; } };
    migration.nodeCreated(node);
    if (comfyClass === "LLMAgentConfig") web.nodeCreated(node);
    return node;
}
function load(node, info) {
    // LiteGraph restores values first, then calls onConfigure.
    if (Array.isArray(info.widgets_values)) info.widgets_values.forEach((v, i) => {
        if (node.widgets[i]) node.widgets[i].value = v;
    });
    node.properties = { ...info.properties };
    node.onConfigure(info);
}
function values(node) { return Object.fromEntries(node.widgets.map(w => [w.name, w.value])); }
function fixture(name, type) {
    const workflow = JSON.parse(fs.readFileSync(`tests/fixtures/${name}.json`, "utf8"));
    const info = workflow.nodes.find(n => n.type === type);
    const node = create(type);
    node.inputs = structuredClone(info.inputs);
    node.outputs = structuredClone(info.outputs);
    load(node, info);
    return { workflow, info, node };
}

test("optional host controls are visually reordered before positional serialization", () => {
    const node = create("LLMAgentConfig");
    assert.deepEqual(node.widgets.map(w => w.name), [
        "system_prompt", "output_format", "json_schema", "json_enforcement", "json_retries", "include_workflow_context",
        "tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool",
        "web_tool", "allow_local_web", "max_iterations",
    ]);
});

test("version 2 agent migrates positional and named values without shifting", () => {
    for (const named of [undefined, { web_tool: false, tool_registration: "discovery" }]) {
        const node = create("LLMAgentConfig");
        load(node, { properties: { llmclient_agent_config_layout: 2, llmclient_legacy_target_model: "kept" },
            widgets_values: ["prompt", "json", "keys", false, true, true, true, "native", 13, true],
            widgets_values_named: named });
        const v = values(node);
        assert.equal(v.tool_registration, named ? "discovery" : "dynamic");
        assert.equal(v.tool_mode, "native");
        assert.equal(v.max_iterations, 13);
        assert.equal(v.inspect_workflow_tool, true);
        assert.equal(v.web_tool, !named);
        assert.equal(v.allow_local_web, true);
        assert.equal(v.include_workflow_context, true);
        assert.equal(node.properties.llmclient_legacy_target_model, "kept");
        assert.equal(node.inputs[0].link, 42);
        const saved = node.widgets.filter(w => w.serialize !== false).map(w => w.value);
        const next = create("LLMAgentConfig");
        load(next, { properties: { ...node.properties }, widgets_values: saved });
        assert.deepEqual(values(next), v);
    }
});

test("serialized v2 fixture migrates, preserves links and notice, and reopens", () => {
    const { workflow, node } = fixture("agent_layout_v2", "LLMAgentConfig");
    const v = values(node);
    assert.equal(v.system_prompt, "V2 system prompt");
    assert.equal(v.inspect_workflow_tool, true);
    assert.equal(v.web_tool, false);
    assert.equal(v.allow_local_web, true);
    assert.equal(v.tool_registration, "dynamic");
    assert.equal(v.tool_mode, "native");
    assert.equal(v.max_iterations, 13);
    assert.equal(v.include_workflow_context, true);
    assert.match(v["Legacy workflow preference"], /previous preference/);
    assert.equal(node.inputs[0].link, 1);
    assert.deepEqual(workflow.links[0], [1, 1, 0, 2, 0, "LLM_RAG_CONFIG"]);
    const saved = node.widgets.filter(w => w.serialize !== false);
    const reopened = create("LLMAgentConfig");
    reopened.inputs = structuredClone(node.inputs);
    load(reopened, { properties: { ...node.properties }, widgets_values: saved.map(w => w.value) });
    assert.deepEqual(values(reopened), v);
    assert.equal(reopened.inputs[0].link, 1);
});

for (const strategy of ["dynamic", "static", "discovery"]) {
    test(`registration ${strategy} survives a version 4 roundtrip`, () => {
        const { node } = fixture("agent_layout_v2", "LLMAgentConfig");
        node.widgets.find(w => w.name === "tool_registration").value = strategy;
        const saved = node.widgets.filter(w => w.serialize !== false);
        const reopened = create("LLMAgentConfig");
        load(reopened, { properties: { ...node.properties }, widgets_values: saved.map(w => w.value) });
        assert.equal(values(reopened).tool_registration, strategy);
        assert.equal(values(reopened).tool_mode, "native");
    });
}

test("v2 named invalid registration values fall back to dynamic", () => {
    for (const invalid of ["unknown", "", null, false, 42, [], {}, ["static"]]) {
        const node = create("LLMAgentConfig");
        load(node, { properties: { llmclient_agent_config_layout: 2 },
            widgets_values_named: { tool_registration: invalid } });
        assert.equal(values(node).tool_registration, "dynamic");
    }
});

test("version 3 preserves all positional values and connected sockets through migration and save", () => {
    const node = create("LLMAgentConfig");
    node.inputs.push({ name: "system_prompt", link: 77, widget: { name: "system_prompt" } });
    const inputs = structuredClone(node.inputs);
    load(node, { properties: { llmclient_agent_config_layout: 3 },
        widgets_values: ["saved prompt", "json", "answer", false, true, false, true,
            "discovery", "native", 23, true] });
    const expected = {
        system_prompt: "saved prompt", output_format: "json", json_schema: "", json_enforcement: "auto", json_retries: 1,
        include_workflow_context: true, tool_registration: "discovery", tool_mode: "native",
        assets_tool: false, inspect_workflow_tool: true, web_tool: false, allow_local_web: true,
        max_iterations: 23,
    };
    assert.deepEqual(values(node), expected);
    assert.deepEqual(node.inputs, inputs);
    assert.equal(node.properties.llmclient_agent_config_layout, 5);
    const reopened = create("LLMAgentConfig");
    reopened.inputs = structuredClone(node.inputs);
    load(reopened, { properties: { ...node.properties }, widgets_values: node.widgets.map(w => w.value) });
    assert.deepEqual(values(reopened), expected);
    assert.deepEqual(reopened.inputs, inputs);
});

for (const [version, data] of [
    [undefined, ["prompt", "json", "keys", false, true, "json", 9, true, true, "auto", "unused"]],
    [1, ["prompt", "json", "keys", false, true, true, "json", 9, true, "auto", "unused"]],
]) test(`agent old layout ${version ?? 0} restores values without shifts`, () => {
    const node = create("LLMAgentConfig");
    load(node, { properties: { llmclient_agent_config_layout: version }, widgets_values: data });
    const v = values(node);
    assert.equal(v.system_prompt, "prompt"); assert.equal(v.output_format, "json");
    assert.equal(v.json_schema, ""); assert.equal(v.assets_tool, false);
    assert.equal(v.inspect_workflow_tool, true); assert.equal(v.web_tool, true);
    assert.equal(v.allow_local_web, true); assert.equal(v.tool_mode, "json");
    assert.equal(v.max_iterations, 9); assert.equal(v.include_workflow_context, true);
    assert.equal(v.tool_registration, "dynamic");
    assert.equal(node.properties.llmclient_agent_config_layout, 5);
    assert.equal(node.inputs[0].link, 42);
});

test("chat manual preference retained as metadata with notice, never prompt", () => {
    const node = create("LLMChat");
    load(node, { widgets_values: ["request", "auto", "high", 11, "randomize", "system", true, "session", "manual", "profile"] });
    const v = values(node);
    assert.equal(v.system_prompt, "system"); assert.equal(v.prompt, "request");
    assert.equal(v.seed, 11); assert.equal(v.control_after_generate, "randomize");
    assert.equal(v.memory, true); assert.equal(v.sessions, "session");
    assert.equal(v.include_workflow_context, false);
    assert.equal(node.properties.llmclient_legacy_target_model, "profile");
    assert.match(v["Legacy workflow preference"], /Move this preference to your prompt/);
    assert.equal(node.widgets.at(-1).serialize, false);
});

test("named values override positional including explicit false and roundtrip", () => {
    const node = create("LLMAgentConfig");
    load(node, { properties: { llmclient_agent_config_layout: 1 },
        widgets_values: ["x", "text", "", true, true, true, "auto", 18, true, "auto", ""],
        widgets_values_named: { inspect_workflow_tool: false, include_workflow_context: false, web_tool: false } });
    assert.equal(values(node).inspect_workflow_tool, false);
    assert.equal(values(node).include_workflow_context, false);
    assert.equal(values(node).web_tool, false);
    assert.equal(node.widgets.find(w => w.name === "allow_local_web").type, "hidden");
    const saved = node.widgets.filter(w => w.serialize !== false).map(w => w.value);
    const next = create("LLMAgentConfig");
    load(next, { properties: { ...node.properties }, widgets_values: saved });
    assert.deepEqual(values(next), values(node));
});

test("named object and web callback restore conditional sizing", () => {
    const node = create("LLMAgentConfig");
    assert.deepEqual(node.widgets.slice(8, 12).map(w => w.name),
        ["assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web"]);
    load(node, { widgets_values: { system_prompt: "kept", workflow_tool: true, workflow_context: "auto", web_tool: false } });
    assert.equal(values(node).system_prompt, "kept");
    assert.equal(values(node).inspect_workflow_tool, true);
    assert.equal(values(node).include_workflow_context, true);
    const w = node.widgets.find(w => w.name === "web_tool");
    const local = node.widgets.find(w => w.name === "allow_local_web");
    assert.equal(local.type, "hidden");
    w.value = true; w.callback();
    assert.equal(local.type, "text"); assert.equal(node.size[1], 224);
});

test("serialized pre-awareness workflow keeps all fields and RAG slot", () => {
    const { workflow, node } = fixture("agent_pre_awareness", "LLMAgentConfig");
    const v = values(node);
    assert.equal(v.system_prompt, "Pre-awareness system prompt");
    assert.equal(v.output_format, "json"); assert.equal(v.json_schema, "");
    assert.equal(v.assets_tool, false); assert.equal(v.inspect_workflow_tool, false);
    assert.equal(v.web_tool, true); assert.equal(v.allow_local_web, true);
    assert.equal(v.tool_mode, "json"); assert.equal(v.max_iterations, 9);
    assert.equal(v.include_workflow_context, false);
    assert.equal(node.inputs[0].name, "rag_config"); assert.equal(node.inputs[0].link, 1);
    assert.deepEqual(workflow.links[0], [1, 1, 0, 2, 0, "LLM_RAG_CONFIG"]);
    assert.equal(node.outputs[0].type, "LLM_AGENT_CONFIG");
});

test("serialized initial agent manual preference survives a current-layout roundtrip", () => {
    const { node } = fixture("agent_initial_context", "LLMAgentConfig");
    const v = values(node);
    assert.equal(v.system_prompt, "Initial context system prompt");
    assert.equal(v.output_format, "json"); assert.equal(v.json_schema, "");
    assert.equal(v.assets_tool, true); assert.equal(v.inspect_workflow_tool, true);
    assert.equal(v.web_tool, false); assert.equal(v.allow_local_web, true);
    assert.equal(v.tool_mode, "native"); assert.equal(v.max_iterations, 13);
    assert.equal(v.include_workflow_context, false);
    assert.equal(node.properties.llmclient_legacy_target_model, "MOSS-Image SFT");
    assert.equal(node.inputs[0].link, 1);
    const serializable = node.widgets.filter(w => w.serialize !== false);
    const next = create("LLMAgentConfig");
    load(next, { properties: { ...node.properties }, widgets_values: serializable.map(w => w.value),
        widgets_values_named: Object.fromEntries(serializable.map(w => [w.name, w.value])) });
    assert.deepEqual(values(next), v);
    assert.equal(next.properties.llmclient_legacy_target_model, "MOSS-Image SFT");
});

test("serialized initial chat preserves seed control, prompts, sessions, and preference", () => {
    const { node } = fixture("chat_initial_context", "LLMChat");
    const v = values(node);
    assert.equal(v.system_prompt, "Chat system prompt"); assert.equal(v.prompt, "Chat user prompt");
    assert.equal(v.vision, "enabled"); assert.equal(v.reasoning_effort, "high");
    assert.equal(v.seed, 12345); assert.equal(v.control_after_generate, "increment");
    assert.equal(v.memory, true); assert.equal(v.sessions, "saved-session");
    assert.equal(v.include_workflow_context, false);
    assert.equal(node.properties.llmclient_legacy_target_model, "Flux profile");
    assert.deepEqual(node.inputs.map(i => i.name), ["model", "model_config", "context_management", "image"]);
});

test("old agent without local-web widget defaults it off after positional restoration", () => {
    const node = create("LLMAgentConfig");
    load(node, { widgets_values: ["old", "text", "", true, true, "auto", 17] });
    assert.equal(values(node).allow_local_web, false);
    assert.equal(values(node).max_iterations, 17);
    assert.equal(values(node).inspect_workflow_tool, false);
});

test("file loader migrates positional and named paths and converted sockets without losing links", () => {
    for (const saved of [
        { widgets_values: ["input:old"] },
        { widgets_values: { document_path: "input:old" } },
        { widgets_values_named: { file_path: "input:old", document_path: "input:old" } },
    ]) {
        const path = { name: "file_path", value: "" };
        const node = { comfyClass: "LLMLoadDocuments", widgets: [path], properties: {},
            inputs: [{ name: "document_path", link: 17, widget: { name: "document_path" } }],
            outputs: [{ name: "documents", type: "LLM_DOCUMENTS", links: [42] }] };
        migration.nodeCreated(node);
        node.onConfigure(saved);
        assert.equal(path.value, "input:old");
        assert.deepEqual(node.inputs, [{ name: "file_path", link: 17, widget: { name: "file_path" } }]);
        assert.deepEqual(node.outputs, [{ name: "files", type: "LLM_DOCUMENTS", links: [42] }]);
        const reopened = { comfyClass: "LLMLoadDocuments", widgets: [{ name: "file_path", value: "" }],
            inputs: structuredClone(node.inputs), outputs: structuredClone(node.outputs) };
        migration.nodeCreated(reopened);
        reopened.onConfigure({ widgets_values: [path.value] });
        assert.equal(reopened.widgets[0].value, "input:old");
        assert.deepEqual(reopened.inputs, node.inputs);
        assert.deepEqual(reopened.outputs, node.outputs);
    }
});

test("conflicting named file paths are rejected rather than selected", () => {
    const node = { comfyClass: "LLMLoadDocuments", widgets: [{ name: "file_path", value: "" }] };
    migration.nodeCreated(node);
    assert.throws(() => node.onConfigure({ widgets_values: { document_path: "old" },
        widgets_values_named: { file_path: "new" } }), /Conflicting file_path and document_path/);
    assert.equal(node.widgets[0].value, "");
});

test("agent documents socket is renamed in place preserving ordinal and links", () => {
    const node = { comfyClass: "LLMAgent", inputs: [
        { name: "model", link: 1 }, { name: "documents", link: 42 }, { name: "image", link: 9 },
    ] };
    migration.nodeCreated(node);
    node.onConfigure({});
    assert.deepEqual(node.inputs, [
        { name: "model", link: 1 }, { name: "files", link: 42 }, { name: "image", link: 9 },
    ]);
});

test("serialized file socket labels migrate without changing custom labels or titles", () => {
    const loader = { comfyClass: "LLMLoadDocuments", title: "My loader",
        widgets: [{ name: "file_path", value: "" }],
        inputs: [{ name: "document_path", localized_name: "document_path", link: 12,
            widget: { name: "document_path" } }],
        outputs: [{ name: "documents", localized_name: "documents", links: [42] }] };
    migration.nodeCreated(loader);
    loader.onConfigure({ widgets_values: ["input:old"] });
    assert.equal(loader.title, "My loader");
    assert.deepEqual(loader.inputs[0], { name: "file_path", localized_name: "file_path", link: 12,
        widget: { name: "file_path" } });
    assert.deepEqual(loader.outputs[0], { name: "files", localized_name: "files", links: [42] });
    const agent = { comfyClass: "LLMAgent", title: "My agent", inputs: [
        { name: "documents", localized_name: "My references", link: 42 },
    ] };
    migration.nodeCreated(agent);
    agent.onConfigure({});
    assert.equal(agent.title, "My agent");
    assert.deepEqual(agent.inputs[0], { name: "files", localized_name: "My references", link: 42 });
    agent.inputs[0].localized_name = "documents";
    agent.onConfigure({});
    assert.equal(agent.inputs[0].localized_name, "files");
    loader.outputs[0].localized_name = "My output";
    loader.inputs[0].localized_name = "My path";
    loader.onConfigure({});
    assert.equal(loader.outputs[0].localized_name, "My output");
    assert.equal(loader.inputs[0].localized_name, "My path");
});

test("duplicate legacy and canonical file sockets are rejected without altering links", () => {
    for (const [comfyClass, inputs] of [
        ["LLMAgent", [{ name: "documents", link: 1 }, { name: "files", link: 2 }]],
        ["LLMLoadDocuments", [
            { name: "document_path", link: 3, widget: { name: "document_path" } },
            { name: "file_path", link: 4, widget: { name: "file_path" } },
        ]],
    ]) {
        const original = structuredClone(inputs);
        const node = { comfyClass, inputs: [], widgets: [{ name: "file_path", value: "" }] };
        migration.nodeCreated(node);
        node.inputs = inputs;
        assert.throws(() => node.onConfigure({}), /Conflicting .* input sockets/);
        assert.deepEqual(node.inputs, original);
    }
});

test("API-only aliases are removed from new node UI and prompt serialization", () => {
    const canonical = { name: "file_path", value: "input:files", options: {} };
    const alias = { name: "document_path", value: "", options: {} };
    const loader = { comfyClass: "LLMLoadDocuments", widgets: [canonical, alias],
        inputs: [{ name: "file_path", link: 4, widget: { name: "file_path" } },
            { name: "document_path", link: null, widget: { name: "document_path" } }] };
    migration.nodeCreated(loader);
    assert.deepEqual(loader.widgets.map(w => w.name), ["file_path"]);
    assert.equal(alias.serialize, false);
    assert.equal(alias.options.serialize, false);
    assert.deepEqual(loader.inputs.map(i => i.name), ["file_path"]);
    // Comfy graphToPrompt honors options.serialize, independently of workflow serialize.
    const prompt = Object.fromEntries([canonical, alias].filter(w => w.options?.serialize !== false)
        .map(w => [w.name, w.value]));
    assert.deepEqual(prompt, { file_path: "input:files" });
    loader.onConfigure({ widgets_values: ["input:old", "old button", "old folder button"] });
    assert.equal(canonical.value, "input:old");
    const agent = { comfyClass: "LLMAgent", inputs: [
        { name: "model", link: 1 }, { name: "files", link: 42 }, { name: "sessions", link: null },
        { name: "documents", link: null },
    ] };
    migration.nodeCreated(agent);
    agent.onConfigure({});
    assert.deepEqual(agent.inputs.map(i => [i.name, i.link]), [
        ["model", 1], ["files", 42], ["sessions", null],
    ]);
});

test("new Agent removes its API alias before appended widget-backed inputs", () => {
    const inputs = [
        { name: "model", link: null }, { name: "files", link: null },
        { name: "documents", link: null },
        ...["prompt", "vision", "seed", "memory", "sessions"].map(name => ({
            name, link: null, widget: { name },
        })),
    ];
    const node = { comfyClass: "LLMAgent", inputs };
    migration.nodeCreated(node);
    assert.deepEqual(node.inputs.map(input => input.name),
        ["model", "files", "prompt", "vision", "seed", "memory", "sessions"]);
    node.onConfigure({});
    assert.equal(typeof node.onConfigure, "function");
    // Loaded workflows still reject ambiguity instead of renumbering saved links.
    node.inputs = [
        { name: "files", link: 42 }, { name: "documents", link: null },
        { name: "prompt", link: 43, widget: { name: "prompt" } },
    ];
    assert.throws(() => node.onConfigure({}), /Conflicting .* input sockets/);
    assert.equal(node.inputs[2].link, 43);
});

test("current Chat example restores authoritative named values across host widget ordering", () => {
    const example = JSON.parse(fs.readFileSync("examples/llm-chat-files-starter.json", "utf8"));
    const info = example.nodes.find(node => node.type === "LLMChat");
    const node = create("LLMChat");
    load(node, info);
    const restored = values(node);
    for (const [name, value] of Object.entries(info.widgets_values_named))
        assert.equal(restored[name], value, name);
    assert.equal(restored.vision, "auto");
    assert.equal(restored.seed, -1);
    const reopened = create("LLMChat");
    load(reopened, { properties: { ...node.properties },
        widgets_values: node.widgets.map(widget => widget.value),
        widgets_values_named: restored });
    assert.deepEqual(values(reopened), restored);
});
