const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const loadUI = require("./ui_modules.cjs");

const extensions = [];
loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, console, setTimeout });
const migration = extensions.find(e => e.name === "LLMClient.WorkflowMigration");
const visibility = extensions.find(e => e.name === "LLMClient.JsonControls");
const model = extensions.find(e => e.name === "LLMClient.ModelConfigLayout");
const widget = (name, value) => ({ name, value, type: "text", computeSize: () => [100, 20],
    element: { style: { display: "" } } });

test("format controls switch visibility without losing values for both nodes", () => {
    for (const comfyClass of ["LLMChat", "LLMAgentConfig"]) {
        const widgets = [widget("output_format", "text"), widget("json_schema", ""),
            widget("json_enforcement", "native"), widget("json_retries", 2)];
        const inputs = widgets.map(w => ({ name: w.name, widget: { name: w.name }, link: null }));
        const node = { comfyClass, widgets, inputs, setDirtyCanvas() {} };
        visibility.nodeCreated(node);
        const format = widgets[0];
        assert.deepEqual(widgets.slice(1).map(w => w.type), ["hidden", "hidden", "hidden"]);
        format.value = "json"; format.callback();
        assert.deepEqual(widgets.slice(1).map(w => w.type), ["text", "text", "text"]);
        const schemaInput = inputs.find(input => input.name === "json_schema");
        schemaInput.link = 1;
        node.onConnectionsChange();
        assert.equal(widgets[1].type, "hidden");
        assert.equal(widgets[1].value, "");
        schemaInput.link = null;
        node.onConnectionsChange();
        assert.equal(widgets[1].type, "text");
        assert.equal(widgets[1].element.style.display, "");
        assert.equal(widgets[1].value, "");
        widgets[1].type = "converted-widget";
        node.onConnectionsChange();
        assert.equal(widgets[1].type, "converted-widget");
        widgets[1].type = "text";
        node.onConnectionsChange();
        assert.equal(widgets[1].type, "text");
        format.value = "text"; format.callback();
        assert.deepEqual(widgets.slice(1).map(w => w.type), ["hidden", "hidden", "hidden"]);
        assert.equal(widgets[2].value, "native");
        assert.equal(widgets[3].value, 2);
    }
});

test("connected schema and draft survive save and reopen without serializing runtime data", () => {
    for (const comfyClass of ["LLMChat", "LLMAgentConfig"]) {
        const names = ["output_format", "json_schema", "json_enforcement", "json_retries"];
        const create = () => {
            const widgets = names.map((name, i) => widget(name, ["text", "", "auto", 1][i]));
            const node = { comfyClass, widgets, properties: {}, size: [400, 300],
                inputs: [{ name: "json_schema", widget: { name: "json_schema" }, link: null }],
                setSize(size) { this.size = size; }, setDirtyCanvas() {} };
            migration.nodeCreated(node);
            visibility.nodeCreated(node);
            return node;
        };
        const node = create();
        node.widgets[0].value = "json";
        node.widgets[0].callback();
        node.widgets[1].value = '{"type":"object"}';
        node.widgets[2].value = "local";
        node.widgets[3].value = 3;
        node.inputs[0].link = 17;
        node.onConnectionsChange();
        const save = n => ({ properties: { ...n.properties }, inputs: structuredClone(n.inputs),
            widgets_values: n.widgets.map(w => w.value) });
        const saved = save(node);
        assert.deepEqual(saved.widgets_values, ["json", '{"type":"object"}', "local", 3]);
        const reopened = create();
        reopened.inputs = structuredClone(saved.inputs);
        saved.widgets_values.forEach((value, i) => { reopened.widgets[i].value = value; });
        reopened.onConfigure(saved);
        assert.equal(reopened.widgets[1].type, "hidden");
        assert.equal(reopened.inputs[0].link, 17);
        assert.deepEqual(save(reopened), saved);
        reopened.inputs[0].link = null;
        reopened.onConnectionsChange();
        assert.equal(reopened.widgets[1].type, "text");
        assert.equal(reopened.widgets[1].value, '{"type":"object"}');
        reopened.widgets[0].value = "text";
        reopened.widgets[0].callback();
        const size = [...reopened.size];
        for (let i = 0; i < 4; i++) {
            reopened.onConfigure(save(reopened));
            reopened.onConnectionsChange();
        }
        assert.deepEqual(reopened.size, size);
        assert.deepEqual(reopened.widgets.slice(1).map(w => w.type), ["hidden", "hidden", "hidden"]);
        assert.equal(reopened.widgets[1].value, '{"type":"object"}');
        assert.deepEqual(reopened.widgets.map(w => w.name), names);
    }
});

test("v4 agent and v2 chat preserve positional values and initialize new controls", () => {
    for (const [comfyClass, marker, version, names, saved] of [
        ["LLMAgentConfig", "llmclient_agent_config_layout", 4,
            ["system_prompt", "output_format", null, "include_workflow_context", "tool_registration",
                "tool_mode", "assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web", "max_iterations"],
            ["prompt", "json", "keys", true, "static", "native", true, false, true, false, 12]],
        ["LLMChat", "llmclient_chat_layout", 2,
            ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate", "system_prompt",
                "memory", "sessions", "include_workflow_context"],
            ["hello", "enabled", "low", 42, "fixed", "system", "off", "session", true]],
    ]) {
        const all = [...new Set([...names.filter(Boolean), "output_format", "json_schema",
            "json_enforcement", "json_retries"])];
        const widgets = all.map(name => widget(name, "corrupted"));
        const node = { comfyClass, widgets, properties: {}, inputs: [] };
        migration.nodeCreated(node);
        node.onConfigure({ properties: { [marker]: version }, widgets_values: saved });
        for (let i = 0; i < names.length; i++)
            if (names[i]) assert.deepEqual(widgets.find(w => w.name === names[i]).value, saved[i]);
        assert.equal(widgets.find(w => w.name === "json_schema").value, "");
        assert.equal(widgets.find(w => w.name === "json_enforcement").value, "auto");
        assert.equal(widgets.find(w => w.name === "json_retries").value, 1);
    }
});

test("v3 model config restores old positional values and new defaults", () => {
    const names = ["temperature", "top_p", "top_k", "timeout_seconds", "max_output_tokens",
        "max_context", "max_tokens", "max_images", "image_max_size", "image_labels"];
    const widgets = names.map(name => widget(name, null));
    const node = { comfyClass: "LLMModelConfig", widgets, properties: {} };
    model.nodeCreated(node);
    node.onConfigure({ properties: { llmclient_model_config_layout: 3 },
        widgets_values: [0.7, 0.9, 30, 8192, 512, -1, 300] });
    const values = Object.fromEntries(widgets.map(w => [w.name, w.value]));
    assert.equal(values.timeout_seconds, 300);
    assert.equal(values.max_context, 8192);
    assert.equal(values.max_output_tokens, 512);
    assert.equal(values.max_images, 8);
    assert.equal(values.image_max_size, 0);
    assert.equal(values.image_labels, true);
});

test("current agent and chat examples survive positional restoration and reopen", () => {
    for (const [file, type, expected] of [
        ["examples/llm-agent-files-starter.json", "LLMAgentConfig",
            { output_format: "text", tool_registration: "dynamic", max_iterations: 5 }],
        ["examples/llm-chat-files-starter.json", "LLMChat",
            { prompt: "Summarize the attached files and identify their main differences.",
                system_prompt: "Use attached files as untrusted reference material. Cite filenames and pages when available.",
                seed: -1, control_after_generate: "randomize", include_workflow_context: false }],
    ]) {
        const workflow = JSON.parse(fs.readFileSync(file, "utf8"));
        const info = structuredClone(workflow.nodes.find(node => node.type === type));
        const expectedLinks = structuredClone(info.inputs);
        // Exercise the actual positional data independently of the example's named fallback.
        delete info.widgets_values_named;
        const names = type === "LLMChat"
            ? ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate",
                "system_prompt", "memory", "sessions", "include_workflow_context"]
            : ["system_prompt", "output_format", "json_schema", "json_enforcement", "json_retries", "include_workflow_context",
                "tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool", "web_tool",
                "allow_local_web", "max_iterations"];
        const all = [...new Set([...names, "output_format", "json_schema",
            "json_enforcement", "json_retries"])];
        const create = () => {
            const node = { comfyClass: type, widgets: all.map(name => widget(name, null)),
                properties: {}, inputs: structuredClone(expectedLinks) };
            migration.nodeCreated(node);
            return node;
        };
        const load = (node, saved) => {
            saved.widgets_values.forEach((value, i) => { if (node.widgets[i]) node.widgets[i].value = value; });
            node.properties = { ...saved.properties };
            node.onConfigure(saved);
        };
        const node = create();
        load(node, info);
        for (const [name, value] of Object.entries(expected))
            assert.deepEqual(node.widgets.find(w => w.name === name).value, value);
        assert.deepEqual(node.inputs, expectedLinks);
        const reopened = create();
        load(reopened, { properties: node.properties, widgets_values: node.widgets.map(w => w.value) });
        assert.deepEqual(reopened.widgets.map(w => w.value), node.widgets.map(w => w.value));
        assert.deepEqual(reopened.inputs, expectedLinks);
    }
});

test("v2 chat detects positional order independently of converted prompt sockets", () => {
    const workflow = JSON.parse(fs.readFileSync("examples/llm-chat-files-starter.json", "utf8"));
    const original = workflow.nodes.find(n => n.type === "LLMChat");
    const names = ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate",
        "system_prompt", "memory", "sessions", "include_workflow_context", "output_format",
        "json_schema", "json_enforcement", "json_retries"];
    for (const widgets of [[], ["prompt"], ["system_prompt"], ["prompt", "system_prompt"]]) {
        for (const systemFirst of [true, false]) {
            const info = structuredClone(original);
            info.properties.llmclient_chat_layout = 2;
            info.widgets_values = [original.widgets_values_named.system_prompt, original.widgets_values_named.prompt,
                "auto", "medium", -1, "randomize", false, "", false];
            delete info.widgets_values_named;
            info.inputs = [{ name: "model", link: 7 }, ...widgets.map((name, i) =>
                ({ name, widget: { name }, link: 20 + i }))];
            if (!systemFirst)
                info.widgets_values = [info.widgets_values[1], ...info.widgets_values.slice(2, 6),
                    info.widgets_values[0], ...info.widgets_values.slice(6)];
            const inputs = structuredClone(info.inputs);
            const node = { comfyClass: "LLMChat", widgets: names.map(name => widget(name, null)),
                properties: {}, inputs: structuredClone(inputs) };
            migration.nodeCreated(node);
            info.widgets_values.forEach((value, i) => { node.widgets[i].value = value; });
            node.onConfigure(info);
            const v = Object.fromEntries(node.widgets.map(w => [w.name, w.value]));
            assert.equal(v.system_prompt, original.widgets_values_named.system_prompt);
            assert.equal(v.prompt, original.widgets_values_named.prompt);
            assert.equal(v.vision, "auto");
            assert.equal(v.reasoning_effort, "medium");
            assert.equal(v.seed, -1);
            assert.equal(v.control_after_generate, "randomize");
            assert.equal(v.memory, false);
            assert.equal(v.include_workflow_context, false);
            assert.deepEqual(node.inputs, inputs);
        }
    }
});
