const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const loadUI = require("./ui_modules.cjs");
const extensions = [];
loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, console, setTimeout });
const visibility = extensions.find(e => e.name === "LLMClient.JsonControls");
const generate = extensions.find(e => e.name === "LLMClient.GenerateLayout");
const widget = (name, value) => ({ name, value, type: "text", computeSize: () => [100, 20],
    element: { style: { display: "" } } });

test("Generate JSON controls preserve drafts and links through mode changes and reload", () => {
    const create = () => {
        const widgets = ["output_format", "json_schema", "json_enforcement", "json_retries"]
            .map((name, i) => widget(name, ["text", "", "auto", 1][i]));
        const node = { comfyClass: "LLMGenerate", widgets, properties: {}, size: [400, 300],
            inputs: [{ name: "json_schema", widget: { name: "json_schema" }, link: null }],
            setSize(size) { this.size = size; }, setDirtyCanvas() {} };
        visibility.nodeCreated(node);
        generate.nodeCreated(node);
        return node;
    };
    const node = create();
    assert.deepEqual(node.widgets.slice(1).map(w => w.type), ["hidden", "hidden", "hidden"]);
    node.widgets[0].value = "json"; node.widgets[0].callback();
    node.widgets[1].value = '{"type":"object"}';
    node.widgets[2].value = "local"; node.widgets[3].value = 3;
    node.inputs[0].link = 17; node.onConnectionsChange();
    node.widgets[0].value = "text"; node.widgets[0].callback();
    const saved = { properties: { ...node.properties }, inputs: structuredClone(node.inputs),
        widgets_values: node.widgets.map(w => w.value) };
    assert.deepEqual(saved.widgets_values, ["text", '{"type":"object"}', "local", 3]);
    assert.equal(saved.inputs[0].link, 17);
    const reopened = create();
    reopened.inputs = structuredClone(saved.inputs);
    saved.widgets_values.forEach((value, i) => { reopened.widgets[i].value = value; });
    reopened.onConfigure(saved);
    reopened.widgets[0].value = "json"; reopened.widgets[0].callback();
    assert.equal(reopened.widgets[1].type, "hidden");
    reopened.inputs[0].link = null; reopened.onConnectionsChange();
    assert.equal(reopened.widgets[1].type, "text");
    assert.equal(reopened.widgets[1].value, '{"type":"object"}');
    assert.equal(reopened.widgets[2].value, "local");
    assert.equal(reopened.widgets[3].value, 3);
    const size = [...reopened.size];
    for (let i = 0; i < 4; i++) reopened.onConnectionsChange();
    assert.deepEqual(reopened.size, size);
});

test("Generate current example named values survive host ordering and reopen", () => {
    const workflow = JSON.parse(fs.readFileSync("examples/advanced/llm-chat-files-starter.json", "utf8"));
    const info = workflow.nodes.find(node => node.type === "LLMGenerate");
    assert.ok(info);
    const names = Object.keys(info.widgets_values_named);
    const node = { comfyClass: "LLMGenerate", widgets: names.map(name => widget(name, null)), properties: {} };
    generate.nodeCreated(node);
    info.widgets_values.forEach((value, i) => { if (node.widgets[i]) node.widgets[i].value = value; });
    node.onConfigure(info);
    for (const [name, value] of Object.entries(info.widgets_values_named))
        assert.deepEqual(node.widgets.find(w => w.name === name).value, value);
    // Monitoring preferences add a version-3 named layout without changing
    // legacy inference values from this version-2 example.
    assert.equal(node.properties.llmclient_generate_layout, 4);
});

test("JSON controls do not apply to Agent Config or retired nodes", () => {
    for (const comfyClass of ["LLMAgentConfig", "LLMChat", "LLMAgent"]) {
        const format = widget("output_format", "text"), schema = widget("json_schema", "draft");
        visibility.nodeCreated({ comfyClass, widgets: [format, schema] });
        assert.equal(schema.type, "text");
        assert.equal(format.callback, undefined);
    }
});
