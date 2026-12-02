const { test } = require("node:test");
const assert = require("node:assert/strict");
const loadUI = require("./ui_modules.cjs");
const wait = () => new Promise(resolve => setTimeout(resolve, 10));

function setup(modeSets) {
    const extensions = [], window = new EventTarget(), requests = [];
    window.prompt = () => "vendor-custom";
    const api = { fetchApi: async (path, options) => {
        const body = JSON.parse(options.body);
        requests.push(body);
        return { ok: true, json: async () => ({ modes: modeSets[body.model] || [] }) };
    } };
    loadUI({ app: { registerExtension: e => extensions.push(e) }, api, window, Event, setTimeout, console });
    const extension = extensions.find(e => e.name === "LLMClient.ReasoningModes");
    const field = { name: "reasoning_effort", value: "default", type: "text", options: {} };
    const provider = { widgets: [{ name: "base_url", value: "http://example.test" }, { name: "model", value: "a" }] };
    const node = { comfyClass: "LLMGenerate", widgets: [field], inputs: [{name: "model", link: 20}],
        graph: { links: {20: {origin_id: 3}}, getNodeById: () => provider }, setDirtyCanvas() {} };
    extension.nodeCreated(node);
    return { node, field, provider, requests, window };
}

test("Generate uses one reasoning widget with advertised modes, default, and custom values", async () => {
    const s = setup({ a: ["low", "medium", "high"], b: ["max"] });
    await wait();
    assert.equal(s.field.type, "combo");
    assert.deepEqual(s.field.options.values, ["default", "low", "medium", "high", "Enter custom effort…"]);
    assert.equal(s.node.widgets.length, 1);
    s.field.callback("high");
    assert.equal(s.field.value, "high");
    s.field.callback("Enter custom effort…");
    assert.equal(s.field.value, "vendor-custom");
    s.window.prompt = () => null;
    s.field.callback("Enter custom effort…");
    assert.equal(s.field.value, "vendor-custom");
    s.provider.widgets[1].value = "b";
    s.window.dispatchEvent(new Event("llmclient-provider-changed"));
    await wait();
    assert.deepEqual(s.field.options.values, ["default", "max", "vendor-custom", "Enter custom effort…"]);
    s.node.inputs[0].link = null;
    s.node.onConnectionsChange(1, 0, false);
    await wait();
    assert.equal(s.field.type, "text");
    assert.equal(s.field.value, "vendor-custom");
    s.node.onRemoved();
});
