const { test } = require("node:test");
const assert = require("node:assert/strict");
const loadUI = require("./ui_modules.cjs");
const wait = () => new Promise(resolve => setTimeout(resolve, 10));

function setup(modeSets) {
    const extensions = [], window = new EventTarget(), requests = [];
    const api = { fetchApi: async (path, options) => {
        const body = JSON.parse(options.body);
        requests.push(body);
        return { ok: true, json: async () => ({ modes: modeSets[body.model] || [] }) };
    } };
    loadUI({ app: { registerExtension: e => extensions.push(e) }, api, window, Event, setTimeout, console });
    const extension = extensions.find(e => e.name === "LLMClient.ReasoningModes");
    const field = { name: "reasoning_effort", value: "vendor-custom" };
    const config = { comfyClass: "LLMModelConfig", widgets: [field],
        outputs: [{ name: "model_config", links: [10, 11] }], setDirtyCanvas() {},
        addWidget(type, name, value, callback, options) {
            const w = { type, name, value, callback, options }; this.widgets.push(w); return w;
        } };
    const a = { comfyClass: "LLMGenerate", inputs: [
        { name: "model", link: 20 }, { name: "model_config", link: 10 }] };
    const b = { comfyClass: "LLMGenerate", inputs: [
        { name: "model", link: 21 }, { name: "model_config", link: 11 }] };
    const provider = model => ({ widgets: [{ name: "base_url", value: "http://example.test" },
        { name: "model", value: model }] });
    const nodes = { 1: a, 2: b, 3: provider("a"), 4: provider("b") };
    const graph = { links: {
        10: { target_id: 1, target_slot: 1 }, 11: { target_id: 2, target_slot: 1 },
        20: { origin_id: 3 }, 21: { origin_id: 4 },
    }, getNodeById: id => nodes[id] };
    config.graph = graph; a.graph = graph; b.graph = graph;
    extension.nodeCreated(config); extension.nodeCreated(a); extension.nodeCreated(b);
    return { config, field, a, b, nodes, graph, requests, window };
}

test("shared ModelConfig offers only modes common to its Generate providers", async () => {
    const state = setup({ a: ["low", "medium", "high"], b: ["medium", "high", "extreme"] });
    await wait();
    let selector = state.config.widgets.find(w => w.name === "provider_reasoning_modes");
    assert.deepEqual(selector.options.values, ["Choose advertised mode", "medium", "high"]);
    assert.equal(state.field.value, "vendor-custom");
    assert.equal(selector.value, "Choose advertised mode");
    assert.equal(selector.serialize, false); assert.equal(selector.options.serialize, false);
    selector.callback("high"); assert.equal(state.field.value, "high");
    state.field.value = "another-custom"; state.field.callback();
    assert.equal(selector.value, "Choose advertised mode");
    assert.equal(state.field.value, "another-custom");
    // A changed provider updates the intersection without overwriting the string.
    state.nodes[4].widgets[1].value = "a";
    state.window.dispatchEvent(new Event("llmclient-provider-changed"));
    await wait();
    selector = state.config.widgets.find(w => w.name === "provider_reasoning_modes");
    assert.deepEqual(selector.options.values, ["Choose advertised mode", "low", "medium", "high"]);
    assert.equal(state.field.value, "another-custom");
    assert.equal(state.requests.filter(r => r.model === "a").length, 2);
    // A disconnected provider is unresolved, so no misleading selector is offered.
    state.b.inputs[0].link = null;
    state.b.onConnectionsChange(1, 0, false);
    await wait();
    assert.equal(state.config.widgets.find(w => w.name === "provider_reasoning_modes"), undefined);
    assert.equal(state.field.value, "another-custom");
    state.config.onRemoved();
});

test("conflicting provider modes never replace arbitrary reasoning string", async () => {
    const state = setup({ a: ["low"], b: ["high"] });
    await wait();
    assert.equal(state.config.widgets.find(w => w.name === "provider_reasoning_modes"), undefined);
    assert.equal(state.field.value, "vendor-custom");
    state.config.onRemoved();
});
