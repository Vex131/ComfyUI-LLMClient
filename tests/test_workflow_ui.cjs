const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const loadUI = require("./ui_modules.cjs");
const extensions = [];
loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, console, setTimeout });
const configLayout = extensions.find(e => e.name === "LLMClient.ConfigLayout");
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
    layout.nodeCreated(node);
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
        require("../web/shared/lifecycle.mjs").installCurrentValues(node);
        configLayout.nodeCreated(node);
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
    loaded.onConfigure({ widgets_values_named: Object.fromEntries(names.map((n,i)=>[n,[false,"DEBUG",true,true,true,true,2][i]])) });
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

test("Config layout normalizes saved height on every reload without accumulating growth", () => {
    const create = autoCompaction => {
        const names = ["max_context", "include_workflow_context", "auto_compaction", "buffer", "keep_recent_tokens"];
        const values = [-1, true, autoCompaction, "15%", 2048];
        const widgets = names.map((name, i) => ({ name, value: values[i], type: "text",
            element: { style: { display: "" } }, computeSize: () => [120, 20] }));
        const node = { comfyClass: "LLMContextManagement", widgets, properties: {}, inputs: [],
            size: [320, 520], setSize(size) { this.size = size; }, setDirtyCanvas() {},
            computeSize() { return [320, 100 + this.widgets.reduce((sum, w) =>
                sum + (w.type === "hidden" ? 0 : w.computeSize()[1] + 4), 0)]; } };
        require("../web/shared/lifecycle.mjs").installCurrentValues(node);
        configLayout.nodeCreated(node);
        return node;
    };
    const visible = create(true);
    for (let i = 0; i < 3; i++) {
        visible.onConfigure({});
        assert.equal(visible.size[1], 100 + 5 * 24, `reload ${i}`);
    }
    const collapsed = create(false);
    for (let i = 0; i < 3; i++) {
        collapsed.onConfigure({});
        assert.equal(collapsed.size[1], 100 + 3 * 24, `collapsed reload ${i}`);
    }
    collapsed.widgets.find(w => w.name === "auto_compaction").value = true;
    collapsed.widgets.find(w => w.name === "auto_compaction").callback();
    assert.equal(collapsed.size[1], 100 + 5 * 24);
});

test("Agent layout normalizes saved height on reload and toggling without blank space", () => {
    const widgets = names.map((name, i) => ({ name, value: defaults[i], type: "text",
        computeSize: () => [100, 20] }));
    const node = { comfyClass: "LLMAgentConfig", widgets, properties: {}, inputs: [],
        size: [300, 520], setSize(size) { this.size = size; }, setDirtyCanvas() {},
        computeSize() { return [300, 100 + this.widgets.reduce((sum, w) =>
            sum + (w.type === "hidden" ? 0 : w.computeSize()[1] + 4), 0)]; } };
    layout.nodeCreated(node);
    for (let i = 0; i < 3; i++) {
        node.onConfigure({});
        assert.equal(node.size[1], 100 + 6 * 24, `hidden local web reload ${i}`);
    }
    const web = node.widgets.find(w => w.name === "web_tool");
    web.value = true; web.callback();
    assert.equal(node.size[1], 100 + 7 * 24);
    web.value = false; web.callback();
    assert.equal(node.size[1], 100 + 6 * 24);
});
