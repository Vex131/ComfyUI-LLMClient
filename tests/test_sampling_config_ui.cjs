const { test } = require("node:test");
const assert = require("node:assert/strict");
const { registerFrontend } = require("./ui_modules.cjs");

const names = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty"];
const flag = name => `${name}_use_provider_default`;
const values = [-1, -1, -1, .05, 1, 0, 0];
const order = [...names.flatMap(n => [flag(n), n]), "max_output_tokens", "timeout_seconds"];
function fixture(saved, inputs = []) {
    const extensions = [], prompts = [];
    const app = { registerExtension: e => extensions.push(e),
        canvas: { prompt: (name, value, callback) => prompts.push({ name, value, callback }) } };
    registerFrontend({ app, api: {} });
    const defaults = Object.fromEntries(names.flatMap((name, i) => [[name, values[i]], [flag(name), true]]));
    const node = { comfyClass: "LLMModelConfig", inputs, size: [420, 400],
        widgets: Object.entries({ ...defaults, max_output_tokens: -1, timeout_seconds: 300 }).map(([name, value]) =>
            ({ name, value, type: typeof value === "boolean" ? "toggle" : "number", options: {} })),
        addCustomWidget(widget) { this.widgets.push(widget); return widget; },
        onConfigure() { this.configured = (this.configured || 0) + 1; },
        onSerialize() { this.serialized = (this.serialized || 0) + 1; },
        onConnectionsChange() { this.connectionsChanged = (this.connectionsChanged || 0) + 1; },
        configure(info) {
            if (info.properties) this.properties = { ...info.properties };
            info.widgets_values?.forEach((v, i) => { if (this.widgets[i]) this.widgets[i].value = v; });
            this.onConfigure(info);
        },
    };
    extensions.find(e => e.name === "LLMClient.NodeLayouts").nodeCreated(node);
    if (saved) node.configure(saved);
    const get = name => node.widgets.find(w => w.name === name);
    const click = (name, x = 100) => get(name).mouse({ type: "pointerdown" }, [x, 0], node);
    return { node, get, click, prompts };
}
const row = name => `__sampling_${name}`;
const save = node => {
    const data = { widgets_values: node.widgets.filter(w => w.serialize !== false).map(w => w.value) };
    node.onSerialize(data);
    return JSON.parse(JSON.stringify(data));
};
const visible = node => node.widgets.filter(w => w.type !== "hidden" && !w.type.startsWith("converted-widget")).map(w => w.name);

test("compact default rows, numeric editing, reset and validation", () => {
    const f = fixture();
    assert.deepEqual(visible(f.node), [row("temperature"), row("top_p"), row("top_k"), row("min_p"),
        "__sampling_penalties", "max_output_tokens", "timeout_seconds"]);
    f.click(row("temperature"));
    assert.equal(f.get(flag("temperature")).value, true);
    assert.equal(f.get("temperature").value, 1);
    f.prompts.pop().callback(null);
    assert.equal(f.get(flag("temperature")).value, true);
    f.click(row("temperature")); f.prompts.pop().callback("5");
    assert.equal(f.get(flag("temperature")).value, true);
    f.click(row("temperature")); f.prompts.pop().callback("-.5");
    assert.equal(f.get(flag("temperature")).value, true);
    f.click(row("temperature"));
    f.prompts.pop().callback("2.75");
    assert.equal(f.get("temperature").value, 2.75);
    assert.equal(f.get(flag("temperature")).value, false);
    f.click(row("temperature"));
    f.prompts.pop().callback("5");
    assert.equal(f.get("temperature").value, 2.75);
    f.click(row("temperature"), 400);
    assert.equal(f.get(flag("temperature")).value, true);
    assert.equal(f.get("temperature").value, 2.75);
});

test("edits notify graph, disclose preserves width, and controls carry tooltips", () => {
    const f = fixture(), events = [];
    f.node.graph = { beforeChange: () => events.push("before"), afterChange: () => events.push("after"),
        change: () => events.push("change") };
    f.node.computeSize = () => [100, 250];
    f.node.setSize = size => { f.node.size = size; };
    assert.ok(f.get(row("temperature")).tooltip);
    assert.ok(f.get("__sampling_penalties").tooltip);
    f.click("__sampling_penalties");
    assert.deepEqual(f.node.size, [420, 250]);
    f.click(row("temperature")); f.prompts.pop().callback(null);
    assert.deepEqual(events, []);
    f.click(row("temperature")); f.prompts.pop().callback(".4");
    f.click(row("temperature"), 400);
    assert.deepEqual(events, ["before", "after", "change", "before", "after", "change"]);
});

test("penalties collapse retains negative overrides and explicit top_k -1", () => {
    const f = fixture();
    f.click(row("top_k")); f.prompts.pop().callback("-1");
    f.click("__sampling_penalties");
    for (const [name, value] of [["frequency_penalty", "-1"], ["presence_penalty", "-2"]]) {
        f.click(row(name)); f.prompts.pop().callback(value);
    }
    f.click("__sampling_penalties");
    assert.equal(f.get(row("frequency_penalty")).type, "hidden");
    const data = save(f.node);
    for (const saved of [data, { widgets_values: data.widgets_values }]) {
        const restored = fixture(saved);
        assert.equal(restored.get("top_k").value, -1);
        assert.equal(restored.get(flag("top_k")).value, false);
        assert.equal(restored.get("frequency_penalty").value, -1);
        assert.equal(restored.get(flag("frequency_penalty")).value, false);
        assert.equal(restored.get("presence_penalty").value, -2);
    }
    assert.equal(fixture().get(flag("frequency_penalty")).value, true);
});

test("legacy positional and named records migrate without losing limits", () => {
    const five = [.7, -1, 40, 512, 900];
    const thirteen = [.7, -1, 40, false, .2, false, 1.5, false, -1, false, -2, 512, 900];
    const named = { temperature: .7, top_p: -1, top_k: 40, max_output_tokens: 512, timeout_seconds: 900,
        frequency_penalty_use_provider_default: false, frequency_penalty: -1 };
    for (const saved of [{ widgets_values: five }, { widgets_values: thirteen }, { widgets_values_named: named }]) {
        const f = fixture(saved);
        assert.equal(f.get("temperature").value, .7);
        assert.equal(f.get(flag("temperature")).value, false);
        assert.equal(f.get(flag("top_p")).value, true);
        assert.equal(f.get("top_p").value, 1);
        assert.equal(f.get("top_k").value, 40);
        assert.equal(f.get(flag("top_k")).value, false);
        assert.equal(f.get("max_output_tokens").value, 512);
        assert.equal(f.get("timeout_seconds").value, 900);
        if (saved.widgets_values?.length === 13 || saved.widgets_values_named) {
            assert.equal(f.get(flag("frequency_penalty")).value, false);
            assert.equal(f.get("frequency_penalty").value, -1);
        }
    }
});

test("legacy negative sampling values are defaults without overriding explicit new flags", () => {
    const old5 = [-.5, -.5, -1, 512, 900];
    const old13 = [-.5, -.5, -1, false, .2, false, 1.5, false, -1, false, -2, 512, 900];
    for (const saved of [{ widgets_values: old5 }, { widgets_values: old13 },
        { widgets_values_named: { temperature: -.5, top_p: -.5, top_k: -1 } }]) {
        const f = fixture(saved);
        for (const name of ["temperature", "top_p", "top_k"])
            assert.equal(f.get(flag(name)).value, true);
    }
    const explicit = fixture({ widgets_values_named: { top_k: -1, top_k_use_provider_default: false } });
    assert.equal(explicit.get("top_k").value, -1);
    assert.equal(explicit.get(flag("top_k")).value, false);
});

test("API primitives, connected inputs and native callbacks remain intact", () => {
    const f = fixture(undefined, [{ name: "top_k", widget: { name: "top_k" }, link: 7 }]);
    assert.equal(f.get(flag("top_k")).value, false);
    assert.equal(f.get(row("top_k")).type, "hidden");
    assert.equal(f.node.inputs[0].link, 7);
    let called = 0;
    f.get("min_p").callback = () => called++;
    f.click(row("min_p")); f.prompts.pop().callback(".25");
    assert.equal(called, 1);
    const data = save(f.node);
    assert.equal(typeof data.widgets_values_named.min_p, "number");
    assert.equal(typeof data.widgets_values_named.min_p_use_provider_default, "boolean");
    assert.ok(!Object.keys(data.widgets_values_named).some(n => n.startsWith("__sampling_")));
    assert.equal(data.widgets_values.length, order.length);
    assert.deepEqual(f.node.widgets.filter(w => w.serialize !== false).map(w => w.name), order);
    assert.equal(f.node.serialized, 1);
    f.node.configure(data);
    assert.equal(f.node.configured, 1);
    f.node.onConnectionsChange();
    assert.equal(f.node.connectionsChanged, 1);
    assert.equal(f.node.inputs[0].link, 7);
});

test("sampling input menu exposes only real numeric sockets and preserves selection", () => {
    const f = fixture(undefined, [{ name: "top_k", widget: { name: "top_k" }, link: null }]);
    const menu = [];
    f.node.getExtraMenuOptions(null, menu);
    const top = menu.find(item => item.content === "Sampling inputs").submenu.options
        .find(item => item.content === "Use input: top_k");
    top.callback();
    assert.equal(f.node.inputs[0].widget, undefined);
    assert.equal(f.get(row("top_k")).type, "hidden");
    assert.deepEqual(f.node.properties.llmclient_sampling_inputs, ["top_k"]);
    const reopened = fixture({ properties: f.node.properties },
        [{ name: "top_k", widget: { name: "top_k" }, link: null }]);
    assert.equal(reopened.node.inputs[0].widget, undefined);
    const next = [];
    reopened.node.getExtraMenuOptions(null, next);
    next[0].submenu.options.find(item => item.content === "Use widget: top_k").callback();
    assert.equal(reopened.node.inputs[0].widget.name, "top_k");
    assert.equal(reopened.get(row("top_k")).type, "custom");
});

function recordingCanvas() {
    const ops = [];
    const ctx = {
        fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left", textBaseline: "alphabetic",
        save() { ops.push(["save"]); },
        restore() { ops.push(["restore"]); },
        beginPath() { ops.push(["beginPath"]); },
        roundRect(...args) { ops.push(["roundRect", ...args]); },
        moveTo(...args) { ops.push(["moveTo", ...args]); },
        lineTo(...args) { ops.push(["lineTo", ...args]); },
        fill() { ops.push(["fill", ctx.fillStyle]); },
        stroke() { ops.push(["stroke", ctx.strokeStyle, ctx.lineWidth]); },
        fillText(text, x, y) {
            ops.push(["fillText", text, x, y, ctx.textAlign, ctx.fillStyle, ctx.font, ctx.textBaseline]);
        },
        measureText(text) { return { width: String(text).length * 6 }; },
    };
    return { ctx, ops };
}

test("sampling rows match native ComfyUI capsule, arrows and typography", () => {
    const f = fixture(), { ctx, ops } = recordingCanvas();
    f.get(row("temperature")).draw(ctx, f.node, 300, 40, 20);
    assert.deepEqual(ops.find(op => op[0] === "roundRect"), ["roundRect", 15, 40, 270, 20, [10]]);
    assert.deepEqual(ops.filter(op => op[0] === "fill"), [["fill", "#222"], ["fill", "#ddd"], ["fill", "#ddd"]]);
    assert.deepEqual(ops.find(op => op[0] === "stroke"), ["stroke", "#666", 1]);
    assert.deepEqual(ops.filter(op => op[0] === "moveTo" || op[0] === "lineTo").map(op => op.slice(1)),
        [[31, 45], [21, 50], [31, 55], [269, 45], [279, 50], [269, 55]]);
    assert.deepEqual(ops.filter(op => op[0] === "fillText"), [
        ["fillText", "temperature", 35, 54, "left", "#999", "normal 12px Inter", "alphabetic"],
        ["fillText", "Default", 250, 54, "right", "#ddd", "normal 12px Inter", "alphabetic"],
    ]);
    assert.deepEqual(ops.at(-1), ["restore"]);
});

test("penalties disclosure uses aligned label and larger responsive chevron", () => {
    const f = fixture();
    f.get("frequency_penalty_use_provider_default").value = false;
    const collapsed = recordingCanvas();
    f.get("__sampling_penalties").draw(collapsed.ctx, f.node, 300, 40, 20);
    assert.deepEqual(collapsed.ops.filter(op => op[0] === "fill"),
        [["fill", "#222"], ["fill", "#ddd"]]);
    assert.deepEqual(collapsed.ops.filter(op => op[0] === "moveTo" || op[0] === "lineTo").map(op => op.slice(1)),
        [[21, 44], [31, 50], [21, 56]]);
    assert.deepEqual(collapsed.ops.filter(op => op[0] === "fillText"), [
        ["fillText", "Penalties", 35, 54, "left", "#999", "normal 12px Inter", "alphabetic"],
        ["fillText", "1 active", 250, 54, "right", "#ddd", "normal 12px Inter", "alphabetic"],
    ]);
    f.click("__sampling_penalties");
    const expanded = recordingCanvas();
    f.get("__sampling_penalties").draw(expanded.ctx, f.node, 300, 40, 20);
    assert.deepEqual(expanded.ops.filter(op => op[0] === "moveTo" || op[0] === "lineTo").map(op => op.slice(1)),
        [[21, 44], [31, 44], [26, 56]]);
    assert.deepEqual(expanded.ops.filter(op => op[0] === "fillText").map(op => [op[1], op[2], op[3]]), [
        ["Penalties", 35, 54],
        ["", 250, 54],
    ]);
});

test("row drawing follows LiteGraph theme constants and truncates long labels", () => {
    const previous = globalThis.LiteGraph;
    globalThis.LiteGraph = {
        WIDGET_BGCOLOR: "#111", WIDGET_OUTLINE_COLOR: "#222",
        WIDGET_TEXT_COLOR: "#333", WIDGET_SECONDARY_TEXT_COLOR: "#444",
        NODE_SUBTEXT_SIZE: 13, NODE_FONT: "TestFont",
    };
    try {
        const f = fixture(), { ctx, ops } = recordingCanvas();
        f.get(row("temperature")).draw(ctx, f.node, 140, 0, 20);
        assert.deepEqual(ops.find(op => op[0] === "fill"), ["fill", "#111"]);
        assert.deepEqual(ops.find(op => op[0] === "stroke"), ["stroke", "#222", 1]);
        const texts = ops.filter(op => op[0] === "fillText");
        assert.deepEqual(texts[0].slice(1), ["…", 35, 14, "left", "#444", "normal 13px TestFont", "alphabetic"]);
        assert.deepEqual(texts[1].slice(1), ["Default", 90, 14, "right", "#333", "normal 13px TestFont", "alphabetic"]);
    } finally {
        if (previous === undefined) delete globalThis.LiteGraph;
        else globalThis.LiteGraph = previous;
    }
});
