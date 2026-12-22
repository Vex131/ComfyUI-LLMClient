const { test } = require("node:test");
const assert = require("node:assert/strict");
const { attachPromptAutoGrow, measurePromptHeight } = require("../web/modules/generate-layout.mjs");

function fixture(names = ["system_prompt", "prompt"], nodeType = null) {
    const listeners = new Map();
    const document = {
        defaultView: { getComputedStyle: () => ({ borderTopWidth: "1px", borderBottomWidth: "1px" }) },
        body: { appendChild() {} },
        createElement() { return {
            style: {}, value: "", setAttribute() {}, remove() {},
            get scrollHeight() {
                const columns = Math.max(1, Math.floor(parseInt(this.style.width) / 10));
                return 8 + 20 * this.value.split("\n").reduce((n, line) => n + Math.max(1, Math.ceil(line.length / columns)), 0);
            },
        }; },
    };
    const widgets = names.map(name => {
        const handlers = new Map();
        listeners.set(name, handlers);
        return { name, value: "", type: "customtext", options: {}, element: {
            tagName: "TEXTAREA", offsetWidth: 300, ownerDocument: document,
            style: { setProperty(key, value) { this[key] = value; } },
            addEventListener(name, cb) { handlers.set(name, cb); },
            removeEventListener(name) { handlers.delete(name); },
        } };
    });
    const queue = [];
    const node = { widgets, inputs: [{ name: "system_prompt_input" }, { name: "prompt_input" }], size: [340, 200],
        comfyClass: nodeType, outputs: [],
        addOutput(name, type) { this.outputs.push({ name, type, links: null }); },
        removeOutput(index) { this.outputs.splice(index, 1); },
        computeSize() { return [340, 100 + widgets.reduce((sum, w) => sum + (w.hidden ? 0 : w.computeSize?.()[1] ?? w.options.getMinHeight?.() ?? 50), 0)]; },
        setSize(size) { this.size = size; this.onResize?.(size); }, setDirtyCanvas() {},
        onConnectionsChange(type, index, linked) { if (!nodeType) widgets[index].hidden = linked; },
        onConfigure(info) { widgets[0].value = info.system; },
    };
    const flush = () => { while (queue.length) queue.shift()(); };
    if (nodeType) {
        node.inputs = [{ name: "text_input" }, { name: "patterns" }];
        const extensions = [];
        require("./ui_modules.cjs").registerFrontend({
            app: { registerExtension: extension => extensions.push(extension), graphToPrompt() {} },
            api: { queuePrompt() {} }, setTimeout: cb => queue.push(cb),
        });
        extensions.find(extension => extension.name === "LLMClient.NodeLayouts").nodeCreated(node);
    } else {
        attachPromptAutoGrow(node, (n, name) => n.widgets.find(w => w.name === name), cb => queue.push(cb));
    }
    flush();
    return { node, widgets, listeners, flush, queue };
}

for (const type of ["LLMPatternExtract", "LLMTypedPatternExtract"]) {
    test(`${type} production text and patterns editors grow independently, restore and clean up`, () => {
        const { node, widgets: [text, patterns], listeners, flush, queue } = fixture(["text", "patterns"], type);
        const declaration = type === "LLMTypedPatternExtract" ? "seed : INT =" : "seed =";
        const edit = (widget, value) => {
            widget.value = value;
            listeners.get(widget.name).get("input")();
            widget.callback?.(value);
            flush();
        };
        assert.equal(text.options.getHeight(), 90);
        assert.equal(patterns.options.getHeight(), 90);
        edit(text, "line\n".repeat(5));
        assert.equal(text.options.getHeight(), 150);
        assert.equal(patterns.options.getHeight(), 90);
        edit(patterns, Array.from({ length: 15 }, (_, i) => `field${i}${declaration.slice(4)}`).join("\n"));
        assert.equal(patterns.options.getHeight(), 230);
        assert.equal(node.outputs.length, 15);
        edit(text, "x".repeat(1000));
        assert.equal(text.options.getHeight(), 230);
        assert.equal(text.element.style.overflowY, "auto");
        assert.equal(patterns.element.style.overflowY, "auto");
        const draft = text.value;
        node.onConnectionsChange(1, 0, true); flush();
        assert.equal(text.options.getHeight(), 0);
        assert.equal(text.value, draft);
        assert.equal(patterns.options.getHeight(), 230);
        node.onConnectionsChange(1, 0, false); flush();
        assert.equal(text.options.getHeight(), 230);
        node.onConfigure({ system: "saved\n".repeat(6) }); flush();
        assert.equal(text.options.getHeight(), 170);
        edit(patterns, declaration);
        edit(text, "");
        assert.equal(text.options.getHeight(), 90);
        assert.equal(patterns.options.getHeight(), 90);
        assert.equal(node.outputs.length, 1);
        assert.deepEqual(widgetsNames(node), ["text", "patterns"]);
        node.onRemoved(); flush();
        assert.equal(listeners.get("text").size, 0);
        assert.equal(listeners.get("patterns").size, 0);
        text.callback?.(); patterns.callback?.(patterns.value);
        assert.equal(queue.length, 0);
    });
}

function widgetsNames(node) {
    return node.widgets.map(widget => widget.name);
}

test("both prompt editors expand independently to ten wrapped lines and shrink to three", () => {
    const { node, widgets: [system, prompt], listeners, flush } = fixture();
    assert.equal(system.options.getMinHeight(), 90);
    assert.deepEqual(system.computeSize(), [0, 90]);
    assert.equal(system.element.style.height, "70px");
    assert.equal(prompt.element.style.height, "70px");
    assert.equal(prompt.options.getMaxHeight(), 90);
    assert.deepEqual(node.size, [340, 280]);
    system.value = "x\n".repeat(5); listeners.get(system.name).get("input")(); flush();
    assert.equal(system.options.getHeight(), 150);
    assert.equal(prompt.options.getHeight(), 90);
    assert.equal(prompt.element.style.height, "70px");
    assert.equal(node.size[1], 340);
    prompt.value = "x".repeat(1000); prompt.callback(); flush();
    assert.equal(prompt.options.getHeight(), 230);
    assert.equal(node.size[1], 480);
    prompt.value = ""; prompt.callback(); flush();
    assert.equal(prompt.options.getHeight(), 90);
    assert.equal(prompt.element.style.height, "70px");
    assert.equal(node.size[1], 340);
    system.value = "x".repeat(150); system.callback(); flush();
    assert.equal(system.options.getHeight(), 130);
    system.element.offsetWidth = 150; node.onResize(); flush();
    assert.equal(system.options.getHeight(), 230);
    system.element.offsetWidth = 600; node.onResize(); flush();
    assert.equal(system.options.getHeight(), 90);
});

test("deferred prompt sizing never arranges an unattached clipboard clone", () => {
    const { node, widgets: [system], flush } = fixture();
    node.arrange = () => { throw new Error("native layout requires graph attachment"); };
    system.value = "clipboard\n".repeat(6);
    system.callback();
    assert.doesNotThrow(flush);
    let arranged = 0;
    node.graph = {};
    node.arrange = () => arranged++;
    system.value = "attached\n".repeat(8);
    system.callback();
    flush();
    assert.equal(arranged, 1);
});

test("workflow restoration and socket visibility retain drafts and recompute node height", () => {
    const { node, widgets: [system, prompt], listeners, flush, queue } = fixture();
    const draft = "saved\n".repeat(12);
    node.onConfigure({system: draft}); flush();
    assert.equal(system.options.getHeight(), 230);
    assert.equal(node.size[1], 420);
    node.onConnectionsChange(1, 0, true); flush();
    assert.equal(system.options.getHeight(), 0);
    assert.equal(node.size[1], 190);
    assert.equal(system.value, draft);
    assert.equal(prompt.options.getHeight(), 90);
    system.computeSize = () => [0, 20]; // host restored legacy sizing callback
    node.onConnectionsChange(1, 0, false); flush();
    assert.equal(system.computeSize()[1], 230);
    assert.equal(system.options.getHeight(), 230);
    assert.equal(node.size[1], 420);
    assert.equal(system.value, draft);
    node.onRemoved();
    assert.equal(listeners.get(system.name).size, 0);
    system.callback(); assert.equal(queue.length, 0);
});

// Exercise the actual production owner, not just the isolated auto-grow helper.
test("production Generate owner composes prompt sizing, visibility, memory and JSON controls", () => {
    const loadUI = require("./ui_modules.cjs");
    const registered = [], queue = [];
    const doc = {
        defaultView: { getComputedStyle: () => ({ borderTopWidth: "1px", borderBottomWidth: "1px" }) },
        body: { appendChild() {} },
        createElement() { return {
            style: {}, value: "", setAttribute() {}, remove() {},
            get scrollHeight() { return 8 + 20 * this.value.split("\n").length; },
        }; },
    };
    const widget = (name, value, prompt = false) => {
        const w = { name, value, type: prompt ? "customtext" : "text", options: {}, computeSize: () => [0, 20] };
        if (prompt) w.element = { tagName: "TEXTAREA", offsetWidth: 300, ownerDocument: doc,
            style: { setProperty(key, value) { this[key] = value; } }, addEventListener() {}, removeEventListener() {} };
        return w;
    };
    const widgets = [widget("system_prompt", "", true), widget("prompt", "", true),
        widget("reasoning_effort", "default"), widget("seed", -1), widget("control_after_generate", "randomize"),
        widget("output_format", "text"), widget("json_schema", ""), widget("json_enforcement", "auto"),
        widget("json_retries", 1), widget("memory", false), widget("sessions", "")];
    const inputs = ["model", "image", "system_prompt_input", "prompt_input"].map(name => ({ name, link: null }));
    let nativeConnections = 0, nativeConfigurations = 0, nativeRemovals = 0;
    const node = { comfyClass: "LLMGenerate", widgets, inputs, properties: {}, size: [340, 200],
        addWidget(type, name, value, callback, options) {
            const w = { type, name, value, callback, options }; widgets.push(w); return w;
        },
        computeSize() { return [340, 100 + widgets.reduce((sum, w) => sum + (w.hidden || w.type === "hidden" ? 0 : w.computeSize?.()[1] ?? 20), 0)]; },
        setSize(size) { this.size = size; this.onResize?.(size); }, setDirtyCanvas() {},
        onConnectionsChange() { ++nativeConnections; return "connection"; },
        onConfigure() { ++nativeConfigurations; return "configuration"; },
        onRemoved() { ++nativeRemovals; return "removed"; },
    };
    const flush = () => { let guard = 0; while (queue.length) { assert.ok(++guard < 100); queue.shift()(); } };
    const api = { fetchApi: async () => ({ ok: true, json: async () => ({ sessions: [] }) }) };
    loadUI.registerFrontend({ app: { registerExtension: e => registered.push(e) }, api,
        crypto: { getRandomValues: arr => arr.fill(1) }, setTimeout: fn => queue.push(fn) });
    const owner = registered.find(e => e.name === "LLMClient.NodeLayouts");
    owner.nodeCreated(node); owner.nodeCreated(node); flush();
    const get = name => widgets.find(w => w.name === name);
    const system = get("system_prompt"), prompt = get("prompt");
    assert.equal(widgets.filter(w => w.name === "session_menu").length, 1);
    assert.equal(system.options.getHeight(), 90); assert.equal(prompt.options.getHeight(), 90);
    const info = { properties: { llmclient_generate_layout: 2 }, widgets_values_named: { system_prompt: "x\n".repeat(7), prompt: "" } };
    assert.equal(node.onConfigure(info), "configuration"); flush();
    assert.equal(nativeConfigurations, 1);
    assert.equal(system.options.getHeight(), 190); assert.equal(prompt.options.getHeight(), 90);
    inputs[2].link = 77;
    assert.equal(node.onConnectionsChange(1, 2, true), "connection"); flush();
    assert.equal(nativeConnections, 1); assert.equal(system.options.getHeight(), 0);
    inputs[2].link = null; node.onConnectionsChange(1, 2, false); flush();
    assert.equal(system.options.getHeight(), 190); assert.equal(system.value, "x\n".repeat(7));
    assert.equal(prompt.options.getHeight(), 90);
    inputs[1].link = 4; node.onConnectionsChange(1, 1, true); flush();
    get("memory").value = true; get("memory").callback();
    assert.equal(get("session_menu").hidden, false);
    assert.equal(get("image_labels"), undefined);
    assert.ok(widgets.indexOf(get("memory")) < widgets.indexOf(get("session_menu")));
    get("output_format").value = "json"; get("output_format").callback();
    assert.equal(get("json_schema").type, "text");
    assert.equal(node.onRemoved(), "removed"); flush();
    assert.equal(nativeRemovals, 1);
});
