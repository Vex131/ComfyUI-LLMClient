const { test } = require("node:test");
const assert = require("node:assert/strict");
const { attachPromptAutoGrow, measurePromptHeight } = require("../web/modules/generate-layout.mjs");

function fixture() {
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
    const widgets = ["system_prompt", "prompt"].map(name => {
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
        computeSize() { return [340, 100 + widgets.reduce((sum, w) => sum + (w.hidden ? 0 : w.computeSize?.()[1] ?? w.options.getMinHeight?.() ?? 50), 0)]; },
        setSize(size) { this.size = size; this.onResize?.(size); }, setDirtyCanvas() {},
        onConnectionsChange(type, index, linked) { widgets[index].hidden = linked; },
        onConfigure(info) { widgets[0].value = info.system; },
    };
    const flush = () => { while (queue.length) queue.shift()(); };
    attachPromptAutoGrow(node, (n, name) => n.widgets.find(w => w.name === name), cb => queue.push(cb));
    flush();
    return { node, widgets, listeners, flush, queue };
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
