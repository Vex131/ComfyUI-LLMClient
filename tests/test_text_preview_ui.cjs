const { test } = require("node:test");
const assert = require("node:assert/strict");
const { register } = require("../web/modules/text-preview.mjs");

function setup(clipboard, succeeds = false) {
    const created = [];
    const document = {
        body: { append(element) { created.push(element); } },
        createElement(tag) {
            const el = { tag, style: {}, children: [], textContent: "", value: "",
                append(...items) { this.children.push(...items); },
                setAttribute() {}, focus() {}, select() { this.selected = true; },
                remove() { this.removed = true; } };
            return el;
        },
        execCommand() { return succeeds; },
    };
    let extension;
    register({ app: { registerExtension(value) { extension = value; } }, document, navigator: { clipboard } });
    const node = () => {
        const n = { comfyClass: "LLMTextPreview", properties: {}, widgets: [], size: [300, 200],
            addDOMWidget(name, type, element, options) {
                const widget = { name, type, element, options, value: "" };
                this.widgets.push(widget); return widget;
            },
            setSize(size) { this.size = size; },
            setDirtyCanvas() {},
            setDirty() { throw new Error("workflow dirty notification"); },
            onExecuted(data) { this.previous = data; },
        };
        extension.nodeCreated(n);
        const root = n.widgets[0].element;
        const [counts, textarea, buttons, status] = root.children;
        return { n, counts, textarea, copy: buttons.children[0], clear: buttons.children[1], status };
    };
    return { node, document, created, extension };
}
function deliver(node, text, truncated = false) {
    node.onExecuted({ llm_text_preview: [{ text, codepoints: Array.from(text).length,
        lines: text ? text.split("\n").length : 0, bytes: Buffer.byteLength(text), truncated }] });
}

test("execution replaces, isolates, bounds and never serializes payload", async () => {
    let copied;
    const host = setup({ async writeText(value) { copied = value; } });
    const a = host.node(), b = host.node();
    const text = "<img onerror=bad>" + "😀".repeat(20000);
    deliver(a.n, text);
    assert.equal(a.n.previous.llm_text_preview, undefined);
    assert.equal(b.textarea.value, "");
    assert.equal(a.textarea.readOnly, true);
    assert.match(a.textarea.title, /Read-only.*shortened/);
    assert.match(a.copy.title, /all available.*not shown/);
    assert.match(a.clear.title, /preview only.*source/);
    assert.deepEqual(a.n.size, [300, 200]);
    assert.ok(Buffer.byteLength(a.textarea.value) <= 65536);
    assert.match(a.counts.textContent, /display truncated/);
    assert.equal(a.n.widgets[0].serialize, false);
    assert.equal(a.n.widgets[0].options.serialize, false);
    assert.equal(a.n.widgets[0].computeSize, undefined);
    assert.equal(a.n.widgets[0].options.getMinHeight(), 90);
    assert.equal(a.n.widgets[0].options.getMaxHeight, undefined);
    assert.equal(a.n.widgets[0].value, "");
    assert.deepEqual(a.n.properties, {});
    await a.copy.onclick();
    assert.equal(copied, text);
    for (let i = 0; i < 20; i++) deliver(a.n, String(i), true);
    assert.equal(a.textarea.value, "19");
    assert.equal(a.copy.textContent, "Copy available preview");
    deliver(a.n, "");
    assert.equal(a.textarea.value, "");
    assert.equal(a.copy.textContent, "Copy");
    deliver(a.n, "secret");
    a.n.onExecuted({ error: ["synthetic failure"] });
    assert.equal(a.textarea.value, "secret");
    a.clear.onclick();
    assert.equal(a.textarea.value, "");
    assert.match(a.counts.textContent, /^0 codepoints/);
    a.n.onRemoved();
    deliver(a.n, "later");
    assert.equal(a.textarea.value, "");
    assert.equal(host.node().textarea.value, "");
});

test("metadata describes full source and nodes remain isolated on removal", () => {
    const host = setup();
    const a = host.node(), duplicate = host.node();
    a.n.onExecuted({ llm_text_preview: [{ text: "retained", codepoints: 900, lines: 42, bytes: 1200, truncated: true }] });
    assert.match(a.counts.textContent, /900 codepoints · 42 lines · 1200 bytes/);
    assert.equal(a.copy.textContent, "Copy available preview");
    deliver(duplicate.n, "independent");
    a.n.onRemoved();
    assert.equal(duplicate.textarea.value, "independent");
    duplicate.n.size = [500, 400];
    deliver(duplicate.n, "updated");
    assert.deepEqual(duplicate.n.size, [500, 400]);
    const unrelated = { comfyClass: "LLMChat", addDOMWidget() { throw Error("unrelated node"); } };
    host.extension.nodeCreated(unrelated);
});

test("rejected clipboard falls back to execCommand with full retained text", async () => {
    const host = setup({ async writeText() { throw Error("not allowed"); } }, true);
    const a = host.node();
    deliver(a.n, "x".repeat(70000), true);
    await a.copy.onclick();
    assert.equal(host.created[0].value.length, 70000);
    assert.equal(host.created[0].removed, true);
    assert.equal(a.textarea.value.length, 65536);
    assert.equal(a.status.textContent, "Copied");
});

test("remote clipboard fallback selects visible text with instructions", async () => {
    const host = setup(undefined);
    const a = host.node();
    deliver(a.n, "x".repeat(70000));
    await a.copy.onclick();
    assert.equal(host.created[0].value.length, 70000);
    assert.equal(host.created[0].removed, true);
    assert.equal(a.textarea.value.length, 65536);
    assert.equal(a.textarea.selected, true);
    assert.match(a.status.textContent, /Ctrl\+C/);
});


test("compact preview follows native text sizing and hides unused status space", async () => {
    const host = setup({ async writeText() {} });
    const a = host.node();
    assert.equal(a.textarea.className, "comfy-multiline-input");
    assert.match(a.textarea.style.cssText, /font-size:var\(--comfy-textarea-font-size,10px\)/);
    assert.match(a.textarea.style.cssText, /font-family:monospace/);
    assert.match(a.textarea.style.cssText, /flex:1 1 0/);
    assert.equal(a.status.style.display, "none");
    deliver(a.n, "normal preview");
    assert.equal(a.counts.style.whiteSpace, "nowrap");
    assert.equal(a.counts.title, a.counts.textContent);
    await a.copy.onclick();
    assert.equal(a.status.style.display, "block");
    deliver(a.n, "next");
    assert.equal(a.status.style.display, "none");
    deliver(a.n, "truncated", true);
    assert.equal(a.counts.style.whiteSpace, "normal");
    assert.match(a.counts.textContent, /delivery truncated/);
    a.clear.onclick();
    assert.equal(a.counts.style.whiteSpace, "nowrap");
    assert.equal(a.status.style.display, "none");
});
