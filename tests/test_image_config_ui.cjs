const { test } = require("node:test");
const assert = require("node:assert/strict");
const { registerFrontend } = require("./ui_modules.cjs");

function fixture(saved) {
    const extensions = [];
    registerFrontend({ app: { registerExtension: e => extensions.push(e) }, api: {} });
    const node = { comfyClass: "LLMImageConfig", inputs: [], size: [360, 100],
        widgets: Object.entries({ max_resolution: -1, image_labels: true }).map(([name, value]) => ({
            name, value, type: name === "max_resolution" ? "number" : "toggle", options: {},
        })),
        configure(info) { this.onConfigure(info); } };
    extensions.find(e => e.name === "LLMClient.NodeLayouts").nodeCreated(node);
    if (saved) node.configure(saved);
    return { node, get: name => node.widgets.find(w => w.name === name) };
}

test("Image Config has only a free numeric edge limit and labels; no conditional encoding UI", () => {
    const { node, get } = fixture();
    assert.deepEqual(node.widgets.map(w => w.name), ["max_resolution", "image_labels"]);
    assert.equal(get("max_resolution").value, -1);
    assert.equal(get("max_resolution").type, "number");
    assert.equal(get("max_resolution").options.values, undefined);
    assert.equal(get("image_labels").value, true);
});

test("Image Config named save/reload and duplication preserve independent settings", () => {
    const a = fixture(), independent = fixture();
    a.get("max_resolution").value = 1379;
    a.get("image_labels").value = false;
    const saved = {};
    a.node.onSerialize(saved);
    const b = fixture(JSON.parse(JSON.stringify(saved)));
    assert.deepEqual(b.node.widgets.map(w => [w.name, w.value]),
        a.node.widgets.map(w => [w.name, w.value]));
    assert.equal(independent.get("max_resolution").value, -1);
    assert.equal(independent.get("image_labels").value, true);
});
