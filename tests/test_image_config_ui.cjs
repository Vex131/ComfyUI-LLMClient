const { test } = require("node:test");
const assert = require("node:assert/strict");
const { registerFrontend } = require("./ui_modules.cjs");

function fixture(saved) {
    const extensions = [];
    registerFrontend({ app: { registerExtension: e => extensions.push(e) }, api: {} });
    const node = { comfyClass: "LLMImageConfig", inputs: [], size: [360, 100],
        widgets: Object.entries({ max_megapixels: 0, image_labels: true, include_metadata: true }).map(([name, value]) => ({
            name, value, type: name === "max_megapixels" ? "number" : "toggle", options: {},
        })),
        configure(info) { this.onConfigure(info); } };
    extensions.find(e => e.name === "LLMClient.NodeLayouts").nodeCreated(node);
    if (saved) node.configure(saved);
    return { node, get: name => node.widgets.find(w => w.name === name) };
}

test("Image Config has megapixels, labels and metadata enabled by default; no legacy sizing controls", () => {
    const { node, get } = fixture();
    assert.deepEqual(node.widgets.map(w => w.name), ["max_megapixels", "image_labels", "include_metadata"]);
    assert.equal(get("max_megapixels").value, 0);
    assert.equal(get("max_megapixels").type, "number");
    assert.equal(get("max_megapixels").options.values, undefined);
    assert.equal(get("max_resolution"), undefined);
    assert.equal(get("image_labels").value, true);
    assert.equal(get("include_metadata").value, true);
});

test("Image Config named save/reload and duplication preserve independent settings", () => {
    const a = fixture(), independent = fixture();
    a.get("max_megapixels").value = 0.5;
    a.get("image_labels").value = false;
    a.get("include_metadata").value = false;
    const saved = {};
    a.node.onSerialize(saved);
    const b = fixture(JSON.parse(JSON.stringify(saved)));
    assert.deepEqual(b.node.widgets.map(w => [w.name, w.value]),
        a.node.widgets.map(w => [w.name, w.value]));
    assert.equal(independent.get("max_megapixels").value, 0);
    assert.equal(independent.get("image_labels").value, true);
    assert.equal(independent.get("include_metadata").value, true);
});
