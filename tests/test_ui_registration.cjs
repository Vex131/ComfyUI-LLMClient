const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const loadUI = require("./ui_modules.cjs");
const { NODE_FEATURES, registerNodeLayouts } = require("../web/nodes/layouts.mjs");
const { hookNode } = require("../web/shared/lifecycle.mjs");

test("entry registers every feature once and host discovers only the entry", () => {
    const files = fs.readdirSync("web/modules");
    assert.ok(files.length > 1);
    assert.ok(files.every(file => file.endsWith(".mjs")));
    const entry = fs.readFileSync("web/llmclient.js", "utf8");
    assert.match(entry, /registerFrontend\(\{ app, api, getWidget, setButtonLabel \}\)/);
    const catalog = fs.readFileSync("web/register.mjs", "utf8");
    const imports = [...catalog.matchAll(/from "\.\/modules\/([^"]+)"/g)].map(m => m[1]);
    assert.deepEqual(imports.slice().sort(), files.slice().sort());
    const names = [];
    loadUI({ app: { registerExtension: extension => names.push(extension.name) }, api: {} });
    assert.equal(names.length, 18);
    assert.ok(names.includes("LLMClient.ExecutionStatus"));
    assert.equal(new Set(names).size, names.length);
    const registered = [];
    loadUI.registerFrontend({ app: { registerExtension: extension => registered.push(extension) }, api: {} });
    assert.deepEqual(registered.map(e => e.name), ["LLMClient.NodeLayouts", "LLMClient.Vault"]);
    assert.equal(registered[1].bottomPanelTabs[0].id, "LLMClient.Vault");
    assert.deepEqual(fs.readdirSync("web").filter(f => path.extname(f) === ".js"), ["llmclient.js"]);
});

test("one explicit owner dispatches all node features once in historical order", () => {
    const features = [], calls = [], registered = [];
    loadUI({ app: { registerExtension: e => features.push(e.nodeCreated ? {
        name: e.name, nodeCreated: node => calls.push([node.comfyClass, e.name]),
    } : e) }, api: {} });
    registerNodeLayouts({ registerExtension: e => registered.push(e) }, features);
    for (const [comfyClass, plan] of Object.entries(NODE_FEATURES)) {
        const node = { comfyClass };
        registered[0].nodeCreated(node);
        registered[0].nodeCreated(node);
        const expected = plan.map(name => `LLMClient.${name}`);
        assert.deepEqual(calls.filter(c => c[0] === comfyClass).map(c => c[1]), expected);
        assert.deepEqual(features.filter(e => expected.includes(e.name)).map(e => e.name), expected);
    }
    assert.throws(() => registerNodeLayouts({ registerExtension() {} }, features.slice(1)), /catalog/);
});

test("composed hooks retain receiver, native result, before/after ordering and error propagation", () => {
    const calls = [];
    const node = { onConfigure(arg) { assert.equal(this, node); calls.push(`native ${arg}`); return 42; } };
    hookNode(node, "onConfigure", { before: arg => calls.push(`before1 ${arg}`), after: arg => calls.push(`after1 ${arg}`) });
    const original = node.onConfigure;
    hookNode(node, "onConfigure", { before: arg => calls.push(`before2 ${arg}`), after: arg => calls.push(`after2 ${arg}`) });
    assert.equal(node.onConfigure, original);
    assert.equal(node.onConfigure("x"), 42);
    assert.deepEqual(calls, ["before2 x", "before1 x", "native x", "after1 x", "after2 x"]);
    const bad = { onConfigure() { throw new Error("native"); } };
    hookNode(bad, "onConfigure", { after: () => assert.fail("after must not run") });
    assert.throws(() => bad.onConfigure(), /native/);
});
