const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const loadUI = require("./ui_modules.cjs");

test("entry registers every feature once and host discovers only the entry", () => {
    const files = fs.readdirSync("web/modules");
    assert.ok(files.length > 1);
    assert.ok(files.every(file => file.endsWith(".mjs")));
    const entry = fs.readFileSync("web/llmclient.js", "utf8");
    const imports = [...entry.matchAll(/from "\.\/modules\/([^"]+)"/g)].map(m => m[1]);
    assert.deepEqual(imports.slice().sort(), files.slice().sort());
    const names = [];
    loadUI({ app: { registerExtension: extension => names.push(extension.name) }, api: {} });
    assert.equal(names.length, 14);
    assert.equal(new Set(names).size, names.length);
    assert.deepEqual(fs.readdirSync("web").filter(f => path.extname(f) === ".js"), ["llmclient.js"]);
});
