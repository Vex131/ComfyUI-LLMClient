const { test } = require("node:test");
const assert = require("node:assert/strict");
const loadUI = require("./ui_modules.cjs");
const { remapTypedPrompt } = require("../web/modules/misc.mjs");
const extractPromptFixture = require("./fixtures/extract_prompt.cjs");

function host(extra = {}) {
    const extensions = [];
    let prompt;
    const app = { registerExtension: extension => extensions.push(extension), graphToPrompt: () => prompt };
    const api = { queuePrompt: (number, value) => value };
    loadUI.registerFrontend({ ...extra, app, api });
    return { app, api, setPrompt(value) { prompt = value; }, attach(node) {
        extensions.find(extension => extension.name === "LLMClient.NodeLayouts").nodeCreated(node);
    } };
}

function node(type, patterns, outputs = []) {
    return {
        id: 1, comfyClass: type, widgets: [{ name: "patterns", value: patterns }], outputs, inputs: [],
        configure() {},
        removeOutput(i) { this.outputs.splice(i, 1); },
        addOutput(name, type) { this.outputs.push({ name, type, links: null }); },
    };
}

test("normal and typed editor sockets grow to eighty fields without losing linked outputs on shrink", () => {
    const h = host();
    for (const [type, separator, kind] of [
        ["LLMPatternExtract", " =", "STRING"],
        ["LLMTypedPatternExtract", " : INT =", "INT"],
    ]) {
        const patterns = Array.from({ length: 80 }, (_, i) => `field${i}${separator}`).join("\n");
        const n = node(type, patterns);
        h.attach(n);
        assert.equal(n.outputs.length, 80);
        assert.equal(n.outputs[79].type, kind);
        assert.equal(n.outputs[79].label, "field79");
        n.outputs[79].links = [90];
        n.widgets[0].value = `field0${separator}`;
        n.widgets[0].callback(n.widgets[0].value);
        assert.equal(n.outputs.at(-1).links[0], 90);
        assert.equal(n.outputs[0].label, "field0");
        if (type === "LLMTypedPatternExtract") assert.deepEqual(n.outputs.map(output => output.name), ["int", "int_80"]);
        else assert.equal(n.outputs.length, 80);
    }
});

test("extended typed sockets restore by canonical name and survive connected runtime declarations", async () => {
    const h = host();
    const n = node("LLMTypedPatternExtract", "first : INT =");
    h.attach(n);
    const saved = [{ name: "int_8", type: "INT", links: [8] }, { name: "int", type: "INT", links: [1] }];
    n.configure({ outputs: saved });
    // The synchronous configure pass keeps the saved order so host link
    // restoration stays index-consistent; the settle tick re-sorts. The
    // declared socket sorts first; the still-linked extended socket keeps
    // its wire and follows it to the end of the declaration-order list.
    await new Promise(resolve => setTimeout(resolve, 0));
    assert.deepEqual(n.outputs.map(output => [output.name, output.links]), [["int", [1]], ["int_8", [8]]]);
    n.inputs = [{ name: "patterns", link: 1 }];
    n.onConnectionsChange(1);
    assert.ok(n.outputs.some(output => output.name === "int_8" && output.links[0] === 8));
    assert.equal(n.outputs.find(output => output.name === "int").links[0], 1);
});

test("typed sockets follow declaration order and their wires follow the sockets", () => {
    const h = host();
    const n = node("LLMTypedPatternExtract", "seed : INT =\npositive : STRING =");
    n.graph = { links: {} };
    h.attach(n);
    // Declaration order on the canvas, not backend slot order.
    assert.deepEqual(n.outputs.map(output => [output.name, output.label]),
        [["int", "seed"], ["string", "positive"]]);
    n.graph.links[7] = { origin_id: 1, origin_slot: 0 };
    n.outputs[0].links = [7];
    n.widgets[0].value = "positive : STRING =\nseed : INT =";
    n.widgets[0].callback(n.widgets[0].value);
    assert.deepEqual(n.outputs.map(output => [output.name, output.label]),
        [["string", "positive"], ["int", "seed"]]);
    // The wire followed its socket to the new position.
    assert.equal(n.graph.links[7].origin_slot, 1);
    assert.deepEqual(n.outputs[1].links, [7]);
    // Queued prompts still resolve each wire by canonical socket name.
    h.setPrompt({
        workflow: { nodes: [{ id: 1, type: n.comfyClass, outputs: n.outputs }] },
        output: { 1: { class_type: n.comfyClass, inputs: {} },
            2: { class_type: "Sink", inputs: { s: ["1", 1], t: ["1", 0] } } },
    });
    const mapped = h.app.graphToPrompt();
    assert.deepEqual(mapped.output[2].inputs.s, ["1", 1]);
    assert.deepEqual(mapped.output[2].inputs.t, ["1", 0]);
});

test("hosts without the prompt mapper keep the fixed backend slot order", () => {
    const extensions = [];
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI.registerFrontend({ app, api: {} });
    const n = node("LLMTypedPatternExtract", "seed : INT =\npositive : STRING =");
    extensions.find(extension => extension.name === "LLMClient.NodeLayouts").nodeCreated(n);
    // Without the mapper, display positions are backend indices, so the
    // compacted slot order is kept instead of declaration order.
    assert.deepEqual(n.outputs.map(output => output.name), ["string", "int"]);
});

test("linked patterns hide declarations and keep sockets in place", () => {
    const h = host();
    const n = node("LLMTypedPatternExtract", "seed : INT =");
    h.attach(n);
    assert.deepEqual(n.outputs.map(output => output.name), ["int"]);
    n.inputs = [{ name: "patterns", link: 3 }];
    n.widgets[0].value = "positive : STRING =\nseed : INT =";
    n.widgets[0].callback(n.widgets[0].value);
    // Runtime declarations are unknown: the existing socket stays put and
    // compatibility sockets append in fixed slot order.
    assert.equal(n.outputs[0].name, "int");
    assert.equal(n.outputs[1].name, "string");
    assert.equal(n.outputs.length, 16);
});

test("normal connected patterns retain known declaration growth and existing linked sockets", () => {
    const h = host();
    const n = node("LLMPatternExtract", "first =");
    h.attach(n);
    n.inputs = [{ name: "patterns", link: 5 }];
    n.widgets[0].value = Array.from({ length: 30 }, (_, i) => `v${i} =`).join("\n");
    n.widgets[0].callback(n.widgets[0].value);
    assert.equal(n.outputs.length, 30);
    n.outputs[29].links = [9];
    n.widgets[0].value = "first =";
    n.widgets[0].callback(n.widgets[0].value);
    assert.equal(n.outputs.length, 30);
    assert.deepEqual(n.outputs[29].links, [9]);
});

test("extended outputs queue genuine typed routers and map only once", async () => {
    const h = host();
    const n = node("LLMTypedPatternExtract", Array.from({ length: 8 }, (_, i) => `v${i} : INT =`).join("\n"));
    h.attach(n);
    const prompt = {
        workflow: { nodes: [{ id: 1, type: n.comfyClass, outputs: n.outputs }] },
        output: { 1: { class_type: n.comfyClass, inputs: {} },
            2: { class_type: "Sink", inputs: { a: ["1", 7], b: ["1", 7], first: ["1", 0] } },
            "1:llmclient-field:29": { class_type: "Unrelated", inputs: {} } },
    };
    h.setPrompt(prompt);
    const mapped = h.app.graphToPrompt();
    assert.deepEqual(mapped.output[2].inputs.first, ["1", 1]);
    assert.deepEqual(mapped.output[2].inputs.a, ["1:llmclient-field:29:1", 1]);
    assert.deepEqual(mapped.output[2].inputs.b, mapped.output[2].inputs.a);
    assert.deepEqual(mapped.output["1:llmclient-field:29:1"], {
        class_type: "LLMExtractOutput", inputs: { fields: ["1", 16], index: 29 },
    });
    const snapshot = JSON.stringify(mapped);
    await h.api.queuePrompt(0, mapped);
    assert.equal(JSON.stringify(mapped), snapshot);
    await h.api.queuePrompt(0, structuredClone(mapped));
    assert.equal(JSON.stringify(mapped), snapshot);
});

test("multi-stage fixture serializes both node kinds without changing the saved workflow", () => {
    const prompt = extractPromptFixture();
    assert.equal(prompt.workflow.nodes[0].outputs.length, 40);
    assert.equal(prompt.workflow.nodes[1].outputs.length, 30);
    assert.deepEqual(prompt.output["typed-sink9"].inputs.i, ["typed:llmclient-field:37", 1]);
    assert.deepEqual(prompt.output["plain-sink29"].inputs.s, ["plain:llmclient-field:29", 0]);
    assert.deepEqual(prompt.output["plain:llmclient-field:29"].inputs, { fields: ["plain", 12], index: 29 });
});

test("explicit internal bundle links survive API import and do not become recursive routers", () => {
    for (const [type, index] of [["LLMPatternExtract", 12], ["LLMTypedPatternExtract", 16]]) {
        const prompt = { workflow: { nodes: [{ id: 1, type,
            outputs: [{ name: "fields", type: "LLM_EXTRACTED_FIELDS" }] }] },
            output: { 1: { class_type: type, inputs: {} },
                2: { class_type: "LLMExtractOutput", inputs: { fields: ["1", 0], index: 80 } } } };
        remapTypedPrompt(prompt);
        assert.deepEqual(prompt.output[2].inputs.fields, ["1", index]);
        assert.equal(Object.keys(prompt.output).length, 2);
    }
});

test("unresolvable saved typed slots reject atomically without changing other links", () => {
    const prompt = {
        workflow: { nodes: [{ id: 1, type: "LLMTypedPatternExtract",
            outputs: [{ name: "int_8", type: "INT" }, { name: "invalid", type: "INT" }] }] },
        output: { 1: { class_type: "LLMTypedPatternExtract", inputs: {} },
            2: { class_type: "Sink", inputs: { a: ["1", 0], b: ["1", 1] } } },
    };
    const original = JSON.stringify(prompt);
    assert.throws(() => remapTypedPrompt(prompt), /cannot safely resolve extract output/);
    assert.equal(JSON.stringify(prompt), original);
});

test("both extract nodes leave help to the native host without widgets, alerts or help fetches", () => {
    const h = host({ alert() { assert.fail("Node help must never open a browser alert"); } });
    h.api.fetchApi = () => assert.fail("Node construction must not fetch custom help");
    for (const kind of ["LLMPatternExtract", "LLMTypedPatternExtract"]) {
        const n = node(kind, kind === "LLMPatternExtract" ? "positive =" : "positive : STRING =");
        const originalWidgets = [...n.widgets];
        const original = n.widgets[0].value;
        n.addWidget = () => assert.fail("Extraction must not add a custom help widget row");
        h.attach(n);
        assert.deepEqual(n.widgets, originalWidgets);
        assert.equal(n.widgets[0].value, original);
        n.configure({ outputs: n.outputs });
        assert.deepEqual(n.widgets, originalWidgets);
        assert.equal(n.widgets[0].value, original);
    }
});
