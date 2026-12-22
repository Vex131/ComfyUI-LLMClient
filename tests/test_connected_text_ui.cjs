const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const loadUI = require("./ui_modules.cjs");

test("connected text overrides hide and restore the editor and node size", async () => {
    const extensions = [];
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api: {}, console, setTimeout });
    const originalSize = () => [200, 100];
    const text = { name: "text", value: "keep me", type: "customtext",
        element: { style: { display: "" } }, computeSize: originalSize };
    const patterns = { name: "patterns", element: { style: { display: "" } } };
    const node = {
        comfyClass: "LLMPatternExtract", widgets: [text, patterns],
        inputs: [{ name: "text_input", link: null }], size: [400, 300],
        computeSize() { return [200, text.type === "hidden" ? 160 : 260]; },
        setSize(size) { this.size = size; }, setDirtyCanvas() {},
    };
    extensions.find(e => e.name === "LLMClient.ConnectedText").nodeCreated(node);
    node.onConnectionsChange(1, 0, true);
    assert.equal(text.element.style.display, "none");
    assert.equal(text.type, "hidden");
    assert.equal(node.size[1], 160);
    assert.equal(patterns.element.style.display, "");
    node.onConnectionsChange(1, 0, false);
    assert.equal(text.element.style.display, "");
    assert.equal(text.computeSize, originalSize);
    assert.equal(text.value, "keep me");
    assert.equal(node.size[1], 300);
    node.inputs[0].link = 42;
    node.onConfigure();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(text.element.style.display, "none");
});

test("typed extract connected text hides the editor without changing typed output links", () => {
    const extensions = [];
    loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, console, setTimeout });
    const text = { name: "text", value: "saved", type: "customtext",
        element: { style: { display: "" } }, computeSize: () => [200, 100] };
    const outputs = ["STRING", "INT", "FLOAT", "BOOLEAN"].map((type, i) =>
        ({ name: type.toLowerCase(), type, links: [i + 10] }));
    const node = { comfyClass: "LLMTypedPatternExtract", widgets: [text], outputs,
        inputs: [{ name: "text_input", link: null }], setDirtyCanvas() {} };
    extensions.find(e => e.name === "LLMClient.ConnectedText").nodeCreated(node);
    node.onConnectionsChange(1, 0, true);
    assert.equal(text.type, "hidden");
    node.onConnectionsChange(1, 0, false);
    assert.equal(text.value, "saved");
    assert.deepEqual(outputs.map(o => [o.type, o.links[0]]),
        [["STRING", 10], ["INT", 11], ["FLOAT", 12], ["BOOLEAN", 13]]);
});

test("typed sockets compact by canonical identity and map once at execution", async () => {
    const extensions = [];
    let prompt;
    const app = {registerExtension: e => extensions.push(e), graphToPrompt: () => prompt};
    const api = {queuePrompt: (number, value) => value};
    loadUI.registerFrontend({app, api});
    const types = ["STRING", "INT", "FLOAT", "BOOLEAN"];
    const node = {id: 1, comfyClass: "LLMTypedPatternExtract", widgets: [{name:"patterns", value:"First : STRING = a\nSecond : STRING = b"}], inputs: [],
        outputs: Array.from({length:12}, (_, i) => ({name: types[i%4].toLowerCase()+(i<4?"":`_${Math.floor(i/4)+1}`), type:types[i%4], links:null})),
        removeOutput(i) { this.outputs.splice(i,1); }, addOutput(name,type) {this.outputs.push({name,type,links:null});} };
    extensions.find(e => e.name === "LLMClient.NodeLayouts").nodeCreated(node);
    assert.deepEqual(node.outputs.map(o=>o.name), ["string", "string_2"]);
    assert.deepEqual(node.outputs.map(o=>o.label), ["First", "Second"]);
    prompt = {workflow:{nodes:[{id:1,type:node.comfyClass,outputs:node.outputs}]},output:{1:{class_type:node.comfyClass,inputs:{}},2:{class_type:"Sink",inputs:{text:["1",1]}}}};
    assert.deepEqual(app.graphToPrompt().output[2].inputs.text,["1",4]);
    assert.deepEqual((await api.queuePrompt(0,prompt)).output[2].inputs.text,["1",4]);
    node.outputs[1].links=[9];
    node.widgets[0].value="First : STRING = a"; node.widgets[0].callback(node.widgets[0].value);
    assert.deepEqual(node.outputs.map(o=>o.name), ["string", "string_2"]);
});

test("sampler declarations expose fourth STRING and INT slots and serialize their canonical indices", () => {
    const extensions = [];
    let prompt;
    const app = { registerExtension: e => extensions.push(e), graphToPrompt: () => prompt };
    const api = { queuePrompt: (number, value) => value };
    loadUI.registerFrontend({ app, api });
    const patterns = { name: "patterns", value: "positive : STRING =\nnegative : STRING =\nseed : INT =\nsteps : INT =\nwidth : INT =\nheight : INT =\ncfg : FLOAT =\nsampler : STRING =\nscheduler : STRING =\ndenoise : FLOAT =" };
    const types = ["STRING", "INT", "FLOAT", "BOOLEAN"];
    // Restore an existing twelve-slot node: the new slots are appended and
    // the sockets are then re-sorted into declaration order.
    const node = {
        id: 1, comfyClass: "LLMTypedPatternExtract", widgets: [patterns], inputs: [],
        outputs: Array.from({ length: 12 }, (_, i) => ({
            name: types[i % 4].toLowerCase() + (i < 4 ? "" : `_${Math.floor(i / 4) + 1}`),
            type: types[i % 4], links: null,
        })),
        removeOutput(i) { this.outputs.splice(i, 1); },
        addOutput(name, type) { this.outputs.push({ name, type, links: null }); },
    };
    extensions.find(e => e.name === "LLMClient.NodeLayouts").nodeCreated(node);
    assert.deepEqual(node.outputs.map(o => [o.name, o.type, o.label]), [
        ["string", "STRING", "positive"], ["string_2", "STRING", "negative"],
        ["int", "INT", "seed"], ["int_2", "INT", "steps"], ["int_3", "INT", "width"], ["int_4", "INT", "height"],
        ["float", "FLOAT", "cfg"], ["string_3", "STRING", "sampler"], ["string_4", "STRING", "scheduler"],
        ["float_2", "FLOAT", "denoise"],
    ]);
    // Declaration-order display positions resolve to these canonical backend indices.
    const expected = [0, 4, 1, 5, 9, 13, 2, 8, 12, 6];
    prompt = {
        workflow: { nodes: [{ id: 1, type: node.comfyClass, outputs: node.outputs }] },
        output: { 1: { class_type: node.comfyClass, inputs: {} },
            2: { class_type: "Sink", inputs: Object.fromEntries(expected.map((_, i) => [`field${i}`, ["1", i]])) } },
    };
    assert.deepEqual(Object.values(app.graphToPrompt().output[2].inputs), expected.map(index => ["1", index]));
    node.outputs[8].links = [99];
    patterns.value = "positive : STRING =";
    patterns.callback(patterns.value);
    assert.deepEqual(node.outputs.map(o => o.name), ["string", "string_4"]);
    assert.deepEqual(node.outputs[1].links, [99]);
});
