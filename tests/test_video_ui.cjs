const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { registerFrontend } = require("./ui_modules.cjs");

function fixture() {
    const extensions = [];
    registerFrontend({ app: { registerExtension: e => extensions.push(e) }, api: {} });
    const values = { mode: "auto", sampling: "fixed_fps", sampling_unit: "fps", sample_fps: 2,
        interval_seconds: 5, target_frames: 128, remove_duplicates: false,
        context_overflow: "reduce_frames", max_megapixels: 0.5, min_megapixels: 0.05,
        start_time: 0, end_time: -1, frame_timestamps: true, calibrate_frame_tokens: false };
    const widgets = Object.entries(values).map(([name, value]) => ({
        name, value, type: "number", options: {}, computeSize: () => [100, 20],
        callback(value) { this.value = value; },
    }));
    widgets.find(w => w.name === "sampling").options.values = ["all_frames", "fixed_fps",
        "uniform_count"];
    const node = { comfyClass: "LLMVideoConfig", widgets, inputs: [], properties: {}, size: [400, 500],
        addWidget(type, name, value, callback) {
            const widget = { type, name, value, callback, options: {}, computeSize: () => [100, 20] };
            widgets.push(widget);
            return widget;
        },
        configure(info) {
            info.widgets_values = Array(18).fill("host-remapped");
            this.onConfigure(info);
        },
        setSize(size) { this.size = size; }, setDirtyCanvas() {} };
    extensions.find(e => e.name === "LLMClient.NodeLayouts").nodeCreated(node);
    const get = name => widgets.find(w => w.name === name);
    return { node, get };
}

test("video controls follow strategy and budget without losing values or width", () => {
    const { node, get } = fixture();
    const expected = {
        all_frames: [], fixed_fps: ["sampling_unit", "sample_fps"],
        uniform_count: ["target_frames"],
    };
    const fields = ["sampling_unit", "sample_fps", "interval_seconds", "target_frames"];
    get("target_frames").value = 47;
    for (const [strategy, visible] of Object.entries(expected)) {
        get("sampling").callback(strategy);
        for (const name of fields) assert.equal(get(name).type !== "hidden", visible.includes(name), `${strategy} ${name}`);
        assert.equal(get("remove_duplicates").type !== "hidden", strategy !== "all_frames");
        assert.equal(node.size[0], 400);
    }
    assert.equal(get("target_frames").value, 47);
    get("sampling").callback("fixed_fps");
    get("sampling_unit").callback("interval_seconds");
    assert.equal(get("sample_fps").type, "hidden");
    assert.notEqual(get("interval_seconds").type, "hidden");
    get("sampling_unit").callback("fps");
    for (const policy of ["error", "reduce_frames", "reduce_resolution", "balanced"]) {
        get("context_overflow").callback(policy);
        assert.equal(get("min_megapixels").type !== "hidden", ["reduce_resolution", "balanced"].includes(policy));
    }
    node.inputs.push({ name: "sampling", link: 9 });
    node.inputs.push({ name: "sampling_unit", link: 10 });
    node.onConnectionsChange();
    for (const name of fields.filter(n => n !== "sampling_unit")) assert.notEqual(get(name).type, "hidden");
    assert.equal(node.inputs[0].link, 9);
});

test("current named video settings round trip without old fields", () => {
    const { node, get } = fixture();
    const named = {sampling:"fixed_fps",sampling_unit:"interval_seconds",interval_seconds:13,remove_duplicates:false,max_megapixels:0.3};
    node.configure({widgets_values_named:named});
    for(const [name,value] of Object.entries(named)) assert.equal(get(name).value,value);
    assert.equal(get("interval_seconds").type,"number");assert.equal(get("sample_fps").type,"hidden");
    const saved={};node.onSerialize(saved);
    assert.equal(Object.keys(saved.widgets_values_named).length,14);
    const next=fixture();next.node.configure(saved);
    assert.deepEqual(next.node.widgets.map(w=>w.value),node.widgets.map(w=>w.value));
    assert.equal(get("config_version"),undefined);assert.equal(get("max_frames"),undefined);
});

test("megapixels remain beside overflow policy without legacy sizing controls", () => {
    const { node, get } = fixture();
    const names = node.widgets.map(w => w.name);
    assert.equal(names[names.indexOf("context_overflow") + 1], "max_megapixels");
    assert.equal(get("max_resolution"), undefined);
    assert.equal(get("min_resolution"), undefined);
    assert.equal(names[names.indexOf("frame_timestamps") + 1], "calibrate_frame_tokens");
    assert.equal(get("device"), undefined);
    for (const method of ["all_frames", "fixed_fps", "uniform_count"]) {
        get("sampling").callback(method);
        for (const policy of ["error", "reduce_frames", "reduce_resolution", "balanced"]) {
            get("context_overflow").callback(policy);
            assert.notEqual(get("max_megapixels").type, "hidden");
        }
    }
});

test("video instances keep independent units and hidden values", () => {
    const a = fixture(), b = fixture();
    a.get("sampling_unit").callback("interval_seconds");
    a.get("interval_seconds").value = 60;
    assert.equal(b.get("sampling_unit").value, "fps");
    assert.notEqual(b.get("sample_fps").type, "hidden");
    assert.equal(a.get("sample_fps").type, "hidden");
    for (const name of ["minimum_fps", "maximum_fps", "scene_sensitivity", "motion_sensitivity"]) {
        assert.equal(a.get(name), undefined);
    }
});
