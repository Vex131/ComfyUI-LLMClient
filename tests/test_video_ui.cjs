const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { registerFrontend } = require("./ui_modules.cjs");

function fixture() {
    const extensions = [];
    registerFrontend({ app: { registerExtension: e => extensions.push(e) }, api: {} });
    const values = { mode: "auto", sampling: "smart_adaptive", sample_fps: 2,
        interval_seconds: 5, target_frames: 128, minimum_fps: 0.1, maximum_fps: 2,
        scene_sensitivity: 0.5, motion_sensitivity: 0.5, remove_duplicates: true,
        context_overflow: "reduce_frames", max_resolution: 768, min_resolution: 256,
        start_time: 0, end_time: -1, frame_timestamps: true };
    const widgets = Object.entries(values).map(([name, value]) => ({
        name, value, type: "number", options: {}, computeSize: () => [100, 20],
        callback(value) { this.value = value; },
    }));
    widgets.find(w => w.name === "sampling").options.values = ["all_frames", "fixed_fps",
        "fixed_interval", "uniform_count", "scene_detection", "adaptive_motion", "smart_adaptive"];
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
        all_frames: [], fixed_fps: ["sample_fps"], fixed_interval: ["interval_seconds"],
        uniform_count: ["target_frames"], scene_detection: ["minimum_fps", "maximum_fps", "scene_sensitivity"],
        adaptive_motion: ["minimum_fps", "maximum_fps", "motion_sensitivity"],
        smart_adaptive: ["minimum_fps", "maximum_fps", "scene_sensitivity", "motion_sensitivity"],
    };
    const fields = ["sample_fps", "interval_seconds", "target_frames", "minimum_fps",
        "maximum_fps", "scene_sensitivity", "motion_sensitivity"];
    get("target_frames").value = 47;
    for (const [strategy, visible] of Object.entries(expected)) {
        get("sampling").callback(strategy);
        for (const name of fields) assert.equal(get(name).type !== "hidden", visible.includes(name), `${strategy} ${name}`);
        assert.equal(get("remove_duplicates").type !== "hidden", strategy !== "all_frames");
        assert.equal(node.size[0], 400);
    }
    assert.equal(get("target_frames").value, 47);
    for (const policy of ["error", "reduce_frames", "reduce_resolution", "balanced"]) {
        get("context_overflow").callback(policy);
        assert.equal(get("min_resolution").type !== "hidden", ["reduce_resolution", "balanced"].includes(policy));
    }
    node.inputs.push({ name: "sampling", link: 9 });
    node.onConnectionsChange();
    for (const name of fields) assert.notEqual(get(name).type, "hidden");
    assert.equal(node.inputs[0].link, 9);
});

test("current named video settings round trip without old fields", () => {
    const { node, get } = fixture();
    const named = {sampling:"fixed_interval",interval_seconds:13,remove_duplicates:false,max_resolution:512};
    node.configure({widgets_values_named:named});
    for(const [name,value] of Object.entries(named)) assert.equal(get(name).value,value);
    assert.equal(get("interval_seconds").type,"number");assert.equal(get("sample_fps").type,"hidden");
    const saved={};node.onSerialize(saved);
    assert.equal(Object.keys(saved.widgets_values_named).length,16);
    const next=fixture();next.node.configure(saved);
    assert.deepEqual(next.node.widgets.map(w=>w.value),node.widgets.map(w=>w.value));
    assert.equal(get("config_version"),undefined);assert.equal(get("max_frames"),undefined);
});
