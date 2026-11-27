// Installed-browser acceptance helper. Use only an isolated browser/host profile.
// Runtime data comes from the host fixture, never from persistent text widgets.
(async () => {
    const { app } = await import("/scripts/app.js");
    const { api } = await import("/scripts/api.js");
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const assert = (ok, message) => { if (!ok) throw new Error(message); };
    const widget = (node, name) => node.widgets?.find(item => item.name === name);
    const bytes = text => new TextEncoder().encode(text).length;
    const drafts = () => Object.entries(localStorage).filter(([key]) => /draft/i.test(key));
    const add = (type, x, y) => {
        const node = LiteGraph.createNode(type);
        assert(node, `Missing ${type}`);
        app.graph.add(node);
        node.pos = [x, y];
        return node;
    };
    const set = (node, name, value) => {
        const item = widget(node, name);
        assert(item, `Missing widget ${name}`);
        item.value = value;
        item.callback?.(value);
    };
    const connect = (source, target, name, slot = 0) => {
        const index = target.inputs.findIndex(input => input.name === name);
        assert(index >= 0, `Missing input ${name}`);
        assert(source.connect(slot, target, index), `Could not connect ${name}`);
    };
    const run = async () => {
        let timer;
        const complete = new Promise((resolve, reject) => {
            const cleanup = () => {
                clearTimeout(timer);
                api.removeEventListener("execution_success", success);
                api.removeEventListener("execution_error", error);
            };
            const success = event => { cleanup(); resolve(event.detail.prompt_id); };
            const error = event => { cleanup(); reject(new Error(JSON.stringify(event.detail))); };
            api.addEventListener("execution_success", success);
            api.addEventListener("execution_error", error);
            timer = setTimeout(() => { cleanup(); reject(new Error("Execution timeout")); }, 60000);
        });
        assert(await app.queuePrompt(0, 1) !== false, "Queue rejected");
        const id = await complete;
        await pause(100);
        return (await fetch(`/history/${id}`).then(response => response.json()))[id];
    };
    const measure = async label => {
        const text = JSON.stringify(app.graph.serialize());
        const nodeText = JSON.stringify(app.graph._nodes.map(node => node.serialize()));
        const savedDrafts = drafts();
        const sentinels = ["GENERATE_RUNTIME_", "GENERATE_ANSWER_SENTINEL_"];
        for (const sentinel of sentinels) {
            assert(!text.includes(sentinel), `${label}: workflow runtime leak`);
            assert(!nodeText.includes(sentinel), `${label}: widget runtime leak`);
            assert(savedDrafts.every(([, value]) => !value.includes(sentinel)), `${label}: draft runtime leak`);
        }
        return { label, workflowBytes: bytes(text),
            drafts: savedDrafts.map(([key, value]) => ({key, bytes: bytes(value)})) };
    };
    const create = async name => {
        await app.loadGraphData({last_node_id: 0, last_link_id: 0, nodes: [], links: [],
            groups: [], config: {}, extra: {}, version: 0.4}, true, true, name);
        await pause(100);
        app.canvas.emitBeforeChange();
        const provider = add("LLMProvider", 30, 80);
        set(provider, "base_url", `${location.origin}/acceptance/v1`);
        set(provider, "model", "acceptance-llm");
        const generate = add("LLMGenerate", 460, 80);
        set(generate, "seed", 7);
        set(generate, "control_after_generate", "fixed");
        set(generate, "prompt", "CAPABILITY_BATCH");
        const preview = add("LLMTextPreview", 980, 80);
        connect(provider, generate, "model");
        connect(generate, preview, "text");
        app.canvas.emitAfterChange();
        await pause(800);
        return {provider, generate, preview};
    };
    globalThis.generateAcceptance = {app, api, pause, assert, widget, bytes, drafts,
        add, set, connect, run, measure, create, measurements: []};
    return {ready: true, origin: location.origin};
})()
