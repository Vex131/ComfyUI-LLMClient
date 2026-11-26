// Run as a script in an isolated installed ComfyUI browser context.
// This exercises production graph/prompt serializers, not test doubles.
(async () => {
    const { app } = await import("/scripts/app.js");
    const { api } = await import("/scripts/api.js");
    const bytes = value => new TextEncoder().encode(value).length;
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const assert = (value, message) => { if (!value) throw new Error(message); };
    const element = node => node.widgets?.find(widget => widget.element)?.element;
    const textarea = node => element(node)?.querySelector("textarea");
    const drafts = () => Object.entries(localStorage)
        .filter(([key]) => /draft/i.test(key))
        .map(([key, value]) => ({
            key, bytes: bytes(value), sentinel: value.includes("PREVIEW_RUNTIME_SENTINEL_"),
            value,
        }));
    const measure = async (label, node) => {
        const prompt = await app.graphToPrompt();
        const workflow = JSON.stringify(app.graph.serialize());
        const serializedNode = JSON.stringify(node.serialize());
        const apiPrompt = JSON.stringify(prompt.output);
        assert(!workflow.includes("PREVIEW_RUNTIME_SENTINEL_"), `${label}: workflow leaked`);
        assert(!apiPrompt.includes("PREVIEW_RUNTIME_SENTINEL_"), `${label}: prompt leaked`);
        assert(!serializedNode.includes("PREVIEW_RUNTIME_SENTINEL_"), `${label}: node leaked`);
        assert(!JSON.stringify(node.properties).includes("PREVIEW_RUNTIME_SENTINEL_"),
            `${label}: properties leaked`);
        assert(drafts().every(draft => !draft.sentinel), `${label}: draft leaked`);
        return {
            label, nodeBytes: bytes(serializedNode), workflowBytes: bytes(workflow),
            promptBytes: bytes(apiPrompt),
            renderedBytes: bytes(textarea(node)?.value ?? ""),
            nodeHeight: node.size[1],
            draftSizes: drafts().map(({ key, bytes }) => ({ key, bytes })),
        };
    };
    const run = async () => {
        let timeout;
        const completed = new Promise((resolve, reject) => {
            const done = event => {
                cleanup();
                resolve(event.detail.prompt_id);
            };
            const error = event => { cleanup(); reject(new Error(JSON.stringify(event.detail))); };
            const cleanup = () => {
                clearTimeout(timeout);
                api.removeEventListener("execution_success", done);
                api.removeEventListener("execution_error", error);
            };
            api.addEventListener("execution_success", done);
            api.addEventListener("execution_error", error);
            timeout = setTimeout(() => { cleanup(); reject(new Error("Execution timeout")); }, 30000);
        });
        const queued = await app.queuePrompt(0, 1);
        assert(queued !== false, "Queue rejected");
        const id = await completed;
        await pause(75);
        return (await fetch(`/history/${id}`).then(response => response.json()))[id];
    };
    globalThis.previewAcceptance = {
        app, api, bytes, pause, assert, element, textarea, drafts, measure, run,
        measurements: [], events: [],
    };
    globalThis.previewAcceptance.create = async name => {
        await app.loadGraphData({
            last_node_id: 0, last_link_id: 0, nodes: [], links: [],
            groups: [], config: {}, extra: {}, version: 0.4,
        }, true, true, name);
        const source = LiteGraph.createNode("PreviewRuntimeSource");
        const preview = LiteGraph.createNode("LLMTextPreview");
        const sink = LiteGraph.createNode("PreviewAcceptanceSink");
        assert(source && preview && sink, "Acceptance node registration missing");
        source.pos = [40, 180];
        preview.pos = [350, 180];
        sink.pos = [780, 180];
        for (const node of [source, preview, sink]) app.graph.add(node);
        const seedControl = source.widgets.find(widget => widget.name === "control_after_generate");
        if (seedControl) seedControl.value = "fixed";
        source.connect(0, preview, 0);
        preview.connect(0, sink, 0);
        app.graph.change();
        Object.assign(globalThis.previewAcceptance, { source, preview, sink });
        await pause(750);
        return await measure("before", preview);
    };
    globalThis.previewAcceptance.matrix = async () => {
        const state = globalThis.previewAcceptance;
        let { source, preview } = state;
        const sizes = [1024, 65536, 1048576, Math.round(5.58 * 1048576), 10485760];
        for (const size of sizes) {
            source.widgets.find(widget => widget.name === "bytes").value = size;
            source.widgets.find(widget => widget.name === "seed").value = 0;
            state.measurements.push({
                inputBytes: size, ...(await measure("before execution", preview)),
            });
            for (let execution = 1; execution <= 20; execution++) {
                // This is a legitimate persistent seed change, not persisted generated text.
                // One-digit values keep the input config's serialized size constant.
                source.widgets.find(widget => widget.name === "seed").value = execution % 10;
                const history = await run();
                const verification = history.outputs[state.sink.id]?.verification?.[0];
                assert(verification?.bytes === size, "Backend passthrough byte length mismatch");
                assert(textarea(preview).readOnly, "Preview is editable");
                assert(bytes(textarea(preview).value) <= 65536, "Rendered limit exceeded");
                if ([1, 5, 10, 20].includes(execution)) {
                    state.measurements.push({
                        inputBytes: size, execution,
                        uiPayloadBytes: bytes(JSON.stringify(history.outputs[preview.id])),
                        backendBytes: verification.bytes,
                        ...(await measure("executed", preview)),
                    });
                }
            }
            const buttons = element(preview).querySelectorAll("button");
            buttons[0].click();
            await pause(100);
            state.measurements.push({
                inputBytes: size, ...(await measure("after copy", preview)),
            });
            buttons[1].click();
            assert(textarea(preview).value === "", "Clear failed");
            state.measurements.push({
                inputBytes: size, ...(await measure("after clear", preview)),
            });
            const saved = JSON.parse(JSON.stringify(app.graph.serialize()));
            assert(!JSON.stringify(saved).includes("PREVIEW_RUNTIME_SENTINEL_"),
                "Saved workflow leaked runtime text");
            await app.loadGraphData(saved, true, true, `Preview roundtrip ${size}.json`);
            source = app.graph._nodes.find(node => node.comfyClass === "PreviewRuntimeSource");
            preview = app.graph._nodes.find(node => node.comfyClass === "LLMTextPreview");
            state.source = source;
            state.preview = preview;
            state.sink = app.graph._nodes.find(node => node.comfyClass === "PreviewAcceptanceSink");
            assert(textarea(preview).value === "", "Reopening persisted text");
            state.measurements.push({
                inputBytes: size, ...(await measure("saved JSON reopened", preview)),
            });
        }
        return state.measurements;
    };
    api.addEventListener("executed", event => {
        globalThis.previewAcceptance.events.push({
            node: event.detail.node, bytes: bytes(JSON.stringify(event.detail.output)),
            keys: Object.keys(event.detail.output),
        });
    });
    return { ready: true, origin: location.origin, secureContext: isSecureContext,
        userAgent: navigator.userAgent };
})()
