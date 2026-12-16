// Opt-in installed-frontend acceptance. Requires execution_status_browser.js.
// Only the loopback STATUS_CASE provider is used; provider settings are untouched.
(async () => {
    const s = globalThis.statusAcceptance;
    if (!s) throw Error("Load execution_status_browser.js first");
    await s.create();
    s.generate.connect(3, s.preview, 0);
    s.generate.pos = [390, 140];
    s.generate.size[0] = 400;
    s.preview.pos = [830, 140];
    s.preview.size = [590, 640];
    s.app.canvas.ds.scale = 1;
    s.app.canvas.ds.offset = [0, 0];
    s.runMedia = async (media = "text", agent = false, enabled = true) => {
        const queue = await (await fetch("/queue")).json();
        if (queue.queue_running.length || queue.queue_pending.length)
            throw Error("Installed host is not idle");
        for (const node of [...s.app.graph._nodes])
            if (node.__statsMediaFixture) s.app.graph.remove(node);
        const widget = s.generate.widgets.find(w => w.name === "live_stats");
        widget.value = enabled;
        widget.callback?.(enabled);
        const add = (type, values) => {
            const node = LiteGraph.createNode(type);
            if (!node) throw Error("Missing installed fixture dependency: " + type);
            node.__statsMediaFixture = true;
            s.app.graph.add(node);
            node.pos = [-900, -900];
            for (const [name, value] of Object.entries(values))
                node.widgets.find(w => w.name === name).value = value;
            return node;
        };
        if (["image", "mixed"].includes(media)) {
            const image = add("EmptyImage", { width: 1024, height: 512, batch_size: 2, color: 0x224466 });
            image.connect(0, s.generate, s.generate.inputs.findIndex(i => i.name === "image"));
        }
        if (["video", "mixed"].includes(media)) {
            const frames = add("EmptyImage", { width: 320, height: 240, batch_size: 18, color: 0x884422 });
            const video = add("CreateVideo", { fps: 2 });
            frames.connect(0, video, 0);
            video.connect(0, s.generate, s.generate.inputs.findIndex(i => i.name === "video"));
        }
        const prompt = await s.app.graphToPrompt();
        const inputs = prompt.output[s.generate.id].inputs;
        // Literal provider data is already supported by the public API and avoids
        // changing persisted provider/model-discovery settings on a user host.
        inputs.model = { base_url: "http://127.0.0.1:18190/v1", model: "qwen2.5-vl-stats-fixture" };
        const provider = s.app.graph._nodes.find(n => n.type === "LLMProvider");
        if (provider) delete prompt.output[provider.id];
        inputs.prompt = "STATUS_CASE:" + JSON.stringify({
            id: crypto.randomUUID(), case: "success", input_tokens: 10000, cached_tokens: 8000,
            header_wait: .8, wait: .15, delay: .15, chunks: 16, paced_tool_reasoning: true
        });
        inputs.context_management = { max_context: 262144, auto_compaction: false, include_workflow_context: false };
        inputs.live_stats = enabled;
        inputs.model_config = { video_config: { mode: "sampled_frames", sampling: "uniform",
            sample_fps: 2, max_frames: 4, max_resolution: 128, start_time: 0, end_time: -1,
            frame_timestamps: true } };
        if (agent) inputs.agent_config = {
            assets_tool: false, web_tool: false, inspect_workflow_tool: true,
            tool_registration: "discovery", tool_mode: "native", max_iterations: 6
        };
        s.frames = {};
        s.capture = true;
        const queued = await s.api.queuePrompt(0, prompt);
        const end = await s.wait(queued.prompt_id);
        s.capture = false;
        const history = (await (await fetch("/history/" + queued.prompt_id)).json())[queued.prompt_id];
        const stats = history.outputs?.[s.preview.id]?.llm_text_preview?.[0]?.text;
        const result = { media, agent, enabled, end, prompt_id: queued.prompt_id, stats,
            events: s.events.filter(e => e.prompt_id === queued.prompt_id),
            frames: s.frames, nodeSize: Array.from(s.generate.size),
            renderingSize: Array.from(s.generate.renderingSize),
            toggleY: widget.last_y };
        if (end !== "execution_success")
            throw Error(JSON.stringify(history.status));
        s.lastMediaResult = result;
        return result;
    };
    s.measurementMatrix = async () => {
        const rows = [];
        for (const theme of ["dark", "light"]) {
            await s.app.extensionManager.colorPalette.loadColorPalette(theme);
            for (const width of [240, 300, 360, 400, 600]) {
                const absent = { generated_tokens: null, generated_characters: null, token_count_source: null,
                    generation_speed: null, speed_source: null, prefill_speed: null, prefill_speed_source: null,
                    prefill_request_index: null, context_tokens: null, context_count_source: null, context_label: null,
                    context_capacity: null, cached_input_tokens: null, new_input_tokens: null, cache_hit_percent: null,
                    cache_request_index: null, iteration: null, max_iterations: null };
                await s.visual({ ...absent, stage: "preparing" });
                s.generate.size[0] = width;
                s.generate.pos = [350, 160];
                const populated = { context_tokens: 23805, context_count_source: "estimated", context_label: "context",
                    context_capacity: 262144, cached_input_tokens: 12410, new_input_tokens: 1282,
                    cache_hit_percent: 100 * 12410 / 13692, cache_request_index: 1,
                    generated_tokens: 1484, token_count_source: "estimated",
                    prefill_speed: 2775.5, prefill_speed_source: "estimated", prefill_request_index: 1 };
                const stages = [
                    { stage: "preparing", iteration: 1, max_iterations: 18 },
                    { stage: "waiting_prompt" },
                    { stage: "reasoning", ...populated },
                    { stage: "response", ...populated, generation_speed: 172.3, speed_source: "estimated" },
                    { stage: "tool", tool_name: "inspect_workflow" },
                    { stage: "waiting_prompt", request_index: 2, iteration: 2, max_iterations: 18 },
                    { stage: "response", request_index: 2, prefill_speed: 3100, prefill_speed_source: "estimated",
                        prefill_request_index: 2 },
                    { stage: "finalizing", request_index: 2 },
                    { stage: "completed", request_index: 2, final_generation_speed: 180 },
                ];
                let expected = { ...absent };
                for (const [index, changes] of stages.entries()) {
                    const event = { ...absent, request_index: 1, elapsed_ms: 3500, ...changes };
                    for (const [key, value] of Object.entries(event)) if (value != null) expected[key] = value;
                    if (event.stage === "completed") Object.assign(expected, {
                        generation_speed: event.final_generation_speed, speed_source: "reported" });
                    const geometry = s.visualEvent(event);
                    const drawing = document.createElement("canvas").getContext("2d"), text = [];
                    drawing.fillText = (value, x, y) => text.push({ value, x, y, align: drawing.textAlign });
                    s.generate.widgets.find(w => w.name === "llm_execution_status")
                        .draw(drawing, s.generate, width, 0);
                    if (index >= 4) for (const retained of ["12,410", "1,282", "≈1,484", "tok/s"])
                        if (!text.some(t => t.value === retained)) throw Error("Lost retained value " + retained);
                    const ink = await s.verifyClearance({
                        event: expected, received: 0, running: index < 8, terminal: index === 8
                    }, width, 0);
                    rows.push({ theme, width, index, stage: event.stage, ...geometry, text, ink });
                }
                const heights = rows.filter(row => row.theme === theme && row.width === width)
                    .map(row => row.renderingSize[1] - row.size[1]);
                if (new Set(heights).size !== 1) throw Error("Unstable installed geometry");
            }
        }
        s.matrixRows = rows;
        return rows;
    };
    return { ready: true };
})();
