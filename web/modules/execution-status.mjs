import { hookNode } from "../shared/lifecycle.mjs";

const labels = {
    preparing: "Preparing request", images: "Processing images", video: "Preparing video",
    documents: "Preparing documents",
    counting: "Counting context", compacting: "Compacting context", waiting: "Waiting for provider",
    waiting_prompt: "Waiting / reading prompt", prefill: "Reading prompt",
    reasoning: "Generating reasoning", response: "Generating response", tool_call: "Generating tool call",
    tool: "Running tool", retrieving: "Retrieving documents", finalizing: "Finalizing response",
    validating: "Validating JSON", repairing: "Repairing JSON", completed: "Completed",
    cancelled: "Cancelled", failed: "Execution failed",
};
const terminal = new Set(["completed", "cancelled", "failed"]);
const maxRoutes = 100, maxBuffered = 256, staleAfter = 10 * 60 * 1000;
const statusHeight = 110;
const generating = new Set(["reasoning", "response", "tool_call"]);
const reading = new Set(["waiting_prompt", "prefill"]);
const integers = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const decimals = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

function measurementFreshness(e) {
    // Legacy snapshots retain their original expiry. New executions carry the
    // backend-resolved interval, not a second frontend configuration default.
    const interval = e.live_stats_interval;
    return typeof interval === "number" && Number.isFinite(interval) && interval >= 0.1 && interval <= 10 ?
        Math.max(1000, interval * 1000 + 1000) : 1000;
}

function cacheMetrics(e) {
    const count = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
    const cached = count(e.cached_input_tokens), fresh = count(e.new_input_tokens);
    const percent = typeof e.cache_hit_percent === "number" && Number.isFinite(e.cache_hit_percent) &&
        e.cache_hit_percent >= 0 && e.cache_hit_percent <= 100 ? e.cache_hit_percent : null;
    const malformed = (e.cached_input_tokens != null && cached == null) ||
        (e.new_input_tokens != null && fresh == null) || (e.cache_hit_percent != null && percent == null);
    const total = cached != null && fresh != null ? cached + fresh : null;
    const contradictory = malformed || (total != null && !Number.isSafeInteger(total)) ||
        (total > 0 && percent != null && Math.abs(percent - 100 * cached / total) > 0.11) ||
        (total === 0 && percent != null && percent !== 0) ||
        (cached === 0 && percent != null && percent > 0.11) ||
        (fresh === 0 && cached > 0 && percent != null && percent < 99.89);
    return contradictory ? { cached: null, fresh: null, percent: null, invalid: true } :
        { cached, fresh, percent: total > 0 ? 100 * cached / total : null, invalid: false };
}

// Live stats OFF hides the entire optional status area: zero reserved height
// at every phase, including terminal events. The Live stats switch itself is
// a native widget and stays visible; only this reservation disappears.
const panelHeight = state => !state || state.event.live_stats === false ? 0 :
    statusHeight + (state.event.cache_status != null || state.event.cached_input_tokens != null ||
        state.event.new_input_tokens != null || state.event.cache_hit_percent != null ? 20 : 0);

export function statusText(state, now) {
    const e = state.event;
    const elapsed = Math.max(0, e.elapsed_ms + (state.running && !state.unavailable ? now - state.received : 0));
    let heading = labels[e.stage], detail = "";
    if (e.stage === "tool" && e.tool_name) heading = `Running ${e.tool_name}`;
    if ((e.request_kind === "repair" && (generating.has(e.stage) || e.stage === "waiting")) || e.stage === "repairing") {
        heading = "Repairing JSON";
        if (e.repair_attempt != null && e.repair_limit != null)
            heading += ` · ${e.repair_attempt}/${e.repair_limit}`;
    } else if (e.request_kind === "compaction" && generating.has(e.stage)) heading = "Compacting context";
    else if (e.request_kind === "finalization" && generating.has(e.stage)) heading = "Finalizing response";
    if (!state.terminal && e.iteration != null && e.max_iterations != null)
        detail = `Iteration ${e.iteration}/${e.max_iterations}`;
    else if (!state.terminal && e.request_index > 1 && ["repair", "finalization"].includes(e.request_kind))
        detail = `Request ${e.request_index}`;
    // A partially reported token sum is not a cumulative token measurement.
    // Prefer the complete character count rather than implying an exact total.
    const tokens = Number.isFinite(e.generated_tokens) && e.generated_tokens >= 0 &&
        !["characters", "partial"].includes(e.token_count_source);
    const chars = Number.isFinite(e.generated_characters) ? e.generated_characters : 0;
    const prompt = reading.has(e.stage);
    const input = Number.isFinite(e.input_tokens) && e.input_tokens >= 0 &&
        ["reported", "estimated"].includes(e.input_token_source);
    const count = prompt ? (input ?
        `${e.input_token_source === "estimated" ? "~" : ""}${integers.format(e.input_tokens)} input tokens` : "") :
        tokens ? `${e.token_count_source === "estimated" ? "~" : ""}${integers.format(e.generated_tokens)} tokens` :
        chars > 0 ? `${integers.format(chars)} characters` : "";
    const speed = state.unavailable ? null : e.stage === "completed" ? e.final_generation_speed :
        e.stage === "prefill" && now - state.received <= measurementFreshness(e) ? e.prefill_speed :
        !state.terminal && generating.has(e.stage) && now - state.received <= measurementFreshness(e) ? e.generation_speed : null;
    const speedText = Number.isFinite(speed) && speed >= 0 ?
        `${e.speed_source === "estimated" && !prompt && e.stage !== "completed" ? "~" : ""}${decimals.format(speed)} tok/s` : "";
    if (state.terminal) heading = labels[e.stage];
    return [state.unavailable ? "Disconnected" : heading,
        state.running && !state.unavailable ? `${(elapsed / 1000).toFixed(1)}s` : "", detail, count, speedText];
}

function ellipsis(ctx, text, width) {
    if (width <= 0) return "";
    if (ctx.measureText(text).width <= width) return text;
    let low = 0, high = text.length;
    while (low < high) {
        const mid = Math.ceil((low + high) / 2);
        if (ctx.measureText(text.slice(0, mid) + "…").width <= width) low = mid;
        else high = mid - 1;
    }
    return low ? text.slice(0, low) + "…" : "";
}

export function drawStatus(ctx, state, width, y, now) {
    if (!state || state.event.live_stats === false || width < 40) return;
    const [heading, elapsed, detail, legacyCount, speed] = statusText(state, now);
    const e = state.event;
    const hasContext = Number.isFinite(e.context_tokens) && e.context_tokens >= 0 &&
        ["reported", "estimated"].includes(e.context_count_source) &&
        ["context", "input", "last_known"].includes(e.context_label);
    const capacity = Number.isFinite(e.context_capacity) && e.context_capacity > 0 ? e.context_capacity : null;
    // Keep legacy prompt text for older events, but always show cumulative output
    // separately when the new context measurement is present.
    const outputCount = hasContext && reading.has(e.stage) ?
        statusText({ ...state, event: { ...e, stage: "response" } }, now)[3] : legacyCount;
    const count = hasContext ? outputCount.replace(/ tokens$/, " generated tokens")
        .replace(/ characters$/, " generated characters") : outputCount;
    const style = globalThis.document?.documentElement &&
        globalThis.getComputedStyle?.(globalThis.document.documentElement);
    const color = (name, fallback) => style?.getPropertyValue(name)?.trim() || fallback;
    const foreground = color("--input-text", globalThis.LiteGraph?.NODE_TEXT_COLOR || "#888");
    const muted = color("--descrip-text", foreground);
    const left = 14, right = width - 14, available = right - left;
    ctx.save();
    ctx.beginPath(); ctx.rect(0, y, width, panelHeight(state)); ctx.clip();
    ctx.globalAlpha = 1;
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.strokeStyle = muted;
    ctx.globalAlpha *= 0.25;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y + 1); ctx.lineTo(right, y + 1); ctx.stroke();
    ctx.globalAlpha *= 4;
    // Static vector indicators: no emoji, animation loop or extra redraw timer.
    ctx.strokeStyle = foreground;
    ctx.lineWidth = 1.5;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const x = left + 6, cy = y + 23;
    ctx.beginPath();
    if (state.event.stage === "completed" && !state.unavailable) {
        ctx.moveTo(x - 4, cy); ctx.lineTo(x - 1, cy + 3); ctx.lineTo(x + 5, cy - 4);
    } else if (state.event.stage === "cancelled") ctx.rect(x - 4, cy - 4, 8, 8);
    else if (state.unavailable || state.event.stage === "failed") {
        ctx.moveTo(x, cy - 5); ctx.lineTo(x, cy + 1);
        ctx.moveTo(x, cy + 4); ctx.lineTo(x, cy + 4.5);
    } else ctx.arc(x, cy, 5, -Math.PI / 2, Math.PI);
    ctx.stroke();
    ctx.fillStyle = foreground;
    ctx.font = "500 14px sans-serif";
    const timeWidth = ctx.measureText(elapsed).width;
    const showTime = elapsed && available - timeWidth - 36 >= 48;
    ctx.fillText(ellipsis(ctx, heading, available - 22 - (showTime ? timeWidth + 12 : 0)), left + 22, y + 28);
    if (showTime) {
        ctx.font = "12px monospace"; ctx.fillStyle = muted; ctx.textAlign = "right";
        ctx.fillText(elapsed, right, y + 28); ctx.textAlign = "left";
    }
    const valueFont = "600 17px monospace", unitFont = "12px sans-serif";
    const parts = text => {
        const split = text.indexOf(" ");
        return split < 0 ? [text, ""] : [text.slice(0, split), text.slice(split + 1)];
    };
    const metricWidth = text => {
        const [value, unit] = parts(text);
        ctx.font = valueFont; const a = ctx.measureText(value).width;
        ctx.font = unitFont; return a + (unit ? 5 + ctx.measureText(unit).width : 0);
    };
    const hasCache = panelHeight(state) > statusHeight;
    const metricY = y + (hasCache ? 118 : 98);
    const metric = (text, x) => {
        const [value, unit] = parts(text);
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        ctx.font = valueFont; ctx.fillStyle = foreground; ctx.fillText(value, x, metricY);
        x += ctx.measureText(value).width + 5;
        ctx.font = unitFont; ctx.fillStyle = muted; ctx.fillText(unit, x, metricY);
    };
    if (hasContext || hasCache) {
        ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
        const cache = cacheMetrics(e);
        const gap = 8, columnWidth = (available - gap * 2) / 3;
        const columns = [left, left + columnWidth + gap, left + 2 * (columnWidth + gap)];
        const number = (value, prefix = "") => {
            if (value == null) return "—";
            const full = prefix + integers.format(value);
            ctx.font = valueFont;
            if (ctx.measureText(full).width <= columnWidth) return full;
            const units = [[1e15, "Q"], [1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "k"]];
            const [scale, suffix] = units.find(([scale]) => value >= scale) || [1, ""];
            return ellipsis(ctx, `~${decimals.format(value / scale)}${suffix}`, columnWidth);
        };
        const names = [e.context_label === "input" ? "Input tokens" :
            e.context_label === "last_known" ? "Last known context" : "Context tokens", "Cached input", "New input"];
        const shortNames = [e.context_label === "last_known" ? "Last ctx" :
            e.context_label === "input" ? "Input" : "Context", "Cached", "New"];
        const values = [hasContext ? number(e.context_tokens, e.context_count_source === "estimated" ? "~" : "") : "—",
            number(cache.cached), number(cache.fresh)];
        for (let i = 0; i < 3; i++) {
            ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
            ctx.font = unitFont; ctx.fillStyle = muted;
            const label = ctx.measureText(names[i]).width <= columnWidth ? names[i] : shortNames[i];
            ctx.fillText(ellipsis(ctx, label, columnWidth), columns[i], y + 46);
            ctx.font = valueFont; ctx.fillStyle = foreground;
            ctx.fillText(values[i], columns[i], y + 65);
        }
        const ratio = capacity == null ? null : e.context_tokens / capacity;
        const accent = ratio > 0.9 ? "#e05b55" : ratio >= 0.75 ? "#d69a24" : foreground;
        if (hasContext && ratio != null) {
            ctx.fillStyle = muted; ctx.globalAlpha *= 0.25;
            ctx.fillRect(left, y + 71, available, 4);
            ctx.globalAlpha *= 4; ctx.fillStyle = accent;
            ctx.fillRect(left, y + 71, available * Math.min(1, ratio), 4);
            ctx.textAlign = "left"; ctx.font = unitFont; ctx.fillStyle = accent;
            const prefix = e.context_count_source === "estimated" ? "~" : "";
            ctx.fillText(ellipsis(ctx, `${prefix}${decimals.format(ratio * 100)}% of ${integers.format(capacity)}`,
                available), left, y + 86);
        }
        if (hasCache) {
            ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
            ctx.font = unitFont; ctx.fillStyle = muted;
            const percent = cache.percent;
            const hit = percent == null ? (cache.invalid ? "unknown" : state.terminal ? "—" : "Pending") :
                decimals.format(percent) === "100" && cache.fresh > 0 ? ">99.9%" :
                percent > 0 && percent < 0.05 ? "<0.1%" : `${decimals.format(percent)}%`;
            const request = Number.isSafeInteger(e.request_index) && e.request_index > 1 ?
                ` · Request ${e.request_index}` : "";
            let label = `Cache hit: ${hit}${request}`;
            if (ctx.measureText(label).width > available) label = `${hit} hit${request}`;
            ctx.fillText(ellipsis(ctx, label, available), left, y + 98);
        }
    }
    let fittedCount = count;
    if (fittedCount && metricWidth(fittedCount) > available) {
        fittedCount = fittedCount.replace("generated tokens", "gen tok")
            .replace("generated characters", "gen chars").replace("input tokens", "input")
            .replace("characters", "chars").replace("tokens", "tok");
    }
    if (fittedCount && metricWidth(fittedCount) > available) {
        const [raw, unit] = parts(fittedCount);
        const numeric = Number(raw.replace(/[~,]/g, ""));
        const units = [[1e15, "Q"], [1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "k"]];
        const scale = units.find(([threshold]) => numeric >= threshold);
        if (scale) fittedCount = `~${decimals.format(numeric / scale[0])}${scale[1]} ${unit}`;
    }
    const countWidth = metricWidth(fittedCount);
    if (fittedCount && countWidth <= available) metric(fittedCount, left);
    if (speed && metricWidth(speed) + countWidth + 20 <= available)
        metric(speed, right - metricWidth(speed));
    else if (!speed && detail) {
        ctx.font = "12px sans-serif"; ctx.fillStyle = muted;
        const detailSpace = available - countWidth - (fittedCount ? 20 : 0);
        if (ctx.measureText(detail).width <= detailSpace) {
            ctx.textAlign = "right"; ctx.fillText(detail, right, metricY);
        }
    }
    ctx.strokeStyle = muted; ctx.globalAlpha *= 0.25;
    ctx.beginPath(); ctx.moveTo(left, y + panelHeight(state) - 1);
    ctx.lineTo(right, y + panelHeight(state) - 1); ctx.stroke();
    ctx.restore();
}

export function register(context) {
    const { app, api } = context;
    const registerFeature = context.registerFeature || (feature => app.registerExtension(feature));
    const now = context.now || (() => performance.now());
    const startInterval = context.setInterval || globalThis.setInterval;
    const stopInterval = context.clearInterval || globalThis.clearInterval;
    const states = new WeakMap(), nodes = new Set(), routes = new Map(), captures = new WeakMap(), versions = new WeakMap();
    const attached = new WeakSet(), laidOut = new WeakMap();
    let pending = 0, buffered = [], order = 0, timer = null, installed = false, original, wrapper, originalGraphToPrompt, graphWrapper;
    const redraw = () => {
        for (const node of nodes) {
            // Native clone/configure runs before the node is attached to a
            // graph; arranging that transient node throws in the canvas host.
            if (!node.graph) continue;
            const visible = panelHeight(states.get(node));
            if (laidOut.get(node) !== visible) {
                laidOut.set(node, visible);
                node.arrange?.();
            }
        }
        app.canvas?.setDirty?.(true, false);
    };
    const live = (node, graph) => nodes.has(node) && node.graph === graph &&
        (graph?._nodes ? graph._nodes.includes(node) : graph?.getNodeById?.(node.id) === node);
    function updateTimer() {
        const running = [...nodes].some(node => {
            const s = states.get(node);
            return s?.running && !s.unavailable && live(node, s.graph);
        });
        if (running && timer == null) timer = startInterval(() => {
            prune();
            for (const node of nodes) {
                const s = states.get(node);
                if (s?.running && !s.unavailable &&
                    (now() - s.received >= staleAfter || (api.socket && api.socket.readyState > 1))) unavailable(s);
            }
            updateTimer(); redraw();
        }, 1000);
        if (!running && timer != null) { stopInterval(timer); timer = null; }
    }
    function prune() {
        for (const [id, route] of routes) {
            for (const [key, node] of route.nodes) if (!live(node, route.graph) ||
                versions.get(node) !== route.versions.get(key)) route.nodes.delete(key);
            if (!route.nodes.size) routes.delete(id);
        }
        while (routes.size > maxRoutes) routes.delete(routes.keys().next().value);
    }
    function applyEvent(e, serial) {
        if (!e || e.version !== 1 || !labels[e.stage] || typeof e.prompt_id !== "string" ||
            typeof e.execution_id !== "string" || !Number.isInteger(e.sequence) ||
            !Number.isFinite(e.elapsed_ms) || e.elapsed_ms < 0) return;
        const route = routes.get(e.prompt_id), node = route?.nodes.get(String(e.node_id));
        if (!node || !live(node, route.graph) || versions.get(node) !== route.versions.get(String(e.node_id))) return;
        // Live stats OFF hides the whole optional area at every phase. Terminal
        // events are still processed for lifecycle ordering elsewhere, but they
        // must never restore the hidden panel, including late toggle-ON races.
        if (e.live_stats === false ||
            node.widgets?.find(widget => widget.name === "live_stats")?.value === false) return;
        if (!route.order) route.order = serial;
        const previous = states.get(node), retired = route.retired.get(String(e.node_id)) || new Set();
        if (retired.has(e.execution_id)) return;
        if (previous && (route.order < previous.order ||
            (previous.event.execution_id === e.execution_id &&
                (previous.terminal || e.sequence <= previous.event.sequence)) ||
            (route === previous.route && previous.event.execution_id !== e.execution_id &&
                (!Number.isFinite(e.execution_started_ms) ||
                    !Number.isFinite(previous.event.execution_started_ms) ||
                    e.execution_started_ms <= previous.event.execution_started_ms)))) return;
        if (previous && route === previous.route && previous.event.execution_id !== e.execution_id) {
            retired.add(previous.event.execution_id);
            while (retired.size > 32) retired.delete(retired.values().next().value);
            route.retired.set(String(e.node_id), retired);
        }
        const done = terminal.has(e.stage);
        if (done && previous?.event.execution_id === e.execution_id) {
            const retained = {};
            for (const key of ["context_tokens", "context_count_source", "context_capacity", "context_label"])
                if (e[key] == null && key in previous.event) retained[key] = previous.event[key];
            e = { ...e, ...retained };
        }
        states.set(node, { event: e, graph: route.graph, route, order: route.order, received: now(),
            running: !done, terminal: done, unavailable: false });
        updateTimer();
        redraw();
    }
    function receive(event) {
        const e = event.detail;
        const serial = ++order;
        if (routes.has(e?.prompt_id)) applyEvent(e, serial);
        else if (pending) {
            buffered.push({ type: event.type, detail: e, serial });
            if (buffered.length > maxBuffered) buffered.shift();
        }
    }
    function finish(event) {
        const detail = event.detail || {}, route = routes.get(detail.prompt_id);
        const serial = event.serial ?? ++order;
        if (!route) {
            if (pending) {
                buffered.push({ type: event.type, detail, serial });
                if (buffered.length > maxBuffered) buffered.shift();
            }
            return;
        }
        if (event.type === "execution_start") {
            if (!route.order) {
                route.order = serial;
                let changed = false;
                for (const node of route.nodes.values()) {
                    const state = states.get(node);
                    if (state && state.order < route.order) { states.delete(node); changed = true; }
                }
                if (changed) { updateTimer(); redraw(); }
            }
            return;
        }
        if (!route.order) route.order = serial;
        if (event.type === "execution_cached") {
            let changed = false;
            for (const id of detail.nodes || []) {
                const node = route.nodes.get(String(id)), state = node && states.get(node);
                if (state && state.order < route.order) { states.delete(node); changed = true; }
            }
            if (changed) { updateTimer(); redraw(); }
            return;
        }
        const stage = event.type === "execution_error" ? "failed" :
            event.type === "execution_interrupted" ? "cancelled" : "completed";
        let changed = false;
        for (const node of route.nodes.values()) {
            const state = states.get(node);
            if (!state || state.route !== route || state.terminal || !live(node, route.graph)) continue;
            state.event = { ...state.event, stage, elapsed_ms: state.event.elapsed_ms +
                (state.running && !state.unavailable ? Math.max(0, now() - state.received) : 0),
                generation_speed: null, speed_source: null };
            state.running = false;
            state.terminal = true;
            state.unavailable = false;
            changed = true;
        }
        if (changed) { updateTimer(); redraw(); }
    }
    function unavailable(s) {
        s.event = { ...s.event, elapsed_ms: s.event.elapsed_ms + Math.max(0, now() - s.received),
            generation_speed: null, speed_source: null };
        s.unavailable = true;
    }
    function disconnect() {
        for (const node of nodes) {
            const s = states.get(node);
            if (!s?.running || s.unavailable) continue;
            unavailable(s);
        }
        updateTimer();
        redraw();
    }
    const listeners = [["llmclient-execution", receive], ["execution_start", finish], ["execution_success", finish],
        ["execution_error", finish], ["execution_interrupted", finish],
        ["execution_cached", finish], ["reconnecting", disconnect]];
    function install() {
        if (installed || !api?.addEventListener || typeof api.queuePrompt !== "function") return;
        installed = true;
        for (const [name, listener] of listeners) api.addEventListener(name, listener);
        if (typeof app.graphToPrompt === "function") {
            originalGraphToPrompt = app.graphToPrompt;
            graphWrapper = function (...args) {
                const graph = app.rootGraph || app.graph;
                const snapshot = new Map((graph?._nodes || []).filter(node => nodes.has(node) && live(node, graph))
                    .map(node => [String(node.id), { node, version: versions.get(node) }]));
                const result = originalGraphToPrompt.apply(this, args);
                const remember = value => {
                    if (!value || typeof value !== "object") return;
                    const capture = { graph, snapshot };
                    if (value.workflow && typeof value.workflow === "object") captures.set(value.workflow, capture);
                    if (value.output && typeof value.output === "object") captures.set(value.output, capture);
                };
                if (result && typeof result.then === "function") result.then(remember, () => {});
                else remember(result);
                return result;
            };
            app.graphToPrompt = graphWrapper;
        }
        original = api.queuePrompt;
        wrapper = function (...args) {
            const workflow = args[1]?.workflow, output = args[1]?.output;
            const byWorkflow = workflow && captures.get(workflow), byOutput = output && captures.get(output);
            const capture = byWorkflow && byWorkflow === byOutput ? byWorkflow : null;
            const graph = capture?.graph || app.rootGraph || app.graph;
            const nativeIdentity = !byWorkflow && !byOutput && workflow?.id != null && graph?.id != null &&
                String(workflow.id) === String(graph.id);
            const captured = new Map(), capturedVersions = new Map();
            for (const info of (capture || nativeIdentity ? workflow?.nodes : []) || []) {
                const key = String(info.id);
                if (output?.[key]?.class_type !== "LLMGenerate") continue;
                const entry = capture?.snapshot.get(key);
                const node = capture ? entry?.node : graph?.getNodeById?.(info.id);
                const version = capture ? entry?.version : versions.get(node);
                if (node?.comfyClass === "LLMGenerate" && live(node, graph) && versions.get(node) === version) {
                    captured.set(key, node);
                    capturedVersions.set(key, version);
                }
            }
            const route = { graph, nodes: captured, versions: capturedVersions, order: 0, retired: new Map() };
            pending++;
            let result;
            try { result = original.apply(this, args); }
            catch (error) { pending--; if (!pending) buffered = []; throw error; }
            return Promise.resolve(result).then(value => {
                if (typeof value?.prompt_id === "string" && captured.size) {
                    routes.set(value.prompt_id, route);
                    prune();
                    for (const event of buffered) if (event.detail?.prompt_id === value.prompt_id) {
                        if (event.type === "llmclient-execution") applyEvent(event.detail, event.serial);
                        else finish(event);
                    }
                }
                return value;
            }).finally(() => { if (!--pending) buffered = []; });
        };
        api.queuePrompt = wrapper;
    }
    function uninstall() {
        if (!installed) return;
        for (const [name, listener] of listeners) api.removeEventListener?.(name, listener);
        if (api.queuePrompt === wrapper) api.queuePrompt = original;
        if (app.graphToPrompt === graphWrapper) app.graphToPrompt = originalGraphToPrompt;
        installed = false;
        routes.clear(); buffered = [];
        if (timer != null) { stopInterval(timer); timer = null; }
    }
    registerFeature({
        name: "LLMClient.ExecutionStatus",
        nodeCreated(node) {
            if (node.comfyClass !== "LLMGenerate" || nodes.has(node) ||
                typeof node.addCustomWidget !== "function") return;
            if (attached.has(node)) {
                versions.set(node, versions.get(node) + 1);
                if (node.graph) { nodes.add(node); install(); }
                return;
            }
            // The installed canvas distinguishes durable size from renderingSize.
            // Extend only this instance's drawing bounds, never its saved layout.
            // Do not mutate durable geometry on older hosts without this API.
            let prototype = node, geometry;
            while (prototype && !geometry) {
                geometry = Object.getOwnPropertyDescriptor(prototype, "renderingSize");
                prototype = Object.getPrototypeOf(prototype);
            }
            const nativeSize = geometry?.get;
            if (!nativeSize) return;
            // The canvas allocates flex widgets using renderingSize. Reserve the
            // projected footer during its layout pass only, not in computeSize
            // or serialized geometry, so multiline widgets cannot consume it.
            let arranging = false;
            const arrangeWidgets = node._arrangeWidgets;
            if (typeof arrangeWidgets === "function") {
                node._arrangeWidgets = function (...args) {
                    const previous = arranging;
                    arranging = true;
                    try { return arrangeWidgets.apply(this, args); }
                    finally { arranging = previous; }
                };
            }
            const projected = [0, 0];
            Object.defineProperty(node, "renderingSize", {
                configurable: true,
                get() {
                    const size = nativeSize.call(this);
                    if (!states.has(node) || this.flags?.collapsed) return size;
                    projected[0] = size[0]; projected[1] = size[1] + panelHeight(states.get(node));
                    return projected;
                },
            });
            attached.add(node);
            versions.set(node, (versions.get(node) ?? -1) + 1);
            // Clipboard serialization also constructs nodes that are never
            // attached. Do not retain those transient clones in the active set
            // or install global subscriptions for them.
            if (node.graph) { nodes.add(node); install(); }
            const liveControl = node.widgets?.find(widget => widget.name === "live_stats");
            if (liveControl) {
                const callback = liveControl.callback;
                liveControl.callback = function (...args) {
                    const result = callback?.apply(this, args);
                    if (this.value === false) { states.delete(node); updateTimer(); redraw(); }
                    return result;
                };
            }
            const statusWidget = {
                name: "llm_execution_status",
                type: "llm_execution_status",
                serialize: false,
                options: { serialize: false },
                computeSize(width) { return [width || 0, arranging && states.has(node) ? panelHeight(states.get(node)) - 4 : -4]; },
                draw(ctx, owner, width, y) {
                    if (!ctx || owner.flags?.collapsed) return;
                    const state = states.get(node);
                    if (!state && owner.widgets?.some(widget => widget.name === "live_stats")) {
                        const style = globalThis.document?.documentElement &&
                            globalThis.getComputedStyle?.(globalThis.document.documentElement);
                        ctx.save();
                        ctx.strokeStyle = style?.getPropertyValue("--descrip-text")?.trim() ||
                            globalThis.LiteGraph?.NODE_TEXT_COLOR || "#888";
                        ctx.globalAlpha *= 0.25;
                        ctx.lineWidth = 1;
                        ctx.beginPath(); ctx.moveTo(14, y - 2);
                        ctx.lineTo(Math.max(14, width - 14), y - 2); ctx.stroke();
                        ctx.restore();
                    }
                    drawStatus(ctx, state, Math.max(0, width || 0),
                        owner.widgets?.some(widget => widget.name === "live_stats")
                            ? y : nativeSize.call(owner)[1], now());
                },
            };
            node.addCustomWidget(statusWidget);
            // Keep the real native Boolean widgets in the canvas layout and
            // hit-testing flow, after the runtime-only status reservation.
            const widgets = node.widgets || [];
            const statusIndex = widgets.indexOf(statusWidget);
            const controlIndex = widgets.findIndex(widget => widget.name === "live_stats");
            if (statusIndex >= 0 && controlIndex >= 0 && statusIndex > controlIndex) {
                widgets.splice(statusIndex, 1);
                widgets.splice(controlIndex, 0, statusWidget);
            }
            hookNode(node, "onConfigure", { before() {
                versions.set(node, versions.get(node) + 1);
                states.delete(node); prune(); updateTimer(); redraw();
            } });
            hookNode(node, "onAdded", { after() {
                if (nodes.has(node)) return;
                nodes.add(node);
                versions.set(node, versions.get(node) + 1);
                install();
            } });
            hookNode(node, "onRemoved", { before() {
                versions.set(node, versions.get(node) + 1);
                nodes.delete(node); states.delete(node); prune(); updateTimer();
                if (!nodes.size) uninstall();
            } });
        },
    });
}
