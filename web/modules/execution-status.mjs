import { hookNode } from "../shared/lifecycle.mjs";

const labels = {
    preparing: "Preparing request", loading_session: "Opening session", saving_session: "Saving session",
    images: "Processing images", video: "Preparing video",
    documents: "Preparing documents",
    counting: "Preparing request", compacting: "Compacting context", waiting: "Waiting for provider",
    waiting_prompt: "Waiting for provider", prefill: "Processing input",
    reasoning: "Generating reasoning", response: "Generating response", tool_call: "Generating tool call",
    tool: "Running tool", retrieving: "Retrieving documents", finalizing: "Finalizing response",
    validating: "Validating JSON", repairing: "Repairing JSON", completed: "Completed",
    cancelled: "Cancelled", failed: "Execution failed",
};
const terminal = new Set(["completed", "cancelled", "failed"]);
const maxRoutes = 100, maxBuffered = 256, staleAfter = 10 * 60 * 1000;
const generating = new Set(["reasoning", "response", "tool_call"]);
const integers = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const decimals = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });
const valueFont = "600 17px monospace", unitFont = "12px sans-serif";
let measureContext;
const measurements = new Map(), measurementLimit = 512;
function measure(value, font) {
    const key = `${font}\0${value}`;
    if (measurements.has(key)) return measurements.get(key);
    if (!measureContext && globalThis.document?.createElement)
        measureContext = document.createElement("canvas").getContext("2d");
    let width;
    if (measureContext) {
        measureContext.font = font;
        width = measureContext.measureText(value).width;
    } else width = value.length * (font === valueFont ? 10 : 7);
    if (measurements.size >= measurementLimit) measurements.delete(measurements.keys().next().value);
    measurements.set(key, width);
    return width;
}
const chunks = (value, width, font) => {
    if (measure(value, font) <= width) return [value];
    const rows = [];
    while (value) {
        let low = 1, high = value.length;
        while (low < high) {
            const mid = Math.ceil((low + high) / 2);
            if (measure(value.slice(0, mid), font) <= width) low = mid;
            else high = mid - 1;
        }
        rows.push(value.slice(0, low));
        value = value.slice(low);
    }
    return rows;
};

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

function contextMetrics(e) {
    const valid = value => Number.isSafeInteger(value) && value >= 0;
    if (e.context_count_source === "reported" && valid(e.context_tokens) &&
        ["context", "input", "last_known"].includes(e.context_label))
        return { tokens: e.context_tokens, label: e.context_label };
    // A generic visual estimate or estimated generated suffix is not a context
    // measurement. Keep only the actual provider input when it is available.
    if (e.input_token_source === "reported" && valid(e.input_tokens))
        return { tokens: e.input_tokens, label: "input" };
    return { tokens: null, label: e.context_label ?? "context" };
}

// Snapshots use null for unavailable measurements. Preserve only measurements
// belonging to the same execution; cache evidence is an atomic request group.
function projectEvent(event, previous) {
    previous ||= {};
    const result = { ...event };
    const groups = [
        ["context_tokens", "context_count_source", "context_label"],
        ["context_capacity"],
        ["generated_tokens", "generated_characters", "token_count_source"],
        ["prefill_speed", "prefill_speed_source", "prefill_request_index"],
        ["generation_speed", "speed_source"],
        ["iteration", "max_iterations"],
    ];
    for (const keys of groups) {
        for (const key of keys)
            if (event[key] == null && key in previous) result[key] = previous[key];
    }
    if (event.stage === "completed" && Number.isFinite(event.final_generation_speed) &&
        event.final_generation_speed >= 0) {
        result.generation_speed = event.final_generation_speed;
        result.speed_source = "reported";
    }
    if (Number.isSafeInteger(event.prefill_invalidated_request_index) &&
        event.prefill_invalidated_request_index === result.prefill_request_index) {
        result.prefill_speed = result.prefill_speed_source = result.prefill_request_index = null;
    }
    const cache = ["cached_input_tokens", "new_input_tokens", "cache_hit_percent"];
    if (cache.every(key => event[key] == null)) {
        for (const key of [...cache, "cache_request_index"])
            if (key in previous) result[key] = previous[key];
    } else result.cache_request_index = event.cache_request_index ?? event.request_index;
    if (Number.isSafeInteger(event.cache_invalidated_request_index) &&
        event.cache_invalidated_request_index === result.cache_request_index) {
        for (const key of [...cache, "cache_request_index"]) result[key] = null;
    }
    return result;
}

// Live stats OFF hides the entire optional status area: zero reserved height
// at every phase, including terminal events. The Live stats switch itself is
// a native widget and stays visible; only this reservation disappears.
export function statusLayout(state, width, now = state?.received ?? 0) {
    const visible = !!state && state.event.live_stats !== false;
    const left = 14, right = Math.max(left, width - 14), available = right - left;
    if (!visible) return { height: 0, left, right, available };
    const e = state.event, cache = cacheMetrics(e), measuredContext = contextMetrics(e);
    const hasContext = measuredContext.tokens != null;
    const hasCapacity = Number.isFinite(e.context_capacity) && e.context_capacity > 0;
    const [,,, count, speed] = statusText(state, now);
    const prefill = prefillText(e);
    const contextValue = hasContext ? integers.format(measuredContext.tokens) : "";
    const capacityText = hasCapacity ? `/ ${integers.format(e.context_capacity)} tokens` : "";
    const budgetCapacity = "/ 262,144 tokens";
    // Ordinary snapshots reserve the same geometry before metrics arrive and
    // after their estimates become exact. Values outside this envelope still
    // wrap responsively instead of being clipped.
    const ordinaryCount = "≈9,999,999", ordinarySpeed = "≈9,999.9";
    const capacitySeparate = Math.max(measure(contextValue, valueFont),
        measure(ordinaryCount, valueFont)) + 6 +
        Math.max(measure(capacityText, unitFont), measure(budgetCapacity, unitFont)) > available;
    const contextRows = hasContext ? chunks(contextValue, available, valueFont).length : 1;
    const capacityRows = capacitySeparate ? Math.max(chunks(capacityText, available, unitFont).length,
        chunks(budgetCapacity, available, unitFont).length) : 0;
    const cacheColumn = (available - 16) / 3;
    const cacheStacked = Math.max(
        measure("Cached", unitFont), measure("New", unitFont), measure("Cache hit", unitFont),
        measure(ordinaryCount, valueFont),
        ...[cache.cached, cache.fresh].map(value => value == null ? 0 : measure(integers.format(value), valueFont))) > cacheColumn;
    const cacheRows = value => value == null ? 1 : chunks(integers.format(value), available, valueFont).length;
    const cacheExtra = cacheStacked ? 80 + (cacheRows(cache.cached) + cacheRows(cache.fresh) - 2) * 18 : 0;
    const countColumn = Math.max(measure("Generated chars", unitFont), measure(ordinaryCount, valueFont),
        count ? measure(count.split(" ")[0], valueFont) : 0);
    const speedColumn = Math.max(measure("Decode speed", unitFont),
        measure(ordinarySpeed, valueFont) + 5 + measure("tok/s", unitFont),
        ...[speed, prefill].map(value => value ? measure(value.split(" ")[0], valueFont) + 5 + measure("tok/s", unitFont) : 0));
    const generationStacked = countColumn + 2 * speedColumn + 24 > available;
    const column = generationStacked ? available : (available - countColumn - 24) / 2;
    const metricRows = (value, unit = false, limit = column) => value ? chunks(value.split(" ")[0],
        Math.max(1, (generationStacked ? available : limit) - (unit ? measure("tok/s", unitFont) + 5 : 0)),
        valueFont).length : 1;
    const countRows = Math.max(metricRows(count, false, countColumn), metricRows(ordinaryCount, false, countColumn));
    const speedRows = Math.max(metricRows(speed, true), metricRows(ordinarySpeed, true));
    const prefillRows = Math.max(metricRows(prefill, true), metricRows(ordinarySpeed, true));
    let cursor = 8;
    const section = (height, gap = 0) => { const top = cursor; cursor += height + gap; return { top, height }; };
    const heading = section(24);
    const detailSection = e.iteration != null && e.max_iterations != null ? heading : null;
    const context = section(51 + (contextRows - 1 + capacityRows) * 18, 6);
    const cacheWideRows = cacheStacked ? 1 : Math.max(chunks(ordinaryCount, cacheColumn, valueFont).length,
        ...[cache.cached, cache.fresh].map(value => value == null ? 1 :
            chunks(integers.format(value), cacheColumn, valueFont).length));
    const cacheSection = section(40 + cacheExtra + (cacheWideRows - 1) * 18, 6);
    const generation = section(generationStacked ?
        120 + (countRows + speedRows + prefillRows - 3) * 18 : 40 + (Math.max(countRows, speedRows, prefillRows) - 1) * 18);
    return { height: cursor + 8, left, right, available, stacked: generationStacked, heading, context,
        cache: cacheSection, generation, detail: detailSection, hasContext, hasCapacity, capacitySeparate,
        count, speed, prefill, cacheMetrics: cache, contextRows, capacityRows, cacheStacked, countColumn,
        generationStacked, countRows, prefillRows };
}
const panelHeight = (state, width, now) => statusLayout(state, width, now).height;

export function statusText(state, now) {
    const e = state.event;
    const elapsed = Math.max(0, e.elapsed_ms + (state.running && !state.unavailable ? now - state.received : 0));
    let heading = labels[e.stage], detail = "";
    if (e.stage === "video" && Number.isSafeInteger(e.video_submitted_frames))
        detail = `${e.video_submitted_frames} frames`;
    else if (e.stage === "video" && Number.isSafeInteger(e.video_progress?.analyzed_count))
        detail = `${e.video_progress.analyzed_count} analyzed`;
    if (e.stage === "tool" && e.tool_name) heading = `Running ${e.tool_name}`;
    if ((e.request_kind === "repair" && (generating.has(e.stage) || e.stage === "waiting")) || e.stage === "repairing") {
        heading = "Repairing JSON";
        if (e.repair_attempt != null && e.repair_limit != null)
            heading += ` · ${e.repair_attempt}/${e.repair_limit}`;
    } else if (e.request_kind === "compaction" && generating.has(e.stage)) heading = "Compacting context";
    else if (e.request_kind === "finalization" && generating.has(e.stage)) heading = "Finalizing response";
    if (Number.isSafeInteger(e.iteration) && e.iteration >= 0 &&
        Number.isSafeInteger(e.max_iterations) && e.max_iterations > 0)
        detail = `Iteration ${e.iteration}/${e.max_iterations}`;
    else if (!state.terminal && e.request_index > 1 && ["repair", "finalization"].includes(e.request_kind))
        detail = `Request ${e.request_index}`;
    // A partially reported token sum is not a cumulative token measurement.
    // Prefer the complete character count rather than implying an exact total.
    const validSource = e.token_count_source == null ||
        ["reported", "estimated", "characters", "partial"].includes(e.token_count_source);
    const invalidTokens = e.generated_tokens != null &&
        (!Number.isFinite(e.generated_tokens) || e.generated_tokens < 0);
    const tokens = validSource && !invalidTokens && Number.isFinite(e.generated_tokens) && e.generated_tokens >= 0 &&
        !["characters", "partial"].includes(e.token_count_source);
    const chars = Number.isFinite(e.generated_characters) && e.generated_characters >= 0 ? e.generated_characters : null;
    const count = !validSource || (invalidTokens && !["characters", "partial"].includes(e.token_count_source)) ? "" :
        tokens ? `${e.token_count_source === "estimated" ? "≈" : ""}${integers.format(e.generated_tokens)} tokens` :
        chars != null && (chars > 0 || ["characters", "partial"].includes(e.token_count_source)) ?
            `${integers.format(chars)} characters` : "";
    const speed = e.generation_speed ?? e.final_generation_speed;
    const speedText = Number.isFinite(speed) && speed >= 0 &&
        (e.speed_source == null || ["reported", "estimated", "measured"].includes(e.speed_source)) ?
        `${e.speed_source === "estimated" ? "≈" : ""}${decimals.format(speed)} tok/s` : "";
    if (state.terminal) heading = labels[e.stage];
    return [state.unavailable ? "Disconnected" : heading,
        state.running && !state.unavailable ? `${(elapsed / 1000).toFixed(1)}s` : "", detail, count, speedText];
}
const prefillText = e => Number.isFinite(e.prefill_speed) && e.prefill_speed >= 0 &&
    (e.prefill_speed_source == null || ["reported", "estimated"].includes(e.prefill_speed_source)) ?
    `${e.prefill_speed_source === "estimated" ? "≈" : ""}${decimals.format(e.prefill_speed)} tok/s` : "";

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
    const layout = statusLayout(state, width, now);
    if (!layout.height || width < 40) return;
    const { left, right, available, stacked } = layout;
    const e = state.event;
    let [heading, elapsed, detail] = statusText(state, now);
    let { count, speed, prefill } = layout;
    const context = layout.hasContext;
    if (context) count = count.replace(/ tokens$/, " generated tokens").replace(/ characters$/, " generated characters");
    const cache = layout.cacheMetrics;
    const style = globalThis.document?.documentElement &&
        globalThis.getComputedStyle?.(globalThis.document.documentElement);
    const color = (name, fallback) => style?.getPropertyValue(name)?.trim() || fallback;
    const foreground = color("--input-text", globalThis.LiteGraph?.NODE_TEXT_COLOR || "#888");
    const muted = color("--descrip-text", foreground);
    const hex = foreground.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i)?.[1];
    const rgb = hex ? (hex.length === 3 ? [...hex].map(c => parseInt(c + c, 16)) :
        [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16))) :
        foreground.match(/^rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)/i)?.slice(1).map(Number);
    const lightTheme = globalThis.document?.body?.classList?.contains("light-theme") ||
        (rgb && (rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722) < 128);
    const blue = color("--llmclient-context-color", lightTheme ? "#5681af" : "#8da2b6");
    const green = color("--llmclient-cache-color", lightTheme ? "#438a69" : "#8baa97");
    ctx.save();
    ctx.beginPath(); ctx.rect(0, y, width, layout.height); ctx.clip();
    ctx.globalAlpha = 1; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
    ctx.strokeStyle = muted; ctx.globalAlpha = 0.25; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y + 1); ctx.lineTo(right, y + 1); ctx.stroke();
    ctx.globalAlpha = 1;
    const text = (value, x, baseline, maxWidth, font = unitFont, fill = muted) => {
        ctx.font = font; ctx.fillStyle = fill; ctx.textAlign = "left";
        ctx.fillText(ellipsis(ctx, value, maxWidth), x, y + baseline);
    };
    const rightText = (value, x, baseline, maxWidth, font = unitFont, fill = muted) => {
        ctx.font = font; ctx.fillStyle = fill; ctx.textAlign = "right";
        ctx.fillText(ellipsis(ctx, value, maxWidth), x, y + baseline);
        ctx.textAlign = "left";
    };
    ctx.font = "12px monospace";
    const timeWidth = ctx.measureText(elapsed).width;
    const showDetail = detail && !detail.startsWith("Request ");
    ctx.font = unitFont;
    const fullDetailWidth = showDetail ? ctx.measureText(detail).width : 0;
    const detailWidth = fullDetailWidth <= available - 52 ? fullDetailWidth :
        Math.max(0, available - 106);
    const showTime = !showDetail && elapsed && available - timeWidth - 12 >= 80;
    const iconX = left + 5, iconY = y + layout.heading.top + 10;
    ctx.strokeStyle = foreground; ctx.lineWidth = 1.5; ctx.beginPath();
    if (e.stage === "completed" && !state.unavailable) {
        ctx.moveTo(iconX - 4, iconY); ctx.lineTo(iconX - 1, iconY + 3); ctx.lineTo(iconX + 5, iconY - 4);
    } else if (e.stage === "cancelled") ctx.rect(iconX - 4, iconY - 4, 8, 8);
    else if (state.unavailable || e.stage === "failed") {
        ctx.moveTo(iconX, iconY - 5); ctx.lineTo(iconX, iconY + 1);
        ctx.moveTo(iconX, iconY + 4); ctx.lineTo(iconX, iconY + 4.5);
    } else ctx.arc(iconX, iconY, 5, -Math.PI / 2, Math.PI);
    ctx.stroke();
    text(heading, left + 18, layout.heading.top + 16,
        available - 18 - (showDetail ? detailWidth + 8 : showTime ? timeWidth + 12 : 0),
        "600 14px sans-serif", foreground);
    if (showTime) text(elapsed, right - timeWidth, layout.heading.top + 16, timeWidth, "12px monospace");
    if (showDetail) rightText(detail, right, layout.heading.top + 16, detailWidth);
    const wrapped = (value, x, baseline, limit, font = valueFont, fill = foreground, alignRight = false) => {
        const rows = chunks(value, limit, font);
        rows.forEach((row, i) => (alignRight ? rightText : text)(row, x, baseline + i * 18, limit, font, fill));
        return rows.length;
    };
    const measuredContext = contextMetrics(e);
    const contextName = measuredContext.label === "input" ? "Input usage" :
        measuredContext.label === "last_known" ? "Last known context" : "Context usage";
    const capacity = Number.isFinite(e.context_capacity) && e.context_capacity > 0 ? e.context_capacity : null;
    const ratio = context && capacity ? measuredContext.tokens / capacity : null;
    const percent = ratio > 0 && ratio * 100 < 0.05 ? "<0.1" : decimals.format(ratio * 100);
    const percentText = ratio == null ? "—" : `${percent}%`;
    ctx.font = unitFont;
    const percentWidth = ctx.measureText(percentText).width;
    {
        const top = layout.context.top;
        text(contextName, left, top + 12, available - (percentText ? percentWidth + 8 : 0));
        const contextValue = context ? integers.format(measuredContext.tokens) : "—";
        wrapped(contextValue, left, top + 34, available, valueFont, context ? foreground : muted);
        ctx.font = valueFont;
        const valueWidth = ctx.measureText(contextValue).width;
        if (capacity) wrapped(`/ ${integers.format(capacity)} tokens`,
            layout.capacitySeparate ? left : left + valueWidth + 6,
            top + (layout.capacitySeparate ? 34 + layout.contextRows * 18 : 34),
            layout.capacitySeparate ? available : Math.max(0, available - valueWidth - 6), unitFont, muted);
    }
    {
        const accent = ratio > 0.9 ? "#e05b55" : ratio >= 0.75 ? "#d69a24" : blue;
        ctx.fillStyle = muted; ctx.globalAlpha = 0.25;
        const barY = y + layout.context.top + 41 + (layout.contextRows - 1 + layout.capacityRows) * 18;
        ctx.fillRect(left, barY, available, 5);
        ctx.globalAlpha = 1;
        if (ratio != null) {
            ctx.fillStyle = accent;
            ctx.fillRect(left, barY, available * Math.min(1, ratio), 5);
        }
        text(percentText, right - percentWidth, layout.context.top + 12, percentWidth);
    }
    ctx.strokeStyle = muted; ctx.globalAlpha = 0.25; ctx.lineWidth = 1;
    for (const section of [layout.context, layout.cache]) {
        if (!section ||
            (section === layout.cache && !layout.generation && !layout.detail)) continue;
        const separatorY = y + section.top + section.height + 2;
        ctx.beginPath(); ctx.moveTo(left, separatorY);
        ctx.lineTo(right, separatorY); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const hit = cache.percent == null ? "" :
        decimals.format(cache.percent) === "100" && cache.fresh > 0 ? ">99.9%" :
        cache.percent > 0 && cache.percent < 0.05 ? "<0.1%" :
            `${decimals.format(cache.percent)}%`;
    const cacheTop = layout.cache.top;
    const cacheColumn = (available - 16) / 3;
    {
        const row = cacheTop + 12;
        text("Cached", left, row, layout.cacheStacked ? available : cacheColumn);
        wrapped(cache.cached == null ? "—" : integers.format(cache.cached), left, row + 20,
            layout.cacheStacked ? available : cacheColumn, valueFont, cache.cached == null ? muted : foreground);
        const hitRow = row + (layout.cacheStacked ?
            22 + (cache.cached == null ? 1 : chunks(integers.format(cache.cached), available, valueFont).length) * 18 : 0);
        const hitX = layout.cacheStacked ? left : left + cacheColumn + 8;
        const centerX = value => layout.cacheStacked ? hitX :
            (left + right - measure(value, value === "Cache hit" ? unitFont : valueFont)) / 2;
        text("Cache hit", centerX("Cache hit"), hitRow, layout.cacheStacked ? available : cacheColumn);
        wrapped(hit || "—", centerX(hit || "—"), hitRow + 20, layout.cacheStacked ? available : cacheColumn,
            valueFont, hit ? green : muted);
        const freshRow = hitRow + (layout.cacheStacked ? 40 : 0);
        rightText("New", right, freshRow, layout.cacheStacked ? available : cacheColumn);
        wrapped(cache.fresh == null ? "—" : integers.format(cache.fresh), right, freshRow + 20,
            layout.cacheStacked ? available : cacheColumn, valueFont, cache.fresh == null ? muted : foreground, true);
    }
    const metric = (value, x, baseline, limit, align = "left") => {
        const number = value?.split(" ")[0] || "—";
        const unitText = value?.includes(" ") ? value.slice(value.indexOf(" ") + 1) : "";
        const fullWidth = measure(number, valueFont) + (unitText ? 5 + measure(unitText, unitFont) : 0);
        if (fullWidth <= limit) x += align === "center" ? (limit - fullWidth) / 2 :
            align === "right" ? limit - fullWidth : 0;
        if (!value) {
            wrapped("—", x, baseline, limit, valueFont, muted);
            return;
        }
        const split = value.indexOf(" ");
        const display = value;
        const numberPart = split < 0 ? display : display.slice(0, split);
        const unit = split < 0 ? "" : display.slice(split + 1);
        const numberLimit = unit ? Math.max(1, limit - measure(unit, unitFont) - 5) : limit;
        const rows = wrapped(numberPart, x, baseline, numberLimit);
        ctx.font = valueFont;
        const last = chunks(numberPart, numberLimit, valueFont).at(-1);
        const numberWidth = ctx.measureText(last).width;
        if (unit && numberWidth + 5 < limit)
            text(unit, x + numberWidth + 5, baseline + (rows - 1) * 18, limit - numberWidth - 5);
    };
    const column = layout.generationStacked ? available : (available - layout.countColumn - 24) / 2;
    const secondX = layout.generationStacked ? left : left + layout.countColumn + 12;
    const thirdX = layout.generationStacked ? left : secondX + column + 12;
    const generationTop = layout.generation?.top;
    text(count.endsWith("characters") || count.endsWith("generated characters") ? "Generated chars" : "Generated",
        left, generationTop + 12, layout.generationStacked ? available : layout.countColumn);
    const speedOffset = layout.generationStacked ? 40 + (layout.countRows - 1) * 18 : 0;
    const decodeOffset = layout.generationStacked ? speedOffset + 40 + (layout.prefillRows - 1) * 18 : 0;
    text("PP speed", secondX + (layout.generationStacked ? 0 : (column - measure("PP speed", unitFont)) / 2),
        generationTop + speedOffset + 12, column);
    if (layout.generationStacked) text("Decode speed", thirdX, generationTop + decodeOffset + 12, column);
    else rightText("Decode speed", right, generationTop + 12, column);
    // The section label supplies the unit; repeating it beside the number adds
    // clutter and can crowd out the value at narrow widths.
    metric(count.replace(/ (?:generated |input )?tokens$/, "").replace(/ (?:generated )?characters$/, ""),
        left, generationTop + 34, layout.generationStacked ? available : layout.countColumn);
    metric(prefill, secondX, generationTop + speedOffset + 34, column, layout.generationStacked ? "left" : "center");
    metric(speed, thirdX, generationTop + decodeOffset + 34, column, layout.generationStacked ? "left" : "right");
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
            const width = node.size?.[0] || 0;
            const visible = `${width}:${panelHeight(states.get(node), width, now())}`;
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
        e = projectEvent(e, previous?.route === route && previous.event.execution_id === e.execution_id ?
            previous.event : null);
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
            };
            state.running = false;
            state.terminal = true;
            state.unavailable = false;
            changed = true;
        }
        if (changed) { updateTimer(); redraw(); }
    }
    function unavailable(s) {
        s.event = { ...s.event, elapsed_ms: s.event.elapsed_ms + Math.max(0, now() - s.received) };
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
                    projected[0] = size[0]; projected[1] = size[1] + panelHeight(states.get(node), size[0], now());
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
                     if (this.value === false) {
                         versions.set(node, versions.get(node) + 1);
                         states.delete(node); prune(); updateTimer(); redraw();
                     }
                    return result;
                };
            }
            const statusWidget = {
                name: "llm_execution_status",
                type: "llm_execution_status",
                serialize: false,
                options: { serialize: false },
                computeSize(width) {
                    // Native arrangement may omit width. Use the same node width
                    // as renderingSize or the host may persist an overflow resize.
                    const availableWidth = width ?? node.size?.[0] ?? 0;
                    return [availableWidth, arranging && states.has(node) ?
                        panelHeight(states.get(node), availableWidth, now()) - 4 : -4];
                },
                draw(ctx, owner, width, y) {
                    if (!ctx || owner.flags?.collapsed) return;
                    const state = states.get(node);
                    drawStatus(ctx, state, Math.max(0, width || 0),
                        owner.widgets?.some(widget => widget.name === "live_stats")
                            ? y : nativeSize.call(owner)[1], now());
                },
            };
            node.addCustomWidget(statusWidget);
            // The runtime-only reservation follows every native configuration widget.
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
