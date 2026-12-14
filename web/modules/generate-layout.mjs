import { hookNode } from "../shared/lifecycle.mjs";

// Measure the actual wrapped text at the editor's logical (unzoomed) width.
// A detached measurement copy avoids changing the live draft, selection or scroll.
export function measurePromptHeight(element, text, width) {
    const doc = element.ownerDocument;
    const view = doc?.defaultView;
    if (!doc?.body || !view?.getComputedStyle || !width) return null;
    const style = view.getComputedStyle(element);
    const probe = doc.createElement("textarea");
    probe.wrap = element.wrap || "soft";
    probe.tabIndex = -1;
    probe.setAttribute("aria-hidden", "true");
    for (const key of ["fontFamily", "fontSize", "fontStyle", "fontWeight", "fontStretch",
        "lineHeight", "letterSpacing", "wordSpacing", "whiteSpace", "overflowWrap", "wordBreak",
        "tabSize", "textIndent", "paddingTop", "paddingRight", "paddingBottom", "paddingLeft",
        "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth", "borderStyle"]) {
        probe.style[key] = style[key];
    }
    Object.assign(probe.style, { position: "fixed", left: "-100000px", top: "0", visibility: "hidden",
        pointerEvents: "none", boxSizing: "border-box", width: `${width}px`, height: "0px",
        minHeight: "0px", maxHeight: "none", minWidth: "0px", maxWidth: "none", overflow: "hidden",
        resize: "none", fieldSizing: "fixed" });
    doc.body.appendChild(probe);
    try {
        probe.value = "M";
        const one = probe.scrollHeight;
        probe.value = "M\nM";
        const line = probe.scrollHeight - one;
        if (line <= 0) return null;
        const border = (parseFloat(style.borderTopWidth) || 0) + (parseFloat(style.borderBottomWidth) || 0);
        const min = one + 2 * line + border;
        const max = one + 9 * line + border;
        probe.value = text;
        const height = text ? probe.scrollHeight + border : min;
        return Math.ceil(Math.max(min, Math.min(max, height)));
    } finally {
        probe.remove();
    }
}

export function attachPromptAutoGrow(node, getWidget, defer = globalThis.setTimeout) {
    const fields = ["system_prompt", "prompt"].map(name => getWidget(node, name)).filter(widget =>
        widget?.element?.tagName?.toUpperCase() === "TEXTAREA");
    if (!fields.length) return;
    let pending = false, force = false, disposed = false, resizing = false;
    const states = fields.map(widget => ({ widget, height: null, width: null, rowHeight: null }));
    const hidden = widget => widget.hidden || widget.options?.hidden || widget.type === "hidden" ||
        widget.type?.startsWith("converted-widget");
    const widthOf = widget => widget.element.offsetWidth || Math.max(1, (node.size?.[0] || 400) - 20);
    const refresh = () => {
        pending = false;
        if (disposed) return;
        let changed = force;
        force = false;
        for (const state of states) {
            const { widget } = state;
            if (hidden(widget)) continue;
            const width = widthOf(widget);
            state.width = width;
            const height = measurePromptHeight(widget.element, String(widget.value ?? ""), width);
            if (height == null) continue;
            // Canvas DOM widgets inset their element within the allocated row.
            // Reserve those margins in addition to the measured textarea box.
            const margin = Number(widget.margin ?? widget.options?.margin ?? 10);
            const rowHeight = height + 2 * (Number.isFinite(margin) ? Math.max(0, margin) : 10);
            const options = widget.options ||= {};
            if (!state.fixedSize) {
                state.fixedSize = () => [0, hidden(widget) ? -4 : state.rowHeight];
                state.fixedHeight = () => hidden(widget) ? 0 : state.rowHeight;
            }
            // Some hosts prefer computeSize to computeLayoutSize. Make both agree.
            // Reinstall after ConnectedText restores the saved widget on disconnect.
            const sizeChanged = state.height !== height || state.rowHeight !== rowHeight ||
                widget.computeSize !== state.fixedSize;
            if (!sizeChanged) continue;
            state.height = height;
            state.rowHeight = rowHeight;
            widget.computeSize = state.fixedSize;
            options.getMinHeight = options.getHeight = options.getMaxHeight = state.fixedHeight;
            const style = widget.element.style;
            style.boxSizing = "border-box";
            style.overflowY = "auto";
            // The DOM renderer can independently assign a height to the editor.
            // Keep its actual border box at the measured content height.
            for (const key of ["height", "min-height", "max-height"]) {
                style.setProperty(key, `${height}px`, "important");
            }
            for (const key of ["--comfy-widget-min-height", "--comfy-widget-height", "--comfy-widget-max-height"]) {
                style.setProperty(key, `${rowHeight}px`);
            }
            changed = true;
        }
        if (changed && node.size && node.computeSize && node.setSize) {
            const size = node.computeSize();
            if (Number.isFinite(size?.[1]) && Math.abs(node.size[1] - size[1]) > 0.5) {
                resizing = true;
                try { node.setSize([node.size[0], size[1]]); }
                finally { resizing = false; }
            }
        }
        if (changed) {
            // Clipboard serialization creates transient, never-attached clones.
            // The native canvas cannot arrange them without a graph.
            if (node.graph) node.arrange?.();
            node.setDirtyCanvas?.(true, true);
        }
    };
    const schedule = (relayout = false) => {
        if (disposed) return;
        force ||= relayout;
        if (pending) return;
        pending = true;
        defer(refresh, 0);
    };
    const observer = typeof globalThis.ResizeObserver === "function" ? new globalThis.ResizeObserver(() => {
        if (states.some(({ widget, width }) => !hidden(widget) && widthOf(widget) !== width)) schedule();
    }) : null;
    const onEdit = () => schedule();
    for (const { widget } of states) {
        widget.element.addEventListener("input", onEdit);
        widget.element.addEventListener("change", onEdit);
        observer?.observe(widget.element);
        const callback = widget.callback;
        widget.callback = function (...args) {
            const result = callback?.apply(this, args);
            schedule();
            return result;
        };
    }
    const chain = (name, after) => hookNode(node, name, { after });
    chain("onConfigure", () => schedule(true));
    chain("onAdded", () => schedule(true));
    chain("onResize", () => { if (!resizing) schedule(); });
    chain("onConnectionsChange", (type, slot) => {
        if (type === 1 && ["system_prompt", "prompt", "system_prompt_input", "prompt_input"].includes(node.inputs?.[slot]?.name)) schedule(true);
    });
    chain("onRemoved", () => {
        disposed = true;
        observer?.disconnect();
        for (const { widget } of states) {
            widget.element.removeEventListener("input", onEdit);
            widget.element.removeEventListener("change", onEdit);
        }
    });
    schedule(true);
}

export function register({ app, registerFeature = extension => app.registerExtension(extension), getWidget, setTimeout = globalThis.setTimeout }) {
    const marker = "llmclient_generate_layout";
    const oldOrder = ["system_prompt", "prompt", "output_format", "json_schema", "json_enforcement",
        "json_retries", "seed", "control_after_generate", "memory", "sessions"];
    const order = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
        "image_labels", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions"];
    registerFeature({
        name: "LLMClient.GenerateLayout",
        nodeCreated(node) {
            if (node.comfyClass !== "LLMGenerate") return;
            const arrange = () => {
                const widgets = node.widgets || [];
                const ordered = [...order, "session_menu", "live_stats"].map(name => getWidget(node, name)).filter(Boolean);
                const slots = widgets.flatMap((widget, i) => ordered.includes(widget) ? [i] : []);
                slots.forEach((slot, i) => { widgets[slot] = ordered[i]; });
            };
            const ensurePromptSockets = () => {
                // Append missing sockets on restored workflows. Never renumber saved links.
                for (const name of ["system_prompt", "prompt"]) {
                    const alias = `${name}_input`;
                    if (node.inputs?.some(input => input.name === alias)) continue;
                    const legacy = node.inputs?.find(input => input.name === name);
                    if (legacy) {
                        // Reuse the existing slot (including its link ID) rather than
                        // leaving a duplicate widget-backed socket on old workflows.
                        legacy.name = alias;
                        legacy.label = name;
                        delete legacy.widget;
                    } else {
                        node.addInput?.(alias, "STRING", { label: name });
                    }
                }
                if (!node.inputs?.some(input => input.name === "session"))
                    node.addInput?.("session", "STRING");
                if (!node.inputs?.some(input => input.name === "debug"))
                    node.addInput?.("debug", "LLM_DEBUG_CONFIG");
                if (!node.inputs?.some(input => input.name === "video"))
                    node.addInput?.("video", "VIDEO");
            };
            const restoreInputOrder = info => {
                const saved = info?.inputs, current = node.inputs;
                if (!Array.isArray(saved) || !Array.isArray(current) || !saved.length ||
                    !current.some(input => input.name === "debug")) return;
                const same = (a, b) => (a?.name === b?.name && a?.widget?.name === b?.widget?.name) ||
                    (["system_prompt", "prompt"].includes(b?.widget?.name) &&
                        a?.name === `${b.widget.name}_input` &&
                        !saved.some(input => input.name === a.name));
                if (saved.every((input, i) => same(current[i], input))) return;
                // Native schemas may already contain the newly appended debug
                // socket before a legacy workflow's widget-backed input slots
                // are restored. Reconstruct the saved prefix first: graph links
                // refer to these exact indices, including unlinked widget slots.
                const remaining = [...current];
                const ordered = saved.map(input => {
                    const index = remaining.findIndex(candidate => same(candidate, input));
                    const target = index < 0 ? { ...input, widget: input.widget && { ...input.widget } } :
                        remaining.splice(index, 1)[0];
                    target.link = input.link;
                    return target;
                });
                current.splice(0, current.length, ...ordered, ...remaining);
            };
            // The native configure method can insert new schema sockets into
            // info.inputs in place before onConfigure runs. Capture its original
            // saved prefix before that mutation, including converted-widget slots.
            let configuringInputs = null;
            const configure = node.configure;
            if (typeof configure === "function") node.configure = function (info, ...args) {
                const previous = configuringInputs;
                configuringInputs = Array.isArray(info?.inputs) ?
                    info.inputs.map(input => ({ ...input, widget: input.widget && { ...input.widget } })) : null;
                try {
                    // Native configuration merges schema slots in current order
                    // before restoring graph links. Set that order first, not
                    // only in onConfigure after its link remapping has begun.
                    if (configuringInputs) {
                        // At this boundary the graph has already assigned saved
                        // link IDs to native positional slots. Reordering live
                        // proxied slots can disconnect those links. Seed fresh
                        // slot records in saved order before native validation.
                        const current = [...(node.inputs || [])];
                        const ordered = configuringInputs.map(input => {
                            const index = current.findIndex(candidate => candidate.name === input.name &&
                                candidate.widget?.name === input.widget?.name);
                            const native = index < 0 ? {} : current.splice(index, 1)[0];
                            return { ...native, ...input, widget: input.widget && { ...input.widget } };
                        });
                        node.inputs = [...ordered, ...current.map(input => ({ ...input, link: null }))];
                    }
                    return configure.call(this, info, ...args);
                }
                finally { configuringInputs = previous; }
            };
            arrange();
            ensurePromptSockets();
            const ordered = order.map(name => getWidget(node, name)).filter(Boolean);
            const defaults = Object.fromEntries(ordered.map(w => [w.name, w.value]));
            const controls = ["live_stats"];
            const controlDefaults = Object.fromEntries(controls.map(name => [name, getWidget(node, name)?.value ?? true]));
            for (const [name, label] of [["live_stats", "Live stats"]]) {
                const field = getWidget(node, name);
                if (field) {
                    field.label = label;
                    Object.assign(field.options ||= {}, { on: "ON", off: "OFF" });
                }
            }
            hookNode(node, "onSerialize", { after(info) {
                if (!info) return;
                info.widgets_values_named = { ...info.widgets_values_named,
                    ...Object.fromEntries([...order, ...controls].map(name => [name, getWidget(node, name)?.value])
                        .filter(([, value]) => value !== undefined)) };
                delete info.widgets_values_named.console_logs;
                delete info.widgets_values_named.cache_policy;
            } });
            const labels = getWidget(node, "image_labels");
            const labelType = labels?.type, labelSize = labels?.computeSize;
            const refreshLabels = (changed, connected) => {
                if (!labels || labels.type?.startsWith("converted-widget")) return;
                const visible = (changed === "image" ? connected : node.inputs?.some(i => i.name === "image" && i.link != null))
                    && !node.inputs?.some(i => (i.widget?.name || i.name) === "image_labels" && i.link != null);
                const before = labels.type;
                labels.type = visible ? labelType : "hidden";
                labels.hidden = !visible;
                (labels.options ||= {}).hidden = !visible;
                labels.computeSize = visible ? labelSize : () => [0, -4];
                if (changed !== undefined && before !== labels.type && node.size && node.setSize) {
                    const height = (labelSize?.call(labels, node.size[0])?.[1] ?? 20) + 4;
                    node.setSize([node.size[0], node.size[1] + (visible ? height : -height)]);
                }
                node.setDirtyCanvas?.(true, true);
            };
            hookNode(node, "onConnectionsChange", { after(type, slot, linked) {
                if (type === 1) refreshLabels(node.inputs?.[slot]?.name, linked);
            } });
            hookNode(node, "onConfigure", { after(info) {
                const version = info?.properties?.[marker];
                let positional = Array.isArray(info?.widgets_values) ? [...info.widgets_values] : [];
                let oldLive;
                if (version === 3 && positional.length >= 2 &&
                    positional.slice(-2).every(value => typeof value === "boolean")) {
                    oldLive = positional.at(-2);
                    positional = positional.slice(0, -2);
                } else if (version === 4 && typeof positional.at(-1) === "boolean") {
                    oldLive = positional.at(-1);
                    positional = positional.slice(0, -1);
                }
                const names = oldOrder;
                const named = { ...(!Array.isArray(info?.widgets_values) ? info?.widgets_values : {}),
                    ...info?.widgets_values_named };
                const linked = new Set((info?.inputs || []).filter(i => i.widget && i.link != null)
                    .map(i => i.widget.name));
                const ambiguous = linked.size > 0;
                let restored = {};
                if ((version === 2 || version === 3 || version === 4) && positional.length) {
                    // Hosts have saved both layout orders, with either all widgets
                    // or linked converted widgets omitted. Try complete shapes and
                    // validate types before choosing; a text value at any one index
                    // is not enough to distinguish the two layouts.
                    const available = order.filter(name => getWidget(node, name));
                    const alternate = [...available.filter(name => name !== "image_labels"),
                        ...available.filter(name => name === "image_labels")];
                    const valid = (name, value) => {
                        if (value == null && linked.has(name)) return true;
                        if (["image_labels", "memory"].includes(name)) return typeof value === "boolean";
                        if (["seed", "json_retries"].includes(name)) return typeof value === "number" && Number.isFinite(value);
                        if (name === "output_format") return ["text", "json"].includes(value);
                        if (name === "json_enforcement") return ["auto", "native", "local"].includes(value);
                        return typeof value === "string";
                    };
                    const candidates = [];
                    for (const layout of [available, alternate]) for (const omit of [false, true]) {
                        const fields = omit ? layout.filter(name => !linked.has(name)) : layout;
                        for (const policy of [false, true]) {
                            if (positional.length !== fields.length + Number(policy) ||
                                (policy && !["prefer", "require", "disabled"].includes(positional.at(-1)))) continue;
                            if (!fields.every((name, i) => valid(name, positional[i]))) continue;
                            candidates.push(Object.fromEntries(fields.map((name, i) => [name, positional[i]])));
                        }
                    }
                    // Only values common to every viable interpretation are safe.
                    if (candidates.length) for (const name of order) {
                        if (candidates[0][name] != null && candidates.every(candidate => Object.hasOwn(candidate, name) &&
                            Object.is(candidate[name], candidates[0][name])))
                            restored[name] = candidates[0][name];
                    }
                    if (!candidates.length || candidates.some(candidate =>
                        order.some(name => Object.hasOwn(candidate, name) !== Object.hasOwn(restored, name)))) {
                        node.properties ||= {};
                        node.properties.llmclient_legacy_generate_layout = {
                            widgets_values: positional, inputs: info.inputs,
                        };
                    }
                    // Host positional assignment has already run and may have
                    // shifted every widget, including omitted converted widgets.
                    for (const [name, fallback] of Object.entries(defaults)) {
                        const field = getWidget(node, name);
                        if (field) field.value = restored[name] ?? fallback;
                    }
                } else if (version !== 2 && version !== 3 && version !== 4 && (!ambiguous || positional.length === names.length)) {
                    restored = Object.fromEntries(names.slice(0, positional.length).map((name, i) => [name, positional[i]]));
                }
                const values = { ...restored, ...named };
                for (const name of controls) {
                    const field = getWidget(node, name);
                    if (field) field.value = typeof named[name] === "boolean" ? named[name] :
                        typeof oldLive === "boolean" ? oldLive : controlDefaults[name];
                }
                if (version !== 2 && version !== 3 && version !== 4 && (positional.length || Object.keys(named).length)) {
                    // Preserve the original representation when converted widgets make positional data ambiguous.
                    node.properties ||= {};
                    if (ambiguous && positional.length !== names.length)
                        node.properties.llmclient_legacy_generate_layout = { widgets_values: positional, inputs: info.inputs };
                    for (const [name, fallback] of Object.entries(defaults)) {
                        const field = getWidget(node, name);
                        if (field) field.value = values[name] ?? fallback;
                    }
                    // The old model config owned these settings. Resolve after graph configuration.
                    // Never migrate over a value already explicitly stored on Generate.
                    setTimeout(() => {
                        const input = node.inputs?.find(i => i.name === "model_config");
                        const link = input?.link != null ? node.graph?.links?.[input.link] : null;
                        const source = link && node.graph?.getNodeById(link.origin_id);
                        const legacy = source?.properties?.llmclient_moved_model_settings;
                        for (const name of ["reasoning_effort", "image_labels"]) {
                            const field = getWidget(node, name);
                            const linked = node.inputs?.some(i => (i.widget?.name || i.name) === name && i.link != null);
                            if (field && !linked && !Object.hasOwn(values, name) && field.value === defaults[name] &&
                                legacy?.values?.[name] !== undefined && !legacy.inputs?.some(i => (i.widget?.name || i.name) === name && i.link != null)) {
                                field.value = legacy.values[name];
                                field.callback?.(field.value);
                            }
                        }
                        node.setDirtyCanvas?.(true, true);
                    }, 0);
                } else {
                    for (const [name, value] of Object.entries(values)) {
                        const field = getWidget(node, name);
                        if (field && value !== undefined && (!controls.includes(name) || typeof value === "boolean"))
                            field.value = value;
                    }
                }
                node.properties ||= {};
                node.properties[marker] = 4;
                restoreInputOrder(configuringInputs ? { inputs: configuringInputs } : info);
                ensurePromptSockets();
                arrange();
                refreshLabels();
                node._llmRefreshConnectedText?.();
                node._llmRefreshJsonControls?.();
            } });
            node.properties ||= {};
            node.properties[marker] = 4;
            refreshLabels();
            attachPromptAutoGrow(node, getWidget, setTimeout);
        },
    });
}
