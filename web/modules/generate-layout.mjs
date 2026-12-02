export function register({ app, getWidget, setTimeout = globalThis.setTimeout }) {
    const marker = "llmclient_generate_layout";
    const oldOrder = ["system_prompt", "prompt", "output_format", "json_schema", "json_enforcement",
        "json_retries", "seed", "control_after_generate", "memory", "sessions"];
    const order = ["system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
        "image_labels", "output_format", "json_schema", "json_enforcement", "json_retries", "memory", "sessions"];
    app.registerExtension({
        name: "LLMClient.GenerateLayout",
        nodeCreated(node) {
            if (node.comfyClass !== "LLMGenerate") return;
            const arrange = () => {
                const widgets = node.widgets || [];
                const ordered = [...order, "session_menu"].map(name => getWidget(node, name)).filter(Boolean);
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
            };
            arrange();
            ensurePromptSockets();
            const ordered = order.map(name => getWidget(node, name)).filter(Boolean);
            const defaults = Object.fromEntries(ordered.map(w => [w.name, w.value]));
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
            const connected = node.onConnectionsChange;
            node.onConnectionsChange = function (type, slot, linked, ...args) {
                const result = connected?.call(this, type, slot, linked, ...args);
                if (type === 1) refreshLabels(node.inputs?.[slot]?.name, linked);
                return result;
            };
            const configured = node.onConfigure;
            node.onConfigure = function (info, ...args) {
                const result = configured?.call(this, info, ...args);
                const version = info?.properties?.[marker];
                const positional = Array.isArray(info?.widgets_values) ? info.widgets_values : [];
                // Some hosts saved optional image_labels last despite the v2 layout marker.
                // The sixth canonical value is boolean, while the alternate is output_format.
                const names = version === 2
                    ? (typeof positional[5] === "string" && ["text", "json"].includes(positional[5])
                        ? [...order.filter(name => name !== "image_labels"), "image_labels"] : order)
                    : oldOrder;
                const named = { ...(!Array.isArray(info?.widgets_values) ? info?.widgets_values : {}),
                    ...info?.widgets_values_named };
                const ambiguous = (info?.inputs || []).some(i => i.widget && i.link != null);
                const values = { ...((!ambiguous || positional.length === names.length) && positional.length
                    ? Object.fromEntries(names.slice(0, positional.length).map((name, i) => [name, positional[i]])) : {}), ...named };
                if (version !== 2 && (positional.length || Object.keys(named).length)) {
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
                        if (field && value !== undefined) field.value = value;
                    }
                }
                node.properties ||= {};
                node.properties[marker] = 2;
                ensurePromptSockets();
                arrange();
                refreshLabels();
                node._llmRefreshConnectedText?.();
                node._llmRefreshJsonControls?.();
                return result;
            };
            node.properties ||= {};
            node.properties[marker] = 2;
            refreshLabels();
        },
    });
}
