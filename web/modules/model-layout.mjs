export function register({ app, getWidget }) {
    app.registerExtension({
        name: "LLMClient.ModelConfigLayout",
        nodeCreated(node) {
            if (node.comfyClass !== "LLMModelConfig") return;
            const marker = "llmclient_model_config_layout";
            const order = ["temperature", "top_p", "top_k", "max_output_tokens", "reasoning_effort",
                "timeout_seconds", "vision", "max_images", "image_max_size", "image_labels"];
            const widgets = node.widgets || [];
            const ordered = order.map(name => getWidget(node, name)).filter(Boolean);
            const slots = widgets.map((widget, index) => ordered.includes(widget) ? index : -1)
                .filter(index => index !== -1);
            for (let i = 0; i < slots.length; i++) widgets[slots[i]] = ordered[i];
            const defaults = Object.fromEntries((node.widgets || []).map(w => [w.name, w.value]));
            const layouts = {
                0: ["temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds", "max_context"],
                2: ["temperature", "top_p", "top_k", "max_context", "timeout_seconds", "max_output_tokens", "max_tokens"],
                3: ["temperature", "top_p", "top_k", "max_context", "max_output_tokens", "max_tokens", "timeout_seconds"],
                4: ["temperature", "top_p", "top_k", "max_context", "max_output_tokens", "max_tokens",
                    "max_images", "image_max_size", "image_labels", "timeout_seconds"],
            };
            const configured = node.onConfigure;
            let notice;
            node.onConfigure = function (info, ...args) {
                const result = configured?.call(this, info, ...args);
                const version = info?.properties?.[marker];
                if (version !== 5) {
                    const names = layouts[version ?? 0];
                    const positional = Array.isArray(info?.widgets_values) ? info.widgets_values : [];
                    const ambiguous = (info?.inputs || []).some(input => input.widget && input.link != null);
                    const values = names && !ambiguous ? Object.fromEntries(names.flatMap((name, i) =>
                        i < positional.length ? [[name, positional[i]]] : [])) : {};
                    Object.assign(values, !Array.isArray(info?.widgets_values) ? info?.widgets_values : {},
                        info?.widgets_values_named);
                    for (const [name, fallback] of Object.entries(defaults)) {
                        const widget = getWidget(node, name);
                        if (widget) widget.value = values[name] ?? fallback;
                    }
                    if ((values.max_output_tokens === undefined || values.max_output_tokens === -1) &&
                        typeof values.max_tokens === "number" && values.max_tokens !== -1) {
                        const output = getWidget(node, "max_output_tokens");
                        if (output) output.value = values.max_tokens;
                    }
                    node.properties ||= {};
                    node.properties.llmclient_legacy_model_config = {
                        version: version ?? 0,
                        values: Object.fromEntries(Object.entries(values).filter(([name]) => !(name in defaults))),
                        inputs: (info?.inputs || []).filter(input =>
                            ["max_context", "max_tokens"].includes(input.widget?.name || input.name) ||
                            (input.widget && input.link != null)),
                        widgets_values: info?.widgets_values,
                        widgets_values_named: info?.widgets_values_named,
                    };
                } else {
                    for (const [name, value] of Object.entries(info?.widgets_values_named || {})) {
                        const widget = getWidget(node, name);
                        if (widget && value !== undefined) widget.value = value;
                    }
                }
                node.properties ||= {};
                node.properties[marker] = 5;
                if (node.properties.llmclient_legacy_model_config && !notice && node.addWidget) {
                    notice = node.addWidget("text", "Legacy configuration",
                        "Legacy model settings are preserved in node properties. Move max_context to Context Management and reconnect old inputs manually.", () => {}, {});
                    notice.serialize = false;
                    (notice.options ||= {}).serialize = false;
                }
                return result;
            };
            node.properties ||= {};
            node.properties[marker] = 5;
        },
    });
}
