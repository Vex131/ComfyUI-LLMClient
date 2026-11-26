export function register(context) {
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
app.registerExtension({
    name: "LLMClient.ModelConfigLayout",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMModelConfig") return;
        const widgets = node.widgets || [];
        const legacyOutput = getWidget(node, "max_tokens");
        if (legacyOutput && getWidget(node, "max_output_tokens")) {
            legacyOutput.type = "hidden";
            legacyOutput.computeSize = () => [0, -4];
        }
        const context = getWidget(node, "max_context");
        const timeout = getWidget(node, "timeout_seconds");
        const from = widgets.indexOf(context), to = widgets.indexOf(timeout);
        if (from >= 0 && to >= 0 && from > to) {
            widgets.splice(from, 1);
            widgets.splice(to, 0, context);
        }
        const timeoutIndex = widgets.indexOf(timeout);
        if (timeoutIndex >= 0 && timeoutIndex !== widgets.length - 1) {
            widgets.splice(timeoutIndex, 1);
            widgets.push(timeout);
        }
        const configured = node.onConfigure;
        node.onConfigure = function (info, ...args) {
            const result = configured?.call(this, info, ...args);
            const layout = info?.properties?.llmclient_model_config_layout;
            if (!layout && Array.isArray(info?.widgets_values)) {
                const named = info.widgets_values_named;
                const oldTimeout = named?.timeout_seconds ?? info.widgets_values[4];
                const oldContext = named?.max_context ?? info.widgets_values[5] ?? -1;
                if (timeout && typeof oldTimeout === "number") timeout.value = oldTimeout;
                if (context && typeof oldContext === "number") context.value = oldContext;
            } else if (layout === 2 && Array.isArray(info?.widgets_values)) {
                const named = info.widgets_values_named;
                const oldContext = named?.max_context ?? info.widgets_values[3];
                const oldTimeout = named?.timeout_seconds ?? info.widgets_values[4];
                const oldOutput = named?.max_output_tokens ?? info.widgets_values[5];
                const oldLegacyOutput = named?.max_tokens ?? info.widgets_values[6];
                const output = getWidget(node, "max_output_tokens");
                if (context && typeof oldContext === "number") context.value = oldContext;
                if (timeout && typeof oldTimeout === "number") timeout.value = oldTimeout;
                if (output && typeof oldOutput === "number") output.value = oldOutput;
                if (legacyOutput && typeof oldLegacyOutput === "number") legacyOutput.value = oldLegacyOutput;
            } else if (layout === 3) {
                const names = ["temperature", "top_p", "top_k", "max_context",
                    "max_output_tokens", "max_tokens", "timeout_seconds"];
                for (const [index, name] of names.entries()) {
                    const widget = getWidget(node, name);
                    const value = info?.widgets_values_named?.[name] ?? info?.widgets_values?.[index];
                    if (widget && value !== undefined) widget.value = value;
                }
                for (const [name, value] of Object.entries(info?.widgets_values_named || {})) {
                    const widget = getWidget(node, name);
                    if (widget && value !== undefined) widget.value = value;
                }
            } else if (layout === 4) {
                for (const [name, value] of Object.entries(info?.widgets_values_named || {})) {
                    const widget = getWidget(node, name);
                    if (widget && value !== undefined) widget.value = value;
                }
            }
            if (layout !== 4) {
                for (const [name, fallback] of Object.entries({ max_images: 8, image_max_size: 0, image_labels: true })) {
                    const widget = getWidget(node, name);
                    if (widget) widget.value = info?.widgets_values_named?.[name] ?? fallback;
                }
            }
            node.properties ||= {};
            node.properties.llmclient_model_config_layout = 4;
            return result;
        };
        node.properties ||= {};
        node.properties.llmclient_model_config_layout = 4;
    },
});

}
