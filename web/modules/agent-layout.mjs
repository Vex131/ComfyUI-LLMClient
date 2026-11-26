export function register(context) {
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
app.registerExtension({
    name: "LLMClient.AgentWebAccess",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMAgentConfig") return;
        const widgets = node.widgets || [];
        const order = ["system_prompt", "output_format", "json_schema", "json_enforcement",
            "json_retries", "include_workflow_context",
            "tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool",
            "web_tool", "allow_local_web", "max_iterations"];
        const ordered = order.map(name => getWidget(node, name)).filter(Boolean);
        const slots = widgets.map((widget, index) => ordered.includes(widget) ? index : -1)
            .filter(index => index !== -1);
        for (let i = 0; i < slots.length; i++) {
            widgets[slots[i]] = ordered[i];
        }
        const web = getWidget(node, "web_tool");
        const local = getWidget(node, "allow_local_web");
        if (!web || !local) return;
        const originalType = local.type;
        const originalSize = local.computeSize;
        let visible = !!web.value;
        const refresh = () => {
            local.type = web.value ? originalType : "hidden";
            local.computeSize = web.value ? originalSize : () => [0, -4];
            visible = !!web.value;
            node.setDirtyCanvas?.(true, true);
        };
        const callback = web.callback;
        web.callback = function (...args) {
            const result = callback?.apply(this, args);
            const changed = visible !== !!web.value;
            refresh();
            if (changed && node.size && node.setSize) {
                const height = originalSize?.call(local, node.size[0])?.[1] ?? 20;
                node.setSize([node.size[0], node.size[1] + (visible ? 1 : -1) * (height + 4)]);
            }
            return result;
        };
        const configured = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            const info = args[0];
            refresh();
            return result;
        };
        refresh();
    },
});

app.registerExtension({
    name: "LLMClient.JsonControls",
    nodeCreated(node) {
        if (!["LLMAgentConfig", "LLMChat"].includes(node.comfyClass)) return;
        const format = getWidget(node, "output_format");
        if (!format) return;
        const fields = ["json_schema", "json_enforcement", "json_retries"]
            .map(name => ({ name, widget: getWidget(node, name) }))
            .filter(field => field.widget)
            .map(field => ({ ...field, type: field.widget.type, size: field.widget.computeSize,
                display: field.widget.element?.style.display }));
        const refresh = () => {
            for (const field of fields) {
                const visible = format.value === "json";
                // Modern ComfyUI exposes widget-backed input slots even when
                // unconnected. Only a link (or an old converted-widget marker)
                // suppresses the editor.
                const connected = node.inputs?.some(input =>
                    input.widget?.name === field.name && input.link != null);
                const converted = field.widget.type?.startsWith("converted-widget");
                if (converted) continue;
                field.widget.type = visible && !connected ? field.type : "hidden";
                field.widget.computeSize = visible && !connected ? field.size : () => [0, -4];
                if (field.widget.element)
                    field.widget.element.style.display = visible && !connected ? field.display : "none";
            }
            node.setDirtyCanvas?.(true, true);
        };
        const callback = format.callback;
        format.callback = function (...args) {
            const height = () => fields.reduce((sum, field) =>
                sum + (field.widget.type === "hidden" ? 0 :
                    ((field.size?.call(field.widget, node.size?.[0])?.[1] ?? 20) + 4)), 0);
            const before = height();
            const result = callback?.apply(this, args);
            refresh();
            if (node.size && node.setSize)
                node.setSize([node.size[0], node.size[1] + height() - before]);
            return result;
        };
        const configured = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            refresh();
            return result;
        };
        const connected = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
            const result = connected?.apply(this, args);
            refresh();
            return result;
        };
        refresh();
    },
});

}
