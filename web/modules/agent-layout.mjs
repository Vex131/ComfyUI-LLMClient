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
        const order = ["system_prompt", "output_format", "json_hint", "include_workflow_context",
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
    name: "LLMClient.AgentJsonHint",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMAgentConfig") return;
        const format = getWidget(node, "output_format");
        const hint = getWidget(node, "json_hint");
        if (!format || !hint) return;
        const originalType = hint.type;
        const originalSize = hint.computeSize;
        const originalDisplay = hint.element?.style.display;
        let visible = format.value === "json";
        const refresh = () => {
            visible = format.value === "json";
            hint.type = visible ? originalType : "hidden";
            hint.computeSize = visible ? originalSize : () => [0, -4];
            if (hint.element) hint.element.style.display = visible ? originalDisplay : "none";
            node.setDirtyCanvas?.(true, true);
        };
        const callback = format.callback;
        format.callback = function (...args) {
            const result = callback?.apply(this, args);
            const changed = visible !== (format.value === "json");
            refresh();
            if (changed && node.size && node.setSize) {
                const height = originalSize?.call(hint, node.size[0])?.[1] ?? 20;
                node.setSize([node.size[0], node.size[1] + (visible ? 1 : -1) * (height + 4)]);
            }
            return result;
        };
        const configured = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            refresh();
            return result;
        };
        refresh();
    },
});

}
