import { captureVisibility, setVisible, linkedWidget } from "../shared/visibility.mjs";
import { hookNode, reorderWidgets } from "../shared/lifecycle.mjs";

export function register(context) {
    const registerFeature = context.registerFeature || (extension => context.app.registerExtension(extension));
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
registerFeature({
    name: "LLMClient.AgentWebAccess",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMAgentConfig") return;
        reorderWidgets(node, ["tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool",
            "web_tool", "allow_local_web", "max_iterations"]);
        const web = getWidget(node, "web_tool");
        const local = getWidget(node, "allow_local_web");
        if (!web || !local) return;
        const localField = captureVisibility(local);
        const originalSize = local.computeSize;
        let visible = !!web.value;
        const refresh = () => {
            visible = (!!web.value || linkedWidget(node, "web_tool")) && !linkedWidget(node, "allow_local_web");
            setVisible(localField, visible);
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
        hookNode(node, "onConfigure", { after: refresh });
        hookNode(node, "onConnectionsChange", { after: refresh });
        refresh();
    },
});

registerFeature({
    name: "LLMClient.JsonControls",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMGenerate") return;
        const format = getWidget(node, "output_format");
        if (!format) return;
        const fields = ["json_schema", "json_enforcement", "json_retries"]
            .map(name => ({ name, widget: getWidget(node, name) }))
            .filter(field => field.widget)
            .map(field => ({ ...field, type: field.widget.type, size: field.widget.computeSize,
                display: field.widget.element?.style.display }));
        const refresh = () => {
            for (const field of fields) {
                const visible = format.value === "json" || linkedWidget(node, "output_format");
                // Modern ComfyUI exposes widget-backed input slots even when
                // unconnected. Only a link (or an old converted-widget marker)
                // suppresses the editor.
                const connected = node.inputs?.some(input =>
                    input.widget?.name === field.name && input.link != null);
                const converted = field.widget.type?.startsWith("converted-widget");
                if (converted) continue;
                setVisible(field, visible && !connected);
            }
            node.setDirtyCanvas?.(true, true);
        };
        node._llmRefreshJsonControls = refresh;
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
        hookNode(node, "onConfigure", { after: refresh });
        hookNode(node, "onConnectionsChange", { after: refresh });
        refresh();
    },
});

}
