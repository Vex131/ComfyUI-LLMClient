import { hookNode, reorderWidgets } from "../shared/lifecycle.mjs";
import { captureVisibility, setVisible, linkedWidget } from "../shared/visibility.mjs";

export function register(context) {
    context.registerFeature({
        name: "LLMClient.ConfigLayout",
        nodeCreated(node) {
            const debug = node.comfyClass === "LLMDebugConfig";
            const order = debug ? ["console_logs", "log_level", "request_diagnostics", "cache_diagnostics",
                "performance_profiling", "effective_prompt_trace", "live_stats_interval"] :
                ["max_context", "include_workflow_context", "auto_compaction", "buffer", "keep_recent_tokens"];
            reorderWidgets(node, order);
            const enabled = context.getWidget(node, debug ? "console_logs" : "auto_compaction");
            if (!enabled) return;
            const fields = (debug ? order.slice(1, -1) : order.slice(3))
                .map(name => context.getWidget(node, name)).filter(Boolean).map(captureVisibility);
            const refresh = (resize = false) => {
                let delta = 0;
                for (const field of fields) {
                    const visible = (!!enabled.value || linkedWidget(node, enabled.name)) && !linkedWidget(node, field.widget.name);
                    if (setVisible(field, visible))
                        delta += (visible ? 1 : -1) * ((field.size?.call(field.widget, node.size?.[0])?.[1] ?? 20) + 4);
                }
                if (resize && node.size && node.setSize) {
                    const computed = node.computeSize?.()?.[1];
                    const height = Number.isFinite(computed) ? computed : node.size[1] + delta;
                    if (Number.isFinite(height) && Math.abs(height - node.size[1]) > 0.5)
                        node.setSize([node.size[0], height]);
                }
                node.setDirtyCanvas?.(true, true);
            };
            const callback = enabled.callback;
            enabled.callback = function (...args) {
                const result = callback?.apply(this, args); refresh(true); return result;
            };
            hookNode(node, "onConfigure", { after() { refresh(true); } });
            hookNode(node, "onConnectionsChange", { after() { refresh(true); } });
            refresh();
        },
    });
}
