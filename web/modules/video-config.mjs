import { hookNode, reorderWidgets } from "../shared/lifecycle.mjs";
import { captureVisibility, setVisible, linkedWidget } from "../shared/visibility.mjs";

const names = ["mode", "sampling", "sampling_unit", "sample_fps", "interval_seconds", "target_frames", "remove_duplicates",
    "context_overflow", "max_megapixels", "min_megapixels", "start_time", "end_time", "frame_timestamps",
    "calibrate_frame_tokens", "include_audio"];
const matrix = {
    sampling_unit: ["fixed_fps"], sample_fps: ["fixed_fps"],
    interval_seconds: ["fixed_fps"], target_frames: ["uniform_count"],
};

export function register(context) {
    context.registerFeature({
        name: "LLMClient.VideoConfig",
        nodeCreated(node) {
            const get = name => context.getWidget(node, name);
            const fields = [...Object.keys(matrix), "remove_duplicates", "min_megapixels"]
                .map(get).filter(Boolean).map(captureVisibility);
            const arrange = () => reorderWidgets(node, names);
            const refresh = () => {
                const sampling = get("sampling")?.value, policy = get("context_overflow")?.value;
                let delta = 0;
                for (const field of fields) {
                    const name = field.widget.name;
                    let visible = name in matrix ? linkedWidget(node, "sampling") || matrix[name].includes(sampling)
                        : name === "remove_duplicates" ? linkedWidget(node, "sampling") || sampling !== "all_frames"
                         : linkedWidget(node, "context_overflow") || ["reduce_resolution", "balanced"].includes(policy);
                    if (["sample_fps", "interval_seconds"].includes(name) && !linkedWidget(node, "sampling_unit")) {
                        visible &&= get("sampling_unit")?.value === (name === "sample_fps" ? "fps" : "interval_seconds");
                    }
                    visible &&= !linkedWidget(node, name);
                    if (setVisible(field, visible)) delta += (visible ? 1 : -1) * ((field.size?.call(field.widget, node.size?.[0])?.[1] ?? 20) + 4);
                }
                if (node.size && node.setSize) {
                    const computed = node.computeSize?.()?.[1];
                    const height = Number.isFinite(computed) ? computed : Math.max(0, node.size[1] + delta);
                    if (height !== node.size[1]) node.setSize([node.size[0], height]);
                }
                node.setDirtyCanvas?.(true, true);
            };
            for (const name of ["sampling", "sampling_unit", "context_overflow"]) {
                const widget = get(name);
                if (!widget) continue;
                const callback = widget.callback;
                widget.callback = function (...args) {
                    const result = callback?.apply(this, args);
                    refresh();
                    return result;
                };
            }
            hookNode(node, "onConnectionsChange", { after: refresh });
            hookNode(node, "onConfigure", { after(info) {
                arrange();
                refresh();
            } });
            hookNode(node, "onSerialize", { after(info) {
                info.widgets_values_named = Object.fromEntries(names.flatMap(name => get(name) ? [[name, get(name).value]] : []));
            } });
            arrange();
            refresh();
        },
    });
}
