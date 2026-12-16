import { hookNode, reorderWidgets } from "../shared/lifecycle.mjs";
import { captureVisibility, setVisible, linkedWidget } from "../shared/visibility.mjs";

const names = ["mode", "sampling", "sample_fps", "interval_seconds", "target_frames",
    "minimum_fps", "maximum_fps", "scene_sensitivity", "motion_sensitivity", "remove_duplicates",
    "context_overflow", "max_resolution", "min_resolution", "start_time", "end_time", "frame_timestamps"];
const contentAware = ["scene_detection", "adaptive_motion", "smart_adaptive"];
const matrix = {
    sample_fps: ["fixed_fps"], interval_seconds: ["fixed_interval"], target_frames: ["uniform_count"],
    minimum_fps: contentAware, maximum_fps: contentAware,
    scene_sensitivity: ["scene_detection", "smart_adaptive"],
    motion_sensitivity: ["adaptive_motion", "smart_adaptive"],
};

export function register(context) {
    context.registerFeature({
        name: "LLMClient.VideoConfig",
        nodeCreated(node) {
            const get = name => context.getWidget(node, name);
            let lastSampling = get("sampling")?.value;
            let duplicates = { [lastSampling]: get("remove_duplicates")?.value };
            const fields = [...Object.keys(matrix), "remove_duplicates", "min_resolution"]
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
            for (const name of ["sampling", "context_overflow"]) {
                const widget = get(name);
                if (!widget) continue;
                const callback = widget.callback;
                widget.callback = function (...args) {
                    const result = callback?.apply(this, args);
                    if (name === "sampling") {
                        const sampling = get("sampling")?.value;
                        if (sampling !== lastSampling && get("remove_duplicates")) {
                            duplicates[lastSampling] = get("remove_duplicates").value;
                            get("remove_duplicates").value = duplicates[sampling] ?? contentAware.includes(sampling);
                        }
                        lastSampling = sampling;
                    }
                    refresh();
                    return result;
                };
            }
            hookNode(node, "onConnectionsChange", { after: refresh });
            hookNode(node, "onConfigure", { after(info) {
                lastSampling = get("sampling")?.value;
                duplicates = { ...info?.properties?.llmclient_video_duplicates, [lastSampling]: get("remove_duplicates")?.value };
                arrange();
                refresh();
            } });
            hookNode(node, "onSerialize", { after(info) {
                info.widgets_values_named = Object.fromEntries(names.flatMap(name => get(name) ? [[name, get(name).value]] : []));
                info.properties ||= {};
                info.properties.llmclient_video_duplicates = { ...duplicates, [get("sampling")?.value]: get("remove_duplicates")?.value };
            } });
            arrange();
            refresh();
        },
    });
}
