export function register(context) {
    const registerFeature = context.registerFeature || (extension => context.app.registerExtension(extension));
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
function parsePatternLabels(text) {
    const labels = [];
    for (let line of (text || "").split("\n")) {
        line = line.trim();
        if (!line || line.startsWith("#")) {
            continue;
        }
        const idx = line.indexOf("=");
        const label = (idx >= 0 ? line.slice(0, idx) : line).trim();
        if (label) {
            labels.push(label);
        }
    }
    return labels;
}

function applyExtractLabels(node, text = getWidget(node, "patterns")?.value) {
    if (!node.outputs) {
        return;
    }
    const labels = parsePatternLabels(text);
    // Keep linked legacy slots intact; removing a linked output destroys its wires.
    let count = Math.min(labels.length, 12);
    node.outputs.forEach((output, i) => {
        if (output.links?.length) count = Math.max(count, i + 1);
    });
    while (node.outputs.length > count) node.removeOutput(node.outputs.length - 1);
    while (node.outputs.length < count) {
        node.addOutput(`field_${node.outputs.length + 1}`, "STRING");
    }
    node.outputs.forEach((output, i) => {
        output.name = labels[i] || `field_${i + 1}`;
        output.label = output.name;
    });
    if (node.size && node.computeSize) {
        const size = node.computeSize();
        node.setSize([Math.max(node.size[0], size[0]), size[1]]);
    }
    node.setDirtyCanvas(true, true);
}

registerFeature({
    name: "LLMClient.UnloadModes",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMUnload") return;
        const mode = getWidget(node, "mode");
        if (!mode) return;
        let sequence = 0;
        let removed = false;
        const refresh = async () => {
            const current = ++sequence;
            const graph = node.graph;
            const input = node.inputs?.find(input => input.name === "model");
            const link = input?.link != null ? graph?.links?.[input.link] : null;
            const provider = link && graph?.getNodeById(link.origin_id);
            const base_url = getWidget(provider, "base_url")?.value;
            let modes = ["release_all"];
            if (base_url) {
                try {
                    const response = await api.fetchApi("/llmclient/unload-options", {
                        method: "POST", headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ base_url }),
                    });
                    if (response.ok) {
                        const data = await response.json();
                        if (data.modes?.includes("offload_vram_to_ram")) modes.push("offload_vram_to_ram");
                    }
                } catch (error) {
                    console.warn("Unable to load unload modes:", error);
                }
            }
            if (removed || current !== sequence) return;
            // Do not silently replace an existing unsupported or legacy selection.
            if (mode.value && !modes.includes(mode.value)) modes.push(mode.value);
            mode.options = mode.options || {};
            mode.options.values = modes;
            node.setDirtyCanvas?.(true, true);
        };
        const schedule = () => { ++sequence; setTimeout(refresh, 0); };
        for (const name of ["onConnectionsChange", "onConfigure"]) {
            const original = node[name];
            node[name] = function (...args) {
                const result = original?.apply(this, args);
                schedule();
                return result;
            };
        }
        const originalCallback = mode.callback;
        mode.callback = function (...args) {
            const result = originalCallback?.apply(this, args);
            schedule();
            return result;
        };
        window?.addEventListener?.("llmclient-provider-changed", schedule);
        const originalRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
            removed = true;
            ++sequence;
            window?.removeEventListener?.("llmclient-provider-changed", schedule);
            return originalRemoved?.apply(this, args);
        };
        schedule();
    },
});

registerFeature({
    name: "LLMClient.FreeModels",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMFreeComfyModels") return;
        const configure = node.configure.bind(node);
        node.configure = function (info) {
            const result = configure(info);
            const mode = getWidget(node, "mode");
            if (mode?.value === "free_vram_and_ram_experimental") mode.value = "free_vram_and_ram";
            return result;
        };
    },
});

registerFeature({
    name: "LLMClient.Vision",
    nodeCreated(node) {
        if (!["LLMChat", "LLMAgent"].includes(node.comfyClass)) return;
        const configure = node.configure.bind(node);
        node.configure = function (info) {
            const result = configure(info);
            const vision = getWidget(node, "vision");
            if (vision?.value === "yes") vision.value = "enabled";
            if (vision?.value === "no") vision.value = "disable";
            return result;
        };
    },
});

registerFeature({
    name: "LLMClient.Extract",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMPatternExtract") {
            return;
        }
        const patterns = getWidget(node, "patterns");
        if (patterns) {
            const original = patterns.callback;
            patterns.callback = function (value, ...args) {
                original?.call(this, value, ...args);
                applyExtractLabels(node, value);
            };
        }
        const originalConfigure = node.configure.bind(node);
        node.configure = function (info) {
            const result = originalConfigure(info);
            applyExtractLabels(node);
            return result;
        };
        applyExtractLabels(node);
    },
});

}
