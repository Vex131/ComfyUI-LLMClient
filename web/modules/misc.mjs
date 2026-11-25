export function register(context) {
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

app.registerExtension({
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

app.registerExtension({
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

app.registerExtension({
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
