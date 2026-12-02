export function register({ app, api, getWidget, window = globalThis.window,
    setTimeout = globalThis.setTimeout }) {
    app.registerExtension({
        name: "LLMClient.ReasoningModes",
        nodeCreated(node) {
            if (node.comfyClass !== "LLMGenerate") return;
            const field = getWidget(node, "reasoning_effort");
            if (!field) return;
            const originalType = field.type;
            const originalValues = field.options?.values;
            const custom = "Enter custom effort…";
            let modes = [], sequence = 0, removed = false, last = field.value;
            const updateOptions = () => {
                if (field.type?.startsWith("converted-widget") || node.inputs?.some(i =>
                    (i.widget?.name || i.name) === field.name && i.link != null)) return;
                field.options ||= {};
                if (modes.length) {
                    field.type = "combo";
                    field.options.values = [...new Set(["default", ...modes, field.value, custom])];
                } else {
                    field.type = originalType;
                    field.options.values = originalValues;
                }
                node.setDirtyCanvas?.(true, true);
            };
            const oldCallback = field.callback;
            field.callback = function (value, ...args) {
                if (value === custom) {
                    const entered = window?.prompt?.("Reasoning effort (provider-specific value)", last);
                    field.value = entered?.trim() || last;
                } else if (typeof value === "string") field.value = value;
                last = field.value;
                updateOptions();
                return oldCallback?.call(this, field.value, ...args);
            };
            const refresh = async () => {
                const current = ++sequence;
                const input = node.inputs?.find(i => i.name === "model");
                const link = input?.link != null ? node.graph?.links?.[input.link] : null;
                const provider = link && node.graph?.getNodeById(link.origin_id);
                const base_url = getWidget(provider, "base_url")?.value;
                const model = getWidget(provider, "model")?.value;
                let advertised = [];
                if (base_url && model) {
                    try {
                        const response = await api.fetchApi("/llmclient/reasoning-options", {
                            method: "POST", headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ base_url, model }),
                        });
                        if (response.ok) {
                            const data = await response.json();
                            if (Array.isArray(data.modes)) advertised = data.modes.filter(m => typeof m === "string" && m && m !== custom);
                        }
                    } catch (error) { console.warn("Unable to load reasoning modes:", error); }
                }
                if (removed || current !== sequence) return;
                modes = advertised;
                last = field.value;
                updateOptions();
            };
            const schedule = () => { ++sequence; setTimeout(refresh, 0); };
            for (const name of ["onConfigure", "onConnectionsChange"]) {
                const previous = node[name];
                node[name] = function (...args) {
                    const result = previous?.apply(this, args);
                    schedule();
                    return result;
                };
            }
            window?.addEventListener?.("llmclient-provider-changed", schedule);
            const previous = node.onRemoved;
            node.onRemoved = function (...args) {
                removed = true;
                ++sequence;
                window?.removeEventListener?.("llmclient-provider-changed", schedule);
                return previous?.apply(this, args);
            };
            schedule();
        },
    });
}
