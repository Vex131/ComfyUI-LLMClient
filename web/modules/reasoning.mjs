export function register({ app, api, getWidget, window = globalThis.window,
    Event = globalThis.Event, setTimeout = globalThis.setTimeout }) {
    const connectionsChanged = "llmclient-reasoning-connections-changed";
    app.registerExtension({
        name: "LLMClient.ReasoningModes",
        nodeCreated(node) {
            if (node.comfyClass === "LLMGenerate") {
                const previous = node.onConnectionsChange;
                node.onConnectionsChange = function (...args) {
                    const result = previous?.apply(this, args);
                    window?.dispatchEvent?.(new Event(connectionsChanged));
                    return result;
                };
                return;
            }
            if (node.comfyClass !== "LLMModelConfig") return;
            const field = getWidget(node, "reasoning_effort");
            if (!field) return;
            const placeholder = "Choose advertised mode";
            let selector;
            let sequence = 0;
            let removed = false;
            const selected = modes => modes.includes(field.value) ? field.value : placeholder;
            const oldCallback = field.callback;
            field.callback = function (...args) {
                const result = oldCallback?.apply(this, args);
                if (selector) selector.value = selected(selector.options.values);
                return result;
            };
            const refresh = async () => {
                const current = ++sequence;
                const graph = node.graph;
                const providers = new Map();
                let unresolved = false;
                for (const output of node.outputs || []) {
                    for (const id of output.links || []) {
                        const link = graph?.links?.[id];
                        const target = link && graph?.getNodeById(link.target_id);
                        if (target?.comfyClass !== "LLMGenerate" ||
                            target.inputs?.[link.target_slot]?.name !== "model_config") continue;
                        const modelInput = target.inputs.find(input => input.name === "model");
                        const modelLink = modelInput?.link != null ? graph?.links?.[modelInput.link] : null;
                        const provider = modelLink && graph?.getNodeById(modelLink.origin_id);
                        const base_url = getWidget(provider, "base_url")?.value;
                        const model = getWidget(provider, "model")?.value;
                        if (!base_url || !model) { unresolved = true; continue; }
                        providers.set(JSON.stringify([base_url, model]), { base_url, model });
                    }
                }
                let modes = [];
                if (!unresolved && providers.size) {
                    try {
                        const lists = await Promise.all([...providers.values()].map(async provider => {
                            const response = await api.fetchApi("/llmclient/reasoning-options", {
                                method: "POST", headers: { "Content-Type": "application/json" },
                                body: JSON.stringify(provider),
                            });
                            if (!response.ok) return [];
                            const data = await response.json();
                            return Array.isArray(data.modes)
                                ? data.modes.filter(mode => typeof mode === "string" && mode && mode !== placeholder)
                                : [];
                        }));
                        modes = [...new Set(lists[0])].filter(mode => lists.every(list => list.includes(mode)));
                    } catch (error) {
                        console.warn("Unable to load reasoning modes:", error);
                    }
                }
                if (removed || current !== sequence) return;
                if (!modes.length) {
                    if (selector) {
                        const index = node.widgets.indexOf(selector);
                        if (index !== -1) node.widgets.splice(index, 1);
                        selector = undefined;
                    }
                } else {
                    const values = [placeholder, ...modes];
                    if (!selector) {
                        selector = node.addWidget("combo", "provider_reasoning_modes", selected(modes), value => {
                            if (!modes.includes(value)) return;
                            field.value = value;
                            field.callback?.(value);
                        }, { values, serialize: false });
                        selector.serialize = false;
                    } else {
                        selector.options.values = values;
                        selector.value = selected(modes);
                        // The callback must use the latest intersection, not the initial one.
                        selector.callback = value => {
                            if (!modes.includes(value)) return;
                            field.value = value;
                            field.callback?.(value);
                        };
                    }
                }
                node.setDirtyCanvas?.(true, true);
            };
            const schedule = () => {
                ++sequence;
                if (selector) {
                    selector.options.values = [placeholder];
                    selector.value = placeholder;
                    selector.callback = () => {};
                }
                setTimeout(refresh, 0);
            };
            const previous = node.onConnectionsChange;
            node.onConnectionsChange = function (...args) {
                const result = previous?.apply(this, args);
                schedule();
                return result;
            };
            const configured = node.onConfigure;
            node.onConfigure = function (...args) {
                const result = configured?.apply(this, args);
                schedule();
                return result;
            };
            window?.addEventListener?.("llmclient-provider-changed", schedule);
            window?.addEventListener?.(connectionsChanged, schedule);
            const previousRemoved = node.onRemoved;
            node.onRemoved = function (...args) {
                removed = true;
                ++sequence;
                window?.removeEventListener?.("llmclient-provider-changed", schedule);
                window?.removeEventListener?.(connectionsChanged, schedule);
                return previousRemoved?.apply(this, args);
            };
            schedule();
        },
    });
}
