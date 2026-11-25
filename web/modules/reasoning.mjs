export function register(context) {
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
app.registerExtension({
    name: "LLMClient.ReasoningModes",
    nodeCreated(node) {
        if (!["LLMChat", "LLMAgent"].includes(node.comfyClass)) return;
        let selector;
        let sequence = 0;
        const reasoningField = getWidget(node, "reasoning_effort");
        if (reasoningField) {
            const oldCallback = reasoningField.callback;
            reasoningField.callback = function (...args) {
                const result = oldCallback?.apply(this, args);
                if (selector?.options?.values?.includes(reasoningField.value)) {
                    selector.value = reasoningField.value;
                }
                return result;
            };
        }
        const refresh = async () => {
            const current = ++sequence;
            const input = node.inputs?.find(item => item.name === "model");
            const link = input?.link != null ? node.graph?.links?.[input.link] : null;
            const provider = link && node.graph?.getNodeById(link.origin_id);
            const base_url = getWidget(provider, "base_url")?.value;
            const model = getWidget(provider, "model")?.value;
            let modes = [];
            if (base_url && model) {
                try {
                    const response = await api.fetchApi("/llmclient/reasoning-options", {
                        method: "POST", headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ base_url, model }),
                    });
                    if (response.ok) modes = (await response.json()).modes || [];
                } catch (error) {
                    console.warn("Unable to load reasoning modes:", error);
                }
            }
            if (current !== sequence) return;
            const field = getWidget(node, "reasoning_effort");
            if (!field) return;
            if (!modes.length) {
                if (selector) {
                    const index = node.widgets.indexOf(selector);
                    if (index !== -1) node.widgets.splice(index, 1);
                    selector = undefined;
                }
            } else {
                const selected = modes.includes(field.value) ? field.value :
                    (modes.includes("medium") ? "medium" : modes[0]);
                field.value = selected;
                if (!selector) {
                    selector = node.addWidget("combo", "provider_reasoning_modes", selected, value => {
                        field.value = value;
                        field.callback?.(value);
                    }, { values: modes });
                    selector.serialize = false;
                } else {
                    selector.options.values = modes;
                    selector.value = selected;
                }
            }
            node.setDirtyCanvas(true, true);
        };
        const original = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
            const result = original?.apply(this, args);
            refresh();
            return result;
        };
        const previousConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = previousConfigure?.apply(this, args);
            setTimeout(refresh, 0);
            return result;
        };
        window.addEventListener("llmclient-provider-changed", refresh);
        const previousRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
            window.removeEventListener("llmclient-provider-changed", refresh);
            return previousRemoved?.apply(this, args);
        };
        setTimeout(refresh, 0);
    },
});

}
