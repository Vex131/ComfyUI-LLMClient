import { hookNode, originalConfiguration } from "../shared/lifecycle.mjs";
import { linkedWidget } from "../shared/visibility.mjs";
import { attachPromptAutoGrow } from "./generate-layout.mjs";

export function register(context) {
    const registerFeature = context.registerFeature || (extension => context.app.registerExtension(extension));
    const { api, getWidget, window = globalThis.window,
        setTimeout = globalThis.setTimeout } = context;

function parsePatternLabels(text) {
    const labels = [];
    for (let line of String(text ?? "").split("\n")) {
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
    const unknown = linkedWidget(node, "patterns") || context.typedMapping?.importing();
    const isFields = output => output.type === "LLM_EXTRACTED_FIELDS";
    // The execution-only bundle is not a user field. Preserve it when restoring
    // an API prompt that explicitly links an internal field router.
    if (!unknown) for (let i = node.outputs.length - 1; i >= 0; i--)
        if (isFields(node.outputs[i]) && !node.outputs[i].links?.length) node.removeOutput(i);
    let outputs = node.outputs.filter(output => !isFields(output));
    // Keep linked output slots intact; removing a linked output destroys its wires.
    let count = unknown ? Math.max(12, outputs.length, labels.length) : labels.length;
    outputs.forEach((output, i) => {
        if (output.links?.length) count = Math.max(count, i + 1);
    });
    while (outputs.length > count) node.removeOutput(node.outputs.indexOf(outputs.pop()));
    while (outputs.length < count) {
        node.addOutput(`field_${outputs.length + 1}`, "STRING");
        outputs = node.outputs.filter(output => !isFields(output));
    }
    outputs.forEach((output, i) => {
        output.name = labels[i] || `field_${i + 1}`;
        output.label = output.name;
        output.localized_name = output.name;
    });
    if (node.size && node.computeSize) {
        const size = node.computeSize();
        node.setSize([Math.max(node.size[0], size[0]), size[1]]);
    }
    node.setDirtyCanvas?.(true, true);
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
            // Do not silently replace an existing unsupported selection.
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
        const refresh = () => applyExtractLabels(node);
        if (typeof node.configure === "function") hookNode(node, "configure", { after: refresh });
        else hookNode(node, "onConfigure", { after: refresh });
        hookNode(node, "onConnectionsChange", { after(type) { if (type === 1 && !originalConfiguration(node, null)) refresh(); } });
        const edit = () => applyExtractLabels(node, patterns?.element?.value ?? patterns?.value);
        patterns?.element?.addEventListener?.("input", edit);
        hookNode(node, "onRemoved", { before() {
            patterns?.element?.removeEventListener?.("input", edit);
            context.typedMapping?.remove(node);
        } });
        context.typedMapping?.add(node, refresh);
        refresh();
        attachPromptAutoGrow(node, getWidget, setTimeout, ["text", "patterns"]);
    },
});

registerFeature({
    name: "LLMClient.TypedExtract",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMTypedPatternExtract") return;
        const patterns = getWidget(node, "patterns");
        if (!patterns || !node.outputs || !node.addOutput || !node.removeOutput) return;
        const refresh = (text = patterns.value, reorder = true) => {
            const labels = typedPatternSlots(text);
            const unknown = linkedWidget(node, "patterns") || context.typedMapping?.importing();
            const keep = new Set(labels.keys());
            if (unknown) {
                for (let i = 0; i < 16; i++) keep.add(typedSlot(i).name);
                for (const output of node.outputs)
                    if (typedSlotIndex(output.name) !== undefined || output.type === "LLM_EXTRACTED_FIELDS")
                        keep.add(output.name);
            }
            // On unsupported hosts keep the fixed API order, trimming only a
            // trailing unused suffix. Never compact without a prompt mapper.
            if (!context.typedMapping?.supported) {
                const end = Math.max(-1, ...[...keep, ...node.outputs.filter(o => o.links?.length).map(o => o.name)]
                    .map(name => typedSlotIndex(name) ?? -1));
                for (let i = 0; i <= end; i++) keep.add(typedSlot(i).name);
            }
            for (let i = node.outputs.length - 1; i >= 0; i--) {
                const slot = node.outputs[i];
                if (!keep.has(slot.name) && !slot.links?.length) node.removeOutput(i);
            }
            for (const name of [...keep].sort((a, b) => typedSlotIndex(a) - typedSlotIndex(b))) {
                const index = typedSlotIndex(name);
                if (index !== undefined && !node.outputs.some(o => o.name === name))
                    node.addOutput(name, typedSlot(index).type);
            }
            // With the prompt mapper active and readable declarations, show
            // sockets in declaration order; wires keep following their socket.
            // Without the mapper the display index is also the backend index,
            // and a linked patterns input hides the declarations, so the
            // fixed slot order is retained in both cases. The configure path
            // defers reordering so the host restores links against the saved
            // order first; see settle().
            if (reorder && context.typedMapping?.supported && !unknown)
                reorderTypedOutputs(node, labels.keys());
            for (const output of node.outputs) {
                const label = labels.get(output.name) || output.name;
                output.label = label;
                output.localized_name = label;
            }
            if (node.size && node.computeSize && node.setSize) {
                const size = node.computeSize();
                node.setSize([Math.max(node.size[0], size[0]), size[1]]);
            }
            node.setDirtyCanvas?.(true, true);
        };
        const previous = patterns.callback;
        patterns.callback = function(value, ...args) {
            const result = previous?.call(this, value, ...args);
            refresh(value);
            return result;
        };
        const edit = () => refresh(patterns.element?.value ?? patterns.value);
        patterns.element?.addEventListener?.("input", edit);
        // Native configure restores the saved socket list and links first.
        // Remove only unused unlinked slots through the link-aware host API.
        // The synchronous pass skips reordering so the host can restore links
        // against the saved order; the next tick re-sorts into declaration
        // order and moves each wire with its socket, whatever the host's
        // link-restoration timing.
        const settle = () => { refresh(patterns.value, false); setTimeout(() => refresh(), 0); };
        if (typeof node.configure === "function") hookNode(node, "configure", {
            before(info) {
                const saved = info?.outputs;
                if (!Array.isArray(saved) || !saved.every(o => typedSlotIndex(o.name) !== undefined ||
                    (o.name === "fields" && o.type === "LLM_EXTRACTED_FIELDS")) ||
                    new Set(saved.map(o => o.name)).size !== saved.length) return;
                // Restore the saved native output order before the host restores
                // links by index; never use the newly created node's defaults.
                const current = [...node.outputs];
                if (saved.length !== current.length || saved.some((o, i) => o.name !== current[i]?.name))
                    node.outputs = saved.map(output => ({ ...current.find(o => o.name === output.name), ...output }));
            },
            after() { settle(); },
        });
        else hookNode(node, "onConfigure", { after() { settle(); } });
        hookNode(node, "onConnectionsChange", { after(type) { if (type === 1 && !originalConfiguration(node, null)) settle(); } });
        hookNode(node, "onRemoved", { before() {
            patterns.element?.removeEventListener?.("input", edit);
            context.typedMapping?.remove(node);
        } });
        context.typedMapping?.add(node, refresh);
        refresh();
        attachPromptAutoGrow(node, getWidget, setTimeout, ["text", "patterns"]);
    },
});

}

const types = ["STRING", "INT", "FLOAT", "BOOLEAN"];
function typedSlot(index) {
    return {
    type: types[index % 4], name: types[index % 4].toLowerCase() + (index < 4 ? "" : `_${Math.floor(index / 4) + 1}`),
    };
}

function typedSlotIndex(name) {
    const match = /^(string|int|float|boolean)(?:_([1-9]\d*))?$/.exec(name);
    if (!match) return undefined;
    const occurrence = match[2] ? Number(match[2]) : 1;
    const index = (occurrence - 1) * 4 + types.indexOf(match[1].toUpperCase());
    // Valid declarations already fit in the backend's 8 KiB pattern budget.
    if ((match[2] && occurrence < 2) || !Number.isSafeInteger(index) || index >= 8192 * 4) return undefined;
    return index;
}

export function typedPatternSlots(text) {
    const counts = new Map(), labels = new Map();
    for (const line of String(text ?? "").split(/\r?\n/)) {
        const match = /^([^:=]+?)\s*:\s*(STRING|INT|FLOAT|BOOLEAN)\s*=/.exec(line.trim());
        if (!match || line.trim().startsWith("#")) continue;
        const [, label, kind] = match;
        const count = (counts.get(kind) || 0) + 1;
        counts.set(kind, count);
        labels.set(kind.toLowerCase() + (count === 1 ? "" : `_${count}`), label.trim());
    }
    return labels;
}

// Display declared sockets in declaration order. Outputs that are no longer
// declared but still linked (and the internal bundle) keep their relative
// order after the declared sockets. LiteGraph resolves wire endpoints by
// index, so every moved socket updates the origin slot recorded on its links;
// the canonical socket name, and therefore queued-prompt routing, never moves.
function reorderTypedOutputs(node, declared) {
    const current = node.outputs;
    const names = [...declared];
    const declaredSet = new Set(names);
    const byName = new Map(current.map(output => [output.name, output]));
    const ordered = [];
    for (const name of names) if (byName.has(name)) ordered.push(byName.get(name));
    for (const output of current) if (!declaredSet.has(output.name)) ordered.push(output);
    if (ordered.every((output, index) => output === current[index])) return;
    const positions = new Map(current.map((output, index) => [output, index]));
    ordered.forEach((output, index) => {
        if (positions.get(output) === index || !output.links?.length) return;
        for (const id of output.links) {
            const link = node.graph?.links?.[id];
            if (link) link.origin_slot = index;
        }
    });
    node.outputs = ordered;
}

// The frontend display index is not the fixed backend return index. Map by
// canonical socket name at the prompt boundary; workflow links remain native
// display indices. Extended fields use an execution-only, genuinely typed router
// rather than weakening the backend's fixed RETURN_TYPES validation.
export function remapTypedPrompt(prompt) {
    if (!prompt?.workflow || !prompt?.output) return prompt;
    const mappings = new Map();
    const root = prompt.workflow;
    const definitions = new Map((root.definitions?.subgraphs || []).map(g => [String(g.id), g]));
    const visit = (graph, prefix = "", ancestors = new Set()) => {
        for (const node of graph.nodes || []) {
            const id = prefix + String(node.id);
            if (["LLMTypedPatternExtract", "LLMPatternExtract"].includes(node.type)) {
                let legacyIndex = 0;
                mappings.set(id, (node.outputs || []).map(output => output.type === "LLM_EXTRACTED_FIELDS"
                    ? { bundle: true }
                    : { index: node.type === "LLMTypedPatternExtract" ? typedSlotIndex(output.name) : legacyIndex++ }));
            } else {
                const child = definitions.get(String(node.type));
                if (child && !ancestors.has(child)) visit(child, id + ":", new Set([...ancestors, child]));
            }
        }
    };
    visit(root);
    const changes = [];
    const routers = new Map();
    for (const node of Object.values(prompt.output)) for (const [name, link] of Object.entries(node.inputs || {})) {
        if (!Array.isArray(link) || link.length !== 2) continue;
        const source = prompt.output[link[0]]?.class_type;
        if (!["LLMTypedPatternExtract", "LLMPatternExtract"].includes(source)) continue;
        const typed = source === "LLMTypedPatternExtract", directCount = typed ? 16 : 12;
        const mapping = mappings.get(String(link[0]));
        const output = mapping?.[link[1]];
        if (output?.bundle) {
            changes.push([node.inputs, name, [link[0], directCount]]);
            continue;
        }
        const index = output?.index;
        if (!Number.isSafeInteger(index) || index < 0)
            throw new Error(`LLMClient cannot safely resolve extract output ${link[0]}:${link[1]}. Reopen the workflow before queuing.`);
        if (index < directCount) {
            changes.push([node.inputs, name, [link[0], index]]);
            continue;
        }
        const key = JSON.stringify([String(link[0]), index]);
        if (!routers.has(key)) {
            const base = `${link[0]}:llmclient-field:${index}`;
            let id = base, suffix = 0;
            while (Object.hasOwn(prompt.output, id) || [...routers.values()].some(router => router.id === id))
                id = `${base}:${++suffix}`;
            routers.set(key, { id, node: { class_type: "LLMExtractOutput",
                inputs: { fields: [link[0], directCount], index } } });
        }
        changes.push([node.inputs, name, [routers.get(key).id, typed ? index % 4 : 0]]);
    }
    for (const { id, node } of routers.values()) prompt.output[id] = node;
    for (const [inputs, name, link] of changes) inputs[name] = link;
    return prompt;
}

export function installTypedPromptMapping({ app, api }) {
    const supported = typeof app?.graphToPrompt === "function" && typeof api?.queuePrompt === "function";
    const mapped = new WeakSet(), importNodes = new Map();
    let importing = 0;
    const normalize = prompt => {
        if (!prompt?.workflow || !prompt?.output || mapped.has(prompt.output) || prompt.llmclientTypedSlotsMapped === true) return prompt;
        if (!Object.values(prompt.output).some(node =>
            ["LLMTypedPatternExtract", "LLMPatternExtract"].includes(node.class_type))) return prompt;
        remapTypedPrompt(prompt);
        mapped.add(prompt.output);
        // Also survives callers that clone the entire generated prompt object.
        prompt.llmclientTypedSlotsMapped = true;
        return prompt;
    };
    if (supported) {
        const graphToPrompt = app.graphToPrompt;
        app.graphToPrompt = function(...args) {
            const result = graphToPrompt.apply(this, args);
            return result?.then ? result.then(normalize) : normalize(result);
        };
        // Some host versions call the graph serializer directly during queue.
        const queue = api.queuePrompt;
        api.queuePrompt = function(number, prompt, ...args) {
            return queue.call(this, number, normalize(prompt), ...args);
        };
        if (typeof app.loadApiJson === "function") {
            const loadApiJson = app.loadApiJson;
            app.loadApiJson = async function(...args) {
                importing++;
                try { return await loadApiJson.apply(this, args); }
                finally {
                    importing--;
                    if (!importing) {
                        try { for (const [node, refresh] of importNodes) if (node.graph) refresh(); }
                        finally { importNodes.clear(); }
                    }
                }
            };
        }
    }
    return { supported, importing: () => importing > 0, add: (node, refresh) => { if (importing) importNodes.set(node, refresh); },
        remove: node => importNodes.delete(node) };
}
