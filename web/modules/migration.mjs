export function register(context) {
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
// Restore by name after LiteGraph's positional restoration, which otherwise shifts
// later values when controls are inserted or removed.
app.registerExtension({
    name: "LLMClient.WorkflowMigration",
    nodeCreated(node) {
        if (node.comfyClass === "LLMTypedPatternExtract") {
            // Append only: old workflows keep their first four socket indices and links.
            const configured = node.onConfigure;
            node.onConfigure = function (info, ...args) {
                const result = configured?.call(this, info, ...args);
                const types = ["STRING", "INT", "FLOAT", "BOOLEAN"];
                while ((this.outputs?.length || 0) < 12) {
                    const index = this.outputs?.length || 0;
                    const type = types[index % 4];
                    const slot = Math.floor(index / 4) + 1;
                    this.addOutput(type.toLowerCase() + (slot === 1 ? "" : `_${slot}`), type);
                }
                return result;
            };
            return;
        }
        const loader = node.comfyClass === "LLMLoadDocuments";
        const fileAgent = node.comfyClass === "LLMAgent";
        if (loader || fileAgent) {
            const removeUnusedAlias = (newNode = false) => {
                const inputs = node.inputs || [];
                const canonical = loader ? "file_path" : "files";
                const legacy = loader ? "document_path" : "documents";
                const matches = inputs.map((input, index) => ({ input, index }))
                    .filter(({ input }) => [canonical, legacy].includes(input.name) ||
                        (loader && [canonical, legacy].includes(input.widget?.name)));
                if (matches.length === 1 && newNode && matches[0].input.name === legacy &&
                    matches[0].input.link == null && matches[0].index === inputs.length - 1) {
                    inputs.splice(matches[0].index, 1);
                    return;
                }
                if (matches.length <= 1) return;
                // Current frontends append widget-backed inputs after API-only
                // aliases. New nodes have no saved links to those later slots.
                if (newNode && matches.length === 2) {
                    const alias = matches.find(({ input }) => input.name === legacy && input.link == null);
                    if (alias && inputs.slice(alias.index + 1).every(input => input.widget && input.link == null)) {
                        inputs.splice(alias.index, 1);
                        return;
                    }
                }
                const removable = matches.filter(({ input }) => input.link == null);
                if (matches.length !== 2 || removable.length === 0)
                    throw new Error(`Conflicting ${canonical} and ${legacy} input sockets in workflow.`);
                // Only remove the trailing unused socket: other removals would renumber links.
                const candidate = removable.find(({ index }) => index === inputs.length - 1);
                if (!candidate)
                    throw new Error(`Conflicting ${canonical} and ${legacy} input sockets in workflow.`);
                inputs.splice(candidate.index, 1);
            };
            if (loader) {
                const alias = getWidget(node, "document_path");
                if (alias) {
                    alias.serialize = false;
                    (alias.options ||= {}).serialize = false;
                    node.widgets.splice(node.widgets.indexOf(alias), 1);
                }
            }
            removeUnusedAlias(true);
            const configured = node.onConfigure;
            node.onConfigure = function (info, ...args) {
                if (loader) {
                    const sources = [info?.widgets_values, info?.widgets_values_named]
                        .filter(value => value && !Array.isArray(value) && typeof value === "object");
                    const canonical = sources.filter(value => Object.hasOwn(value, "file_path")).map(value => value.file_path);
                    const legacy = sources.filter(value => Object.hasOwn(value, "document_path")).map(value => value.document_path);
                    if (canonical.length && legacy.length && canonical.some(a => legacy.some(b => a !== b)))
                        throw new Error("Conflicting file_path and document_path values in workflow.");
                    const value = canonical[0] ?? legacy[0] ??
                        (Array.isArray(info?.widgets_values) ? info.widgets_values[0] : undefined);
                    const result = configured?.call(this, info, ...args);
                    const widget = getWidget(node, "file_path");
                    const inputs = node.inputs || [];
                    removeUnusedAlias();
                    if (widget && value !== undefined) widget.value = value;
                    for (const input of inputs) {
                        if (input.name === "document_path") input.name = "file_path";
                        if (input.widget?.name === "document_path") input.widget.name = "file_path";
                        if ((input.name === "file_path" || input.widget?.name === "file_path") &&
                            input.localized_name === "document_path") input.localized_name = "file_path";
                    }
                    for (const output of node.outputs || []) {
                        if (output.name === "documents") output.name = "files";
                        if (output.name === "files" && output.localized_name === "documents")
                            output.localized_name = "files";
                    }
                    return result;
                }
                const result = configured?.call(this, info, ...args);
                const inputs = node.inputs || [];
                removeUnusedAlias();
                for (const input of inputs) {
                    if (input.name === "documents") input.name = "files";
                    if (input.name === "files" && input.localized_name === "documents")
                        input.localized_name = "files";
                }
                return result;
            };
            return;
        }
        const agent = node.comfyClass === "LLMAgentConfig";
        if (!agent && node.comfyClass !== "LLMChat") return;
        const marker = agent ? "llmclient_agent_config_layout" : "llmclient_chat_layout";
        const currentVersion = agent ? 5 : 3;
        let notice;
        const showNotice = () => {
            const preference = node.properties?.llmclient_legacy_target_model;
            if (preference === undefined || notice || !node.addWidget) return;
            notice = node.addWidget("text", "Legacy workflow preference",
                `Previously manual: ${preference || "(empty)"}. Move this preference to your prompt if needed; it is no longer applied automatically.`,
                () => {}, {});
            notice.serialize = false;
            node.setDirtyCanvas?.(true, true);
        };
        const configured = node.onConfigure;
        node.onConfigure = function (info, ...args) {
            const result = configured?.call(this, info, ...args);
            const version = info?.properties?.[marker];
            if (version !== currentVersion) {
                const positional = Array.isArray(info?.widgets_values) ? info.widgets_values : [];
                const named = { ...(info?.widgets_values && !Array.isArray(info.widgets_values) ? info.widgets_values : {}),
                    ...info?.widgets_values_named };
                // Both v2 host orderings exist. The seed's numeric position
                // identifies them even when neither prompt is a converted socket.
                const systemFirst = typeof positional[4] === "number" ? true :
                    typeof positional[3] === "number" ? false :
                    (info?.inputs || []).find(input => ["prompt", "system_prompt"].includes(input.widget?.name))
                        ?.widget?.name === "system_prompt";
                const names = agent
                    ? (version === 4
                        ? ["system_prompt", "output_format", null, "include_workflow_context", "tool_registration", "tool_mode", "assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web", "max_iterations"]
                        : version === 3
                        ? ["system_prompt", "output_format", null, "assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web", "tool_registration", "tool_mode", "max_iterations", "include_workflow_context"]
                        : version === 2
                        ? ["system_prompt", "output_format", null, "assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web", "tool_mode", "max_iterations", "include_workflow_context"]
                        : version === 1
                        ? ["system_prompt", "output_format", null, "assets_tool", "web_tool", "allow_local_web", "tool_mode", "max_iterations", "workflow_tool", "workflow_context", "target_model"]
                        : ["system_prompt", "output_format", null, "assets_tool", "web_tool", "tool_mode", "max_iterations", "allow_local_web", "workflow_tool", "workflow_context", "target_model"])
                    : version === 2
                        ? (systemFirst
                            ? ["system_prompt", "prompt", "vision", "reasoning_effort", "seed", "control_after_generate", "memory", "sessions", "include_workflow_context"]
                            : ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate", "system_prompt", "memory", "sessions", "include_workflow_context"])
                        : ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate", "system_prompt", "memory", "sessions", "workflow_context", "target_model"];
                const values = Object.fromEntries(names.flatMap((name, i) => name ? [[name, positional[i]]] : []));
                Object.assign(values, named);
                for (const [name, fallback] of Object.entries({ output_format: "text",
                    json_schema: "", json_enforcement: "auto", json_retries: 1 })) {
                    const widget = getWidget(node, name);
                    if (widget) widget.value = values[name] ?? fallback;
                }
                for (const name of names) {
                    if (!name) continue;
                    const widget = getWidget(node, name);
                    if (widget && values[name] !== undefined) widget.value = values[name];
                }
                if (agent) {
                    const registration = getWidget(node, "tool_registration");
                    if (registration) registration.value =
                        ["dynamic", "static", "discovery"].includes(values.tool_registration)
                            ? values.tool_registration : "dynamic";
                }
                if (agent && values.allow_local_web === undefined)
                    getWidget(node, "allow_local_web").value = false;
                const tool = getWidget(node, "inspect_workflow_tool");
                if (tool) tool.value = values.inspect_workflow_tool ?? (values.workflow_tool === true);
                const context = getWidget(node, "include_workflow_context");
                if (context) context.value = values.include_workflow_context ?? (values.workflow_context === "auto");
                node.properties ||= {};
                if (values.workflow_context === "manual")
                    node.properties.llmclient_legacy_target_model = values.target_model ?? "";
            } else {
                // Named values remain authoritative even for a current layout:
                // host widget ordering can differ from the saved positional list.
                const named = { ...(info?.widgets_values && !Array.isArray(info.widgets_values)
                    ? info.widgets_values : {}), ...info?.widgets_values_named };
                for (const [name, value] of Object.entries(named)) {
                    const widget = getWidget(node, name);
                    if (widget && value !== undefined) widget.value = value;
                }
                if (agent && Object.hasOwn(named, "tool_registration"))
                    getWidget(node, "tool_registration").value =
                        ["dynamic", "static", "discovery"].includes(named.tool_registration)
                            ? named.tool_registration : "dynamic";
            }
            node.properties ||= {};
            node.properties[marker] = currentVersion;
            showNotice();
            return result;
        };
        node.properties ||= {};
        node.properties[marker] = currentVersion;
    },
});

}
