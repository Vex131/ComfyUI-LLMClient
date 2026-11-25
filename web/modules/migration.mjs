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
        const agent = node.comfyClass === "LLMAgentConfig";
        if (!agent && node.comfyClass !== "LLMChat") return;
        const marker = agent ? "llmclient_agent_config_layout" : "llmclient_chat_layout";
        const currentVersion = agent ? 4 : 2;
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
                const names = agent
                    ? (version === 3
                        ? ["system_prompt", "output_format", "json_hint", "assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web", "tool_registration", "tool_mode", "max_iterations", "include_workflow_context"]
                        : version === 2
                        ? ["system_prompt", "output_format", "json_hint", "assets_tool", "inspect_workflow_tool", "web_tool", "allow_local_web", "tool_mode", "max_iterations", "include_workflow_context"]
                        : version === 1
                        ? ["system_prompt", "output_format", "json_hint", "assets_tool", "web_tool", "allow_local_web", "tool_mode", "max_iterations", "workflow_tool", "workflow_context", "target_model"]
                        : ["system_prompt", "output_format", "json_hint", "assets_tool", "web_tool", "tool_mode", "max_iterations", "allow_local_web", "workflow_tool", "workflow_context", "target_model"])
                    : ["prompt", "vision", "reasoning_effort", "seed", "control_after_generate", "system_prompt", "memory", "sessions", "workflow_context", "target_model"];
                const values = Object.fromEntries(names.map((name, i) => [name, positional[i]]));
                Object.assign(values, named);
                for (const name of names) {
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
