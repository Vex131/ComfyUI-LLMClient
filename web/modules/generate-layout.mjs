export function register({ app, getWidget }) {
    app.registerExtension({
        name: "LLMClient.GenerateLayout",
        nodeCreated(node) {
            if (node.comfyClass !== "LLMGenerate") return;
            const configured = node.onConfigure;
            node.onConfigure = function (info, ...args) {
                const result = configured?.call(this, info, ...args);
                for (const [name, value] of Object.entries(info?.widgets_values_named || {})) {
                    const widget = getWidget(node, name);
                    if (widget && value !== undefined) widget.value = value;
                }
                node.properties ||= {};
                node.properties.llmclient_generate_layout = 1;
                return result;
            };
            node.properties ||= {};
            node.properties.llmclient_generate_layout = 1;
        },
    });
}
