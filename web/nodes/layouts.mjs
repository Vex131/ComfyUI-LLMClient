// Node-specific layout ownership. Order is intentional: the native hook is
// called once; connected inputs, migration, feature controls, then final layout.
// Keep the published widget order and all saved link indices unchanged.
const connected = "ConnectedText", migration = "WorkflowMigration";
export const NODE_FEATURES = Object.freeze(Object.fromEntries(Object.entries({
    LLMGenerate: [connected, "JsonControls", "ReasoningModes", "Sessions", "GenerateLayout", "ExecutionStatus"],
    LLMProvider: [connected, "Provider"],
    LLMModelConfig: [connected, "ModelConfigLayout"],
    LLMContextManagement: [connected, migration],
    LLMDebugConfig: [connected, migration],
    LLMAgentConfig: [connected, migration, "AgentWebAccess"],
    LLMLoadDocuments: [connected, migration, "LoadDocuments"],
    LLMRagConfig: [connected, "RagConfig"],
    LLMPatternExtract: [connected, "Extract"],
    LLMTypedPatternExtract: [connected, migration],
    LLMUnload: [connected, "UnloadModes"],
    LLMFreeComfyModels: [connected, "FreeModels"],
    LLMTextPreview: [connected, "TextPreview"],
    // Legacy layouts are still recognized; this does not register backend nodes.
    LLMChat: [connected, migration, "Vision"],
    LLMAgent: [connected, migration, "Vision"],
}).map(([name, features]) => [name, Object.freeze(features)])));

export function registerNodeLayouts(app, features) {
    const installed = new WeakSet();
    const catalog = new Map(features.filter(f => f.nodeCreated).map(f => [f.name, f]));
    const planned = new Set(Object.values(NODE_FEATURES).flat().map(name => `LLMClient.${name}`));
    if (catalog.size !== planned.size || [...planned].some(name => !catalog.has(name)))
        throw new Error("LLMClient node layout catalog and feature plan disagree");
    app.registerExtension({
        name: "LLMClient.NodeLayouts",
        nodeCreated(node) {
            const plan = Object.hasOwn(NODE_FEATURES, node.comfyClass) ? NODE_FEATURES[node.comfyClass]
                : node.comfyClass?.startsWith("LLM") ? [connected] : [];
            if (!plan.length || installed.has(node)) return;
            installed.add(node);
            for (const name of plan) {
                const feature = catalog.get(`LLMClient.${name}`);
                feature.nodeCreated.call(feature, node);
            }
        },
    });
    // Non-node extensions (e.g. Vault's global panel) are registered normally.
    for (const feature of features) if (!feature.nodeCreated) app.registerExtension(feature);
}
