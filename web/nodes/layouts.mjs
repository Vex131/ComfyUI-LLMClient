import { captureConfiguration, installCurrentValues } from "../shared/lifecycle.mjs";
// Node-specific layout ownership. Order is intentional: the native hook is
// called once; connected inputs, feature controls, then final layout.
// Keep the published widget order and all saved link indices unchanged.
const connected = "ConnectedText", config = "ConfigLayout";
export const NODE_FEATURES = Object.freeze(Object.fromEntries(Object.entries({
    LLMGenerate: [connected, "JsonControls", "ReasoningModes", "Sessions", "GenerateLayout", "ExecutionStatus"],
    LLMProvider: [connected, "Provider"],
    LLMModelConfig: [connected, "ModelConfigLayout"],
    LLMContextManagement: [connected, config],
    LLMDebugConfig: [connected, config],
    LLMVideoConfig: [connected, "VideoConfig"],
    LLMImageConfig: [connected, "ImageConfig"],
    LLMAudioConfig: [connected],
    LLMAgentConfig: [connected, "AgentWebAccess"],
    LLMLoadDocuments: [connected, "LoadDocuments"],
    LLMRagConfig: [connected, "RagConfig"],
    LLMRagConfigV2: [connected, "RagConfig"],
    LLMRagConfigV3: [connected, "RagConfig"],
    LLMDocumentRagConfig: [connected, "RagConfig"],
    LLMVisualRagConfig: [connected, "RagConfig"],
    LLMImageRagConfig: [connected],
    LLMVideoRagConfig: [connected],
    LLMAudioRagConfig: [connected],
    LLMAudioRagConfigV2: [connected, "RagConfig"],
    LLMPatternExtract: [connected, "Extract"],
    LLMTypedPatternExtract: [connected, "TypedExtract"],
    LLMUnload: [connected, "UnloadModes"],
    LLMFreeComfyModels: [connected],
    LLMTextPreview: [connected, "TextPreview"],
}).map(([name, features]) => [name, Object.freeze(features)])));

export function registerNodeLayouts(app, features, { report = (message, error) => console.error(message, error), strict = false } = {}) {
    const installed = new WeakSet();
    const catalog = new Map(features.filter(f => f.nodeCreated).map(f => [f.name, f]));
    const planned = new Set(Object.values(NODE_FEATURES).flat().map(name => `LLMClient.${name}`));
    const missing = [...planned].filter(name => !catalog.has(name));
    const extra = [...catalog.keys()].filter(name => !planned.has(name));
    if (missing.length || extra.length) {
        const message = `LLMClient node layout catalog mismatch: missing ${missing.join(', ')}; extra ${extra.join(', ')}`;
        if (strict) throw new Error(message);
        report(message);
    }
    function install(node, classHint) {
        if (!node || installed.has(node)) return;
        const kind = node.comfyClass || classHint || node.type || node.constructor?.comfyClass;
        const plan = Object.hasOwn(NODE_FEATURES, kind) ? NODE_FEATURES[kind] : null;
        if (!plan) return;
        // The host's prototype hook and global hook can both run. Do not mark
        // an early call before native widgets exist as installed.
        if (!node.widgets?.length && classHint) return;
        if (!node.comfyClass) {
            try { node.comfyClass = kind; } catch (error) { report(`LLMClient class identification failed: ${kind}`, error); }
        }
        installed.add(node);
        installCurrentValues(node);
        for (const name of plan) {
            const feature = catalog.get(`LLMClient.${name}`);
            if (!feature) continue;
            try { feature.nodeCreated.call(feature, node); }
            catch (error) { report(`LLMClient ${kind}: ${name} failed`, error); }
        }
        try { captureConfiguration(node); }
        catch (error) { report(`LLMClient ${kind}: configuration capture failed`, error); }
    }
    app.registerExtension({
        name: "LLMClient.NodeLayouts",
        // Older/newer host lifecycles can differ. Native construction is a
        // second supported entry point; the WeakSet prevents duplicate hooks.
        beforeRegisterNodeDef(nodeType, nodeData) {
            const kind = nodeData?.name || nodeType?.comfyClass;
            if (!Object.hasOwn(NODE_FEATURES, kind) || !nodeType?.prototype) return;
            const previous = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function (...args) {
                const result = previous?.apply(this, args);
                install(this, kind);
                return result;
            };
        },
        nodeCreated(node) { install(node); },
        loadedGraphNode(node) { install(node); },
    });
    for (const feature of features) if (!feature.nodeCreated) {
        try { app.registerExtension(feature); }
        catch (error) { report(`LLMClient ${feature.name} registration failed`, error); }
    }
}
