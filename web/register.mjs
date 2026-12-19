import { register as registerConnectedText } from "./modules/connected.mjs";
import { register as registerConfigLayout } from "./modules/config-layout.mjs";
import { register as registerAgentLayout } from "./modules/agent-layout.mjs";
import { register as registerProviderVault } from "./modules/provider-vault.mjs";
import { register as registerReasoning } from "./modules/reasoning.mjs";
import { register as registerModelLayout } from "./modules/model-layout.mjs";
import { register as registerSessions } from "./modules/sessions.mjs";
import { register as registerDocuments } from "./modules/documents.mjs";
import { register as registerMisc, installTypedPromptMapping } from "./modules/misc.mjs";
import { register as registerTextPreview } from "./modules/text-preview.mjs";
import { register as registerGenerateLayout } from "./modules/generate-layout.mjs";
import { register as registerExecutionStatus } from "./modules/execution-status.mjs";
import { register as registerVideoConfig } from "./modules/video-config.mjs";
import { register as registerImageConfig } from "./modules/image-config.mjs";
import { registerNodeLayouts } from "./nodes/layouts.mjs";

export function featureCatalog(context) {
    const features = [];
    const featureContext = { ...context, registerFeature: feature => features.push(feature) };
    for (const register of [registerConnectedText, registerConfigLayout, registerAgentLayout, registerProviderVault, registerReasoning, registerModelLayout, registerSessions, registerDocuments, registerMisc, registerTextPreview, registerGenerateLayout, registerExecutionStatus, registerVideoConfig, registerImageConfig]) {
        try { register(featureContext); }
        catch (error) {
            if (!context.report) throw error;
            context.report(`LLMClient feature initialization failed: ${register.name}`, error);
        }
    }
    const names = features.map(feature => feature.name);
    if (new Set(names).size !== names.length) {
        if (!context.report) throw new Error("Duplicate LLMClient frontend feature");
        context.report("Duplicate LLMClient frontend feature");
    }
    return features.filter((feature, index) => names.indexOf(feature.name) === index);
}

export function registerFrontend(context) {
    const report = context.report || ((message, error) => console.error(message, error));
    let typedMapping;
    try { typedMapping = installTypedPromptMapping(context); }
    catch (error) { report("LLMClient typed socket mapping unavailable; retaining fixed slot order", error); }
    registerNodeLayouts(context.app, featureCatalog({ ...context, report, typedMapping }), { report });
}
