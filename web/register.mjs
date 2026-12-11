import { register as registerConnectedText } from "./modules/connected.mjs";
import { register as registerWorkflowMigration } from "./modules/migration.mjs";
import { register as registerAgentLayout } from "./modules/agent-layout.mjs";
import { register as registerProviderVault } from "./modules/provider-vault.mjs";
import { register as registerReasoning } from "./modules/reasoning.mjs";
import { register as registerModelLayout } from "./modules/model-layout.mjs";
import { register as registerSessions } from "./modules/sessions.mjs";
import { register as registerDocuments } from "./modules/documents.mjs";
import { register as registerMisc } from "./modules/misc.mjs";
import { register as registerTextPreview } from "./modules/text-preview.mjs";
import { register as registerGenerateLayout } from "./modules/generate-layout.mjs";
import { register as registerExecutionStatus } from "./modules/execution-status.mjs";
import { registerNodeLayouts } from "./nodes/layouts.mjs";

export function featureCatalog(context) {
    const features = [];
    const featureContext = { ...context, registerFeature: feature => features.push(feature) };
    registerConnectedText(featureContext);
    registerWorkflowMigration(featureContext);
    registerAgentLayout(featureContext);
    registerProviderVault(featureContext);
    registerReasoning(featureContext);
    registerModelLayout(featureContext);
    registerSessions(featureContext);
    registerDocuments(featureContext);
    registerMisc(featureContext);
    registerTextPreview(featureContext);
    registerGenerateLayout(featureContext);
    registerExecutionStatus(featureContext);
    const names = features.map(feature => feature.name);
    if (new Set(names).size !== names.length) throw new Error("Duplicate LLMClient frontend feature");
    return features;
}

export function registerFrontend(context) {
    registerNodeLayouts(context.app, featureCatalog(context));
}
