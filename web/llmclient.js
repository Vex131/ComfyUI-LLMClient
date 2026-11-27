import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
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

function getWidget(node, name) {
    return node?.widgets?.find((w) => w.name === name);
}

function setButtonLabel(button, text) {
    button.value = text;
    if (button.options) {
        button.options.content = text;
    }
}

const context = { app, api, getWidget, setButtonLabel };
registerConnectedText(context);
registerWorkflowMigration(context);
registerAgentLayout(context);
registerProviderVault(context);
registerReasoning(context);
registerModelLayout(context);
registerSessions(context);
registerDocuments(context);
registerMisc(context);
registerTextPreview(context);
registerGenerateLayout(context);
