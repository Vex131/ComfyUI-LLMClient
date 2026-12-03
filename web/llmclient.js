import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { registerFrontend } from "./register.mjs";

function getWidget(node, name) {
    return node?.widgets?.find(w => w.name === name);
}

function setButtonLabel(button, text) {
    button.value = text;
    if (button.options) button.options.content = text;
}

registerFrontend({ app, api, getWidget, setButtonLabel });
