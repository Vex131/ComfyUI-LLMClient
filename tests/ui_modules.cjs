// Load the actual side-effect-free ES modules synchronously with test host objects.
const modules = [
    "connected", "migration", "agent-layout", "provider-vault", "reasoning",
    "model-layout", "sessions", "documents", "misc", "text-preview", "generate-layout",
].map(name => require(`../web/modules/${name}.mjs`));

module.exports = function loadUI(context) {
    const getWidget = (node, name) => node?.widgets?.find(w => w.name === name);
    const setButtonLabel = (button, text) => {
        button.value = text;
        if (button.options) button.options.content = text;
    };
    for (const module of modules) module.register({ ...context, getWidget, setButtonLabel });
};
