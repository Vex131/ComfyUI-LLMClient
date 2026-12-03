const { featureCatalog, registerFrontend } = require("../web/register.mjs");

function withHelpers(context) {
    const getWidget = (node, name) => node?.widgets?.find(w => w.name === name);
    const setButtonLabel = (button, text) => {
        button.value = text;
        if (button.options) button.options.content = text;
    };
    return { ...context, getWidget, setButtonLabel };
}
module.exports = function loadUI(context) {
    for (const feature of featureCatalog(withHelpers(context))) context.app.registerExtension(feature);
};
module.exports.registerFrontend = context => registerFrontend(withHelpers(context));
