import { hookNode, reorderWidgets } from "../shared/lifecycle.mjs";

export function register(context) {
    context.registerFeature({
        name: "LLMClient.ImageConfig",
        nodeCreated(node) {
            const arrange = () => reorderWidgets(node, ["max_megapixels", "image_labels"]);
            hookNode(node, "onConfigure", { after: arrange });
            arrange();
        },
    });
}
