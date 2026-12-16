import { reorderWidgets } from "../shared/lifecycle.mjs";
export function register(context) {
    context.registerFeature({ name: "LLMClient.ModelConfigLayout", nodeCreated(node) {
        reorderWidgets(node, ["temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds"]);
    } });
}
