// A frontend-shaped, multi-stage workflow passed through the real serializer.
const { remapTypedPrompt } = require("../../web/modules/misc.mjs");

function extractPromptFixture() {
    const types = ["STRING", "INT", "FLOAT", "BOOLEAN"];
    const text = {}, declarations = [], outputs = [];
    for (let round = 0; round < 10; round++) {
        for (const [kind, value] of [["STRING", `stage-${round}`], ["INT", round + 20],
            ["FLOAT", round + 0.5], ["BOOLEAN", round % 2 === 0]]) {
            const label = `${kind.toLowerCase()}${round}`;
            text[label] = value;
            declarations.push(`${label} : ${kind} =`);
            outputs.push({ name: kind.toLowerCase() + (round ? `_${round + 1}` : ""), type: kind });
        }
    }
    const plain = Object.fromEntries(Array.from({ length: 30 }, (_, i) => [`field${i}`, `plain-${i}`]));
    const prompt = {
        workflow: { nodes: [
            { id: "typed", type: "LLMTypedPatternExtract", outputs },
            { id: "plain", type: "LLMPatternExtract",
                outputs: Object.keys(plain).map(name => ({ name, type: "STRING" })) },
        ] },
        output: {
            typed: { class_type: "LLMTypedPatternExtract",
                inputs: { text: JSON.stringify(text), mode: "json", patterns: declarations.join("\n") } },
            plain: { class_type: "LLMPatternExtract",
                inputs: { text: JSON.stringify(plain), mode: "json", patterns: Object.keys(plain).map(key => `${key} =`).join("\n") } },
        },
    };
    for (let i = 0; i < 10; i++) prompt.output[`typed-sink${i}`] = {
        class_type: "TypedAcceptanceSink",
        inputs: Object.fromEntries(["s", "i", "f", "b"].map((name, offset) => [name, ["typed", i * types.length + offset]])),
    };
    for (let i = 0; i < 30; i++) prompt.output[`plain-sink${i}`] = {
        class_type: "TypedAcceptanceSink",
        inputs: { s: ["plain", i], i: ["typed", 1], f: ["typed", 2], b: ["typed", 3] },
    };
    return remapTypedPrompt(prompt);
}

module.exports = extractPromptFixture;
if (require.main === module) process.stdout.write(JSON.stringify(extractPromptFixture()));
