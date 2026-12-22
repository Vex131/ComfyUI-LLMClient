# Split an LLM response into positive and negative prompts

This is a connection example, not a complete image-generation workflow. Use it
with an existing workflow that has two CLIP Text Encode nodes.

![ComfyUI nodes splitting LLM output into positive and negative prompt connections](../assets/images/prompt-connections.png)

The illustration shows **LLM Generate** returning schema-validated JSON, with
two Text Preview nodes displaying the extracted values before passing them to
the encoders. A MOSS text encoder supplies both CLIP inputs in the illustration;
the conditioning outputs are connection points for a downstream image workflow,
not a completed render. The downloadable partial graph instead wires the
extractor directly to your CLIP Text Encode nodes.

Download the [example workflow JSON](advanced/prompt-connections.json) and open it in
ComfyUI, or add the nodes to your existing workflow. This partial example
requires your own CLIP connections and downstream image workflow before it can
run.

1. Connect **LLM Provider** `model` to **LLM Generate** `model`. Configure the
   provider URL and choose a model.
2. Set Generate `output_format` to `json` and ask it to return an object with
   string keys `positive_prompt` and
   `negative_prompt`. For example:

   > Write prompts for a lighthouse in a storm. Return only a JSON object with
   > two string keys: `positive_prompt` and `negative_prompt`.

3. Connect Generate `output` to **LLM Pattern Extract** `text_input`. Set `mode`
   to `json` and `patterns` to:

   ```text
   positive_prompt =
   negative_prompt =
   ```

   An empty key path uses the label as the JSON key. Set `on_missing` to
   `block` to prevent downstream execution if either value is missing or blank.
4. Connect the extractor's `positive_prompt` and `negative_prompt` outputs to
   the `text` inputs of the corresponding **CLIP Text Encode** nodes. Convert
   the text widget to an input if its socket is not visible. Keep the CLIP
   connections and conditioning outputs from your existing workflow.

The LLM must return valid JSON containing both keys; model output can vary.
Check the result before relying on it. See the
[Pattern Extract reference](../docs/nodes.md#llm-pattern-extract) for
other parsing options.
