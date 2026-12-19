# Supplement | Long answers after long inputs

This exploratory addition requires enough remaining credit after both primary jobs have stopped. It estimates no equivalence margin. It connects the two length conditions that the main study separates. Its results cannot alter the primary decisions.

Take the twelve shortest inputs from the 47 previously audited single- and multi-document QA cases in Study 14 that exceed 32,768 tokens. Select by input length before inspecting the answers for this analysis. The documents are reused. The new requests keep all context, the question and its options. Replace the one-letter instruction with a request for a 450 to 550 word explanation, two short excerpts and a final answer line. Preserve the original key, document hash, original prompt digest, same BF16 model weights and cache configurations. Allow 1,280 output tokens with natural stopping. Three batches of four requests per configuration keep even the BF16 block requirement below capacity.

Count the final choice as correct only at a natural stop with the expected uppercase letter on the exact final line. Check both excerpts as whitespace-normalized substrings in the source, allowing no change in case or punctuation. Count a citation pair only when both excerpts are present, distinct and each contains 4 to 10 whitespace-delimited units. Report the conjunction of a correct answer, two matching excerpts in the requested final layout and at least 512 generated tokens separately. Record the number reaching 1,000 tokens, truncations and approximate prose lengths. Keep all 12 items per arm. The presence of an excerpt does not establish relevance, adequacy of the explanation or support for every claim. Final-letter accuracy does not certify the reasoning. The small selected sample is descriptive.

Source material comes from [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2) at revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9. Use the original release to replay the checks.

Stephane LEOPOLD and AI assisted
