# Llama inference

Decode one sequence per CPU instance with multi-head or grouped-query
attention. The decoder reuses packed projections and a private key/value
cache across tokens. Pass token IDs and sample from the returned float32 logits.

Use [`mlc_llama_fork`](../docs/llama.md#branch-from-a-prompt) to share the
model and start independent continuations from a cached prefix.

The [decoder guide](../docs/llama.md) lists the supported bias-free checkpoint
layout and shows how to reuse a prompt prefix.
