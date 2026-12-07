# Qwen distillation

A local Qwen3 8B quantized Ollama model served as the semantic pilot teacher.
The full teacher attempt uses the public Qwen2.5-7B-Instruct checkpoint pinned
to revision a09a35458c702b33eeacc393d103063234e8bc28. The model card is
https://huggingface.co/Qwen/Qwen2.5-7B-Instruct.

The teacher receives formal grammar, semantic conventions, a short example,
a complete program and a structured question. It chooses among label options.
The interpreter scores the chosen answer. Wrong or invalid selections are
kept in the raw annotation record and excluded from training. The student
supervision is matched-budget structured-target distillation. Teacher logits
and hidden activations are excluded from the student's inputs and loss.

The pinned 7B run streams public BF16 tensors to the allocated device without a
GPFS model cache. The teacher performs greedy decoding restricted to one
valid choice token. Exact tokenizer and weight hashes, revision, device, and
timing are emitted by the downloader and annotation modules. The local pilot
and full teacher records use separate provenance.
