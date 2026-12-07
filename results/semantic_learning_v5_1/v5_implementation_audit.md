# V5 implementation audit

The audit loaded the archived V5 checkpoint and the actual 250,000-row semantic
dataset. The original transformer, numeric representation, regression output
head, and exact metric were used in the elementary memorization test.

| Check | Finding |
| --- | --- |
| Canonical uniqueness | 116,333 distinct token/number/task combinations across 250,000 records |
| Program lengths | 18 to 49 tokens, median 30, 95th percentile 44 |
| Padding | Adding 17 masked padding columns changed no tested checkpoint outputs |
| Truncation | The archived sequence maximum was below the tokenizer context length |
| Numeric representation | All numeric token values were nonnegative. Negative literals were an explicit NEG token followed by positive magnitude, so the numeric feature's sign field never saw a negative literal |
| Target encoding | A shared regression head used asinh(value / 4) for reals and signed one-valued labels for Boolean outputs |
| Gradient flow | Nonzero gradients reached numeric embeddings, transformer layers, and semantic output heads |
| Cache behavior | The optimizer recomputed the entire formal representation on each update. Caching was used for frozen physical inference, outside the semantic training loop |
| Original update budget | V5 ran 5,000 semantic optimizer updates, with measured pre/post results in v5_data_audit.json |
| Exact elementary check | Before the first optimizer step, the interpreter's values for 256 generated elementary programs matched independent arithmetic and binding formulas |
| Memorization | 99.6% exact numeric accuracy on 256 fixed programs after 4,250 updates. The curve plateaued and then improved late |

The audit found effective dataset coverage and input-representation issues.
The overfit result establishes learnability on a small fixed pool. Held-out
compositions remain a separate question. The V5.1 study uses explicit signed
literals, independent numerical and classification losses, a larger and more
varied canonical pool, and supervised intermediate values.

V5's HOLDOUT flag changed several template families while other tasks shared a
common structure. The full V5 score and the V5.1 test macro are different
metrics. A compatible 989-program bridge uses the original V5 benchmark
generator and saved pretraining checkpoints for a direct comparison.
