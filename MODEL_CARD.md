# Model card and release decision

## What was trained

- **Baseline release:** word/character TF-IDF fit on training prompts plus a 77-class logistic regression classifier. The entire learned vocabulary and classification parameters are exported.
- **Transformer candidate:** Google's public 2-layer, 128-hidden, 2-head uncased BERT, pinned at 30b0a37ccaaa32f332884b96992754e246e48c5f. Randomly initialized the classification head and fine-tuned all parameters for six epochs using CPU AdamW (48 examples/batch, peak LR 3e-4, 64-token cap, linear warmup/decay). This is real supervised fine-tuning from an existing pretrained model, not pretraining or a hosted LLM call.
- **Data:** English BANKING77 intent labels only. Started from 10,003 official training examples, removed 7 normalized train/test duplicates and 4 repeated normalized training prompts. Split the remainder into 8,493 training and 1,499 validation records, stratified by intent with seed 20261217. Scored all 3,080 official test rows. Source, file digests and per-class metrics are in the reports. This controlled comparison uses the official test corpus but a cleaned training split, so it is not directly comparable to papers using every training record.
- **Selection:** Picked the Tiny BERT epoch with greatest validation macro-F1. Separately for each model, selected the widest validation coverage achieving at least 95% correct among routed predictions. Probabilities are confidence scores, not independently calibrated uncertainty. No test or synthetic probe labels were used to fit, choose checkpoints or set thresholds.

## What actually happened

| Measured result | Baseline | Tiny BERT |
| --- | ---: | ---: |
| Official test macro-F1 | **0.9074** | 0.7595 |
| Official test accuracy | **90.71%** | 77.56% |
| Confidence cutoff chosen on validation | 0.445 | 0.375 |
| Held-out coverage at that cutoff | **91.75%** | 46.53% |
| Held-out accuracy among routed cases | **94.69%** | 94.28% |
| Synthetic out-of-scope prompts handed off | 17 / 24 | **20 / 24** |
| CPU p95 inference (excludes HTTP) | 3.25 ms | **1.01 ms** |
| CPU training wall clock | **5.58 s** | 89.31 s |

Fine-tuning loss moved from 3.896 to 1.209 and validation macro-F1 from 0.401 to 0.758. The simpler model won this particular head-to-head. The transformer used four PyTorch threads; measurements are environment-specific and are not evidence of throughput at load. The 24 synthetic OOD prompts are a qualitative stress sample, not a robust estimate of rates.

**Decision:** Use the baseline as the demonstration default. At similar precision for accepted predictions, it routes almost twice as many support requests. Neither meets the nominal 95% target on held-out traffic; investigate the coverage/quality tradeoff and gather an independent, representative dataset before any live rollout. Tiny BERT's latency and narrower acceptance are useful contrasts, not sufficient reason to replace the baseline. Both models falsely routed some unfamiliar messages. Inspect each report's `synthetic_ood.examples` and `test.error_examples`; the latter lists official CSV record positions, not customer content.

## Boundary and failure handling

Banking support intent suggestion only. Do not use for lending, automated payment/refund execution, fraud determinations, customer identification, non-English messages, or irreversible decisions. On ambiguous text, route to a real human queue in a deployment rather than executing a decision; this portfolio API returns the recommendation, not a real case record. Short text always goes to review. No representative fairness analysis, production monitoring history, compliance review, authenticated multi-tenant service or external load test was performed. The Docker targets and GitHub CI workflow are supplied but not independently run here; see recorded local verification.

## Evidence

- [Baseline metrics, errors and coverage curve](evidence/baseline-v2.json)
- [Transformer epoch logs and metrics](evidence/tiny-bert-v1.json)
- [Portable comparison report](evidence/comparison.html)
- [Actual local HTTP serve/promote/rollback and degraded fallback](evidence/http-release-drill.json)
- [Source and weights attribution](licenses/NOTICE)
