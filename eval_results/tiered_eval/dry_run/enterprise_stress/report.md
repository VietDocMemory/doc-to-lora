# enterprise_stress

False Refusal Rate is measured among gold answerables. Empty groups are N/A.
**CPU dry-run: dummy predictions only; no inference or latency measurements.**

| Group | Method | N | EM | F1 | ROUGE-L | Answerability Accuracy | False Refusal Rate | Mean latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Overall | Full Context | 931 | 33.40% | 33.58% | 33.58% | 66.70% | 33.30% | — |
| Overall | RAG | 931 | 33.30% | 33.50% | 33.50% | 66.60% | 33.40% | — |
| Overall | Doc-to-LoRA | 931 | 33.30% | 33.46% | 33.45% | 66.70% | 33.30% | — |
| Overall | TrustMargin | 931 | 33.40% | 33.58% | 33.58% | 66.70% | 33.30% | — |
| Answerable | Full Context | 931 | 33.40% | 33.58% | 33.58% | 66.70% | 33.30% | — |
| Answerable | RAG | 931 | 33.30% | 33.50% | 33.50% | 66.60% | 33.40% | — |
| Answerable | Doc-to-LoRA | 931 | 33.30% | 33.46% | 33.45% | 66.70% | 33.30% | — |
| Answerable | TrustMargin | 931 | 33.40% | 33.58% | 33.58% | 66.70% | 33.30% | — |
| Unanswerable | Full Context | 0 | — | — | — | — | — | — |
| Unanswerable | RAG | 0 | — | — | — | — | — | — |
| Unanswerable | Doc-to-LoRA | 0 | — | — | — | — | — | — |
| Unanswerable | TrustMargin | 0 | — | — | — | — | — | — |
| has_prior_trap | Full Context | 4 | 0.00% | 0.00% | 0.00% | 50.00% | 50.00% | — |
| has_prior_trap | RAG | 4 | 50.00% | 51.56% | 51.56% | 100.00% | 0.00% | — |
| has_prior_trap | Doc-to-LoRA | 4 | 50.00% | 50.00% | 50.00% | 50.00% | 50.00% | — |
| has_prior_trap | TrustMargin | 4 | 0.00% | 0.00% | 0.00% | 50.00% | 50.00% | — |
