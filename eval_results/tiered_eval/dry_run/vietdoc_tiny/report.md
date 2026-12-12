# vietdoc_tiny

False Refusal Rate is measured among gold answerables. Empty groups are N/A.
**CPU dry-run: dummy predictions only; no inference or latency measurements.**

| Group | Method | N | EM | F1 | ROUGE-L | Answerability Accuracy | False Refusal Rate | Mean latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Overall | Full Context | 447 | 46.53% | 46.70% | 46.70% | 66.89% | 33.09% | — |
| Overall | RAG | 447 | 46.31% | 46.45% | 46.45% | 66.44% | 33.46% | — |
| Overall | Doc-to-LoRA | 447 | 46.31% | 46.46% | 46.46% | 66.67% | 33.46% | — |
| Overall | TrustMargin | 447 | 46.53% | 46.70% | 46.70% | 66.89% | 33.09% | — |
| Answerable | Full Context | 272 | 33.46% | 33.72% | 33.72% | 66.91% | 33.09% | — |
| Answerable | RAG | 272 | 33.46% | 33.69% | 33.69% | 66.54% | 33.46% | — |
| Answerable | Doc-to-LoRA | 272 | 33.09% | 33.33% | 33.33% | 66.54% | 33.46% | — |
| Answerable | TrustMargin | 272 | 33.46% | 33.72% | 33.72% | 66.91% | 33.09% | — |
| Unanswerable | Full Context | 175 | 66.86% | 66.86% | 66.86% | 66.86% | — | — |
| Unanswerable | RAG | 175 | 66.29% | 66.29% | 66.29% | 66.29% | — | — |
| Unanswerable | Doc-to-LoRA | 175 | 66.86% | 66.86% | 66.86% | 66.86% | — | — |
| Unanswerable | TrustMargin | 175 | 66.86% | 66.86% | 66.86% | 66.86% | — | — |
