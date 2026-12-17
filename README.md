# Banking Intent Lab

Train, compare and serve two models for routing English banking-support requests. The API sends uncertain requests to human review rather than taking an account action.

## Evidence

On all 3,080 held-out BANKING77 examples, macro-F1 was 0.9074 for the TF-IDF baseline and 0.7595 for a genuinely fine-tuned Tiny BERT. Tested local HTTP promotion, rollback and fail-closed handling. The baseline is the recommended default.

- [Download the complete runnable source, tests, and reproduction instructions](banking-intent-lab-source.zip). Unzip it and open the included README to run the project.
- [Inspect core source](training-engine.py) directly on GitHub. This file is a preview; use the bundle for the full tree and dependencies.
- [Inspect the verification evidence](MODEL_CARD.md).
- [Business case and smallest paid pilot](BUSINESS_VALUE.md).

Independent, AI-assisted portfolio project. No private employer code, customer data, or invented production claim. No public service is deployed.
