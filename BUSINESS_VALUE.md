# Banking Intent Lab: Business case

**Potential buyer:** Head of Support Operations at a fintech with multiple queues

**Costly problem:** Manual routing delays and ticket transfers; sensitive messages make a local deployment attractive in some environments.

**Smallest useful pilot:** One English-language queue, shadow mode on approved redacted data; compare recommendations with existing routing without changing the queue.

**How to measure value:** Misroute rate among suggested routes, share routed, handling minutes including manual review, and cost per thousand requests, at a jointly chosen quality floor.

**Offer to test:** Fixed-fee routing audit and pilot, then an annual support agreement if the buyer needs local deployment and ongoing retraining.

**Evidence and limits:** Real 77-intent benchmark: baseline 0.9074 macro-F1 versus 0.7595 for fine-tuned Tiny BERT, 3,080 held-out, and tested local model switching. Neither hit the planned 95% accepted-accuracy target on held-out data. No live ticket savings verified.

**Why a buyer might choose it:** [Zendesk intelligent triage](https://support.zendesk.com/hc/en-us/articles/4964463770650-About-intelligent-triage) already classifies and routes tickets. Compete only where bespoke labels, auditable abstention, or local inference matter more than buying the helpdesk add-on.

This is an independent, AI-assisted portfolio project. Pilot and offer are hypotheses, not existing customer commitments or sales results.
