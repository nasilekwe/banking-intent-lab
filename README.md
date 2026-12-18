# Banking Intent Lab

When a customer says their card was charged twice, the support team needs to know where to send that request. I wanted to see how much of that sorting a model could handle reliably and when it was better to send a case for human review.

## What I wanted to test

I compared a TF-IDF and logistic regression baseline with Tiny BERT on the 77 English support intents in BANKING77. The transformer was fine-tuned for six epochs on CPU. The point was to compare trained models on the same held-out examples and make a release decision from the results.

## What the results told me

On 3,080 held-out examples, the baseline scored **0.9074 macro-F1** versus **0.7595** for Tiny BERT. Tiny BERT was faster in the local inference test, but the baseline routed about **92%** of requests at roughly **95% accuracy** among the cases it routed. Tiny BERT routed about **47%** at roughly **94% accuracy**. Neither met the exact 95% target on held-out data.

I’d keep the baseline as the default. It handled more requests at similar accuracy. In the local testing environment, I also verified that the API could switch models, roll back, and return a human-review recommendation when it couldn’t make a reliable routing decision. It doesn’t take action on a customer’s account.

## Try it locally

1. Download and unzip the [full project](banking-intent-lab-source.zip).
2. Follow the included README to reproduce training and evaluation, then run the local API checks.
3. Start with the [training code](training-engine.py) for the implementation or the [model card](MODEL_CARD.md) for the results and release decision.

## Where I’d start with a support team

I’d start with one English-language queue and compare the model’s suggestions with the routes agents actually choose, without changing the live queue. I’d track wrong routes, cases sent for review, and handling time. That would tell me whether the model saves agents time without creating more rework. [Read the pilot plan](BUSINESS_VALUE.md).
