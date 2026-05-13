# Module 7 Week A — Integration Task: Domain-Shift Analysis

Apply your fine-tuned classifier (from Lab 7A, hosted on Hugging Face Hub) to the tech / entertainment news corpus and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus
```

## TODO for learner — fill these in before submitting

- **Hugging Face Hub model URL:** _(paste your HF Hub model URL here, e.g. `**Hugging Face Hub URL:** https://huggingface.co/Alazzehluma-21/m7-app-review-sentiment`)_
- **Reproducibility command:** `cp .env.example .env` (set MODEL_HUB_ID), then `make apply`.
```bash
# 1. Clone the repo and install dependencies
pip install -r requirements.txt

# 2. Configure your model URL
cp .env.example .env # then  I open .env and set MODEL_HUB_ID inside it

# 3. Run the full corpus
make apply # produces predictions.csv (1,033 rows)

# 4. Run the smoke test (5-row fixture, ~30 seconds)
make smoke                 # produces predictions_smoke.csv
```

Inside `.env`:
```
MODEL_HUB_ID=Alazzehluma-21/m7-app-review-sentiment
```
- **What the model was trained on and why we're applying it here:**
## What the model was trained on

The model at `Alazzehluma-21/m7-app-review-sentiment` is a DistilBERT checkpoint fine-tuned in Lab 7A on a dataset of mobile app reviews. App reviews are short (1–5 sentences), first-person, and highly evaluative — users say things like "This app crashes every time I open it" or "Best update yet, super smooth." The training labels map to three classes: **positive**, **neutral**, and **negative**. Fine-tuning was done for a small number of epochs on top of the `distilbert-base-uncased` pre-trained weights.

## Why we apply it to tech / entertainment news here

This integration task intentionally creates a **domain shift**: we take the app-review classifier and apply it to 1,033 CNN tech and entertainment news articles — a completely different genre. News articles are long, third-person, multi-topic, and rarely take an explicit stance. The goal is to measure how badly the model generalizes, characterize the failure modes (over-confident wrong predictions, systematic label bias, vocabulary mismatch), and build the engineering judgment needed for Module 7 Week B, which revisits this transfer gap when comparing fine-tuned vs. pre-trained models on QA and summarization tasks. The full analysis is in `domain-shift-analysis.md`.


## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into TalentLMS → Module 7 → Integration Task 7A.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.
