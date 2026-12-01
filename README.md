# Rahat AI

**Rahat** (राहत, "relief") is a small experiment in using a fine-tuned language model to triage messages sent during
disasters. Given one message, the model answers two questions that a relief coordinator cares about:

1. **Is this person asking for help?**
2. **What do they need?**

```text
Input:  "We are in Leogane near the church, 30 people, no water since Tuesday, children are sick"
Output: {"request": true, "needs": ["water", "medical_help"]}
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khushboopingle-coder/rahat-ai/blob/main/finetune_rahat.ipynb)

## Why this matters

After an earthquake, flood or cyclone, response teams get thousands of SMS messages, social media posts and news
reports within hours. Most of them aren't requests, and the ones that are say what people need in their own words,
in many forms. Reading everything by hand is slow, and urgent requests get buried.

A model that turns each message into a small, fixed JSON record can:

* **route** requests to the right cluster (WASH for water, food security, shelter, health, search and rescue, ...),
* **count** needs by area so supplies go where they are needed,
* **flag** search-and-rescue and missing-person messages for immediate human review.

The output is deliberately simple and machine-readable so it can go straight into a spreadsheet, a dashboard or a
ticketing system. A small model (0.5B parameters) was chosen because it can run cheaply, even on a laptop or a
low-cost server close to the response, without sending sensitive messages to a third-party API.

> ⚠️ This is a research prototype. It makes mistakes and must not be the only filter between a person asking for help
> and a responder. Use it to prioritise and sort, with a human reviewing what it flags and spot-checking what it drops.

## Labels

| field | meaning |
|---|---|
| `request` | the sender is asking for help, aid or information |
| `needs` | any of `water`, `food`, `shelter`, `medical_help`, `search_and_rescue`, `clothing`, `money`, `missing_people` |

## Data

[`disaster_response_messages`](https://huggingface.co/datasets/community-datasets/disaster_response_messages)
(Figure Eight / Appen): about 26,000 real messages from the 2010 Haiti and Chile earthquakes, the 2010 Pakistan
floods, Hurricane Sandy (2012) and news articles about many other disasters, labelled with 36 categories by human
annotators. Non-English messages were translated to English; the notebook uses the English `message` column.

Cleaning removes empty and very short messages, the ~0.4 % of entries longer than 600 characters (long news articles,
which also exhaust T4 memory), untranslated text, ambiguous `related = maybe` rows and duplicate messages
(26,248 rows → 25,856 unique messages). From these the notebook draws **2,000 training examples** and a **300-message held-out
test set** that is never trained on. Both are enriched with messages that contain needs, so the rare categories
(`missing_people`, `clothing`, `money`) have enough examples to measure.

## What the notebook does

[`finetune_rahat.ipynb`](finetune_rahat.ipynb) runs top to bottom on a **free Colab T4 GPU** in about 30 minutes:

1. Checks that a GPU is available and stops with instructions if not.
2. Loads, cleans and splits the data; turns each message into an instruction example with a JSON target.
3. Trains and evaluates three models on the same test set:
   * **TF-IDF + Logistic Regression** (one classifier per label) as a classic baseline,
   * **`Qwen/Qwen2.5-0.5B-Instruct` out of the box**, with the same prompt,
   * **`Qwen2.5-0.5B-Instruct` fine-tuned with LoRA** (PEFT + TRL `SFTTrainer`, fp16, 2 epochs).
4. Reports for each model: valid-JSON rate, request accuracy, micro-F1 over needs and F1 for every need, plus
   10 messages side by side and the most common mistakes.
5. Writes `results.md` (all numbers, remaining errors and what to try next).
6. Zips `results.md` and the LoRA adapter and downloads them.

## How to run

1. Click **Open in Colab** above.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. When it finishes, your browser downloads `rahat_results.zip`.

No Hugging Face token is needed: the model and dataset are public.

## What is (and isn't) in this repo

* ✅ the notebook and this README
* ❌ model weights: the LoRA adapter is only produced inside Colab and downloaded in the zip; `.gitignore` blocks
  `*.safetensors`, `*.bin` and the adapter folder so it can't be committed by accident.

## Using the adapter

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "rahat-lora-adapter")
tokenizer = AutoTokenizer.from_pretrained("rahat-lora-adapter")
```

Use the same system prompt as in the notebook (`SYSTEM_PROMPT`) so the output format matches.

## Licences

* Base model: Qwen2.5-0.5B-Instruct, Apache 2.0.
* Data: see the dataset card on Hugging Face; the messages come from real people in crisis, so treat them with care.
