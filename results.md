# Rahat AI — results

Task: given a disaster message, output `{"request": bool, "needs": [...]}` with needs from
`water`, `food`, `shelter`, `medical_help`, `search_and_rescue`, `clothing`, `money`, `missing_people`.

* Dataset: `disaster_response_messages` (Figure Eight / Appen, English `message` column), cleaned to 25,856 unique messages.
* Training set: 2,000 examples. Held-out test set: 300 examples, never trained on.
* Both sets are enriched for rare needs (see notebook §4), so scores are higher than on the natural message stream.
* Fine-tuning: `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (r=16, α=32, all linear layers), TRL `SFTTrainer`, fp16, 2 epochs,
  9.2 min on a Tesla T4. Final train loss 0.1057.

## Headline metrics (test set, n=300)

| model | valid JSON % | request accuracy | needs micro-F1 | needs macro-F1 |
|---|---|---|---|---|
| TF-IDF + LogReg | 100.000 | 0.827 | 0.638 | 0.546 |
| Qwen2.5-0.5B (zero-shot) | 85.000 | 0.363 | 0.271 | 0.233 |
| Qwen2.5-0.5B + LoRA | 100.000 | 0.853 | 0.663 | 0.533 |

## F1 per need

|  | test positives | TF-IDF + LogReg | Qwen2.5-0.5B (zero-shot) | Qwen2.5-0.5B + LoRA |
|---|---|---|---|---|
| water | 39 | 0.846 | 0.260 | 0.895 |
| food | 63 | 0.855 | 0.357 | 0.877 |
| shelter | 55 | 0.732 | 0.240 | 0.773 |
| medical_help | 41 | 0.366 | 0.294 | 0.355 |
| search_and_rescue | 24 | 0.242 | 0.118 | 0.250 |
| clothing | 26 | 0.556 | 0.310 | 0.471 |
| money | 26 | 0.412 | 0.164 | 0.412 |
| missing_people | 23 | 0.357 | 0.118 | 0.231 |

## 10 examples side by side

`REQ` = request is true, `---` = not a request, `∅` = no needs.

| message | truth | TF-IDF + LogReg | Qwen2.5-0.5B (zero-shot) | Qwen2.5-0.5B + LoRA |
|---|---|---|---|---|
| The programme also supports a model where low-income families exchange their old and inefficient refrigerators for new ones, leading to a 20 percent drop in the | --- ∅ | --- ∅ | REQ water, food, shelter, medical_help | --- ∅ |
| The Malindi-Garissa trunk road has been severely damaged and is unlikely to be passable for 6-8 weeks at least. | --- ∅ | --- ∅ | REQ water, food, shelter | --- ∅ |
| I am a Haitian citizen, since the passage of the earthquake I lost my job, I need a job | REQ food, shelter, clothing, money | --- ∅ | REQ ∅  ⚠invalid | --- ∅ |
| I need to let my family know that I am starving, they need to send me money. What Money transfer company is openin my area.. | REQ food, money | REQ money | REQ ∅  ⚠invalid | REQ money |
| -- Restoration of the $37.5 million in DOD drawdown authority that was used for response to immediate humanitarian needs in Southern Africa. | --- money | --- ∅ | REQ water, food, shelter | --- money |
| In general, these are all early-maturing varieties of crops. | --- ∅ | --- ∅ | --- water, food, shelter | --- ∅ |
| Agreement between United Nations High Commissioner for Refugees (UNHCR) and the Pakistani government has still not been reached on screening the more than 70,00 | --- shelter, medical_help | --- shelter | --- water, food, shelter, medical_help, search_and_rescue, clothing, money | --- ∅ |
| Still need baby food , women 's shoes ( 9.5 to 10 ) and grocery type food . | REQ food, clothing | REQ food | REQ ∅  ⚠invalid | --- food |
| Where can we receive food distribution cards to receive food, because we have not yet gotten any food. | REQ food | REQ food | REQ food | REQ food |
| The aid delivered so far includes thousands of sachets of oral rehydration salts to prevent diarrhoeal dehydration, as well as water purification tablets, famil | --- water, shelter | --- water, shelter, medical_help | REQ water, food, shelter, medical_help | --- water, food, shelter |

## Most common mistakes

**TF-IDF + LogReg:** missed request (33), missed medical_help (26), false medical_help (26), missed search_and_rescue (20), missed money (19), false request (19)

**Qwen2.5-0.5B (zero-shot):** false food (199), false water (195), false request (188), false shelter (172), false medical_help (52), invalid JSON (45)

**Qwen2.5-0.5B + LoRA:** missed medical_help (30), missed request (28), missed search_and_rescue (20), missed missing_people (20), missed money (19), missed clothing (18)

## What the fine-tuned model still gets wrong

- **Weakest needs:** `missing_people` (F1 0.23, 23 test positives), `search_and_rescue` (F1 0.25, 24 test positives), `medical_help` (F1 0.35, 41 test positives).
- **Misses vs. false alarms:** 155 missed need/request labels vs. 62 false alarms — the model is too conservative.
- **Top error types:** missed medical_help (30), missed request (28), missed search_and_rescue (20), missed missing_people (20), missed money (19).
- The TF-IDF baseline still beats the fine-tuned model on: `medical_help`, `clothing`, `missing_people`.
- Many remaining errors are label noise or judgment calls (e.g. a message about a food *shortage* in general vs. a direct request for food); the crowd-sourced labels are not always consistent.

Examples of fine-tuned errors:

| message | truth | fine-tuned prediction |
|---|---|---|
| Temperatures are very low in the region - and even more extreme temperatures are expected as winter approaches - so the  | REQ shelter, clothing | --- shelter |
| The outbreak of the highly contagious disease in Juba ahead of tomorrow's donor pledging conference in Oslo, organised b | REQ medical_help, money | --- medical_help |
| We are from Radio Echo 200 in Petit Goave. We lost Baselais Volcy. The radio station is really in bad shape. | --- ∅ | REQ ∅ |
| The use of the canine capacity and technical search capacity, that we brought up, means there is potential for us to hav | --- search_and_rescue | --- ∅ |
| There is an on-going need for food, water, winter clothing, housing and medical treatment. | REQ water, food, shelter, medical_help, clothing | REQ water, food, shelter |
| A additional Train service has commenced from Polonnaruwa to Manampitiya to provide transportation to stranded commuters | --- search_and_rescue | --- ∅ |
| Able to bring some supplies to Red Hook on Sunday and Tuesday ; distribute food etc . ; clean ; sort donations | --- food, money | --- food |
| There are many of us in Mangonese Street in Christ-roi in PAP we need food, water, tents and medical assistance | REQ water, food, shelter, medical_help | REQ water, food, shelter |
| A recent upsurge of fighting between pro- and anti-government forces in the northern Liberian county of Lofa "has demand | REQ medical_help | --- ∅ |
| The quake area surviving government servants living in official residences and common survivors residing in rented accom | --- shelter, money | --- shelter |

## What to try next

1. **More data for rare needs.** Train on all ~8,730 messages labelled as a request or with a need (not just 2,000),
   or oversample `missing_people`, `clothing` and `money`.
2. **Bigger base model.** Try Qwen2.5-1.5B/3B-Instruct with 4-bit QLoRA, which still fits on a free T4.
3. **Threshold tuning.** Score each need with the label-token log-probabilities and tune a per-need threshold on a
   validation split instead of greedy decoding.
4. **Constrained decoding.** Force the output to match the JSON schema (e.g. with `outlines` or a JSON grammar) so
   100 % of outputs are valid.
5. **Ensemble.** Combine the LoRA model with the TF-IDF baseline on needs where the baseline is stronger.
6. **Clean the labels.** Re-annotate a few hundred disagreeing examples; label noise caps every model.
7. **Evaluate on the natural distribution** and on held-out disasters (train on Haiti, test on Pakistan floods) to
   check that the model generalises to a new event.
8. **Multilingual input.** Use the `original` column (Haitian Creole, Urdu, ...) so field teams don't need translation.
