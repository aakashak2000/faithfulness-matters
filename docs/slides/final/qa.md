# Faithfulness MATTERS: Q&A and project walkthrough (final, v6, 2026-11-21; matches script v8 and `Faithfulness MATTERS final presentation-6.pdf`)
Vocabulary everywhere: text model, audio model, fusion gate (no "dial" or "listener"). Consolidated from four drafted Q&A sheets, every claim checked against `results/` and the protocols in `docs/`. Read it top to bottom once: it is also a walkthrough of what we did, why, what we got, and why it matters.

**How to answer in the room (1 minute, so 2 or 3 questions):** one or two sentences, one number, then stop. Lead with the result, then the control ("agreement 78%, shuffled gate 79%"). Concede limits plainly ("untested", "one dataset"). The limitations are written on slide 5 but not spoken, so if asked, point at them (S13a.6). Never say "first" or "none of them": say what we add. Say "rules written before each run", never "pre-registered" (some follow-up checks were added after seeing results and are labelled post hoc).

**If the professor points at a number:** define it, name the comparison that makes it meaningful, then state only what it supports. Example (16.7% on slide 3): "That's the share of test clips whose winning input changes when we swap in the 50 most similar clips instead of all 8,004. With 50 random clips it's 5.4%; that's our baseline for using only 50 clips. So the extra comes from the clips being similar, not from using fewer. With the gate held fixed, most of it remains."

Each entry: **Say** (what to say aloud) and **Detail** (for the team: what was done, why, what we got, why it matters). Sources are file names in the repo.

---

## 0. Numbers card (keep identical to the slides)

| Claim | Value | Source |
|---|---|---|
| Learned vs shuffled gate agreement | 78% vs 79% (balanced); 94% vs 94% (text-heavy) | `results/decomposition_null_v2.csv` |
| Midterm agreement, other versions of the test | slides 79% (earlier model); report 74% (balanced) / 92% (text-heavy) | midterm `docs/slides/claim-ledger.md`; `results/corrected_rule_swap_M1.csv`, `_M5.csv` |
| Rachel clip | gate 61% text; audio swap 0.203 vs text swap 0.023 (about 9×); first of 127 qualifying clips | `results/slide_numbers.csv` |
| Gate and swap test disagree | about 1 clip in 4 (balanced); 1 in 12 (text-heavy) | `corrected_rule_swap_*.csv` |
| Winner changes vs all 8,004 clips | similar 50: 17%; random 50 (baseline): 5% (balanced); 8% vs 4% (text-heavy) | `results/reference_sensitivity_v4.csv` |
| Same, with the gate held fixed | 14% and 6% | same file |
| Gate weight on text after the audio changes | 59% control; 67% to 78% after the changes | `results/slide_numbers.csv` |
| Per-clip ranking score (AUROC), which model is right | gate 0.59, probe 0.64, chance 0.50 | `results/controlled_series_posthoc.csv` |
| Wrong-audio clips | gate 0.52, probe 0.51 | same file |
| Accuracy, learned vs shuffled gate (Q&A only) | 53.5% vs 50.8% (balanced; intervals overlap, no paired test) | `decomposition_null_v2.csv` |
| Learned confidence model minus simple rule (lower is better) | −0.008 [−0.018, 0.001] (balanced); −0.005 [−0.011, 0.001] (text-heavy) | `results/selective_attribution_v2.csv` |
| Break-even rule (Q&A only) | wrong claims among the half kept: 14.6% → 11.1% (balanced) | `results/selective_attribution_v2.csv` |

---

## 1. The problem and the question

**Q1. What is your task, exactly: input and output?**
Say: Input is one utterance from *Friends*, its transcript and its audio. Output is one of 7 emotions, plus the gate weight w that says how much the model leaned on text versus audio. Our question is about the second output: does w explain the first?
Detail: Dataset MELD; 7 classes (anger, disgust, fear, joy, neutral, sadness, surprise); test set 2,610 utterances.

**Q2. Why does it matter whether a gate weight is an explanation, if the model predicts well?**
Say: Prediction and explanation are different jobs. Gated-fusion papers report the weight as "how much each modality mattered", and people act on that reading. If the weight doesn't track what actually moved the prediction, those readings are wrong without anyone noticing.

**Q3. What does "faithful" mean in your project?**
Say: Operationally: the modality the gate weights more should be the one whose replacement moves the prediction's score more. That is influence defined by an intervention on the model, not human ground truth about where the emotion is.
Detail: Faithfulness in the sense of Jacovi and Goldberg (2020): an explanation should reflect the model's actual reasoning. We measure it against the model's own behaviour under swaps.

**Q4. Isn't this an accuracy project?**
Say: No. Accuracy is context: our balanced model reaches 58.8 weighted F1 and the text-heavy model 63.6.
Detail: Gate rule with the dev-chosen class-prior correction; without it 55.7 and 57.1 (`docs/model_architecture_registry.md`, `results/harness_models.csv`).

**Q5. Why emotion, and why text plus audio?**
Say: Both channels carry real signal and can disagree (sarcasm, flat delivery of strong wording), so "which one did the model use?" has stakes. And with two channels the gate is one number, so its meaning is as simple as it gets.

**Q6. What did you expect at the start, and how did the question change?**
Say: At the midterm we expected to measure how faithful the weight is, then test whether faithfulness drops when text and audio conflict. Stronger controls showed that a shuffled gate agrees just as often, so the agreement we were measuring doesn't show per-clip learning. So we tested the test first.
Detail: Midterm slides called the weight "informative but miscalibrated" (79% agreement, earlier model). See section 5.

---

## 2. Prior work: what we took, and how we differ

**Q7. What is the single novel thing?**
Say: A shuffled-gate control showing that a shuffled gate agrees with interventions as often as the learned one, evidence that the swap verdict depends on the comparison clips, plus controlled retraining showing what the gate learns instead: mainly an overall mix, not clip-by-clip reliability. The individual ideas have precedents; the combination, in text-plus-audio fusion, is ours.

**Q8. Isn't this the same as Moon et al. (Interspeech 2026)?**
Say: They shuffle reliability weights and measure accuracy; we shuffle the gate and measure explanation. In our data the two come apart: the gate's assignment helps accuracy a little but adds nothing to agreement.
Detail: Moon, Pillai and Campbell freeze the model and permute reliability scores across test examples (StressID, CMU-MOSEI); weights affect accuracy only when they predict the correct expert. Our numbers: agreement 78% vs 79%; accuracy 53.5% vs 50.8% (balanced, suggestive).

**Q9. Isn't this Deshmukh et al. (2026)?**
Say: They show learned feature gates disagree with retrain-based ablation in EEG simulation-based inference, and leave open what the gate tracks instead. We work on modalities in emotion recognition, add a shuffled control and reference changes, and our retraining answers what the gate tracks in our setting.

**Q10. Attention is not explanation: isn't this already known (Jain and Wallace 2019)?**
Say: That work motivates ours. We test a modality gate rather than token attention, with a control that recomputes the prediction under shuffled weights, and we measure what the gate learns. We don't claim weights can never explain; Wiegreffe and Pinter (2019) warned against that, and we agree.

**Q11. Isn't your identity just Linear SHAP?**
Say: Yes, for the raw mixing rule with the gate fixed, and we say so. What the formula doesn't give you is what a trained gate learns, or how the answer changes with the swap-in clips. Those we measured.
Detail: Lundberg and Lee (2017): for a linear model, attribution is weight times deviation from the mean. Kobayashi et al. (2020) make the same point for attention (weight times vector norm).

**Q12. Prior-work table (for the team; cite only what you can explain)**

| Paper | What it does | What we took | How we differ |
|---|---|---|---|
| Liu, Li and Meng, Interspeech 2020 | Group-gated fusion of speech and text for emotion; calls the gate values "interpretable contribution weights" (Sec. 3.6) | The reading we audit | We test that reading against interventions, on our own simpler model |
| He and Xiao 2025 (LPGNet, arXiv preprint) | Gated fusion for emotion; the gate "adaptively assigns importance to each modality" (p. 12; not in the abstract) | Same | Same |
| Moon, Pillai and Campbell, Interspeech 2026 | Shuffle reliability scores, measure accuracy | The shuffle as a control | We measure explanation, not accuracy |
| Deshmukh et al., arXiv 2026 | Feature gates vs retrain ablation (EEG) | Evidence that gates and ablation disagree | Modalities, shuffled control, what the gate learns |
| Jain and Wallace 2019; Wiegreffe and Pinter 2019 | Attention as explanation; random baselines | Random-assignment idea | Applied to a modality gate, prediction recomputed |
| Hessel and Lee 2020 (EMAP); Gat et al. 2021 (perceptual score) | Modality reliance via projection or permutation | Swapping real inputs | Per-utterance swaps with 8,004 donors; reference dependence measured |
| Kobayashi et al. 2020; Lundberg and Lee 2017 | Weight × size of contribution | Our identity | Presented as known, not as our contribution |
| Hasić et al., arXiv 2026 | Counterfactual modality attribution, planted ground truth | Planted-truth idea | They note reference dependence as a limitation; we measure it |
| Kim et al., arXiv 2026 | Add, remove, replace audio for Omni models on MELD | Replaced audio as a manipulation | We ask whether a trained gate detects it |
| Zhang et al. 2023 (QMF); Cao et al. 2024 (PDF) | Uncertainty- or confidence-based fusion weights | Likelihood training rewards reliability | They design weights; we ask whether weights explain |

Verification level: Liu et al. and He and Xiao were read in full by us (`docs/related_work_matrix.md`). Moon, Deshmukh, Kim, Zhang and Jing and Laban were checked by us at arXiv-abstract level; external reviewers report reading Deshmukh, Hasić, and Jing and Laban in full. The others are standard references.

---

## 3. Data, models, training (specifics)

**Q13. Describe the models.**
Say: Frozen pretrained encoders, one linear classifier per modality, and a small gate that outputs w. The prediction is w times the text model's probabilities plus (1 − w) times the audio model's.
Detail:
- Balanced model (M1): text model = linear head on MiniLM sentence embeddings (384-d, 2,695 parameters); audio model = linear head on WavLM-Large, all 25 layers, mean and std pooled (51,200-d, 358,407 parameters).
- Text-heavy model (M5): RoBERTa-large features (all 25 layers) plus dialogue context, and the same strong audio side.
- Gate: MLP, MiniLM embedding + pooled 1,024-d WavLM embedding → 128 hidden → 1 sigmoid; 180,481 parameters. The gate reads these embeddings, not the models' outputs.
- 10 gates (seeds) for M1, 3 for M5. Encoders frozen; training on CPU for determinism.

**Q14. How is the gate trained?**
Say: On its own split, held out from the one used for the classifiers, to minimise the fused prediction's class-weighted loss, with early stopping on dev.
Detail: Adam, learning rate 1e-3, full batch. A class-prior correction q = softmax(log p + α log π), α = 0.25 (M1) / 0.5 (M5), fitted on dev, adjusts for MELD's dominant neutral class (`docs/model_architecture_registry.md`).

**Q15. Why late fusion with a scalar gate, not cross-attention?**
Say: This is exactly the object papers read as importance, and it is where the weight's meaning is clearest. If the reading fails here, there is less reason to trust it in deeper fusion. Deeper fusion is our main untested extension.

**Q16. Why frozen encoders? Why not end-to-end?**
Say: One implementer, CPU only; and freezing keeps every experiment controlled: only heads and gates change.

**Q17. Why MELD, and not video or IEMOCAP?**
Say: MELD is the standard text-and-audio conversational emotion set. We left out video to keep a two-way gate with a clean break-even point. IEMOCAP wasn't available to us.

**Q18. Did you tune on test? Leakage?**
Say: Every choice (α, thresholds, temperatures) was fitted on dev. Classifiers, gate and dev use separate splits.
Detail: Honest caveat: our exploratory analyses re-examine the same test set many times; we say so and label the work exploratory. 42 test clips share byte-identical audio with another clip; every result was rerun without them and nothing changed (largest change 0.007; `results/*_no_audio_shared.csv`).

---

## 4. The swap test

**Q19. How exactly does the swap test work?**
Say: For each test clip we replace its text, or its audio, with those of each of 8,004 training clips, recompute the prediction, and average the change in the predicted emotion's score. Whichever swap moves it more "won". Agreement is how often w > 0.5 names that winner.
Detail: We swap stored embeddings, not raw audio or text (frozen encoders make thousands of swaps feasible). Donors byte-identical to the clip are excluded. Primary measure: the absolute value of the mean signed change, E_m = | (1/|D|) Σ_d [q_c(x) − q_c(x with modality m from donor d)] |, where c is the original predicted class and q the corrected probability. This is not the same as the mean of absolute changes (opposite-direction changes can cancel), which we report separately. Settings: class-prior correction on, gate recomputed after each swap. Secondary measures: average absolute change, and share of swaps that flip the label.

**Q20. Why swap real clips instead of zeroing or deleting a modality?**
Say: Zeros or silence are inputs the model never saw, so the effect can reflect the oddity of the input. A real clip keeps the input realistic, the same reason Gat et al. permute modalities.

**Q21. Why score change, not label flips?**
Say: Most single swaps don't flip the label, so flips are coarse. Score change is continuous and answers "how hard did this channel push?" Flip share is reported as a secondary check.

**Q22. Is the swap test ground truth?**
Say: No. It's the model's own behaviour under intervention, which is what the gate claims to describe. Finding 2 shows even that behaviour depends on what you swap in, so any claim must name its comparison.

**Q23. Uncertainty?**
Say: 95% intervals from 1,000 bootstrap draws that resample whole dialogues, because clips in one dialogue aren't independent.

---

## 5. The midterm, and what changed since

**Q24. At the midterm you said 79% and "informative but miscalibrated". Now agreement isn't evidence. Which is it?**
Say: Both observations hold; we now know why. The midterm's better cutoff, 0.37 instead of 0.5, was an average break-even point: how much a model moves the answer depends on how far its guess is from its usual guess, so the right cutoff differs per clip. And a shuffled gate matches the learned one, so agreement never showed per-clip learning.
Detail: Midterm slides (earlier model): 79% at cutoff 0.5, always-text 77%, dev-fitted cutoff 0.37 gave 82%. Midterm report (current models): 74% balanced (always-text 53%, gain +20.8 [18.5, 23.2]); 92% text-heavy (always-text 93%, gain −0.9 [−1.9, −0.0]).

**Q25. Why did the numbers move from 79 / 74 to 78?**
Say: Three versions of the test. 79% was an earlier model. 74% uses the class correction with the gate recomputed after each swap. 78% uses the raw mixing rule with the gate held fixed during swaps, which is the version our shuffle control uses. (Raw with the gate recomputed gives 75%.) The 79% also involved an earlier model, so two things changed there: the model and the version of the test.
Detail: Sources: midterm claim ledger; `corrected_rule_swap_M1.csv`; `decomposition_null_v2.csv`; `rescoring.csv` (block A, raw_real 0.754).

**Q26. What happened to the conflict test you proposed (H2)?**
Say: We paused it, because it relies on agreement meaning something, and we had to check that first. That check became slides 3 and 4. A midterm pilot with label-mismatched pairs was inconclusive, and the stricter human-checked version is designed and packaged; it's our next step.
Detail: Pilot on the earlier model: `scripts/20_conflict_h2.py`, `results/conflict_h2_diff.csv` (gain, conflict minus control, +0.008 [−0.018, +0.034] in one random pairing, +0.041 [+0.014, +0.068] in the other). Confirmatory protocol frozen 2026-10-23 (`docs/conflict_experiment_protocol.md`); Stage A annotation package built (`scripts/46`, `47`), annotation not run.

**Q27. What were the four claims you withdrew?**
Say: That the weight ranks influence well; that the gate is biased toward text; a "fraction mechanical vs learned" figure; and that similar clips move influence away from text. Each failed a stronger control.
Detail: (1) Ranking looked good (AUROC about 0.83), but weights drawn at random score above 0.5 too. (2) The cutoff above 0.5 came from the models, not a gate bias (in M5 the text model is the more distinctive one). (3) A drop in correlation is not a decomposition. (4) The direction came from where we searched for neighbours. Sources: `docs/rescoring_protocol.md`, `docs/decomposition_protocol.md`, `docs/reference_pools_protocol.md`.

**Q28. What did you do since the midterm, in order?**
Detail (six experiments, scripts 49 to 63, each protocol in `docs/`):
1. Re-scoring with threshold-free metrics (step 49).
2. Structural decomposition and the shuffled gate (steps 50 to 52).
3. Reference sensitivity: five swap-in sets (steps 53 to 58).
4. Selective attribution: a learned confidence score vs the break-even rule (steps 54, 56).
5. Controlled retraining: 6 conditions, 33 gates (steps 59 to 61).
6. Post-hoc probes and constant-weight checks (step 62).

---

## 6. Finding 1: agreement and the shuffled gate

**Q29. Isn't this just math? The fusion equation tells you everything.**
Say: The equation tells you how a given gate setting turns into influence. It doesn't tell you what a trained gate learns, that it captures only part of the per-clip information available, or that the answer changes with the swap-in clips. Those we measured.

**Q30. What does the equation say, then?**
Say: With the raw rule and the gate fixed, swapping text moves the score by w times the text model's distinctiveness, and audio by (1 − w) times the audio model's. So text wins exactly when w is above a break-even point set by the two models, not at 0.5. In the talk we call it the tipping point.
Detail: Break-even τ = d_audio / (d_text + d_audio). The rule "w > τ" matches the full swap test on 87% (balanced) and 92% (text-heavy) of clips (`results/decomposition.csv`).

**Q31. What is "distinctiveness"?**
Say: How far a model's vote for the predicted emotion is from its average vote across swap-in clips. A confident model saying something unusual is highly distinctive.

**Q32. How exactly did you build the shuffled gate, and why is it fair?**
Say: Each clip gets another clip's weight; we recompute the prediction and the swap winner under that weight, with the gate held fixed during swaps. Same distribution of weights, wrong clips, everything recomputed consistently.
Detail: Result: excess agreement −0.006 [−0.017, 0.005] (balanced), −0.001 [−0.006, 0.004] (text-heavy). Our first version kept each clip's original predicted class fixed while shuffling and showed a fake "learned" gain (+0.067), because the gate influences which class is predicted; recomputing removed it. We did not run a shuffle with the gate recomputed after each swap; other self-consistent shuffle designs are possible, and ours is the frozen-gate one (the same definition is used in phase 2, `scripts/60_controlled_series_analysis.py`).

**Q32a. Wasn't that result guaranteed by the formula?**
Say: Partly induced, not guaranteed. The weight is a factor in the swap effect, so agreement is pushed up for any weight. But nothing forces the shuffled gate to land within a point of the learned one; that we measured: −0.6 points [−1.7, +0.5].

**Q33. Why is the shuffled gate stronger than "always say text"?**
Say: Always-text tests a constant. The shuffle keeps the gate's real spread of weights and only breaks which clip gets which weight, so it tests exactly the per-clip claim.

**Q34. So is the gate useless?**
Say: Not for prediction: in the balanced model accuracy is 53.5% [51.6, 55.5] learned vs 50.8% [49.0, 52.6] shuffled. Suggestive only: intervals overlap and we didn't test the paired difference; the text-heavy model barely differs (52.9 vs 52.2). It's just not an explanation of what mattered.

**Q35. The text-heavy model gets 94%. Isn't that strong?**
Say: Text wins the swap on 93% of its clips, so always-text already scores 93%. High agreement there is mostly the base rate.

**Q36. Is the Rachel clip cherry-picked?**
Say: Chosen by a rule written before looking: the first of 127 clips where the gate says text (w ≥ 0.6), the two models disagree, and the swap says audio. It illustrates a disagreement that happens on about 1 clip in 4 in the balanced model.
Detail: And yes, the text model was unsure (28%): that's the point. The gate reflects general trust; the swap measures how hard each model pushed on this clip (`docs/slides/final/example_clip_rule.md`).

**Q37. What does the gate track per clip, if not influence?**
Detail: Which model is correct, only weakly (AUROC 0.59 balanced, 0.56 text-heavy). When exactly one model is right, it is also the one that moved the output only 70% / 75% of the time. Reliable models tend to be the more distinctive ones (0.66 / 0.62), which is why the gate looks decent at all (`results/rescoring_v2.csv`, `results/decomposition_gate_free_tau.csv`).

---

## 7. Finding 2: what mattered depends on the comparison

**Q38. Which swap-in sets did you compare?**
Say: All 8,004 donors; a random 50 (four separate draws, for the random baseline); 50 from the same speaker; and the 50 nearest clips by embedding similarity.
Detail: Same-speaker needs at least 50 donors from that speaker, true for 82.6% of test clips (the six main characters). Nearest by cosine in the gate's embeddings (MiniLM for text, pooled WavLM for audio).

**Q39. Doesn't 17% flipping just mean noise?**
Say: No. Both numbers compare a 50-clip set with all 8,004 clips. Random 50-clip sets change the winner on 5%, our baseline for using only 50 clips, stable across four draws (5.2% to 5.6%). Similar clips: 17%, about 11 points above that baseline (8% vs 4% in the text-heavy model).

**Q40. Isn't it the gate reacting to its own changed input?**
Say: Mostly not: with the gate held fixed during swaps, 14% still flip (6% text-heavy), 85% of the excess.
Detail: The gate's reaction is real, though: in the text-heavy model the audio swap acts about as much through the gate (0.028) as through the audio model (0.025) (`reference_sensitivity_v4.csv`).

**Q41. Isn't it obvious that similar clips cause smaller changes?**
Say: Yes, smaller changes are expected. What's not obvious is that the ranking between text and audio changes. That's what flips.

**Q42. Did speaker identity matter?**
Say: We found no clear extra effect: same-speaker sets behave like random ones (excess 0.8 points, interval includes 0). Content similarity is what moved the answer here; that doesn't prove speaker identity never matters.

**Q43. Which reference is "right"?**
Say: Neither; they answer different questions: compared with a typical clip, or with a similar one. Our point is that a claim must say which.

**Q44. If overall agreement stays at 73–74%, why care?**
Say: Because explanations are given per clip. A stable average hides that about 1 in 5 balanced-model clips (22%) don't get the same winner across all four swap-in sets.

**Q45. Why did you drop the claim about flips leaning away from text?**
Say: It came from where we searched for neighbours: for text we searched in the same space the text model reads. With a matched search, distinctiveness collapsed equally for both models, so we withdrew the direction.
Detail: Output-space neighbours leave both models' outputs nearly unchanged (distinctiveness about 0.01), so winners there are near coin-flip (50% / 47% disagreement); that set can't support per-clip claims at all.

---

## 8. Finding 3: what the gate learns (controlled retraining)

**Q46. What exactly did you change?**
Say: Only the audio model, four ways, then retrained the gate each time (3 seeds): trained on 25% of the data (it came out overconfident); the same with a temperature fix restoring its distinctiveness; sharper and flatter versions around its best calibration; and 30% of clips given another dialogue's audio. 33 gates in all, with controls.
Detail: The control refit reproduces the original audio model exactly. Temperatures: best calibration T* = 1.10; sharper T = 0.55, flatter T = 2.19; distinctiveness fix 1.06 to 1.10. Planted condition: fixed 30% per split (seed 2026), audio from a different dialogue. α refitted on dev per condition. Protocol committed before any run (`docs/controlled_series_protocol.md`).

**Q47. Did the 25%-data audio model actually get worse?**
Say: Not in test accuracy, a fair catch. It got worse in likelihood on the gate's own training split and became overconfident (top probability 0.53 to 0.55 vs 0.47). So that condition changes likelihood, not accuracy, and we report it that way.
Detail: Test accuracy 47.9% to 48.6% vs 45.1% control; gate-split NLL 1.48 to 1.52 vs 1.46 (post-hoc check, step 61).

**Q48. What did the gate do?**
Say: Turned the audio down every time: from 59% text to 67–78%.
Detail: Shifts in log-odds toward text: 25% data +0.96; with temperature fix +0.93 [0.90, 0.96], positive for all three data subsets; sharper +0.34 [0.30, 0.38]; flatter +0.56 [0.53, 0.59]; wrong audio +1.36 [1.29, 1.43].

**Q49. Why both sharper and flatter?**
Say: They move distinctiveness in opposite directions but both make the audio model's likelihood worse. The gate turned the audio down in both, which fits likelihood-sensitive training and not a gate that just follows sharpness.
Detail: Consistent with likelihood, not proof that likelihood is the only cause.

**Q50. Does the gate learn only a constant?**
Say: No: it gives different weights to different clips. But in 4 of 5 comparisons, the best single fixed weight shifts about as far as the gate's average. Training mostly sets one overall mix.
Detail: Ratios 1.16, 1.16, 0.98, 0.66, 0.81; the flatter condition is the exception, so our stricter "every case" rule was not met; post hoc. Also post hoc, over five points: the shift follows how much the audio adds on top of the text (rank −0.90) more than the audio's own likelihood (−0.30). Intuition only, not evidence.

**Q51. What is the probe, and is comparing it to the gate fair?**
Say: A model with the gate's exact architecture and inputs, trained only to predict which model is correct. It scores AUROC 0.64 vs the gate's 0.59, where 0.5 is chance. It's a diagnostic of what the inputs contain, not a claim the gate was trained badly: the signal is weak, and the gate captures part of it. The probe is a comparable model trained for the task, not an upper bound: a different design might do better.
Detail: Difference +0.054 [0.026, 0.079]. AUROC is a ranking score, not accuracy: 0.64 does not mean "right 64% of the time".

**Q52. Why couldn't the gate spot the wrong-audio clips?**
Say: The same kind of probe, trained only for that, scored 0.51, chance. So those pooled embeddings barely carry that information; it's not the gate's failure. A model on richer audio features might do better; we didn't test that.
Detail: Gate 0.522 [0.497, 0.546]. Yet the gate still shifted hard toward text overall (+1.36): it noticed that audio got worse in general, not which clips.

**Q53. Did the model still use the wrong audio?**
Say: Yes, as much as real audio: swap effects 0.050 on planted clips vs 0.053 on clean ones. Influence measures use, not correctness.

**Q54. Did the learned assignment add self-consistency in any condition?**
Say: No: excess over the shuffled gate is at most 0.011 in every retrained condition.

---

## 9. Fixes (objective 2)

**Q55. Did anything improve the explanation?**
Say: A simple rule: judge a gate reading's confidence by its distance from the break-even point, not from 50/50. In the balanced model, wrong claims among the half we keep drop from 14.6% to 11.1%.
Detail: Evaluated against the nearest-neighbour swap-in set. Post hoc in origin (suggested by fitted coefficients), then compared under a rule written before the run.

**Q56. Why only the balanced model?**
Say: The gate's 50/50 cutoff and the break-even point disagree on 22% of balanced-model clips but only 6% of text-heavy ones, so there's little to fix there.

**Q57. Did you try a learned fix?**
Say: Yes: a confidence score fitted on dev to predict which claims survive a change of swap-in set. Its job was to flag which gate explanations stay the same when the replacement clips change, without running swaps. On a held-out set it did not reliably beat the break-even rule: it was slightly better (−0.008), but the interval [−0.018, 0.001] includes zero. An honest null.
Detail: Its first apparent win (−0.024) was on a swap-in set close to one used in fitting; refitted without nearest-neighbour donors and tested on them, the gain disappeared (`selective_attribution.csv`, `_v2.csv`).

**Q58. Why not train the gate to agree with the swap test?**
Say: That trains on the evaluation itself: circular, and with trivial solutions, like always picking one model. We dropped it.

**Q59. What about weight × distinctiveness as the explanation?**
Say: In our setting it's exact by construction (the Linear SHAP formula), so it can't be validated here. It needs a setting where it can fail, like feature-level fusion.

---

## 10. Rigor and process

**Q60. Were these pre-registered?**
Say: Each analysis had its pass/fail rule written down before it ran. Some follow-up checks were added after seeing results and are labelled post hoc in the protocols. Everything is exploratory.

**Q61. How do we know the code is right?**
Say: Every new analysis first reproduces an earlier result exactly (for example, the midterm swap effects to 0.0 difference), and refactors were checked byte-for-byte against the committed outputs.
Detail: Steps 49 to 63 each print VALIDATION lines; a cloud code review found six issues, all fixed and re-verified.

---

## 11. Limits and next steps

**Q62. Did you prove gate weights can't be explanations?**
Say: No. We showed the agreement evidence doesn't justify the reading in our tested setting. Other architectures, objectives or datasets could differ.

**Q63. Biggest limitation?**
Say: Our own two related models, one dataset, scalar late fusion, and no human labels of which channel carried the cue.

**Q64. Would it generalise to bigger models or other fusion?**
Say: Untested. Feature-level gates are the obvious next test, because there the identity no longer holds exactly. Auditing a published gated model with released code would be the strongest extension.

**Q65. Why MUStARD++ next?**
Say: It has human labels saying whether a sarcastic line's cue lives in the text (embedded, 87 clips) or the delivery (illocutionary, 178 clips): a target the gate never saw.
Detail: Caveats: illocutionary includes visual cues; type is confounded with TV show (cleanest test within The Big Bang Theory: 61 vs 76); canned laughter is a known shortcut. Labels downloaded; media not yet.

**Q66. What should a practitioner do?**
Say: Don't report gate weights as modality importance on their own. If you must, test against a shuffled gate, name your swap-in comparison, and judge confidence from the break-even point.

**Q67. One-sentence contribution?**
Say: A controlled audit showing that gate weight, intervention influence and model reliability are different things, demonstrated with a shuffled-gate control, reference changes and controlled retraining.

---

## 12. Quick-fire: hostile questions

| Question | One-line answer |
|---|---|
| "Wasn't the shuffle result guaranteed?" | Partly induced by the formula, not guaranteed; the near-identical number was measured (Q32a). |
| "Isn't this just algebra?" | The identity is algebra; the null, the reference dependence and what the gate learns are measured. |
| "Already known from attention papers?" | They motivate us; we add a self-consistent shuffled control, reference changes and controlled retraining for a modality gate. |
| "74 vs 78?" | Different versions of the test; our shuffle control uses the version with the gate held fixed during swaps. |
| "Does 17% mean 17% of predictions were wrong?" | No: the winning model changed under a different comparison. |
| "Are 0.59 and 0.64 accuracies?" | No: ranking scores (AUROC); 0.5 is chance. Pick a clip where only text was right and one where only audio was right: the gate gives the first more text weight 59% of the time. |
| "Was the 25% audio model really worse?" | In likelihood and confidence, not test accuracy; we say so. |
| "Did your fix work?" | The simple break-even rule helps in the balanced model; our learned confidence model didn't reliably beat it. |
| "Does it generalise?" | Not established: two related models, one dataset. |
| "Did you test images?" | No. The advice follows from the fusion logic, which doesn't depend on input type, but we only tested text and audio. |
| "Did you try a simpler gate, like model confidence?" | Yes, at the midterm: a confidence rule agreed about 93%, but structurally, because its weight is built from the same probabilities it mixes. It's the extreme case of slide 3 (`results/bootstrap_ci.csv`, earlier model). |

---

## 13. Slide by slide: questions about the text and figures
Follows the final deck (`Faithfulness MATTERS final presentation-6.pdf`, 5 slides). Quoted slide text is the v6 wording. Colour scheme on every chart: **yellow = our model's gate, grey = a baseline or control** (red on slide 3 just marks the "similar 50 clips" condition; it does not mean bad). Sections 6 to 8 are organised by finding: Findings 1 and 2 are the two panels of slide 3, Finding 3 is slide 4.

### Slide 1: "Faithfulness MATTERS" (problem, Rachel clip, prior work)

**S1.1. In the diagram, does the gate look at the two models' answers?**
Say: No, and that matters. The gate reads the clip's embeddings (the MiniLM text embedding and a pooled WavLM audio embedding), not the models' guesses or how confident they are. It outputs w, and the final answer is w × the text model's probabilities plus (1 − w) × the audio model's.

**S1.2. "Out: one of 7 emotions, plus the gate's weight on text." Which 7?**
Say: Anger, disgust, fear, joy, neutral, sadness, surprise. The gate's weight w is the share of the mix given to the text model.

**S1.3. What do 0.023 and 0.203 mean?**
Say: How much the predicted emotion's probability, here neutral, moves when we swap in each of 8,004 other clips' text, or audio: the absolute value of the average signed change. 0.203 is about 20 percentage points; 0.023 about 2. The ratio is about 9.
Detail: Primary version: class correction on, gate recomputed after each swap. `results/slide_numbers.csv` (0.203 vs 0.023).

**S1.4. "Changed the predicted emotion's score": did the predicted emotion change?**
Say: Not necessarily. It's the probability of the predicted emotion that moves, averaged over swaps, not a count of label changes.

**S1.5. The gate gives text 61%, yet the final answer is neutral, the audio model's guess. How?**
Say: We mix the full seven-emotion probability vectors, not the two winning labels. The text model's vote is spread thin (its top choice, surprise, only 28%); the audio model's is concentrated (69% neutral), so 39% of a concentrated vote can outweigh 61% of a flat one. The class-prior correction also favours neutral, MELD's most frequent class.

**S1.6. Why does a 61% text gate coexist with a audio effect 9 times larger?**
Say: The effect of a swap is the weight times how far that model's vote moves when its input changes. The text model's vote barely moves; the audio model's moves a lot. That product is exact only with the gate held fixed. In this version of the test the gate is also recomputed after the swap, which adds a second path, so here it is a good intuition, not an identity.

**S1.7. Was the model right on this clip? Is it cherry-picked?**
Say: Yes, the gold label is neutral. We wrote the selection rule before looking: gate at least 60% text, the two models disagree, the swap test says audio, 3 to 15 words, no shared audio. 127 clips met it; we show the first in file order. It illustrates a disagreement, not a typical clip.

**S1.8. How often do the gate and the swap test disagree?**
Say: About 1 clip in 4 in the balanced model (74% agreement in this version of the test); about 1 in 12 in the text-heavy model.

**S1.9. "Since the midterm: before the planned conflict test, we tested the test itself." What does that mean?**
Say: The conflict test measures whether agreement drops when text and audio conflict. That only means something if agreement itself reflects what the gate learned. So we checked that first, and it became slides 3 and 4.

**S1.10. Prior-work strip: does Liu et al. really read the gate as contribution?**
Say: Their paper calls the gate values "interpretable contribution weights". We audit that kind of reading on our own model, not a specific number they report.

**S1.11. Moon et al. also shuffle weights. How is yours different?**
Say: They shuffle reliability scores across examples and measure accuracy. We use a shuffle as a control for the explanation: does agreement with an intervention need the right weight on the right clip? It doesn't.

**S1.12. Deshmukh et al. is EEG. Why is it relevant?**
Say: It shows gate values and removal tests can disagree, on feature gates in a different domain. We test a modality gate, add a shuffled control, vary the comparison, and retrain to see what the gate learns.

**S1.13. "Ours: test the gate's weight as an explanation, with controls": which controls?**
Say: A shuffled gate, random vs similar swap-in clips, a single fixed weight, and a probe trained just for the question. Slides 3 and 4.

### Slide 2: "Setup, and what we did since the midterm"

**S2.1. "Agreement and flip rate (%); AUROC ranking score (50 = chance, not accuracy)": define them.**
Say: Agreement: how often the gate's side of 50/50 names the same input as the swap test. Flip rate: how often the winning input changes when we change the swap-in clips. AUROC: how well a number ranks the right cases above the wrong ones; 50 is chance, and it is not accuracy.

**S2.2. "Bigger change in score = more influence, by this test": is that your definition of "mattered"?**
Say: It's how our swap test measures influence: an input counts as more influential if swapping it moves the predicted emotion's score more. It's an intervention definition, not a human judgement or ground truth; we say so in the limitations.

**S2.3. Baselines: what is each one?**
Say: Shuffled gate: the same gate settings given to the wrong clips. Random swap-in clips: 50 random clips, our random baseline. One fixed weight: the single best constant gate setting. Probe: a network with the gate's design and inputs, trained only to answer the question being asked.

**S2.4. 58.8 and 63.6 F1: which F1, on what?**
Say: Weighted F1 on the 2,610 test clips, with the class-prior correction chosen on dev. Accuracy is context here, not the claim.
Detail: Without the correction, 55.7 and 57.1 (`results/harness_models.csv`).

**S2.5. What are the two models?**
Say: Balanced: MiniLM text model plus a strong all-layer WavLM audio model. Text-heavy: RoBERTa features plus dialogue context with the same audio side. Same scalar-gate late fusion in both.

**S2.6. Why 8,004 swap-in clips but only 2,610 test clips?**
Say: The 2,610 are the clips we evaluate. The 8,004 come from the classifier-training split and are the pool of replacements, so each test prediction is compared against the training distribution.

**S2.7. "Done: 33 gates": what are the 33?**
Say: 3 seeds for the control; 9 each for the 25%-data audio model and its temperature-fixed version (3 data subsets × 3 seeds); 3 each for its best-calibrated, sharper and flatter versions; 3 for the wrong-audio condition.

**S2.8. "Fix the explanation. Tested: a learned confidence model did not reliably beat a simple rule." What fix, what rule?**
Say: We tried to predict when the gate's answer is safe to believe: a small model that guesses, without running any swaps, whether the gate's answer would still agree with the swap test if we changed the replacement clips. We compared it with a free rule from the fusion formula. Every clip has a tipping point: the weight at which text and audio would move the score equally (generally not 50/50). The further the gate's weight is from it, the safer the answer. A trained model is only worth having if it beats that free rule, and it didn't reliably: slightly better, −0.008, but the interval [−0.018, 0.001] includes zero. The free rule does help: in the balanced model, among the half of answers it trusts most, wrong ones drop from 14.6% to 11.1%, compared with judging by 50/50.
Detail: The simple rule was suggested by the first version's fitted coefficients, after results were seen, then compared under a rule written before the rerun (`docs/reference_pools_protocol.md`, Amendment 1). Slide 2 used to say "a simple rule still wins"; that was wrong, since the learned model did not lose.

**S2.9. "Conflict test: Paused." Did you do anything on it?**
Say: Yes, two things. At the midterm a pilot with label-mismatched pairs was inconclusive: two random pairings disagreed. Since then we wrote a stricter protocol with human-checked conflict pairs and built the annotation package, then paused before annotation, because the test relies on agreement meaning something, and we had to check that first.
Detail: Pilot `scripts/20_conflict_h2.py`, `results/conflict_h2_diff.csv` (gain, conflict minus control: +0.008 [−0.018, +0.034] in one draw, +0.041 [+0.014, +0.068] in the other; earlier model). Protocol `docs/conflict_experiment_protocol.md` (frozen 2026-10-23); package `scripts/46`, `47`.

**S2.10. "6 experiments", but you wrote far more scripts. Which is it?**
Say: Six families of investigation; each has several scripts for controls, validation and follow-ups (scripts 49 to 63).

**S2.11. "4 own claims withdrawn": which?**
Say: That the weight ranks influence well; that the gate is biased toward text; a "fraction mechanical vs learned" figure; and that similar clips move influence away from text. Each failed a stronger control (Q27).

**S2.12. Your midterm slides also promised robustness checks and a stronger audio model. Where are they?**
Say: The stronger audio model is the balanced model's audio model (all 25 WavLM layers), used throughout. The robustness checks became the swap-in comparison on slide 3, plus reruns without the 42 shared-audio clips and with a second influence definition.

### Slide 3: "Two limits of our evaluation evidence"
Panel headings: "1 · Agreement metric: a shuffled gate agrees as often"; "2 · The swap test: verdicts depend on the swap-in clips". Method details (raw rule, gate held fixed, recomputed winners, gate-frozen 14%) are in the speaker notes, not on the slide.

**S3.1. Left chart: what is on the y-axis?**
Say: The percentage of the 2,610 test clips where the gate's side of 50/50 names the same model as the swap test.

**S3.2. Is 78.3 vs 78.9 significant? Is the learned gate worse?**
Say: No. The paired difference is −0.6 points, interval −1.7 to +0.5, so zero is inside. Not equivalence, but any learned edge is at most about half a point.

**S3.3. What are the error bars?**
Say: 95% intervals from resampling whole dialogues (1,000 draws). Learned 78.3 [76.8, 79.7] vs shuffled 78.9 [78.0, 79.8]; text-heavy 94.3 [93.5, 95.1] vs 94.4 [93.8, 95.1].
Detail: `results/decomposition_null_v2.csv`.

**S3.4. How exactly did you shuffle, and why is that fair?**
Say: We keep the same set of gate weights and hand them to the wrong clips, then recompute both the prediction and the swap winner under the shuffled weight, with the gate held fixed during swaps and the raw mixing rule. 200 reshuffles for the number shown, 20 inside each bootstrap draw for the interval. Holding the gate fixed keeps the comparison self-consistent.

**S3.5. Your midterm said 74% (or 79%). Why 78% here?**
Say: Different versions of the test. 79% on the midterm slides was an earlier model. 74% is this balanced model with the class correction on and the gate recomputed after each swap. 78% is the same model under the raw rule with the gate held fixed, which is the version the shuffle uses. (Raw with the gate recomputed gives 75%.)

**S3.6. Are both panels the same version of the test?**
Say: No. The left panel uses the raw rule with the gate held fixed, to match the shuffle. The right panel's flips and the 73 to 74% use our primary version: class correction on, gate recomputed. Each comparison is within one version.

**S3.7. If agreement is just structure, why is the text-heavy model so much higher?**
Say: Text wins the swap test on 93% of its clips, and its gate is above 50% text on most of them, so agreement is mostly that base rate.

**S3.8. The "Why" box: what does "text influence = w × d_text, audio influence = (1 − w) × d_audio" mean?**
Say: With the gate held fixed, the change from swapping the text is exactly w times how far the text model's vote moves from its average over the swap-in clips; for audio it's (1 − w) times the same for the audio model. The gate only sets the first factor. That's why a shuffled gate can agree about as often, though the formula alone doesn't make the numbers match; we measured that.
Detail: Exact for the raw rule with the gate held fixed; approximate once the class correction and a recomputed gate are added. The gate's embeddings may carry related information, which is why we say "the weight alone", not "the gate can't know".

**S3.9. Right chart: what is on the y-axis?**
Say: The percentage of clips whose winning model with a 50-clip swap-in set differs from the winner using all 8,004 swap-in clips.

**S3.10. What are "random 50" and "similar 50"?**
Say: Random: 50 clips drawn at random, our baseline: how often using only 50 clips changes the winner compared with all 8,004. Similar: the 50 most similar clips, by cosine similarity in the gate's embeddings (MiniLM for text, pooled WavLM for audio). Same size, so anything above the random bar comes from similarity.

**S3.11. Is 16.7 vs 5.4 significant?**
Say: Yes. Balanced: 16.7 [15.4, 18.2] vs 5.4 [4.6, 6.2]. Text-heavy: 8.4 [7.4, 9.5] vs 3.9 [3.2, 4.6]. The random floor was stable over four separate draws (5.2% to 5.6%).
Detail: `results/reference_sensitivity_v4.csv`.

**S3.12. Does 1 in 6 mean the predicted emotion changed?**
Say: No. It's the model with the larger swap effect that changed, not the predicted label.

**S3.13. Isn't that just because similar clips change the input less?**
Say: Smaller moves are expected. What we measure is whether the ranking of text vs audio changes, and it does on 1 clip in 6, three times the random baseline.

**S3.14. "With the gate frozen, 14% still flip": what's that test, and which model?**
Say: Balanced model. We reran the swaps with the gate's weight frozen, so it can't react to the swap. Flips stay at 14% (text-heavy 6%), about 85% and 74% of the excess, so it's mostly the models, not the gate reacting.

**S3.15. "Overall agreement stays at 73–74%": which model, and why does that matter?**
Say: Balanced model, across the swap-in sets. The average looks stable while per-clip answers flip, so the headline number hides the instability.

**S3.16. Is panel 2 a problem with the gate or with your test?**
Say: With the test. The gate's weights don't change; the swap test's per-clip verdict does. So any per-clip claim, from the gate or from the test, has to name its comparison. That's why the slide title calls these limits of our evaluation evidence.

**S3.17. You find audio neighbours in a 1,024-d embedding, but the audio model reads 51,200-d features. Isn't that a mismatch?**
Say: Yes, and we checked it. Searching in each model's own output space makes the swap-in clips nearly identical, so winners become coin flips (Q45). The embedding-space result is the usable one, and we dropped the direction claim it suggested.

**S3.18. Same-speaker sets aren't on the chart. Why?**
Say: They behaved like random sets (excess 0.8 points, interval includes 0), so the chart shows the two that differ.

**S3.19. The title says "limits of our evaluation evidence". Is slide 3 about the gate at all?**
Say: Panel 1 is about the agreement metric: it can't show per-clip learning. Panel 2 is about the swap test. Slide 4 tests the gate itself, with a target that doesn't use swaps: which model is correct.

**S3.20. Wasn't the shuffled result guaranteed by the formula?**
Say: Partly induced, not guaranteed. See Q32a.

### Slide 4: "The gate adapts its overall mix, but only weakly tracks which model is right per clip"

**S4.1. Left chart: what is the y-axis?**
Say: The gate's average weight on text over the 2,610 test clips, averaged over its retrained seeds.

**S4.2. What does each bar mean?**
Say: No change 58.5%; audio model trained on 25% of the data ("Less data") 77.5% (9 gates); sharper audio probabilities 68.5%; flatter 67.1%; 30% of clips given another clip's audio ("Wrong audio") 77.0%.

**S4.3. "Alter the audio model and retrain": did less data actually make the audio model less accurate?**
Say: Not on test accuracy. It was worse in likelihood on the gate's training split and more overconfident (top probability 0.53 to 0.55 vs 0.47). That's why the heading says "alter", not "damage", and the † footnote says so.

**S4.4. Making probabilities sharper doesn't hurt a model, does it?**
Say: Right: temperature changes the probabilities without changing the predicted class. Sharper and flatter both worsen the audio model's likelihood, which is what the gate responded to.

**S4.5. "Every shift's 95% interval excludes 0": show me.**
Say: In log-odds toward text: less data +0.96 [0.92, 1.00], with temperature fix +0.93 [0.90, 0.96], sharper +0.34 [0.30, 0.38], flatter +0.56 [0.53, 0.59], wrong audio +1.36 [1.29, 1.43].
Detail: `results/controlled_series.csv`.

**S4.6. Why no error bars on the left chart?**
Say: The bars are average weights. The claim is about the shifts: their intervals are in S4.5, and all exclude zero.

**S4.7. Sharper and flatter: compared with 58.5?**
Say: With their own reference, 58.1%: the same audio model at its best-calibrated temperature with gates retrained. Sharper and flatter are measured from that point.

**S4.8. "Post hoc: one fixed weight shifts about as far in 4 of 5 comparisons": how was that tested, and why five?**
Say: For each condition we fitted the best constant weight on the gate's training split and compared its shift with the learned gate's average shift: within 25% in four comparisons; flatter is the exception. Five comparisons because the less-data condition also has a temperature-fixed version, not plotted (shift +0.93 vs +0.96). Post hoc: we added it after seeing the results.

**S4.9. Title: "adapts its overall mix". So the gate is just a constant?**
Say: No. It still gives different weights to different clips, and ranks the right model at 58.8, above chance. What we found is that its average shift is largely matched by a single fixed weight. "Mainly an overall setting" is the accurate wording.

**S4.10. "Per-clip reliability": what do you mean by reliability?**
Say: Which model is correct on that clip. The right chart asks whether the gate puts more weight on the model that's right.

**S4.11. Right chart: what is on the y-axis?**
Say: AUROC × 100 for ranking the correct model higher: on clips where exactly one model is correct, does a higher weight on text go with the text model being the correct one? 50 is chance, 100 perfect.

**S4.12. "Not accuracy": why say that?**
Say: Because 58.8 looks like a percentage correct. It isn't: take one clip where only the text model was right and one where only the audio model was right; the gate gives the first more text weight 59% of the time. 50 is chance.

**S4.13. What is the probe, and is 58.8 vs 64.2 significant?**
Say: A network with the gate's exact design and inputs, trained only to find the correct model, averaged over 3 seeds. Gate 58.8 [55.4, 62.3], probe 64.2 [60.6, 67.6], difference +5.4 [2.6, 7.9]: the interval excludes zero.
Detail: `results/controlled_series_posthoc.csv`.

**S4.14. Is comparing a probe trained for correctness with a gate trained for prediction fair?**
Say: It's a comparison, not a claim that the gate was trained for the same task. The probe is a comparable model trained specifically for this, not an upper bound. The same embeddings support somewhat better ranking than the gate gives, and even the probe is weak.

**S4.15. Wrong audio shifts the gate the most. Can the gate find which clips have the wrong audio?**
Say: No: population-level and clip-level are different. Training with 30% mismatched audio lowers the overall audio weight without giving any per-clip signal: gate 52.2 [49.7, 54.6], and a probe on the same inputs can't find them either, 51.3 [48.5, 54.1]. So missing them isn't the gate's failure.

### Slide 5: "Takeaways and limitations"

**S5.1. "Does not by itself show which input mattered most": what's the evidence chain?**
Say: Slide 3: the right weight on the right clip adds nothing to agreement, and the per-clip answer depends on the comparison. Slide 4: training mainly sets the overall mix, and per clip the gate captures only a weak signal.

**S5.2. "78 vs 79%" here, but 78.3 vs 78.9 on slide 3?**
Say: Same numbers, rounded.

**S5.3. "59 vs 64 AUROC: the gate only weakly tracks which model is right": weakly, or not at all?**
Say: Weakly. 58.8 is above chance (its interval starts at 55.4), but below what a probe gets from the same inputs.

**S5.4. "'Mattered' is set by our swap test, not human labels": isn't that circular?**
Say: It's a definition, and we state it. That's why the next step uses human-labelled sarcasm types as an outside proxy.

**S5.5. "A learned fix did not beat a simple rule": which rule?**
Say: The tipping-point rule (S2.8): the further the gate's weight is from the weight at which text and audio would move the score equally, the safer its answer. Our learned model didn't reliably beat it: −0.008 [−0.018, +0.001] in the balanced model. (In the script and Q&A, "tipping point" and "break-even point" mean the same thing.)

**S5.6. "Two related models": why related?**
Say: They share the same audio side and the same fusion design; they differ in the text side. So they bracket one design, not many.

**S5.7. MUStARD++: what labels, and why "proxies"?**
Say: MUStARD++ has human-labelled sarcasm types, for example propositional sarcasm (carried by what's said) and illocutionary sarcasm (carried by how it's said). They're proxies for text and delivery cues, not labels of which input caused a model's prediction.
Detail: 1,201 utterances; the type labels are confounded with the show, which the protocol must handle.

**S5.8. "A gate that sees both models' predictions": why would that help?**
Say: Influence depends on the weight and how far each vote moves. A gate that sees the votes could in principle account for the second part. It's a proposal; we haven't tested it.

**S5.9. Limitations say some checks were post hoc. Which?**
Say: The single-fixed-weight comparison, the probes, and the break-even rule as a comparator. Each is labelled in the protocols. The shuffled gate, the swap-in sets and the retraining each had their rules written before the run.

---

## 13a. Questions prompted by the spoken script (v8)

**S13a.1. "The gate is partly grading its own homework": what does that mean exactly?**
Say: In the shuffled-gate check, the effect of swapping the text is the text weight times how much the text model's answer moves. So the weight is a factor in the very test used to judge it, which pushes agreement up for any weight. The shuffle measures how much of the agreement that explains.
Detail: Exact with the gate held fixed during swaps (the setting of the shuffle check); approximate in the primary test, where the gate is recomputed after each swap. "Partly": nothing in the formula forces the shuffled number to land within a point of the learned one; that was measured.

**S13a.2. "Within the margin of error": what margin?**
Say: The 95% interval for the difference, from resampling whole dialogues: −0.6 points, [−1.7, +0.5]. It includes zero. That's not proof the two are equal, but any learned edge is at most about half a point.
Detail: `results/decomposition_null_v2.csv`.

**S13a.3. What is the "tipping point"?**
Say: The weight at which swapping the text and swapping the audio would move the score equally. It depends on how much each model's answer moves, so it's generally not 50/50. In the balanced model, the 50/50 cutoff and the tipping point disagree on 22% of clips.
Detail: Same as the break-even point τ = d_audio / (d_text + d_audio) in Q30. Rule and numbers in S2.8.

**S13a.4. "The gate pointed to the text, but the swap test pointed to the audio." So which one is right?**
Say: Neither is ground truth. The swap test measures how the model actually behaves when we change an input; the rest of the talk asks whether that test is a fair judge. And Rachel was picked by a rule to show a disagreement; on about 74% of clips the two agree.

**S13a.5. You told builders to test what happens when each input changes. Isn't that expensive?**
Say: In our setup it's cheap, because we swap stored embeddings rather than rerunning the encoders. With end-to-end models you'd rerun them, so you'd use fewer replacement clips, and our slide 3 result says to report which ones you used.

**S13a.6. You didn't mention limitations. What are they?**
Say: They're on slide 5: two related models on one dataset; "mattered" is defined by our swap test, not human labels; a learned fix didn't reliably beat a simple rule; and some checks were added after seeing results, marked post hoc.

**S13a.7. "Text, audio, or images": did you test images?**
Say: No. We tested two text-plus-audio models on one dataset. The advice follows from how a weighted mix works, which doesn't depend on the input type, but we haven't shown it for images.

**S13a.8. "Existing research has shuffled such weights to see how accuracy changes": who?**
Say: Moon, Pillai and Campbell, Interspeech 2026. They shuffle reliability weights and measure accuracy; we use a shuffle to test the explanation. In our data the two come apart: the shuffled gate agrees as often but is less accurate (53.5% vs 50.8% in the balanced model).

**S13a.9. You said the gate moved weight toward text "every time". Because the audio got worse?**
Say: Because the audio model changed in ways that made it fit the gate's training data worse. In the "less data" condition, test accuracy didn't drop; the audio model became overconfident (S4.3). All five shifts have intervals excluding zero (S4.5).

**S13a.10. What's next, since you didn't say it?**
Say: On slide 5: sarcasm from MUStARD++, where text and tone can disagree, using its human-labelled sarcasm types as proxies; and a gate that sees both models' predictions.

---

## 14. Corrections to the drafted Q&A sheets (do not say these)
- "Pre-registered", or "rules committed before every run": early protocols were committed together with their results. Say "written before each run".
- "We ran a shuffle with the gate recomputed and it also showed no excess": we did not run that.
- "The fixed-class shuffle was one of the four withdrawn claims": it was a corrected analysis; the four are listed in Q27.
- "A fair null must not change the prediction and the explanation at the same time": our null recomputes both under the shuffled weight; what's held fixed is the gate during swaps.
- "We pick up their exact setup (testing whether w explains a single prediction)": prior work did not test that; say what we add.
- "None of them tests…": say what we add instead.
- "The voice decided" / "nothing could spot the wrong audio" / "agreement was never evidence": say "the audio moved the score far more", "a probe of the same kind sat at chance", "agreement alone doesn't show per-clip learning".
- "Random 50 is just noise": say "random 50 is our baseline for using only 50 clips".
- "The probe is the upper bound / the most the inputs can give": say "a comparable model trained for the task".
- "The shuffle result is guaranteed by the formula": say "partly induced by the formula; the near-identical number was measured".
- "Weight times vote movement is exact" (in general): exact only with the gate held fixed.
- "A simple rule still wins": the learned model did not reliably beat it; it didn't lose.
- "Publishable, likely": say "possibly, as a careful workshop paper".
