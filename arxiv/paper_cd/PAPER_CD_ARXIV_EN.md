# Where Semantic Cache Verifiers Break: Minimal Pairs, Uncertainty, and Calibration Drift

Chengyou Xin (LoopDot AI Research) · Maryam Aly Mohamed Aly Abouelseoud (Alexandria University)

*2026-12-30.*

Code and experimental artifacts: https://github.com/imxinchengyou/CacheVerifier

## Abstract

Semantic caches verify borderline hits with a small cross-encoder and a threshold set at calibration. We stress-test this on three benchmark streams and a real support stream.
(1) On 306 LLM-generated minimal pairs (negation, action, direction, entity, quantity), scored as if every hit were verified, an off-the-shelf verifier accepts 84.0% and in-domain fine-tuning does not help. Judging repairs by false accepts alone misleads: a word-level diff of the cached query cuts them to 12.4% mostly by rejecting correct rewordings. On a test with correct edits as small as the adversarial ones, the diff hurts in all eight cases, and only an NLI-pretrained cross-encoder with targeted data clearly beats similarity (AUC 0.82–0.86 vs 0.68); it still accepts 41–51% of adversarial pairs at 10% false rejects.
(2) Neither deferring to an LLM judge by the score's margin nor a per-request gate for conformal risk control beats a cost-tuned threshold with periodic recalibration.
(3) Feeding the discarded retrieval similarity back into the decision helps only when the verifier is weak. In a two-candidate cascade, the second candidate's correct rate climbs from 0% to 83% as the cache fills, which defeats fit-then-freeze calibration. At a matched per-request target, where a frozen threshold overshoots, an online adaptive threshold with full, immediate feedback stays near target (4.8–6.4% at 5%) but gives no prospective guarantee, and neither method brings the error among accepted hits near target.

## 1. Introduction

Verified semantic caching adds a second stage to embedding retrieval. A request whose nearest cached entry is very similar is served directly; one in a similarity gray zone goes to a verifier, usually a small cross-encoder scoring (new request, cached answer), and a threshold set on calibration data decides reuse. Companion work measured what this gains on natural traffic (Xin & Abouelseoud, 2026) and when the threshold carries a finite-sample risk guarantee (Xin & Abouelseoud, 2026b). Both rest on three assumptions this paper tests:
1. **Natural pairs suffice to judge the verifier** (§4). They do not: natural fine-tuning does not protect against minimal pairs, judging repairs by false accepts rewards edit-size shortcuts, and on a size-matched test only NLI with targeted data partly helps.
2. **Per-request uncertainty signals add value** (§5). They do not: score-margin deferral and a per-request validity gate both lose to a cost-tuned threshold with periodic recalibration.
3. **One score and a calibrated threshold suffice** (§6). Not always: the similarity the gate discards helps when the verifier is weak, and in cascades the population reaching the verifier shifts with the cache's state, which breaks static thresholds.

## 2. Setup

**Pipeline.** Requests arrive in stream order; the nearest cached entry is found by embedding cosine similarity. Similarity ≥ τ_high = 0.97 is served directly; [τ_low, τ_high) with τ_low = 0.80 is the gray zone. "Honest calibration" splits the gray-zone stream chronologically 50/50, picks the threshold on the first half (Youden's J unless stated) and evaluates on the second. Unless stated otherwise, *error* and *risk* mean the wrong-reuse rate per request, P(accepted and wrong), not the error among accepted hits, P(wrong | accepted); hit rate counts every accepted request.

**Streams.** *SemCacheLMArena* (60,000 chatbot prompts) and *SemCacheSearchQueries* (150,000 search queries, answers regenerated after a data defect) from vCache (Schroeder et al., 2026), where reuse is correct when two requests share an equivalence class; *Quora Question Pairs* (Iyer et al., 2017), classes rebuilt by union-find, the matched question standing in for the answer; and *comcastcares*, a timestamped Twitter support stream (Axelbrooke, 2017), used in §6.3.

**Verifiers.** Off-the-shelf `cross-encoder/ms-marco-MiniLM-L6-v2` (gray-zone AUC 0.72 / 0.61 / 0.60 on LmArena / Quora / SearchQueries); the same model fine-tuned on the first-half labels of LmArena (0.88) and SearchQueries (0.71); and `cross-encoder/nli-MiniLM2-L6-H768` (§4).

## 3. Related Work

Paraphrase and duplicate detectors rely on lexical overlap and fail on minimal pairs, which motivated adversarial sets such as PAWS (Zhang et al., 2019); semantic-cache work has documented false hits from near-duplicates with different conditions and routes each request to reuse, verification or regeneration on similarity, calibrated risk and uncertainty (Pan et al., 2026), and has learned thresholds online under a user-set error bound (Schroeder et al., 2026). We propose neither a router nor an online threshold: we measure where the verifier stage inside such a pipeline fails, test repairs on correct edits as small as the adversarial ones, and test when existing mechanisms hold. Classification with a reject option (Chow, 1970; El-Yaniv & Wiener, 2010; Geifman & El-Yaniv, 2017), learning to defer (Cortes et al., 2016; Mozannar & Sontag, 2020) and conformal reject options (Szabadváry et al., 2025) make abstention learnable; §5.1 asks whether the verifier's own score supplies the needed signal. Weighted conformal prediction handles covariate shift with density ratios (Tibshirani et al., 2019), and adaptive conformal inference (ACI) adjusts a threshold online (Gibbs & Candès, 2021); the companion paper bounds an audited ACI threshold in a cache (Xin & Abouelseoud, 2026b, Theorem 1), whose full-feedback case we use in §6.3.

## 4. Adversarial Queries

### 4.1 Red-teaming

`deepseek-chat` generated triples (query_a, query_b, answer_b) on five axes (negation, action-verb swap, direction reversal, named-entity swap, quantity swap), with answer_b correct for query_b and wrong for query_a. Pairs were kept if their `all-MiniLM-L6-v2` similarity is at least τ_low = 0.80; four rounds of 20 per axis were pooled (306 of 400), because single rounds swung between 58.2% and 85.2% false accepts. 136 of the 306 reach τ_high (66 of 76 direction reversals, 59 of 79 negations) and would be direct hits under default thresholds, so we score the verifier as if every hit were verified (Xin & Abouelseoud, 2026b, §7). The rates below therefore describe the verifier under forced verification, not the end-to-end false-accept rate of a deployed pipeline: on the 170 gray-zone pairs the off-the-shelf verifier accepts 80.0%, and with the direct hits 88.9% of all 306 pairs are reused. Both LmArena verifiers scored (query_a, answer_b), with 95% bootstrap intervals:

| Axis | Pairs | Off-the-shelf false accepts | Fine-tuned false accepts |
|---|---|---|---|
| Negation | 79 | 96.2% | 98.7% |
| Quantity swap | 80 | 96.2% | 90.0% |
| Direction reversal | 76 | 86.8% | 92.1% |
| Named-entity swap | 39 | 48.7% | 66.7% |
| Action-verb swap | 32 | 59.4% | 68.8% |
| **Total** | **306** | **84.0%** [79.7, 87.9] | **87.6%** [83.7, 91.2] |

The errors are confident ("can I use this gift card on sale items" against its negation scored 11.32, threshold 0), and natural fine-tuning teaches the stream's noise, not robustness: without a threshold the two models separate correct from wrong edits at AUC 0.58 and 0.60 (§4.3).

### 4.2 False accepts alone mislead: two shortcuts

We first judged repairs by false accepts. Each repair adds 223 separately generated triples, each as a wrong pair (query_a, answer_b) and a right pair (query_b, answer_b): 446 rows beside 11,271 natural ones (3.8% of the mix). We tried *targeted data* alone, targeted data plus a *word-level diff* of the cached query ("removed: pause; added: cancel"), and an *NLI starting point* with the same data. At the default threshold false accepts fall from 84.0% to 53.6%, to 12.4% with the diff, and to 3.6–15.7% with NLI and the diff on three streams, with LmArena natural AUC at 0.86–0.88.

**Shortcut 1: "any change, reject".** In the right pair the new query equals the cached one, so its diff is always "identical". On 277 meaning-preserving paraphrases of query_b (generated and checked by `deepseek-chat`), the six diff models reject 14–91% (LmArena 52% and 29% for ranker and NLI, Quora 64% and 91%, SearchQueries 40% and 14%), against 5% for natural fine-tuning; all six fail the matched test below (AUC 0.56–0.67).

**Shortcut 2: "large change, accept".** Using paraphrases as right pairs creates the opposite shortcut: they change a median of 12 words, adversarial queries 2, so edit size alone separates the classes at AUC 0.995, and the retrained diff models reject 40–69% of exact repeats. Natural traffic barely carries this signal (edit-size AUC 0.61 LmArena, 0.51 Quora), so correct test edits must be as small, and of the same kind, as the adversarial ones.

### 4.3 A matched test

**Construction.** For each test triple, `deepseek-chat` made a minimal meaning-preserving edit of query_b along the adversarial axis: a number written differently (12 → twelve), the entity named differently, the negation rephrased (don't → do not), an exact verb synonym (pause → suspend), or a reordered direction phrase. The test and the 223 training triples came from the same five per-axis generation instructions in separate runs, so this is a prompt-family-matched test: it does not show transfer to unseen edit types or templates (overlap is checked below). Edits were kept if they change 1–4 tokens, keep similarity ≥ 0.80, and both `deepseek-chat` and `gpt-4o-mini` judge the answer unchanged: 253 of 306 (direction 41 of 76). Against the 306 negatives, edit size gives AUC 0.55 and a rule flagging digits, negation words or non-initial capitals 0.51 (0.67 on synonym-only edits, which is why edits follow the axis); similarity to the cached query gives 0.684, the baseline $B^*$. For a verifier score $s$, correct edits $\mathcal{P}$ and adversarial pairs $\mathcal{N}$, the matched AUC is

$$\mathrm{AUC} = \Pr\big[s(p) > s(n)\big] + \tfrac{1}{2}\Pr\big[s(p) = s(n)\big], \qquad p \sim \mathcal{P},\ n \sim \mathcal{N}.$$

The decision rule was fixed before generation: a model passes if $\mathrm{AUC} \ge 0.70$ and $\mathrm{AUC} - B^* \ge 0.10$ with the lower end of the 99% triple-level bootstrap interval of $\mathrm{AUC} - B^*$ above 0.

| Verifier (LmArena unless stated) | AUC | AUC − $B^*$ [99% CI] | Pass | FA at 10% FR |
|--------------------------------------|---------|------------------------------|-------|--------------|
| Off-the-shelf ranker | 0.583 | −0.101 [−0.143, −0.057] | no | 87.7% |
| Natural fine-tune | 0.602 | −0.083 [−0.127, −0.037] | no | 83.5% |
| Ranker + targeted data | 0.709 | +0.025 [−0.021, +0.067] | no | 77.1% |
| Ranker + targeted data + diff | 0.585 | −0.099 [−0.149, −0.045] | no | 83.5% |
| **NLI + targeted data** | **0.859** | **+0.174** [+0.131, +0.218] | yes | **40.8%** |
| NLI + targeted data + diff | 0.620 | −0.064 [−0.117, −0.015] | no | 85.7% |
| **NLI + targeted data, Quora** | **0.835** | **+0.150** [+0.105, +0.194] | yes | 44.0% |
| **NLI + targeted data, SearchQueries** | **0.823** | **+0.139** [+0.091, +0.184] | yes | 44.7% |

*All rows are scored on the same 306 triples, so $B^*$ = 0.684 is shared; the stream names the training data. FA at 10% FR: false accepts when 10% of the correct edits are rejected. Cross-fitted over random halves of the triples (2,000 splits; realized false rejects 10.6–10.7%). With paraphrase positives, NLI + targeted data reaches AUC 0.82–0.83 (FA at 10% FR 49–51%), 0.73–0.74 with the diff.*

- **The diff hurts** in all eight comparisons (two streams × two bases × two training variants), by 0.05–0.24, every interval below zero (SearchQueries agrees).
- **Targeted data alone does not beat similarity.** The ranker's drop to 53.6% false accepts is mostly a threshold shift: its rejections of correct edits rise from 13.4% to 24.5%.
- **Only the NLI-pretrained configuration passes**, on all three streams and also with paraphrase training (LmArena, Quora), with natural AUC matching the ranker's (0.880 vs 0.875 LmArena, 0.739 vs 0.738 Quora, 0.639 vs 0.653 SearchQueries). Across the eight NLI-versus-ranker comparisons (LmArena and Quora training × with or without the diff × original or paraphrase positives; SearchQueries has no paraphrase arm, and with the diff there NLI is 0.02 lower), NLI is higher in all eight: by 0.07–0.15 in six, and by +0.03 in the two original-training diff arms; the 95% triple-level paired bootstrap interval is above zero in all but the Quora diff arm (table below). It also differs in architecture and size (about 81M vs 23M parameters), so objective and capacity are not separated.
- **By axis** (LmArena NLI): quantity 0.95, negation 0.94, action 0.89, entity 0.71, direction **0.57** [0.50, 0.65]; no model exceeds 0.57 on direction.
- **Overlap and trivial edits.** The training triples were generated separately, but 58 test triples have a query near-identical (cosine ≥ 0.90) to a training query; dropping them moves every margin over $B^*$ by at most 0.01. 60 negation edits only change case (NOT → not); dropping them lowers $B^*$ to 0.59 and raises the NLI margins to +0.20–0.24, but NLI's negation AUC falls from 0.94 to 0.83.
- **Gray zone only** (82 correct edits, 170 adversarial pairs, 10 directions): similarity 0.641, NLI + targeted data 0.78–0.87, NLI with diff 0.59–0.78, rankers 0.45–0.66: same ordering, small samples.
- **Still not safe.** At 10% false rejects the best models accept 41–51% of adversarial pairs.

| Training stream, positives | NLI − ranker, no diff | NLI − ranker, diff |
|---|---|---|
| LmArena, original | +0.150 [+0.117, +0.177] | +0.035 [+0.001, +0.067] |
| Quora, original | +0.105 [+0.075, +0.136] | +0.031 [−0.003, +0.068] |
| LmArena, paraphrase | +0.129 [+0.099, +0.157] | +0.103 [+0.074, +0.132] |
| Quora, paraphrase | +0.104 [+0.073, +0.136] | +0.069 [+0.033, +0.105] |

*Matched AUC of NLI minus ranker with the same data, 95% triple-level paired bootstrap intervals (2,000 resamples); the pass rule uses 99% intervals.*

## 5. Uncertainty Signals

### 5.1 Does the score's margin tell when to defer?

Deferring a band around the threshold θ to an LLM judge trivially helps if the judge is perfect; the question is whether the margin $|s - \theta|$ locates the verifier's errors well enough to pay for a judge call. We tested the raw margin and an isotonic-calibrated distance $|p - 0.5|$ for the off-the-shelf verifier on three streams and the fine-tuned one on LmArena and SearchQueries, against random and oracle abstention. The judge (`deepseek-chat`, 160 stratified gray-zone pairs per stream) had false-accept / over-rejection rates of 0.075 / 0.600 (LmArena), 0.000 / 0.975 (Quora) and 0.125 / 0.625 (SearchQueries), uniform across the margin. Two criteria were preregistered. P1 compares the area $A$ under the error-versus-abstention curve with random and oracle abstention; P2 compares cost against **no abstention at the cost-optimal single threshold**, since changing the threshold is free:

$$\kappa = \frac{A_{\mathrm{signal}} - A_{\mathrm{random}}}{A_{\mathrm{oracle}} - A_{\mathrm{random}}}, \qquad \mathrm{cost} = r\cdot\mathrm{error} + (1 - \mathrm{hit}) + c_j\cdot\mathrm{judge\ calls},$$

with $r \in \{0.5, \dots, 50\}$ and $c_j \in \{0.3, 0.7\}$.

- *Structure is narrow and fragile.* κ is non-trivial only for Quora's and SearchQueries' calibrated signal (0.452, 0.286) and LmArena fine-tuned (0.28–0.30), turns negative at τ_low = 0.86 and 0.92, and fine-tuning removes it on SearchQueries (0.286 → 0.008). Abstaining on 10% of LmArena's gray zone lowers error from 6.32% to 6.23% (random: 6.29%).
- *It never pays.* Over 5 conditions × 7 values of $r$ × 2 of $c_j$, the cost-optimal abstention rate for both signals is 0 in most cells and always 0 at $c_j = 0.7$; the few wins abstain on ~70% or save under 0.002. Ensemble and conformal-nonconformity signals were not tested.
- *Labels.* A language model reread the judge–benchmark disagreements: Quora's 79 are a framing artifact (a question judged as an answer); on SearchQueries the benchmark was wrong in 19 of 54 and the judge in 16; on LmArena (77, full text) 36% and 48%. Neither label source is reliable, and P2 does not depend on this.

### 5.2 When does time-ordered CRC fail, and can a per-request gate save it?

Conformal risk control (CRC) holds α under random splits but overshoots under chronological splits on Quora and SearchQueries (Xin & Abouelseoud, 2026b, §4). The overshoot is stable (all 28 cells of 7 split points × 4 α levels; reversed by reversing the split; Quora block-bootstrap interval [+0.15, +0.37] at α = 5%) but has two different causes.
- *Quora: an annotation artifact.* Gray-zone error rises along the stream (0.454 → 0.677). On 800 relabelled pairs it rises by +0.16 under the QQP labels but only +0.01 under a judge, and the score distribution does not move. Quora's order is the order of first appearance in the QQP file, so the gradient is a labelling batch effect.
- *SearchQueries: covariate shift.* Base error is flat (~0.51), but scores and similarity drift up (5.57 → 6.04; 0.882 → 0.907), so more pairs clear a fixed threshold.

On SearchQueries, calibrating on the first 30% of the stream, we compared a fixed CRC threshold, a global margin, periodic recalibration, weighted conformal with a plug-in density ratio on (score, similarity), the odds of a logistic classifier on equal-size calibration and recent samples, refitted on rolling windows and normalized to mean one (an estimated ratio, so the exact guarantee of Tibshirani et al. does not carry over), and a per-request gate that declines to certify when that ratio is high. The ratio has no tail (median 1.06–1.10, maximum 2.5–3.2) and its mean is *lower* for certified errors than for correct reuses (1.20 vs 1.28): the estimated ratio does not single out errors. At α = 5% the fixed threshold reaches 6.3% risk at 16.9% certified, the global margin 4.4% / 12.3%, periodic recalibration 4.6% / 13.0%, weighted conformal 5.9% (above α; its weights keep an effective sample size of at least 86% of the calibration set, so it barely moves the threshold); the gate's best setting reduces to the global margin (with a 50/50 split it is dominated: 4.3% / 11.9%), and all lie on one trade-off line. Periodic recalibration with a drift alarm handles diffuse score drift; a per-request gate adds nothing.

## 6. The Signal the Gate Discards

### 6.1 Joint decisions help when the verifier is weak

The gray-zone gate discards the similarity that admitted a request. A rule on the verifier score alone is nested in rules on both signals, though a fitted model need not realize this in finite samples. We replaced the verifier score $s$ by a logistic score on standardized similarity and verifier score, $s_{\mathrm{joint}} = \sigma(\beta_0 + \beta_1\,\widetilde{\mathrm{sim}} + \beta_2\,\tilde{s})$, fitted on the calibration half under honest calibration, after reproducing the published LmArena fine-tuned operating point exactly.

| Stream, verifier | Hit-rate gain at matched error | 95% CI |
|---|---|---|
| LmArena, off-the-shelf | −1.05pp | [−1.74, −0.54] |
| LmArena, fine-tuned | −0.09pp | [−0.17, +0.03] |
| Quora, off-the-shelf | +0.56pp | [+0.26, +0.64] |
| SearchQueries, off-the-shelf | +1.69pp | [+1.48, +1.85] |
| SearchQueries, fine-tuned | +0.17pp | [+0.10, +0.28] |

**Dose-response.** On LmArena, with similarity, labels and splits fixed, Gaussian noise on the off-the-shelf score (σ from 0 to 3 calibration-score SDs, seven levels, 30 independent draws each) lowers its AUC on the test half from 0.739 (0.72 on the whole gray zone, §2) to 0.576, and the joint gain moves from −1.05pp to +1.98pp (SD over draws 0.62pp). It crosses zero between AUC 0.67 (positive in 17% of draws) and 0.63 (90%), where Quora (0.631) and SearchQueries (0.598) sit. Only the verifier changes in this intervention, so weakening it raises the value of the discarded similarity signal; weakness from capacity, shift or label noise may behave differently. No calibration-time test predicted the held-out sign: the Wald test on the similarity coefficient (p ≈ 0 everywhere), a single internal split (2 of 5 wrong, both harmful), forward-chained cross-validation (right in 3 of 5) and recency weighting all failed.

### 6.2 Cascades: a gain that cannot be measured statically

In a two-candidate cascade (Xin & Abouelseoud, 2026) the second candidate is consulted when the first is rejected. The joint rule there first gave +21.13pp on LmArena, but the requests reaching the second candidate (8.6% of traffic) have a correct rate that climbs from 0% to 83% across deciles of these requests (513–514 each; first 0/513, 95% CI 0–0.7%; last 427/514, 80–86%) as the cache fills (trend test $\chi^2_1$ = 2,444); meanwhile the share of first candidates rejected falls from 61% in the first tenth of the stream to 20–24%. Forward chaining cut the gain to +13.38pp, with folds (+1.6, +8.9, +20.5, +22.6pp) tracking the climb, and a stream-position covariate raised it to +17.42pp; no fit-then-freeze protocol pins it down. SearchQueries (+6.8 to +8.9pp) and Quora (+1 to +1.5pp) were stable. An intervention (labels only, first candidate rejected by an oracle) shows a cache-state-dependent selection shift, not an ordering effect: shuffling the stream leaves the climb unchanged, a fixed 20,000-entry cache removes it, and late requests given a 1,000-entry cache fall to early-stream rates. The oracle fixes the first-stage rule, so drift in the verifier's rejections cannot explain the climb. What changes is the population reaching the second candidate, P(correct | second candidate consulted, cache state), not the verifier: which requests get there, and how often their candidate is right, depend on what the cache holds. As in §5.2, static calibration assumes the calibration window's ranking and base rate persist.

### 6.3 Online thresholds

An ACI-style threshold

$$\theta_{t+1} = \theta_t + \gamma\,(\mathrm{err}_t - \alpha), \qquad \mathrm{err}_t = \mathbb{1}\{\text{request } t \text{ is accepted and the reuse is wrong}\}, \tag{1}$$

with α = 5%, run after the same warm-up as a frozen threshold: $\theta_0$ is the frozen threshold, γ is 0.05 × the warm-up SD of the decision score (0.006–0.24), θ is updated after every request with its label, and it is not projected. We compare both at two matched targets. *Per request*: the frozen threshold is the most permissive warm-up threshold with per-request risk ≤ α, and ACI uses (1). *Among accepted hits*: the frozen threshold has warm-up error among accepted hits ≤ α, and ACI uses $\theta_{t+1} = \theta_t + \gamma(\mathrm{err}_t - \alpha\,\mathrm{acc}_t)$, $\mathrm{acc}_t$ marking acceptance; its bound is (3) below. Per-request target:

| Cascade condition | Frozen: hit / error / among hits | ACI: hit / error / among hits |
|---|---|---|
| LmArena, verifier score | 26.32% / 6.88% / 26.1% | 22.89% / 4.80% / 21.0% |
| LmArena, joint score | 68.58% / 9.47% / 13.8% | 59.60% / 6.42% / 10.8% |
| SearchQueries, verifier score | 7.97% / 4.23% / 53.1% | 9.41% / 4.99% / 53.0% |
| SearchQueries, joint score | 22.16% / 8.65% / 39.0% | 14.40% / 5.06% / 35.2% |

The frozen threshold overshoots α by 1.4–1.9× in three of four conditions, the selection shift of §6.2. ACI lands at 4.8–5.1% in three and 6.4% in one, and where the frozen threshold overshoots it accepts fewer requests: it buys the target, not hits. At the accepted-hit target neither comes close (wrong/accepted, 95% Wilson interval; SQ = SearchQueries):

| Condition | Frozen hit / error | Frozen among hits | ACI hit / error | ACI among hits |
|-------------------|-------------------|------------------------|-----------------|------------------------|
| LmArena score | 2.53% / 0.28% | 11.1% [7, 18] (13/117) | 1.93% / 0.26% | 13.5% [8, 22] (12/89) |
| LmArena joint | 10.77% / 1.33% | 12.3% [9, 16] (41/332) | 3.05% / 0.36% | 11.7% [7, 20] (11/94) |
| SQ score | 0.11% / 0.05% | 50.0% [34, 66] (17/34) | 0.03% / 0.01% | 37.5% [14, 69] (3/8) |
| SQ joint | 0.10% / 0.03% | 32.3% [19, 50] (10/31) | 0.01% / 0.01% | 66.7% [21, 94] (2/3) |

Every interval lies above 5%. ACI shrinks acceptance to 0.01–3% of requests, where the counts are too small to pin the rate down. Applied to the SearchQueries CRC overshoot (50/50 split), where both methods target per-request risk, ACI brings it to α (0.0623 → 0.0500 at α = 5%), though 4–7 of 10 windows still exceed it and hits fall from 16.4% to 13.4%; it equally "corrects" Quora's label artifact, as it tracks observed labels, not true risk. On comcastcares (1,106 held-out rows) it showed no clear gain at three α levels or over a 100× step-size range.

With full feedback, summing (1) over any window of $W$ requests telescopes:

$$\theta_{t+W} - \theta_t = \gamma \sum_{u=t}^{t+W-1} (\mathrm{err}_u - \alpha) \quad\Longrightarrow\quad \Big|\frac{1}{W}\sum_{u=t}^{t+W-1} \mathrm{err}_u - \alpha\Big| \le \frac{\theta_{\max} - \theta_{\min}}{W\gamma}, \tag{2}$$

the full-feedback case of Xin & Abouelseoud (2026b, Theorem 1). This is a pathwise bound: $[\theta_{\min}, \theta_{\max}]$ must contain $\theta_t$ throughout. Our runs are unprojected and use the observed range, so (2) holds after the fact, is two-sided, and says nothing about $\Pr(\mathrm{err}_{t+1} = 1 \mid \text{past})$. It is loose here: 0.029 on SearchQueries ($W$ = 4,314) and 0.18 on Quora ($W$ = 852), against α = 0.05; a pre-specified guarantee needs $\theta_t$ confined to a fixed interval, e.g. by projection (not analysed here). Feedback in the replays is immediate and complete; in production it is delayed and partial, the one-sided setting Xin & Abouelseoud (2026b) analyse. Since the left side of (2) never exceeds $\max(\alpha, 1-\alpha)$, the bound is non-trivial only for $W > W^* = (\theta_{\max} - \theta_{\min}) / (\gamma \max(\alpha, 1-\alpha))$, about 130–161 observations here; a ±0.01 bound needs $W \ge 100\,(\theta_{\max} - \theta_{\min})/\gamma$. Observed deviations stay one to two orders of magnitude below the bound (Figure 1). For the accepted-hit update the same sum gives, over windows with $N_{\mathrm{acc}} = \sum_u \mathrm{acc}_u \ge 1$,

$$\Big|\frac{\sum_u \mathrm{err}_u}{N_{\mathrm{acc}}} - \alpha\Big| \le \frac{\theta_{\max} - \theta_{\min}}{N_{\mathrm{acc}}\,\gamma}, \tag{3}$$

with acceptances, not requests, in the denominator: when ACI drives acceptance toward zero, (3) is vacuous. Like (2), it bounds a realized ratio and gives no guarantee on future accepted hits.

![Bound (2) on the window deviation, capped at max(α, 1 − α), against ACI's observed mean deviation over non-overlapping windows (α = 0.05; zero deviations omitted).](figs/aci_window_bound.pdf)

## 7. Discussion

Natural accuracy and minimal-pair robustness are different capabilities: fine-tuning raised LmArena AUC from 0.72 to 0.88 but minimal-pair AUC only to 0.60, and what helped was NLI pretraining with targeted data; targeted data alone did not beat similarity, and the diff hurt in every arm (confounds in §8). Robustness tests must score false rejects, not only false accepts, with correct cases as small as the adversarial ones. Across §5 and §6, per-request uncertainty and conformal gates add little over a cost-tuned threshold, scheduled recalibration and a drift alarm; with full feedback an online threshold brings per-request risk near target at a hit-rate cost, with no prospective guarantee. The weak point is static calibration. Quora's labels mark question equivalence, not answer correctness, so its rates describe matching rather than served answers. Verification is a state-dependent decision under selection, not a fixed classification.

## 8. Limitations

- Adversarial pairs and matched edits are LLM-generated and checked by two models, not humans; direction has only 41 matched edits and the gray-zone subset is small.
- The NLI comparison changes objective, architecture and capacity together, and NLI was tested only with targeted data.
- Matched-test operating points are cross-fitted on the test triples, for comparison only.
- One judge model relabels several experiments; case audits used a language model.
- Only one real stream (comcastcares) has timestamps; all results are trace replays on the datasets named, with immediate and complete feedback in the online experiments.

## 9. Conclusion

Verifiers that look good on natural traffic fail on minimal pairs; on equally small correct edits, a diff of the cached query hurts, and NLI with targeted data helps but still accepts 41–51% of adversarial pairs. Margin-based deferral and per-request gates add nothing over a cost-tuned threshold with recalibration. The discarded similarity helps when the verifier is weak, and a cache-state-dependent selection shift breaks static thresholds; with full feedback, online thresholds stay near a per-request target, not an accepted-hit one.

## Competing Interests

Chengyou Xin develops and operates CacheVerifier (https://www.cacheverifier.com), a commercial hosted verification service for semantic caches. No experiment here uses it.

## References

- Axelbrooke, S. (2017). Customer Support on Twitter. Kaggle dataset.
- Chow, C. K. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory*, 16(1), 41–46.
- Cortes, C., DeSalvo, G., & Mohri, M. (2016). Learning with rejection. *ALT 2016*, 67–82.
- El-Yaniv, R., & Wiener, Y. (2010). On the foundations of noise-free selective classification. *Journal of Machine Learning Research*, 11, 1605–1641.
- Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *NeurIPS 2017*. arXiv:1705.08500.
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS 2021*. arXiv:2106.00170.
- Iyer, S., Dandekar, N., & Csernai, K. (2017). First Quora dataset release: Question pairs. Quora data release.
- Mozannar, H., & Sontag, D. (2020). Consistent estimators for learning to defer to an expert. *ICML 2020*. arXiv:2006.01862.
- Pan, S., Tian, Z., Chen, W., Chen, Z., & Li, D. (2026). Beyond query similarity: Safety-conditioned cache routing for LLM response reuse. arXiv:2611.10418.
- Schroeder, L. G., Desai, A., Cuadron, A., Chu, K., Liu, S., Zhao, M., Krusche, S., Kemper, A., Zaharia, M., & Gonzalez, J. E. (2026). vCache: Verified semantic prompt caching. *ICLR 2026*. arXiv:2502.03771.
- Szabadváry, J. H., Löfström, T., Johansson, U., Sönströd, C., Ahlberg, E., & Carlsson, L. (2025). Classification with reject option: Distribution-free error guarantees via conformal prediction. *Machine Learning with Applications*, 20. arXiv:2506.21802.
- Tibshirani, R. J., Foygel Barber, R., Candès, E. J., & Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS 2019*. arXiv:1904.06019.
- Xin, C., & Abouelseoud, M. A. M. A. (2026). Synchronous verified semantic caching: An empirical study. arXiv:2611.40702.
- Xin, C., & Abouelseoud, M. A. M. A. (2026b). Risk control for semantic caches under self-selection and one-sided feedback. Submitted to arXiv; Zenodo, https://doi.org/10.5281/zenodo.25803997.
- Zhang, Y., Baldridge, J., & He, L. (2019). PAWS: Paraphrase adversaries from word scrambling. *NAACL 2019*. arXiv:1904.01130.
