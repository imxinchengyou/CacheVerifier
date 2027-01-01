# Risk Control for Semantic Caches under Self-Selection and One-Sided Feedback

Chengyou Xin (LoopDot AI Research) · Maryam Aly Mohamed Aly Abouelseoud (Alexandria University)

*2027-01-01.*

Code and experimental artifacts: https://github.com/imxinchengyou/CacheVerifier

## Abstract

A semantic cache that verifies borderline hits can be given a risk budget: the per-request probability of serving a wrong answer should not exceed α. Conformal risk control (CRC) gives this guarantee in finite samples under exchangeability, which deployment breaks. We measure the breaks on three benchmark and two real customer-support streams.
(1) **Time order.** CRC holds α under random splits with little loss of utility. Deployed forward in time, it holds on the support streams but overshoots one benchmark by up to 80%, an annotation artifact.
(2) **Decisions shape the cache.** If the cache is written only on misses, the gate's approvals decide what later requests can match. On the most redundant stream this triples risk, and online recalibration removes only part of it.
(3) **One-sided feedback.** Only rejected requests get free labels. Recalibrating on them alone drives risk to 4.8–13.9× α while the hit rate rises. A random audit of approvals restores α: at 5% for 0.07–0.46% extra LLM calls, at 1–2% mostly by falling back to rejection (0.37–0.89× full-label reuse). Training the verifier on reject-side labels is harmless.
(4) **Coverage.** Unverified direct hits cause 2–7× more wrong replies per request than the certified gray zone. Verifying every hit restores a per-request guarantee for about 2.5 extra verifier calls per 100 requests.
(5) **Online bound.** For an audited ACI-type threshold we prove a time-uniform high-probability bound that needs no distributional assumption and covers self-selection. Its rate matches the order of related lower bounds, but at our scale it is too wide to use. A concurrent budget-gated cache (Wang et al., 2026) has a stronger, prefix-wise guarantee; in our loop it holds α but reuses 0.23–1.21× as much as audited CRC.
All guarantees are relative to the label source; we give the transfer to true correctness.

## 1. Introduction

A deployer who adds verification to a semantic cache eventually asks: *can you guarantee that at most 1% of served answers are wrong?* A threshold tuned on held-out data answers a different question, namely what the error was on that data.

CRC (Angelopoulos et al., 2024) answers the deployer's question: choose the verifier threshold from a calibration set so that expected risk on a new request is at most α, exactly, at any sample size. The guarantee assumes that calibration and future requests are exchangeable. A cache violates this in three ways specific to caching: traffic drifts, so calibration data come from the past; the cache is written by its own decisions, so what it holds tomorrow depends on what the gate approved today; and feedback is one-sided, since only rejected requests, which call the LLM anyway, yield a label (§2).

This paper measures how much each violation costs and what repairs it. The contributions are:

- **C1.** Offline guarantees: CRC and its high-probability variant (Learn-then-Test) on three benchmark streams and two time-stamped support streams, under random and temporal splits (§4).
- **C2.** A closed-loop test of self-selection, which standard benchmark harnesses cannot exhibit, with a dose-response over three streams and a mechanism audit (§5).
- **C3.** Under one-sided feedback, recalibrating on reject-side labels ratchets the threshold loose while the hit rate rises, so the failure looks like an improvement. Randomly audited approvals with inverse weights, the known remedy for selective observation (Bai et al., 2026), repair it inside the closed loop; at low audit rates mainly through the finite-sample correction, at a large cost in reuse. The same selection is harmless for training the verifier (§6).
- **C4.** The unverified direct-hit zone dominates per-request error. One threshold over all hits closes the gap (§7).
- **C5.** A time-uniform high-probability bound for an audited ACI-type threshold under adversarial, self-selected streams. AstralCache (Wang et al., 2026), posted concurrently, already proves a prefix-wise bound for a budget-gated cache, so our contribution is narrower: the analysis of a tracking update, its relation to label-efficient prediction and betting, a closed-loop comparison with AstralCache's rule, and an example ruling out a pathwise $O(1/T)$ bound under inverse weighting (§8, Appendix C).

This paper builds on the setting, datasets and verifiers of Xin & Abouelseoud (2026), hereafter *the core paper*, and restates only what is needed.

## 2. Setting

**Gray-zone gating.** A request $q$ retrieves its nearest cached entry with embedding similarity $s$.
- If $s \ge \tau_{high}$ (0.97), the cached answer is served directly (a *direct hit*).
- If $s < \tau_{low}$ (0.80), the request is a miss.
- Otherwise the request is in the *gray zone*: a cross-encoder verifier scores the pair, and the cached answer is served if the score exceeds a threshold λ.

**Risk.** With $w = 1$ if the cached answer is wrong for $q$, the controlled quantity is the marginal risk

$$R(\lambda) = P(w = 1 \wedge \mathrm{served}_\lambda),$$

per gray-zone request (§4–§6) or per request (§7). This is not a false discovery rate: the denominator is all requests, not approvals. The accept rule must be strict ($\mathrm{score} > \lambda$) for $R$ to be right-continuous, as CRC requires.

**Feedback.** A rejected request calls the LLM; the fresh and cached answers can be compared, so $w$ is observed at no extra cost, and no error is served. An approved request serves the cached answer, and $w$ is unobserved. An *audit* turns an approval into a forced miss with known probability $p$: the fresh answer is served, $w$ is observed, and no error is served. This is label-efficient prediction (Cesa-Bianchi et al., 2005) in which one action reveals the label for free, the mirror image of apple tasting (Helmbold et al., 2000), where the label comes from accepting.

**Guarantees used.**

| Method | Statement | Assumption |
|------------------|---------------------|------------------|
| CRC (Angelopoulos et al., 2024) | $\mathrm{E}[R(\hat\lambda)] \le \alpha$ | Exchangeable calibration and test |
| Learn-then-Test (Angelopoulos et al., 2021) | $P(R(\hat\lambda) \le \alpha) \ge 1 - \delta$ | Same |
| Audited ACI (§8) | Long-run average risk $\le \alpha + O(\sqrt{\alpha/(pT)})$, w.h.p., uniformly in $T$ | None on $(s, w)$; audit coin independent |

**Data.**

| Stream | Requests | Labels |
|------------------------|---------|-----------------|
| SemCacheLMArena (Schroeder et al., 2026) | 60,000 | Benchmark equivalence classes |
| SemCacheSearchQueries (Schroeder et al., 2026; corrected) | 150,000 | Benchmark equivalence classes |
| Quora Question Pairs (Iyer et al., 2017) | ≈60,000 | QQP duplicate labels |
| AmazonHelp (Kaggle "Customer Support on Twitter"; Axelbrooke, 2017) | 60,000 | DeepSeek judge |
| comcastcares (same corpus) | 30,180 | DeepSeek judge |

- The support streams have real timestamps and are replayed in order. Their labels ask whether the cached reply could be sent unchanged (YES = correct). A second label version uses the judge with thinking enabled.
- The verifier is the off-the-shelf cross-encoder `ms-marco-MiniLM-L6-v2` on the benchmarks (the core paper's Group D). On the support streams it is the same model fine-tuned on an initial segment of each stream; only later pairs are evaluated (Xin, 2026b, `ENTERPRISE_COMPARISON.md`).

## 3. Related Work

**Verified semantic caching.** vCache (Schroeder et al., 2026) learns a threshold per cache entry to meet a user-specified error rate, using a parametric model of correctness given similarity; its verification is asynchronous and informs only future decisions. Krites (Singh et al., 2026) promotes entries to a static tier with an asynchronous LLM judge. SafeCache (Pan et al., 2026) routes among reuse, verify and regenerate using condition sets; its authors describe its α as an empirical operating target, not a distribution-free guarantee. The core paper compares synchronous gating with static thresholds and with a port of vCache's policy.

AstralCache (Wang et al., 2026), posted concurrently with this draft, is the closest prior work to Sections 6 and 8. It selects among cached candidates and gates admission on an error budget. With all rejections verified and each admission audited with probability ε, it proves $\Pr(\forall t: F_t \le B_t \le \delta t) \ge 1-\alpha_{ctl}$, where $F_t$ counts served erroneous reuses among all $t$ processed requests and $\delta$ is an error budget (in Theorem 1 below, δ is instead a failure probability). The proof needs only fresh audit coins. Its experiments use ε = 0.1 on vCache's benchmarks, among others, with the benchmarks' own correctness labels and no model of label error. Of the conditions studied here it shares only one-sided feedback with audits; it studies neither offline CRC nor self-selection nor what a label-relative guarantee means.

**Risk control.** CRC (Angelopoulos et al., 2024) and Learn-then-Test (Angelopoulos et al., 2021) give offline guarantees. Adaptive conformal inference (ACI; Gibbs & Candès, 2021) gives long-run guarantees for arbitrary sequences under full feedback. Anytime-valid variants of CRC exist (Hultberg et al., 2026), and conformal guarantees have been applied to cache eviction for agentic inference (Luo et al., 2027).

**Partial feedback.** Zhao et al. (2025; I-ACI) and Wang et al. (2025; IM-OCP) run online conformal updates with intermittent, inverse-propensity-weighted labels; IM-OCP's guarantee is in expectation. Lee et al. (2026; ExAUL) control a conditional FDR when feedback arrives only on answering. Qiao et al. (2026, Thm 5.1, 5.4) prove a high-probability coverage bound for inverse-propensity online conformal prediction at a fixed horizon, of order $\sqrt{\log(K/\delta)/(T\pi_{min})}$, with a matching lower bound in expectation. Bai et al. (2026) control the risk of predictive sets when outcomes are observed only after an alert or a randomized audit of silent periods; they show that alert-side labels alone do not identify the risk and bound the inverse-weighted risk with a time-uniform martingale-mixture inequality. Section 6 is the closed-loop counterpart in a cache, where the same identification failure appears as a ratchet that the hit rate disguises. Betting-based methods give anytime-valid risk control with sparse labels: A-RCPS (Xu et al., 2024) with an active labelling policy under a label budget and a variance-reducing predictor, and CSA (Khosravi & Huo, 2026) with one e-process per candidate threshold, a verifier run on acted or randomly sampled rounds, and a closed-loop policy. Einbinder et al. (2024) use prediction-powered inference on unlabelled data to make offline risk control less conservative.

Our setting differs in three ways: labels on one side are free and the cache is written by its own decisions; an audit removes the risk of that round; and the target is marginal risk, not coverage or FDR. Our bound is uniform in time, as are the betting-based guarantees and AstralCache's. We analyse an ACI-type update; in the closed loop we compare it with budget gating (§6, S6) but not with betting (§11).

**Where cache errors come from.** Under Zipf demand a single wrong cached answer can be reused hundreds of times (Allahwerdi et al., 2026). Threshold policies tuned to an error budget often leave much of it unspent (Cui et al., 2026). Benchmark equivalence labels are noisy at high similarity: an estimated 81–88% of direct hits labelled wrong are servable (core paper), which affects what any guarantee means (§9).

## 4. Offline Guarantees and Exchangeability

**Procedure.** CRC selects $\hat\lambda = \inf\{\lambda : \frac{n}{n+1}\hat R_n(\lambda) + \frac{1}{n+1} \le \alpha\}$ on $n$ calibration points, rejecting the whole gray zone if no $\lambda$ qualifies. This needs $n \ge \lceil 1/\alpha - 1 \rceil$ (199 at $\alpha = 0.5\%$), far below every calibration set used here (8,051–43,140). *Protocol R* splits each stream uniformly at random, 50/50, 200 times; *Protocol T* calibrates on the first half and tests on the second. η is utility relative to the oracle threshold on the full pool.

**Random splits (the theorem applies).**

| Stream (AUC, n_cal) | Metric | α = 5% | 2% | 1% | 0.5% |
|---|---|---|---|---|---|
| LmArena (0.720, 8,051) | Mean risk | 0.0499 | 0.0200 | 0.0100 | 0.0050 |
| | Gray-zone reuse | 68.98% | 40.67% | 21.32% | 9.87% |
| | η | 0.999 | 1.001 | 1.002 | 1.022 |
| Quora (0.631, 8,520) | Mean risk | 0.0499 | 0.0199 | 0.0100 | 0.0050 |
| | Gray-zone reuse | 10.01% | 4.34% | 2.37% | 1.21% |
| | η | 0.997 | 0.996 | 1.000 | 0.985 |
| SearchQueries (0.598, 43,140) | Mean risk | 0.0498 | 0.0199 | 0.0100 | 0.0050 |
| | Gray-zone reuse | 13.99% | 6.10% | 3.24% | 1.67% |
| | η | 0.999 | 0.997 | 0.999 | 0.997 |

*200 random splits per cell.*

- Mean risk sits on α, because CRC picks the loosest admissible threshold, so a single run exceeds α about half the time (0.435–0.525); the guarantee is on the mean. The finite-sample correction costs at most 3% of oracle utility. AUC does not order risk-constrained utility: SearchQueries has the lowest AUC but serves more than Quora at every α.
- On the support streams the same holds (300 splits; mean risk 0.0491–0.0499 at α = 5%, 0.0196–0.0203 at 2%, 0.0098–0.0104 at 1%). Learn-then-Test (one-sided Clopper–Pearson, δ = 0.1, fixed-sequence testing) exceeds α in 1.7–6.3% of splits, below δ, and costs 12–26% of gray-zone acceptances at α = 2%.

**Time order (the theorem does not apply).**

| Stream | Gray-zone error, 1st → 2nd half | Result |
|--------------|----------------|--------------------|
| LmArena | 0.409 → 0.057 | Conservative at all α |
| SearchQueries | 0.515 → 0.517 | 20–25% above α at all α |
| Quora | 0.551 → 0.656 | Above α at all α, up to 80% at α = 0.5% |
| AmazonHelp, comcastcares (2 label versions × 3 α) | — | 0.14–1.04× α; 1 of 12 above α |

- **Quora.** The overshoot is not drift. Relabelling its gray zone with an independent judge, stratified by stream position, removes the early-to-late error gradient (+0.16 under QQP labels, +0.01 under the judge; Xin, 2026a): it is a batch effect of the crowdsourced annotation.
- **SearchQueries.** The overshoot comes from a real shift in the score distribution that recalibration absorbs (Xin, 2026a).
- **Support streams.** The only streams with real timestamps: over their 2–4-week test windows a forward-deployed CRC threshold mostly stays within α.

Exchangeability is the binding assumption. Sample size is not: the limit on reuse at a given α is the verifier's discrimination.

## 5. When Decisions Shape the Cache

**A hidden convention.** Benchmark harnesses for semantic caching, including vCache's, insert every request into the cache, hit or miss. The cache's contents then never depend on the policy, and self-selection cannot occur. Production caches typically write only on a miss.

**Design.** The same stream is run under three regimes, at α = 2%:
- **baseline**: insert every request; threshold calibrated on a warm-up of 1,500 gray-zone observations, then frozen;
- **self_select**: insert on miss only, with baseline's threshold copied as a number, so write semantics is the only change;
- **self_select_recal**: insert on miss only; threshold recalibrated by CRC every 500 gray-zone observations on the latest 2,000.

Risks are compared after warm-up with an unpaired bootstrap (2,000 resamples), since the regimes' candidate sequences diverge. The baseline harness reproduces Section 4's Quora candidate count exactly (17,040).

**Results.**

| Stream | Direct hits | Cache size | self_select − baseline | recal − self_select | recal − baseline |
|--------------|--------|--------|-------------------|-------------------|-------------------|
| Quora | 3.7% | −5.1% | −0.0001 [−0.0036, +0.0034] | −0.0055 [−0.0090, −0.0021] | −0.0057 [−0.0091, −0.0023] |
| SearchQueries | 28.1% | −31.4% | **+0.0068** [+0.0050, +0.0085] | −0.0195 [−0.0211, −0.0180] | −0.0127 [−0.0142, −0.0112] |
| LmArena | 72.8% | −77.4% | **+0.0305** [+0.0274, +0.0337] | −0.0239 [−0.0270, −0.0206] | **+0.0065** [+0.0038, +0.0093] |

*Direct hits: direct-hit rate. Cache size: self_select relative to baseline. Other cells: difference in gray-zone risk with 95% bootstrap interval.*

- **Dose-response.** Harm grows with the direct-hit rate. It is undetectable on Quora, moderate on SearchQueries, and more than triples risk on LmArena.
- **Recalibration.** It removes the harm on two streams but leaves a significant residual on LmArena.
- **Partial rewriting.** Rewriting the cache on a fraction $p$ of hits reduces the LmArena residual only slowly: +0.0065 at $p = 0$, +0.0042 [+0.0013, +0.0070] at $p = 0.75$. A mitigation that keeps the write savings does not remove the harm.

**Mechanism.** For every post-warm-up false accept in self_select, we searched back for an earlier member of the same equivalence class and checked whether any such member was ever written to the cache.

| Stream | False accepts | First occurrences | "Crowded out" among the rest |
|---|---|---|---|
| LmArena | 1,098 | 58 (5.3%) | **717 / 1,040 (68.9%)** |
| SearchQueries | 3,667 | 2,081 (56.7%) | 196 / 1,586 (12.4%) |
| Quora | 432 | 353 (81.7%) | 12 / 79 (15.2%) |

- **LmArena.** The correct entry is reused so often that its paraphrases are never written. Later variants then match a topically similar but non-equivalent entry that still fools the verifier. LmArena contains large clusters of rephrased puzzle prompts, which makes this common.
- **SearchQueries.** Its harm is mostly not explained by crowding out; we leave its mechanism open.

All recalibration in this section uses labels for every gray-zone request, including approved ones. Section 6 removes that assumption.

## 6. One-Sided Feedback

### 6.1 Reject-Only Labels and Audits (S0–S3)

We keep Section 5's closed loop (write on miss, recalibrate every 500 observations) and vary only the calibration data:

- **S0:** labels for all gray-zone requests (Section 5; not available in production);
- **S1:** labels of rejected requests only (free);
- **S2:** S1 plus a random audit of approved requests at rate $p$, recalibrated by weighted CRC (Tibshirani et al., 2019; Angelopoulos et al., 2024) on the latest 2,000 labelled points. Rejected points get weight $w_i = 1$ and audited approvals $w_i = 1/p$. With $W = \sum_i w_i$, $\hat R_w(\lambda) = \sum_i w_i \mathbf{1}\{\mathrm{score}_i > \lambda,\ \text{wrong}_i\}/W$ and test weight $w^*$,

  $$\hat\lambda = \inf\Big\{\lambda : \frac{W}{W + w^*}\hat R_w(\lambda) + \frac{w^*}{W + w^*} \le \alpha\Big\}.$$

  The unseen test point gets the largest weight in the window ($w^* = 1/p$ once it contains an audit), the conservative choice. With all weights 1 this is CRC. Inverse weights make the risk estimate unbiased, but the closed loop is not exchangeable, so S2 carries no finite-sample guarantee. If no $\lambda$ qualifies, the threshold falls back to the highest score in the window, which rejects almost the whole gray zone;
- **S3:** a random holdout at rate $h$; holdout requests bypass the gate, are served fresh, and alone form the calibration set.

S0 reproduces Section 5's self_select_recal exactly. The comparisons below were preregistered.

| Calibration source | Quora | SearchQueries | LmArena |
|---|---|---|---|
| S0 all labels | 2.07% / 4.4% / 0 | 2.05% / 6.8% / 0 | 2.03% / 18.4% / 0 |
| **S1 reject-only** | **13.38%** / 25.0% / 0 | **27.73%** / 64.5% / 0 | **9.51%** / 83.0% / 0 |
| S2 audit 1% | 1.93% / 3.9% / 0.01% | 1.01% / 3.3% / 0.03% | 0.53% / 8.7% / 0.05% |
| S2 audit 2% | 0.98% / 2.0% / 0.02% | 0.78% / 2.5% / 0.04% | 0.45% / 8.3% / 0.07% |
| S2 audit 5% | 1.55% / 3.5% / 0.07% | 1.27% / 4.3% / 0.14% | 1.63% / 24.8% / 0.46% |
| S3 holdout 1% | 2.64% / 5.4% / 0.04% | 1.74% / 5.9% / 0.27% | 3.69% / 37.2% / 0.72% |
| S3 holdout 5% | 2.11% / 4.3% / 0.25% | 1.82% / 6.4% / 1.40% | 2.40% / 21.5% / 3.40% |

*Cells: gate risk / share of gray-zone requests approved / extra LLM calls per request. α = 2%. S2 rows are seed 0.*

- **Reject-only labels ratchet.** Every labelled point lies below the current threshold, so the region above it looks error-free and CRC loosens the threshold; the labelled set then shrinks and moves lower, and the next recalibration loosens it again. Risk reaches 6.7×, 13.9× and 4.8× α, worse than not recalibrating at all (self_select: 2.62%, 4.00%, 4.42%). The hit rate over all requests rises at the same time (SearchQueries 28.8% → 58.9%), so an operator would read the failure as an improvement.
- **At a 5% audit rate, audits work as intended.** Risk holds α on all three streams (1.27–1.63%) for 0.07–0.46% extra calls, almost no recalibration falls back (0–1 of 32–178), and gray-zone reuse is 0.80×, 0.63× and 1.35× that of full labels (S0).
- **At 1–2%, α holds for a different reason.** The correction term $w^*/(W + w^*)$ with $w^* = 1/p$ exceeds α unless the 2,000-point window holds at least 30 audits at 1%, or 10 at 2%, but whole runs contain only 9–55 audits. A window with an audit but too few of them falls back to the strictest threshold (21–22 of 32 recalibrations on Quora, 129–130 of 177 on SearchQueries, 27–30 of 37 on LmArena), and a window without one applies S1's reject-only rule. S2 at these rates is therefore S1's ratchet, reset to near-total rejection whenever an audit enters the window. It holds α (0.45–1.93%) at 0.37–0.89× the gray-zone reuse of full labels, a loss that the hit rate over all requests hides (LmArena 69.3% vs 70.2%) because direct hits dominate it.
- **A longer window recovers reuse but is not uniformly safe (S2$'$).** In a follow-up preregistered after this analysis, S2$'$ extends the calibration window backwards whenever it holds an audit, until the correction is at most α/2 (about 10,000 gray-zone requests at 1%, 5,000 at 2%); everything else is S2's. Over 3 seeds per cell, fallbacks drop to 1–12 per run, and at 1–2% gray-zone reuse rises 1.17–1.99× over S2 (SearchQueries 3.9% → 6.4% at 1%, LmArena 8.6% → 17.1%), 0.6–2.9 percentage points of all requests on those two streams. But on Quora at 1% the 3-seed mean risk is 2.34% (runs 1.80–2.63%), above the preregistered limit of 2.2%, so S2$'$ fails its validity criterion; one SearchQueries run at 1% also reached 2.32%. A longer window replaces the fallback with staler labels. At 5% the window is extended at most once per run, and S2$'$ matches S2.
- **Holdouts do not dominate audits.** On Quora and LmArena a holdout stays above α at every budget; on LmArena even a 5% holdout, at 7× the extra calls of a 5% audit, reaches 2.40%. On SearchQueries a holdout holds α with more gray-zone reuse than S2 (5.9–6.4% vs 2.5–4.3%), at 2–10× the extra calls. Risk comes only from approvals: an audit spends its whole budget there, a holdout much of it on requests the gate would reject.

### 6.2 Covered Alternatives: Audited ACI and Budget Gating (S4, S6)

**The algorithm Theorem 1 covers (S4).** S2 is not the algorithm analysed in Section 8, so we also ran that algorithm (S4) in the same closed loop, with the same streams, warm-up, frozen threshold and audit coins: the audited ACI update of Section 8 with $f \equiv 0$, $\gamma = 0.01$ and $\theta_{lo} = 0$, on scores normalized by the empirical CDF of the warm-up gray-zone scores, fixed afterwards, with 3 seeds per audit rate for both S2 and S4. The verdict rule was preregistered: S4 holds α if every cell's 3-seed mean risk is at most $1.1\alpha$ (2.2%).

| Stream, arm | Audit 1% | Audit 2% | Audit 5% |
|---|---|---|---|
| Quora S2 | 1.96 / 4.1 | 1.07 / 2.3 | 1.40 / 3.1 |
| Quora S4 | 1.70 (0.80–2.28) / 3.5 | 2.03 (1.97–2.05) / 4.1 | 2.04 (1.41–2.47) / 4.1 |
| SearchQueries S2 | 1.24 / 3.9 | 0.87 / 2.7 | 1.25 / 4.3 |
| SearchQueries S4 | 2.11 (1.39–2.98) / 5.6 | 1.93 (1.89–1.99) / 5.4 | 1.82 (1.80–1.84) / 5.3 |
| LmArena S2 | 0.51 / 8.6 | 0.43 / 8.3 | 1.60 / 28.0 |
| LmArena S4 | **3.02** (1.00–6.86) / 34.1 | **2.28** (1.74–3.33) / 36.6 | 2.09 (1.55–3.11) / 36.6 |
| Quora S6 | 0.96 / 2.0 | 0.97 / 2.0 | 1.14 / 2.5 (2.2–3.0) |
| SearchQueries S6 | 0.96 / 2.9 (2.6–3.2) | 1.05 / 3.3 (2.6–4.0) | 1.49 / 4.5 (4.0–4.9) |
| LmArena S6 | 0.12 / 2.0 | 0.26 / 5.5 (2.0–7.2) | 0.89 / 21.0 (10.1–28.4) |

*Cells: gate risk % (S4: range over seeds) / share of gray-zone requests approved % (S6: range over seeds). 3-seed means. α = 2%. S2 differs slightly from the table above, which shows seed 0. Per-seed results, with audit counts, are in Appendix B.*

- **S4 does not hold α at low audit rates.** On LmArena at 1% and 2% audits its mean risk exceeds 2.2%, and one run reaches 6.86% (3.4α). Theorem 1 itself is never violated in 45 S4 runs (27 above and 18 with $\gamma \in \{0.003, 0.03\}$), but over 15,000–89,000 post-warm-up gray-zone requests per run its bound is 3.0–9.7% (1.5–4.9α), so it permits these overshoots.
- **S2 is conservative.** On SearchQueries and LmArena it spends only 20–80% of α, at 1–2% audits mostly because of the fallback (§6.1). S4 approves 1.2–4.4× as many gray-zone requests in 8 of 9 cells.

**A budget-gated rule with a prefix-wise guarantee (S6).** We also ran AstralCache's admission rule (Wang et al., 2026, Eqs. 8–9) in the same loop, with the same verifier and frozen threshold as its proposal and its own constants ($\alpha_{ctl} = 0.05$, audit rate $\varepsilon = p$). A proposal is admitted only if a running upper confidence bound on served errors, built from audited errors, still fits within $\delta t$, where $\delta = \alpha$ and $t$ counts post-warm-up gray-zone requests. The rule and the verdict (valid if every 3-seed mean is at most 2.2%; worse than S2 if its approval share is at most 0.9× S2's in 6 of 9 cells) were preregistered.
- **S6 holds α everywhere** (largest cell mean 1.49%, largest run 1.62%), and its theorem event ($F_t > B_t$ for some $t$) occurred in none of 45 runs. **It is more conservative than S2**: 7 of 9 cells approve at most 0.9× as many gray-zone requests (ratio 0.23–1.21; 0.06–0.85 of S4).
- The reason is arithmetic. The certificate starts at $\log(1/\alpha_{ctl})/a$ errors, where ${a = -\tfrac12\log(1-\varepsilon) \approx p/2}$, that is about $2\log(20)/p$ (596 at 1%, 297 at 2%). This is of the order of $\delta T$ on the short streams (311 on Quora, about 360 on LmArena). Until audited errors make the certificate bind, the gate caps reuse at $\delta t$, that is 2% of gray-zone requests. Only the long SearchQueries stream and 5% audits escape the cap, and whether LmArena escapes at 2–5% depends on the seed.
- Counting $t$ over all requests, as AstralCache does, loosens the budget (LmArena at 5% audits: 37.7% approved) but no longer bounds gray-zone risk (2.26–2.62% on Quora and SearchQueries). Removing the verifier and gating every proposal on the budget alone approves no more and errs more.

The three arms show the same limit from three sides. Labels in the approved region come only from audits, so at $p \le 2\%$ a method must either act conservatively (S2, S6) or accept large deviations (S4). Only S6 is both covered by a guarantee and safe in our runs; we keep S2 as the recommendation because it reuses more at the same audit rate.

### 6.3 Verifier Training

The same selection might bias the verifier itself if it is fine-tuned online on reject-side labels. On fixed traces, we fine-tuned it in windows on four streams (3 seeds each), using (T1) reject-side labels only, or (T0-sub) the same number of random labels. With the threshold held at its oracle value, we measured the gain in hits at 2% risk, $G$. The verdict rule (stop if $\rho = G(\mathrm{T1})/G(\mathrm{T0\text{-}sub}) \ge 0.9$ on at least 4 of 5 streams) was fixed in advance.

| Stream | G(T0-sub) | G(T1) | ρ |
|---|---|---|---|
| LmArena | +0.139 | +0.144 | 1.03 |
| Quora | +0.024 | +0.021 | 0.90 |
| AmazonHelp | +0.077 | +0.072 | 0.94 |
| comcastcares | +0.045 | +0.043 | 0.96 |

The verifier only needs a roughly correct ranking. Hiding high-score labels barely moves the attainable frontier, and the number of labels matters an order of magnitude more than how they are selected (LmArena: all labels, seed 0, +0.18 vs T0-sub +0.14). SearchQueries was not completed; it cannot change the verdict. Quora passes at the boundary ($\rho = 0.9004$; the 95% interval for $G(\mathrm{T0\text{-}sub}) - G(\mathrm{T1})$ is $[-0.0001, +0.0046]$), so the conclusion rests mainly on the other three streams.

**Conclusion.** The cache's feedback structure is harmful at the threshold and harmless at the model. Free labels can train the verifier; only audited labels should set its threshold.

## 7. The Unverified Direct-Hit Zone

A gray-zone guarantee says nothing about direct hits ($s \ge 0.97$), which are served unverified.

| Wrong replies per request, test half | AmazonHelp | comcastcares |
|------------------------------|------------------|------------|
| Gray zone under CRC, α = 2%, time order | 0.14–0.19% | 0.20–0.21% |
| Direct hits, unverified | 0.41% (0.94% with the thinking-mode judge) | 0.36–0.46% |

Direct hits contribute 2–7× more errors per request than the certified gray zone. Typical cases are short follow-ups ("ok", "any update?") that match an earlier message almost verbatim but need a reply that depends on their own conversation. The direct-hit error alone (0.36–0.94% per request) exceeds the strictest per-request targets, which are therefore unreachable while direct hits bypass the verifier.

**Four policies, per-request risk.** *Gray only* is the usual setup. *Plug-in* sets the gray-zone budget to α minus the direct-hit error estimated on calibration data, with no guarantee. *Verify all* uses one CRC threshold over every candidate with $s \ge 0.80$. *Split budget* uses separate CRC thresholds for direct hits ($f\alpha$) and the gray zone ($(1-f)\alpha$), with $f$ fixed in advance.

| Policy | Random splits, risk / α | Time order, risk / α | Verifier calls per request |
|------------|--------------|--------------------|------------|
| Gray only | 1.34–4.53× | 1.45–4.72× (12/12 above) | 13.2% / 14.6% |
| Plug-in | 0.96–3.53× | 0.83–3.76× (9/12 above) | 13.2% / 14.6% |
| **Verify all** | **0.96–1.004×** | 0.96–1.46× (10/12 above) | 15.7% / 17.2% |
| Split budget | 0.60–1.004× | 0.48–1.96× | 15.7% / 17.2% |

*Ranges cover 2 streams × 2 label versions × $\alpha \in \{1\%, 0.5\%, 0.25\%\}$. Verifier calls are AmazonHelp / comcastcares.*

**Verify all** holds the per-request target on random splits in all 12 settings, for about 2.5 extra verifier calls per 100 requests. It rejects 24–63% of former direct hits and still serves 1.4–2.6% of requests at α = 0.25%, a target the gray-only and plug-in policies cannot meet. In time order it overshoots by up to 1.46×, mostly at α = 0.25%, where the calibration half holds only 9–17 errors; strict per-request targets need recalibration with audits (§6) and longer calibration windows. The verifier should be fine-tuned on direct-hit pairs as well: one trained on the gray zone alone still yields a valid guarantee, but on comcastcares at α = 0.25% serves 1.36% of requests instead of 2.59%. These labels are judge labels (§9).

## 8. Online Control with Audits

CRC needs exchangeability, which Section 5's closed loop breaks. ACI needs no distributional assumption but assumes full feedback. We combine ACI with Section 6's audit.

**Algorithm.** At round $t$:
- $s_t \in [0, 1]$ is the normalized score, $w_t \in \{0, 1\}$ indicates that the cached answer is wrong, and $A_t = \mathbf{1}\{s_t \ge \theta_t\}$ indicates approval.
- An approval is audited ($Z_t = 1$) with probability $p_t \ge p_{min}$.
- The controlled risk is $e_t = A_t w_t$; the served error $A_t(1 - Z_t)w_t \le e_t$.
- With a predictable control variate $f_t \in [0, 1]$ ($f \equiv 0$ gives plain inverse weighting),

  $$\hat e_t = A_t\Big[f_t + \frac{Z_t}{p_t}(w_t - f_t)\Big], \qquad \theta_{t+1} = \max\big(\theta_{lo},\ \theta_t + \gamma(\hat e_t - \alpha)\big).$$

  $w_t$ enters only when $Z_t = 1$, so $\hat e_t$ is always computable.

**Assumptions.**
- p_t and f_t depend only on the observed history and s_t. (Appendix A proves the theorem under a weaker condition.)
- Z_t is fresh randomness with mean p_t.
- $(s_t, w_t)$ may be chosen by an adaptive adversary who sees the whole history, including past audit outcomes, as long as they are fixed before Z_t is drawn. Self-selection (§5) is covered.
- Reject-side and audit labels come from the same source that defines $w_t$. The bound is relative to that source (§9).

**Theorem 1.** Let $V_T = \sum_{t\le T} A_t(w_t - f_t)^2(1 - p_t)/p_t$, $K = \lceil \log_2(T_{max}/p_{min}) \rceil$ and $L = \log((K{+}1)/\delta)$. With probability at least $1 - \delta$, simultaneously for all $T \le T_{max}$,

$$\frac{1}{T}\sum_{t\le T} e_t \;\le\; \alpha + \frac{1-\theta_1+\gamma/p_{min}}{\gamma T} + \frac{2\sqrt{\max(V_T,1)\,L} + \frac{2}{3p_{min}}L}{T}.$$

*Proof sketch (Appendix A).*
1. Telescoping the update bounds the average of ê_t deterministically, as in full-feedback ACI.
2. Conditional on $w_t$, which is fixed before $Z_t$ is drawn but may be unobserved, $D_t = e_t - \hat e_t$ is a martingale difference with conditional variance $A_t(w_t - f_t)^2(1 - p_t)/p_t$ and increments bounded by $1/p_{min}$.
3. Freedman's inequality (Freedman, 1975; Tropp, 2011), peeling over powers of two for V_T, and a union bound give the second term uniformly in $T$.

**Corollary.** With $f \equiv 0$ and constant $p$, solving for $\sum_t e_t$ gives

$$\frac{1}{T}\sum_{t\le T} e_t \le \alpha + 2\sqrt{\frac{\alpha(1-p)L}{pT}} + O\Big(\frac{L}{pT} + \frac{1}{\gamma T}\Big).$$
This bound contains no unobserved quantity, so a deployer can compute it. With $p = 1$ the martingale term vanishes and the deterministic $O(1/T)$ ACI bound is recovered.

**Rate.** The leading term matches the first-order label-efficient bound of Cesa-Bianchi et al. (2005, Thm 10) with $L^* \approx \alpha T$ and $pT$ queries. Their lower-bound construction (Thm 13), with $\mathrm{Bernoulli}(\alpha)$ in place of $\mathrm{Bernoulli}(1/2)$, suggests $\Omega(\sqrt{\alpha/(pT)})$ for regret; we do not prove a lower bound for the risk-constraint problem studied here. Qiao et al. (2026) prove a fixed-horizon high-probability rate for inverse-propensity online conformal prediction and a matching lower bound. The order of the rate is therefore not new. Our contribution is the risk-constraint form with free reject-side labels and a forced-miss audit, and uniformity in time for a tracking update. Betting-based constructions (Xu et al., 2024; Khosravi & Huo, 2026) certify a threshold instead of tracking one, so a bad period cannot be offset by a good one, at the price of acting conservatively until enough evidence accrues. AstralCache (Wang et al., 2026) takes this certifying route inside a cache; its guarantee holds at every prefix, which ours does not (§3, §6.2).

**Why the rate is $1/\sqrt{T}$ and not $1/T$.** With full feedback, ACI's telescoping bounds the realized error at rate $O(1/T)$ on every path. With inverse-weighted feedback (the update also used by Zhao et al., 2025), the same telescoping bounds only the weighted estimate; the realized error differs from it by a martingale, so no pathwise $O(1/T)$ bound on the realized error is possible, and typical paths, not only rare ones, leave the $O(1/T)$ envelope (Appendix C). The extra cost comes from the label budget, and the related lower bounds above suggest that no choice of step size removes it.

**Reducing V_T.** A control variate and Neyman allocation of audits can shrink V_T (Appendix C). On the real streams almost all of the saving comes from a constant $f$ equal to the recent error rate among approvals. Use that, or $f \equiv 0$ under drift, and always set p_min.

**At deployment scale the bound is vacuous.** On the support streams (audit rates 5–20%, 50 runs) the bound was never violated, but it is 6–26% wide against α of 1–5%. With 10% audits at α = 2%, realized risk was 2.9–5.2% over the whole test half and 2.2–3.0% over its second half. A bound near α needs a few hundred thousand gray-zone requests. The closed loop shows the same picture (§6.2). The theorem justifies audited online control; it does not yet supply a number a deployer can quote.

## 9. Label Noise and What a Guarantee Means

Every guarantee above is relative to the label source: benchmark equivalence classes, or an LLM judge. Let $S$ be the event that the cached answer is served, $C$ the true correctness, $\hat C$ the proxy label, $e = P(S, C = 0)$ and $\hat e = P(S, \hat C = 0)$. With $\beta_S = P(\hat C = 1 \mid S, C = 0)$, the proxy's miss rate inside the served region,

$$e \le \frac{\hat e}{1-\beta_S},$$

with equality when the proxy never wrongly rejects inside $S$. The bound does not assume that noise is independent of similarity, but without knowledge of β_S a proxy guarantee places no constraint on $e$. β_S depends on the threshold and may grow as it tightens, because the remaining served errors are the ones that fool both verifier and proxy. Estimating β_S needs true errors inside $S$, roughly $\alpha$ of it: about 3,000 audited items for 30 errors at α = 1%. Those same audits already bound $e$ directly.

**Evidence on the label sources.** On the benchmarks, 81–88% of direct hits labelled wrong are servable (core paper). Gray-zone labels are mostly reliable on LmArena, but about 40% of gray-zone requests labelled wrong on SearchQueries are servable, which makes SearchQueries thresholds conservative. On LmArena, a language model (not human annotators) reread the full text of the 77 items where benchmark and judge disagree and judged the benchmark wrong in 36% and the judge wrong in 48% (Xin, 2026a). AstralCache's Arena and Search results (Wang et al., 2026) use the same vCache equivalence annotations, so its guarantee is relative to the same labels, and the transfer bound above applies to it unchanged. On the support streams the judge's YES agrees with a human 82% of the time, and the judge is stricter than the human.

## 10. Deployment Recipe

1. Calibrate the gray-zone threshold with CRC, or with Learn-then-Test when a per-calibration guarantee is needed.
2. Verify every hit, including direct hits, if the target is per request.
3. Recalibrate periodically on reject-side labels **plus** a random audit of approvals, with inverse-probability weights. Use an audit rate of about 5%. At 1–2%, weighted CRC with a fixed window mostly falls back to rejecting the gray zone, and lengthening the window to avoid this recovers reuse but overshot α on one stream (§6.1). Never recalibrate on reject-side labels alone.
4. Fine-tuning the verifier on reject-side labels is safe.
5. Write on miss only if the stream's direct-hit rate is low; with high redundancy, expect self-selection harm that recalibration only partly removes.
6. Report the guarantee as relative to its label source, and audit the label source on served items.

**Economics.** Verification pays only when a served error costs more than a miss. Re-analysing the core paper's operating points, it beats the best static threshold once the cost ratio of an error to a miss exceeds roughly 1.3–3.6 with a fine-tuned verifier and 3.2–12.6 with an untuned one, depending on the stream.

## 11. Limitations

- **Setup.** Labels are benchmark equivalence classes or LLM judges, not human judgments, except for small audits. The closed-loop experiments (§5, §6) are trace-driven simulations at α = 2%, with fixed warm-up, cadence and window sizes, and one verifier family. The benchmark streams have no real timestamps; the support streams have short test windows (2–4 weeks).
- **Theorem 1** controls a long-run average, so a bad period can be offset by a good one, and it says nothing about hit rate. It assumes labels arrive immediately. With a general control variate $V_T$ is not observable; with $f \equiv 0$ and constant $p$ the Corollary removes it, but at our scale that bound is no tighter than the one reported in §8. The proof has been checked by simulation and by a human reviewer, but not yet peer-reviewed.
- **Theory–practice gap.** The recommended method (S2) has no guarantee, leaves 20–80% of the risk budget unused on two streams, and at 1–2% audits holds α mainly through its fallback to rejection; lengthening its window recovers reuse but overshoots α on Quora (§6.1). The method Theorem 1 covers (S4) overshoots α at $p \le 2\%$, and the method with a prefix-wise guarantee (S6) is safe but reuses less (§6.2). A method that is valid and less conservative at low audit rates is open.
- **Certifying alternatives.** We do not run anytime-valid betting methods (Xu et al., 2024; Khosravi & Huo, 2026) in our closed loop. AstralCache's budget-gated admission (S6) was run with our verifier as its proposal, not with its own candidate selection and learned admission.

## 12. Conclusion

Finite-sample risk control for semantic caching is cheap when its assumptions hold, and each way deployment breaks them can be measured. Drift mattered less than expected on real support traffic, and the worst benchmark case was an annotation artifact. Self-selection is real and scales with redundancy. One-sided feedback is the sharpest hazard: the free labels make a recalibrated cache look better as it gets worse. A random audit removes the hazard, at a 5% rate with a modest loss of reuse and at 1–2% mainly by falling back to rejection; the same free labels are safe for training. Guarantees on the gray zone leave the largest error source, unverified direct hits, uncovered. Online guarantees under audits exist, at the order of related lower bounds, but are not yet tight enough to quote; a prefix-wise certifying rule is safe in the same loop but reuses less.

## Competing Interests

Chengyou Xin develops and operates CacheVerifier (https://www.cacheverifier.com), a commercial hosted verification service for semantic caches whose threshold calibration uses methods studied in this paper. No experiment in this paper uses that service: all results come from the code and data in the public repository linked above. The other author declares no competing interests.

## References

- Allahwerdi, I., Soomro, G. M., Katta, R., Krayem, S., & Chramcov, B. (2026). When reuse repeats mistakes: Answer stability and error concentration in large language model semantic caching. *Machine Learning and Knowledge Extraction*, 8(11), 346. doi:10.3390/make8110346.
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2021). Learn then test: Calibrating predictive algorithms to achieve risk control. arXiv:2110.01052.
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). Conformal risk control. *ICLR 2024*. arXiv:2208.02814.
- Axelbrooke, S. (2017). Customer Support on Twitter. Kaggle dataset.
- Bai, S., Fang, Z., & Chen, J. (2026). Risk-controlling predictive sets for time-series events under selective observation with finite-sample guarantees. *Axioms*, 15(9), 706. doi:10.3390/axioms15090706.
- Cesa-Bianchi, N., Lugosi, G., & Stoltz, G. (2005). Minimizing regret with label efficient prediction. *IEEE Transactions on Information Theory*, 51(6), 2152–2162.
- Cui, H., Ma, Q., & Tang, Z. (2026). Semantic caches for LLM web services leave their error budget unspent. arXiv:2611.02498.
- Einbinder, B.-S., Ringel, L., & Romano, Y. (2024). Semi-supervised risk control via prediction-powered inference. arXiv:2412.11174.
- Freedman, D. A. (1975). On tail probabilities for martingales. *The Annals of Probability*, 3(1), 100–118.
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS 2021*. arXiv:2106.00170.
- Helmbold, D. P., Littlestone, N., & Long, P. M. (2000). Apple tasting. *Information and Computation*, 161(2), 85–139.
- Hultberg, B., Zachariah, D., & Ribeiro, A. H. (2026). Anytime-valid conformal risk control. arXiv:2602.04364.
- Iyer, S., Dandekar, N., & Csernai, K. (2017). First Quora dataset release: Question pairs. Quora data release.
- Khosravi, H., & Huo, X. (2026). Conformal selective acting: Anytime-valid risk control for RLVR-trained LLMs. arXiv:2605.20270.
- Lee, M., Jung, Y., & Park, S. (2026). Online conformal abstention under adversarial bandit feedback. *NeurIPS 2026* (accepted). arXiv:2506.14067.
- Luo, Q., Li, K., Wang, Z., Wang, D., & Chen, Y. (2027). TRACE: Tool-relevance-aware cache eviction with conformal guarantees for agentic inference. *AAAI-27* (accepted). arXiv:2611.34954.
- Pan, S., Tian, Z., Chen, W., Chen, Z., & Li, D. (2026). Beyond query similarity: Safety-conditioned cache routing for LLM response reuse. arXiv:2611.10418.
- Qiao, X., Lin, Y., Ji, K., Wang, X., & Yao, T. (2026). Counterfactual online conformal prediction under adaptive logging. arXiv:2609.30811.
- Schroeder, L. G., Desai, A., Cuadron, A., Chu, K., Liu, S., Zhao, M., Krusche, S., Kemper, A., Zaharia, M., & Gonzalez, J. E. (2026). vCache: Verified semantic prompt caching. *ICLR 2026*. arXiv:2502.03771.
- Singh, A. K., Wang, H., Attaluri, L. N. S., Chiam, T., & Zhu, W. (2026). Asynchronous verified semantic caching for tiered LLM architectures. arXiv:2602.13165.
- Tibshirani, R. J., Foygel Barber, R., Candès, E. J., & Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS 2019*. arXiv:1904.06019.
- Tropp, J. A. (2011). Freedman's inequality for matrix martingales. *Electronic Communications in Probability*, 16, 262–270.
- Wang, B., Zecchin, M., & Simeone, O. (2025). Mirror online conformal prediction with intermittent feedback. arXiv:2503.10345.
- Wang, H., Yang, H., & Ma, Y. (2026). AstralCache: Semantic caching via answer selection and trusted reuse with adaptive learning. arXiv:2612.26411.
- Xin, C. (2026a). Stress-testing semantic cache reuse decisions: Uncertainty signals, a discarded similarity signal, and online adaptive thresholds (Version v2) [Preprint]. Zenodo. doi:10.5281/zenodo.22665784.
- Xin, C. (2026b). Synchronous online verification gating in semantic caches: An empirical study (Version v1.17.0) [Software and data]. Zenodo. doi:10.5281/zenodo.21703364.
- Xin, C., & Abouelseoud, M. A. M. A. (2026). Synchronous verified semantic caching: An empirical study. arXiv:2611.40702.
- Xu, Z., Karampatziakis, N., & Mineiro, P. (2024). Active, anytime-valid risk controlling prediction sets. *NeurIPS 2024*. arXiv:2406.10490.
- Zhao, M., Simmons, R., Admoni, H., Ramdas, A., & Bajcsy, A. (2025). Conformalized interactive imitation learning: Handling expert shift and intermittent feedback. *ICLR 2025*. arXiv:2410.08852.

## Appendix A. Proof of Theorem 1

**Setting.** Requests arrive at $t = 1, \dots, T$.
- $s_t \in [0, 1]$ is the verifier score, $w_t \in \{0, 1\}$ indicates that the cached answer is wrong, and $A_t = \mathbf{1}\{s_t \ge \theta_t\}$.
- On rejection the LLM is called and w_t is observed.
- On approval an audit coin $Z_t \sim \mathrm{Bernoulli}(p_t)$ is drawn. If $Z_t = 1$ the request becomes a forced miss and w_t is observed; otherwise the cached answer is served and w_t is not observed.
- The controlled loss is $e_t = A_t w_t$. The served error $A_t(1 - Z_t)w_t$ is at most $e_t$.

The algorithm is the one in Section 8, with $\theta_{lo} \le 1$ (we use $\theta_{lo} = 0$) and $\theta_1 \in [\theta_{lo}, 1]$.

**Assumptions.** Let $H_{t-1}$ be all information up to round $t - 1$, including the unobserved $w$ and all randomness used by the adversary and by the rules that set $f$ and $p$. Let $G_t = \sigma(H_{t-1}, s_t, w_t)$. $H_t$ contains $H_{t-1}$, $s_t$, $w_t$ and $Z_t$, so $G_t \subset H_t \subset G_{t+1}$.
- **(A1)** $f_t \in [0, 1]$, $\alpha \in (0, 1)$, and $\theta_{lo} \le 1$.
- **(A2)** $p_t \in [p_{min}, 1]$ and $f_t$ are $G_t$-measurable.
- **(A3)** $\mathrm{E}[Z_t \mid G_t] = p_t$.

No assumption is placed on how $(s_t, w_t)$ are generated beyond their being fixed before Z_t is drawn. The adversary may see $Z_t$ from round $t + 1$ on. Reject-side and audit labels must come from the same source that defines w_t.

(A2) is weaker than the condition stated in Section 8. It lets $p_t$ and $f_t$ depend on $w_t$ and on unobserved past labels; the proof allows this, but a deployment cannot compute such rules. Any rule that uses only the observed history and $s_t$, as Section 8 requires, satisfies (A2).

**Lemma 1 (unbiasedness).** $\mathrm{E}[\hat e_t \mid G_t] = e_t$.

*Proof.* $\theta_t$ is a function of $\hat e_1, \dots, \hat e_{t-1}$, hence $H_{t-1}$-measurable, so $A_t = \mathbf{1}\{s_t \ge \theta_t\}$ is $G_t$-measurable. $f_t$ and $p_t$ are $G_t$-measurable by (A2), and $w_t$ by the definition of $G_t$. By (A3), $\mathrm{E}[Z_t/p_t \mid G_t] = 1$. Hence $\mathrm{E}[\hat e_t \mid G_t] = A_t[f_t + (w_t - f_t)] = A_t w_t$. This holds for any $f_t$. □

**Lemma 2 (bounded threshold).** $\theta_t \le \theta_{max} := 1 + \gamma(1/p_{min} - \alpha)$ for all $t$.

*Proof.* First, $\hat e_t \le 1/p_{min}$:
- if $A_t = 0$, then $\hat e_t = 0$;
- if $A_t = 1$ and $Z_t = 0$, then $\hat e_t = f_t \le 1$;
- if $A_t = 1$ and $Z_t = 1$, then $\hat e_t = f_t + (w_t - f_t)/p_t \le f_t + (1 - f_t)/p_t = 1/p_t - f_t(1/p_t - 1) \le 1/p_{min}$.

Since $p_{min} \le 1$ and $\alpha < 1$, $1/p_{min} - \alpha > 0$, so $\theta_{max} > 1 \ge \theta_{lo}$. We argue by induction; $\theta_1 \le 1 < \theta_{max}$.
- If $\theta_t > 1$, then $s_t \le 1 < \theta_t$, so $A_t = 0$, $\hat e_t = 0$ and $\theta_{t+1} = \max(\theta_{lo}, \theta_t - \gamma\alpha) \le \theta_t \le \theta_{max}$, because $\theta_{lo} \le 1 < \theta_t$.
- If $\theta_t \le 1$, then $\theta_t + \gamma(\hat e_t - \alpha) \le 1 + \gamma(1/p_{min} - \alpha) = \theta_{max}$, and $\theta_{lo} < \theta_{max}$, so $\theta_{t+1} \le \theta_{max}$. □

$\hat e_t$ can be negative (an audited correct approval with $f_t > 0$). No step below needs $\hat e_t \ge 0$.

**Lemma 3 (deterministic telescoping).** For every realization,

$$\frac{1}{T}\sum_{t\le T} \hat e_t \;\le\; \alpha + \frac{1-\theta_1+\gamma(1/p_{min}-\alpha)}{\gamma T}.$$

*Proof.* Since $\max(\theta_{lo}, x) \ge x$, the update gives $\theta_{t+1} \ge \theta_t + \gamma(\hat e_t - \alpha)$ for every $t$. Summing over $t \le T$ gives $\gamma \sum_{t \le T} (\hat e_t - \alpha) \le \theta_{T+1} - \theta_1 \le \theta_{max} - \theta_1$ by Lemma 2. Divide by $\gamma T$. □

Lemma 3 bounds the average of $\hat e_t$, not of $e_t$. The two differ by a martingale, so an argument that stops at this step controls only the weighted estimate (§8).

**Lemma 4 (martingale structure).** Let $D_t = e_t - \hat e_t = A_t(w_t - f_t)(1 - Z_t/p_t)$ and $F'_t = G_{t+1}$. Then:
1. $D_t$ is $F'_t$-measurable, and $\mathrm{E}[D_t \mid F'_{t-1}] = \mathrm{E}[D_t \mid G_t] = 0$.
2. $D_t \le c := \max(1, 1/p_{min} - 1) \le 1/p_{min}$.
3. $\mathrm{E}[D_t^2 \mid F'_{t-1}] = \mathrm{Var}(D_t \mid F'_{t-1}) = A_t(w_t - f_t)^2(1 - p_t)/p_t$.

*Proof.*
1. $D_t$ is a function of $A_t$, $w_t$, $f_t$, $p_t$ (all $G_t$-measurable; see Lemma 1) and $Z_t$, all contained in $H_t \subset G_{t+1} = F'_t$. Since $F'_{t-1} = G_t$ and $e_t$ is $G_t$-measurable, $\mathrm{E}[D_t \mid G_t] = e_t - \mathrm{E}[\hat e_t \mid G_t] = 0$ by Lemma 1.
2. If $Z_t = 0$, $D_t = A_t(w_t - f_t) \le 1$, since $w_t \le 1$ and $f_t \ge 0$. If $Z_t = 1$, $D_t = A_t(f_t - w_t)(1/p_t - 1) \le 1/p_{min} - 1$, since $f_t - w_t \le 1$. Finally $c \le 1/p_{min}$ because $p_{min} \le 1$.
3. Given $G_t$, $D_t = a_t(1 - Z_t/p_t)$ with $a_t = A_t(w_t - f_t)$ fixed. $Z_t \in \{0, 1\}$ and $\mathrm{E}[Z_t \mid G_t] = p_t$, so $Z_t$ is $\mathrm{Bernoulli}(p_t)$ given $G_t$ and $\mathrm{Var}(Z_t/p_t \mid G_t) = (1 - p_t)/p_t$. Since $A_t^2 = A_t$ and the conditional mean is 0 (part 1), the conditional variance equals the conditional second moment. □

The shifted filtration makes the conditional variance condition on w_t: the adversary fixes the label before the coin is drawn. This is a device of the proof; the deployer does not observe $w_t$ on an unaudited approval.

**Proof of Theorem 1.**
- *Decomposition.* $\sum_{t\le T} e_t = \sum_{t\le T} \hat e_t + M_T$ with $M_T = \sum_{t\le T} D_t$ and $M_0 = 0$. By Lemma 3, $\sum_{t\le T} \hat e_t \le \alpha T + [1 - \theta_1 + \gamma(1/p_{min} - \alpha)]/\gamma$ for every $T$.
- *Martingale.* By Lemma 4, $M_T$ is a martingale with respect to $F'_T$, its increments are bounded above by $c$, and $V_T = \sum_{t\le T} \mathrm{E}[D_t^2 \mid F'_{t-1}]$ is its predictable quadratic variation.
- *Freedman's inequality* (Tropp, 2011, Thm 1.1, scalar case) gives, for fixed $v > 0$ and $\varepsilon > 0$,

  $$P\big(\exists\, T \le T_{max}:\ M_T \ge \varepsilon \text{ and } V_T \le v\big) \le \exp\!\Big(-\frac{\varepsilon^2}{2(v + c\varepsilon/3)}\Big).$$

- *One layer.* Fix $\delta' \in (0, 1)$ and $L' = \log(1/\delta')$. The right side equals $\delta'$ when $\varepsilon^2 = 2L'(v + c\varepsilon/3)$, that is at $\varepsilon_v = cL'/3 + \sqrt{c^2L'^2/9 + 2vL'} \le \sqrt{2vL'} + \frac{2}{3}cL'$. So with probability at least $1 - \delta'$, every $T \le T_{max}$ with $V_T \le v$ has $M_T < \sqrt{2vL'} + \frac{2}{3}cL'$. This statement is already uniform in $T$.
- *Peeling.* Each term of $V_T$ is at most $(1 - p_t)/p_t < 1/p_{min}$, so $V_T \le T_{max}/p_{min} \le 2^K$ with $K = \lceil \log_2(T_{max}/p_{min}) \rceil$. The layers $I_0 = [0, 1]$ with $v_0 = 1$ and $I_k = (2^{k-1}, 2^k]$ with $v_k = 2^k$, $k = 1, \dots, K$, cover $[0, 2^K]$. Apply the previous step to each $v_k$ with $\delta' = \delta/(K + 1)$, so that $L' = L = \log((K + 1)/\delta)$. By a union bound, with probability at least $1 - \delta$ none of the $K + 1$ failure events occurs.
- *On that event*, fix any $T \le T_{max}$ and let $k$ be the layer with $V_T \in I_k$. Then $M_T < \sqrt{2v_kL} + \frac{2}{3}cL$.
  - If $k \ge 1$, then $v_k = 2 \cdot 2^{k-1} < 2V_T$, so $\sqrt{2v_kL} \le 2\sqrt{V_T L}$.
  - If $k = 0$, then $\sqrt{2v_0L} = \sqrt{2L} \le 2\sqrt{L}$.

  In both cases $M_T \le 2\sqrt{\max(V_T, 1)\,L} + \frac{2}{3}cL$.
- *Combination.* Adding the decomposition, using $c \le 1/p_{min}$ and $\gamma(1/p_{min} - \alpha) \le \gamma/p_{min}$, and dividing by $T$ gives the theorem, simultaneously for all $T \le T_{max}$ with probability at least $1 - \delta$. The statement in Section 8 is therefore slightly looser than what the proof yields. □

**Corollary 1 (full feedback).** If $p_t \equiv 1$, then $Z_t = 1$ almost surely, $D_t \equiv 0$ and $e_t = \hat e_t$. Lemma 3 with $p_{min} = 1$ gives $\frac{1}{T}\sum_t e_t \le \alpha + [1 - \theta_1 + \gamma(1 - \alpha)]/(\gamma T)$, the deterministic ACI bound.

**Corollary 2 (inverse weighting).** Take $f \equiv 0$ and $p_t \equiv p$, and write $S = \sum_{t\le T} e_t$. On the event of Theorem 1,

$$\frac{S}{T} \le \alpha + 2\sqrt{\frac{\alpha(1-p)L}{pT}} + \frac{2B' + 7L/p}{T} = \alpha + 2\sqrt{\frac{\alpha(1-p)L}{pT}} + O\Big(\frac{L}{pT} + \frac{B'}{T}\Big), \qquad B' = \frac{1-\theta_1+\gamma/p}{\gamma}.$$

*Proof.* Since $A_t, w_t \in \{0, 1\}$, $A_t w_t^2 = e_t$, so $V_T = \frac{1-p}{p}S$. Let $b = \sqrt{(1-p)L/p}$ and $X = B' + \frac{2L}{3p}$. Theorem 1 with $p_{min} = p$, multiplied by $T$, gives the self-bounding inequality

$$S \le \alpha T + X + 2\sqrt{\max\big((1-p)S/p,\ 1\big)\,L}.$$

- If $(1-p)S/p \ge 1$: $S \le \alpha T + X + 2b\sqrt{S}$, a quadratic inequality in $\sqrt{S}$, so $\sqrt{S} \le b + \sqrt{b^2 + \alpha T + X}$. Squaring and using $\sqrt{b^2 + y} \le b + \sqrt{y}$ gives $S \le \alpha T + X + 4b^2 + 2b\sqrt{\alpha T + X}$. With $\sqrt{\alpha T + X} \le \sqrt{\alpha T} + \sqrt{X}$ and $2b\sqrt{X} \le b^2 + X$, $S \le \alpha T + 2b\sqrt{\alpha T} + 2X + 5b^2$.
- If $(1-p)S/p < 1$: $S \le \alpha T + X + 2\sqrt{L} \le \alpha T + X + 1 + L \le \alpha T + 2X + L$, since $2\sqrt{L} \le 1 + L$ and $1 \le 1/p \le B' \le X$.

In both cases $S \le \alpha T + 2b\sqrt{\alpha T} + 2B' + \frac{4L}{3p} + \frac{5L}{p}$, using $b^2 \le L/p$ and $L \le 5L/p$. Since $\frac{4}{3} + 5 \le 7$ and $2b\sqrt{\alpha T}/T = 2\sqrt{\alpha(1-p)L/(pT)}$, dividing by $T$ gives the claim. □

**Corollary 3 (served risk).** Since $Z_t \ge 0$, $A_t(1 - Z_t)w_t \le e_t$ for every $t$, so the served error rate $\frac{1}{T}\sum_t A_t(1 - Z_t)w_t$ satisfies the same bounds.

## Appendix B. Per-Seed Closed-Loop Results

Section 6, arms S2, S4 ($\gamma = 0.01$) and S6, α = 2%. Each cell gives gate risk % / share of gray-zone requests approved % / number of audits. Seed 0 of S2 is the first table of Section 6.

| Stream | Arm | Audit | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| Quora | S2 | 1% | 1.93 / 3.9 / 9 | 1.93 / 3.9 / 7 | 2.02 / 4.5 / 7 |
| Quora | S2 | 2% | 0.98 / 2.0 / 11 | 0.89 / 1.9 / 8 | 1.34 / 3.0 / 10 |
| Quora | S2 | 5% | 1.55 / 3.5 / 41 | 1.12 / 2.7 / 34 | 1.52 / 3.1 / 25 |
| Quora | S4 | 1% | 2.02 / 4.3 / 13 | 0.80 / 1.6 / 6 | 2.28 / 4.5 / 7 |
| Quora | S4 | 2% | 2.05 / 4.2 / 21 | 1.97 / 4.0 / 16 | 2.05 / 4.2 / 13 |
| Quora | S4 | 5% | 2.26 / 4.5 / 52 | 1.41 / 2.9 / 36 | 2.47 / 4.9 / 40 |
| Quora | S6 | 1% | 0.95 / 2.0 / 6 | 0.97 / 2.0 / 6 | 0.95 / 2.0 / 3 |
| Quora | S6 | 2% | 0.97 / 2.0 / 11 | 1.00 / 2.0 / 8 | 0.95 / 2.0 / 4 |
| Quora | S6 | 5% | 1.01 / 2.2 / 32 | 0.98 / 2.2 / 30 | 1.43 / 3.0 / 24 |
| SearchQueries | S2 | 1% | 1.01 / 3.3 / 44 | 1.34 / 4.2 / 44 | 1.36 / 4.3 / 40 |
| SearchQueries | S2 | 2% | 0.78 / 2.5 / 55 | 0.80 / 2.6 / 52 | 1.02 / 3.1 / 51 |
| SearchQueries | S2 | 5% | 1.27 / 4.3 / 208 | 1.27 / 4.4 / 201 | 1.21 / 4.1 / 190 |
| SearchQueries | S4 | 1% | 2.98 / 7.6 / 79 | 1.39 / 4.0 / 42 | 1.96 / 5.0 / 45 |
| SearchQueries | S4 | 2% | 1.89 / 5.3 / 100 | 1.92 / 5.4 / 103 | 1.99 / 5.4 / 94 |
| SearchQueries | S4 | 5% | 1.80 / 5.4 / 254 | 1.83 / 5.3 / 245 | 1.84 / 5.2 / 245 |
| SearchQueries | S6 | 1% | 1.03 / 3.2 / 40 | 1.03 / 3.0 / 34 | 0.82 / 2.5 / 23 |
| SearchQueries | S6 | 2% | 1.03 / 3.2 / 65 | 0.85 / 2.6 / 52 | 1.29 / 4.0 / 73 |
| SearchQueries | S6 | 5% | 1.62 / 4.9 / 226 | 1.36 / 4.0 / 178 | 1.50 / 4.6 / 215 |
| LmArena | S2 | 1% | 0.53 / 8.7 / 28 | 0.40 / 8.0 / 23 | 0.59 / 9.1 / 19 |
| LmArena | S2 | 2% | 0.45 / 8.3 / 39 | 0.36 / 8.6 / 39 | 0.48 / 8.1 / 34 |
| LmArena | S2 | 5% | 1.63 / 24.8 / 273 | 1.56 / 28.0 / 303 | 1.62 / 31.1 / 324 |
| LmArena | S4 | 1% | 1.00 / 8.5 / 27 | 1.19 / 19.2 / 44 | 6.86 / 74.5 / 173 |
| LmArena | S4 | 2% | 1.74 / 29.8 / 127 | 3.33 / 50.7 / 213 | 1.77 / 29.2 / 108 |
| LmArena | S4 | 5% | 1.59 / 28.3 / 306 | 1.55 / 29.4 / 310 | 3.11 / 52.1 / 539 |
| LmArena | S6 | 1% | 0.10 / 2.0 / 7 | 0.16 / 2.0 / 6 | 0.12 / 2.0 / 3 |
| LmArena | S6 | 2% | 0.13 / 2.0 / 12 | 0.32 / 7.2 / 33 | 0.33 / 7.2 / 27 |
| LmArena | S6 | 5% | 0.45 / 10.1 / 117 | 1.06 / 24.6 / 249 | 1.17 / 28.4 / 300 |

## Appendix C. The Rate under Inverse Weighting, and Reducing V_T

**No pathwise $O(1/T)$ bound (Section 8).**
- *An elementary example.* Take the quantile update $q_{t+1} = q_t + (\gamma/p)(\mathrm{err}_t - \alpha)\,\mathrm{obs}_t$ with scores in $[0, B]$, $q_1 < B$, and $s_t = B$ for all $t$. On the path where no label is observed, an event of probability $(1-p)^T > 0$, the threshold never moves and every round is an error, so $|\frac1T\sum_t \mathrm{err}_t - \alpha| = 1 - \alpha$. The telescoping envelope $(B + \gamma/p)/(\gamma T)$ is smaller than this for all $T > (B+\gamma/p)/(\gamma(1-\alpha))$, for example $T \ge 123$ when $B = 1$, $\gamma = 0.01$, $p = 0.1$, $\alpha = 0.1$.
- *Typical paths, not only rare ones.* With i.i.d. uniform scores and observations independent of everything else ($\alpha = 0.1$, $\gamma = 0.01$, $T = 160{,}000$, 1,000 runs), the realized average leaves the envelope often:

| $p$ | Runs outside the envelope, quantile / level update | Max deviation / envelope |
|---|---|---|
| 1.0 | 0% / 0% | 0.46 / 0.08 |
| 0.5 | 41.4% / 43.3% | 4.2 / 5.0 |
| 0.1 | 74.6% / 79.3% | 9.7 / 15.9 |

The deviation's standard deviation times $\sqrt{T}$ matches $\sqrt{(1-p)\alpha(1-\alpha)/p}$ (predicted 0.90, measured 0.87–0.92 at $p = 0.1$). In expectation the $O(1/T)$ envelope does hold, by the tower property, and long-run coverage still converges; the high-probability rate is the $O(1/\sqrt{T})$ one of Theorem 1 and Qiao et al. (2026).

**Reducing V_T (Section 8).**
- The optimal control variate $g(s) = P(w = 1 \mid s)$ reduces $V_T$ by at most a factor $1 - \max g$ over the approval region, which is small because approvals are the low-error region.
- Neyman allocation ($p \propto \sqrt{\mathrm{E}[(w - f)^2 \mid s]}$) minimizes V_T for a fixed budget. Xu et al. (2024) derive the analogous optimal labelling policy and predictor for betting-based risk control.
- On a synthetic stream the control variate reduces V_T by 15%, Neyman allocation by 29%, and both together by 37%, with no violations in any variant.
- On the roughly stationary real streams (SearchQueries, Quora, comcastcares; $g$ fit on the first half, applied to the second), almost all savings (16–74%) come from a constant $f$ equal to the recent error rate among approvals. Under LmArena's drift a stale $f$ inflates V_T 2–3×.
- Use a recent constant, or $f \equiv 0$ under drift, and always set p_min.
