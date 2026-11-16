# Machine Learning for Stock Return Prediction: Improving and Validating the Model

Project lens: each day, a sign bet on the open-to-close return of 50 large Taiwan stocks. Score = mean_i (2*yhat_i - 1) * r_i. The current model is a LightGBM 5-seed bag, retrained monthly walk-forward on 100 stocks with a beta-residual target and about 120 features. Rank IC is about 0.10, the score is about 13 bps/day, every model family lands within 1-3 bps/day of the others, and CSCV PBO = 0.12.

Status tags: [PUB] = peer-reviewed or published; [WP] = working paper; [PRE] = arXiv preprint, not peer-reviewed; [PRAC] = practitioner or competition resource.

Annotated list (26 items), grouped by key question below: Q1 has 10 entries (1-10), Q2 has 5 (11-15), Q3 has 3 (16-18), Q4 has 4 (19-22), Q5 has 2 (23-24) and Q6 has 2 (25-26).

---

## Q1. Core ML asset-pricing papers: what they show and what transfers to a 50-large-cap, daily, retail-heavy market

### Takeaway
Across the main papers, trees and neural nets beat linear models mostly by capturing interactions among a few price, liquidity and volatility signals. That edge shrinks a lot in large, liquid stocks and after costs. In a retail-heavy market (China), liquidity is the dominant predictor. The "virtue of complexity" claim is now disputed (Nagel 2025). So adding model complexity is unlikely to be the lever for this project. Better targets (multi-factor residuals) and better liquidity and flow features are more promising.

### Cited Findings
1. [PUB] Gu, S., Kelly, B., & Xiu, D. (2020). "Empirical Asset Pricing via Machine Learning." *Review of Financial Studies* 33(5): 2223-2273. DOI 10.1093/rfs/hhaa009. Earlier version: NBER WP 25398 (Dec 2018).
   - Link: https://doi.org/10.1093/rfs/hhaa009 ; https://www.nber.org/papers/w25398 — [NBER](https://nber.org/papers/w25398), [RePEc](https://econpapers.repec.org/RePEc:oup:rfinst:v:33:y:2020:i:5:p:2223-2273.)
   - Finding: trees and neural nets perform best; the gains come from nonlinear predictor interactions; the dominant signals are variants of momentum, liquidity and volatility.
   - Takeaway for us: this is the benchmark result showing GBDT is a sensible default. The value is in the signals, not the learner, which matches our finding that all model families land within 1-3 bps.
2. [PUB] Chen, L., Pelger, M., & Zhu, J. (2024). "Deep Learning in Asset Pricing." *Management Science* 70(2): 714-750. DOI 10.1287/mnsc.2023.4695. Preprint: arXiv 1904.00745.
   - Link: https://doi.org/10.1287/mnsc.2023.4695 ; https://arxiv.org/abs/1904.00745 — [RePEc](https://econpapers.repec.org/RePEc:inm:ormnsc:v:70:y:2024:i:2:p:714-750), [arXiv](https://arxiv.org/abs/1904.00745v3)
   - Finding: three parts. A feedforward net estimates the SDF weights; an LSTM extracts a small set of macro "economic state" processes; a GAN finds the test portfolios with the most unexplained pricing information. No-arbitrage is built into the loss. The model beats benchmarks out of sample on Sharpe, explained variation and pricing errors.
   - Takeaway for us: condition stock-level predictions on a few compressed market-state variables, such as the US overnight move, TAIEX futures pre-open and FX, instead of hand-adding many macro features.
3. [PUB] Kelly, B., Malamud, S., & Zhou, K. (2024). "The Virtue of Complexity in Return Prediction." *Journal of Finance* 79(1): 459-503. DOI 10.1111/jofi.13298. Earlier version: NBER WP 30217 (2022).
   - Link: https://doi.org/10.1111/jofi.13298 — [RePEc](https://econpapers.repec.org/RePEc:bla:jfinan:v:79:y:2024:i:1:p:459-503), [SFI](https://www.sfi.ch/en/publications/the-virtue-of-complexity-in-return-prediction)
   - Finding: models with more parameters than observations (random Fourier features with ridge) out-predict simple models for US equity market timing, and the authors argue theoretically that simple models understate predictability. The listed author order differs across sources: SFI and EconPapers put Malamud first, while the JF PDF and NBER put Kelly first.
   - Takeaway for us: the claim is about market timing, not cross-sectional selection. Read it together with Nagel (item 4) before buying "bigger is better".
4. [WP] Nagel, S. (2025). "Seemingly Virtuous Complexity in Return Prediction." NBER Working Paper 34104; also BFI Working Paper 2025-104.
   - Link: https://www.nber.org/papers/w34104 — [NBER](https://www.nber.org/papers/w34104), [BFI](https://bfi.uchicago.edu/working-papers/seemingly-virtuous-complexity-in-return-prediction/)
   - Finding: with many more RFF features than observations, the forecast reduces to a similarity-weighted average of training returns, which amounts to a volatility-timed momentum strategy. Its performance comes from momentum having worked historically, not from learned signal. On artificial data with reversals instead of momentum, the method still builds momentum and does poorly.
   - Takeaway for us: run placebo tests on synthetic or label-shuffled data. A gain that shows up there is an artifact of the model, not signal.
5. [PUB] Freyberger, J., Neuhierl, A., & Weber, M. (2020). "Dissecting Characteristics Nonparametrically." *Review of Financial Studies* 33(5): 2326-2377. Earlier version: NBER WP 23227 (2017).
   - Link: https://econpapers.repec.org/RePEc:nbr:nberwo:23227 — [RePEc/NBER](https://econpapers.repec.org/RePEc:nbr:nberwo:23227)
   - Finding: adaptive group LASSO selects characteristics nonparametrically. Many previously documented predictors add no incremental information, nonlinearities matter, and the out-of-sample Sharpe ratio improves by about 50% over linear panel regressions.
   - Takeaway for us: prune the 120 features with a group-sparse or importance-stability screen. Most features are probably redundant, and redundant features hurt the MLP more than the GBDT (see item 11).
6. [PUB] Leippold, M., Wang, Q., & Zhou, W. (2022). "Machine Learning in the Chinese Stock Market." *Journal of Financial Economics* 145(2): 64-82. DOI 10.1016/j.jfineco.2021.08.017. Earlier working title: "Machine-Learning in the Chinese Factor Zoo".
   - Link: https://doi.org/10.1016/j.jfineco.2021.08.017 — [RePEc](https://econpapers.repec.org/RePEc:eee:jfinec:v:145:y:2022:i:2:p:64-82), [SFI](https://www.sfi.ch/en/publications/machine-learning-in-the-chinese-stock-market)
   - Finding: liquidity is the strongest predictor, unlike in US studies. One summary says liquidity and fundamentals dominate while price-trend signals matter less. Results stay economically significant after transaction costs.
   - Takeaway for us: Taiwan is also retail-heavy, so give priority to liquidity and turnover-shock features, and retail-flow proxies such as margin-trading changes and institutional net buying.
7. [PUB] Avramov, D., Cheng, S., & Metzker, L. (2023). "Machine Learning vs. Economic Restrictions: Evidence from Stock Return Predictability." *Management Science* 69(5): 2587-2619. DOI 10.1287/mnsc.2022.4449. Working paper: SSRN 3450322.
   - Link: https://doi.org/10.1287/mnsc.2022.4449 ; https://papers.ssrn.com/abstract=3450322 — [SSRN](https://papers.ssrn.com/abstract=3450322), [RePEc](https://econpapers.repec.org/RePEc:inm:ormnsc:v:69:y:2023:i:5:p:2587-2619)
   - Finding: ML profitability is concentrated in hard-to-trade stocks. Excluding microcaps, distressed firms or high-volatility periods sharply attenuates it, and costs hurt further through high turnover. Deep-learning signals remain profitable on the long side and carry low downside risk.
   - Takeaway for us: our 50 large caps are the "hard" case, so about 13 bps/day gross may already be near what is feasible. Judge new ideas by relative uplift, not against US small-cap results.
8. [PUB] Kelly, B., Pruitt, S., & Su, Y. (2019). "Characteristics Are Covariances: A Unified Model of Risk and Return." *Journal of Financial Economics* 134(3): 501-524. DOI 10.1016/j.jfineco.2019.05.001. Earlier version: NBER WP 24540.
   - Link: https://doi.org/10.1016/j.jfineco.2019.05.001 ; https://www.nber.org/papers/w24540 — [NBER](https://www.nber.org/papers/w24540), [RePEc](https://econpapers.repec.org/RePEc:eee:jfinec:v:134:y:2019:i:3:p:501-524)
   - Finding: IPCA uses observable characteristics as instruments for time-varying loadings on latent factors, and five IPCA factors price the cross-section better than existing models. The count of significant characteristics differs between versions: 10 in the published abstract, 8 in the working paper.
   - Critique: Fieberg, Hornuf, Liedtke & Poddig (CESifo WP 8377) argue that IPCA cannot reliably tell covariances from characteristics. [CESifo](https://www.cesifo.org/DocDL/cesifo1_wp8377_1.pdf)
   - Takeaway for us: build the target from residuals against several latent factors (IPCA or PCA on the 100-stock panel), instead of a single market beta.
9. [PUB] Kelly, B., & Xiu, D. (2023). "Financial Machine Learning." *Foundations and Trends in Finance* 13(3-4): 205-363. DOI 10.1561/0500000064. Earlier version: NBER WP 31502; SSRN 4501707.
   - Link: https://nowpublishers.com/article/Details/FIN-064 ; https://papers.ssrn.com/abstract=4501707 — [now publishers](https://nowpublishers.com/article/Details/FIN-064), [SSRN](https://papers.ssrn.com/abstract=4501707)
   - Finding: a 159-page survey covering complexity, return prediction, risk-return tradeoffs and portfolios.
   - Takeaway for us: the best single reference for the course write-up's related-work section.
10. [PUB] Cakici, N., Fieberg, C., Metko, D., & Zaremba, A. (2023). "Machine Learning Goes Global: Cross-Sectional Return Predictability in International Stock Markets." *Journal of Economic Dynamics and Control* 155: 104725.
    - Link: https://www.econbiz.de/Record/machine-learning-goes-global-cross-sectional-return-predictability-in-international-stock-markets/10014479641 — [EconBiz](https://www.econbiz.de/Record/machine-learning-goes-global-cross-sectional-return-predictability-in-international-stock-markets/10014479641), [ICM open repository](https://open.icm.edu.pl/items/f88ffcae-dc39-44e1-b48a-602d7612de55)
    - Finding: covers 46 markets with 148 characteristics. Predictability comes mainly from momentum, reversal, value and size. All models give gains, but combining models works best. Performance depends on firm size and on how recent the information is, and it varies across countries with the number of listed firms and idiosyncratic risk.
    - Takeaway for us: an international large-sample prior that reversal and momentum carry most of the signal. Combining models helps in that setting, but our blends gain only 1-3 bps, probably because our models are highly correlated.

### Inferences
- The model is probably not the binding constraint. Gu-Kelly-Xiu and Cakici et al. both find that a handful of signal families drive predictability, and our five model families agree within 1-3 bps/day. The highest-value work is probably target design and new information: liquidity and flow, pre-open market state, and multi-factor residuals.
- Avramov et al. imply that predictability in liquid large caps is structurally lower, and the course score ignores costs, so gross bps is the right metric. Still, the "hard-to-trade" concentration suggests that within the 50 names, the smaller or less liquid ones may hold most of the IC. Check IC by liquidity tercile.
- A practical upgrade suggested by Kelly-Pruitt-Su and Guijarro-Ordonez et al. (item 14): replace the single-beta residual target with a residual against market plus sector plus 2-3 statistical factors estimated on the 100-stock training panel. This removes common intraday factor moves the sign bet cannot exploit cross-sectionally.

### Gaps
- No DOI for Freyberger-Neuhierl-Weber or Cakici et al. appeared in the results; the NBER and EconBiz records are verified.
- Leippold et al.'s exact horizon results and small-versus-large split were not retrieved; only the abstract-level liquidity result is verified.
- Whether Taiwan is among Cakici et al.'s 46 markets was not verified.
- No Taiwan-specific peer-reviewed ML cross-section paper was searched for. This is an open gap.

---

## Q2. Trees vs neural nets on tabular data, ensembles, and short-horizon (daily) prediction

### Takeaway
On medium-sized tabular data with uninformative features, tree ensembles remain state of the art. The strongest results come from blending heterogeneous learners (GBDT plus NN). The closest daily analogue to our task, Krauss et al. (2017) on the S&P 500, found that a DNN+GBT+RF ensemble beat any single model but that profits decayed over time.

### Cited Findings
11. [PUB, conference] Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). "Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?" NeurIPS 2022 (Datasets and Benchmarks track; listed as a NeurIPS 2022 poster). arXiv 2207.08815.
    - Link: https://arxiv.org/abs/2207.08815 — [arXiv](https://arxiv.org/abs/2207.08815), [NeurIPS](https://nips.cc/virtual/2022/poster/55627)
    - Finding: trees remain state of the art on about 10K-sample datasets across 45 benchmarks. To compete, a neural net must be robust to uninformative features, preserve the data's orientation (no rotation invariance) and learn irregular functions.
    - Takeaway for us: the MLP is handicapped by the many weak features among our 120. Feature selection or neutralization should help the NN more than the GBDT.
12. [PUB] Shwartz-Ziv, R., & Armon, A. (2022). "Tabular Data: Deep Learning Is Not All You Need." *Information Fusion* 81: 84-90. Preprint: arXiv 2106.03253.
    - Link: https://arxiv.org/abs/2106.03253 — [arXiv](https://arxiv.org/abs/2106.03253v2)
    - Finding: XGBoost generally beats recent deep tabular models; one secondary summary gives 8 of 11 datasets, which is unverified in the primary text. An ensemble of deep models plus XGBoost beats XGBoost alone. Deep models also take much longer to tune.
    - Takeaway for us: blend across families only if the predictions are not highly correlated.
13. [PUB] Krauss, C., Do, X. A., & Huck, N. (2017). "Deep Neural Networks, Gradient-Boosted Trees, Random Forests: Statistical Arbitrage on the S&P 500." *European Journal of Operational Research* 259(2): 689-702. DOI 10.1016/j.ejor.2016.10.031.
    - Link: https://doi.org/10.1016/j.ejor.2016.10.031 — [RePEc](https://econpapers.repec.org/RePEc:eee:ejores:v:259:y:2017:i:2:p:689-702), [FAU WP](https://www.iwf.rw.fau.de/files/2016/03/03-2016.pdf)
    - Finding: daily one-day-ahead probability that each S&P 500 stock outperforms the market, using lagged returns only, over 1992-2015. An equal DNN+GBT+RF ensemble earns more than 0.45%/day for the top/bottom k=10 before costs, and profits decline in recent years.
    - Takeaway for us: the closest published analogue to our daily cross-sectional sign task. It suggests (a) framing the target as "beats the cross-section" classification, and (b) expecting decay, so validate on the most recent period separately.
14. [PRE] Guijarro-Ordonez, J., Pelger, M., & Zanotti, G. (2021, revised 2022). "Deep Learning Statistical Arbitrage." arXiv 2106.04028.
    - Link: https://arxiv.org/abs/2106.04028 — [arXiv](https://arxiv.org/pdf/2106.04028.pdf), [Berkeley CDAR PDF](https://cdar.berkeley.edu/sites/default/files/deep_learning_statistical_arbitrage.pdf)
    - Finding: builds arbitrage portfolios from residuals relative to conditional latent factors, and extracts time-series signals from the residual paths with a convolutional transformer. The authors report consistently high out-of-sample returns and Sharpe ratios.
    - Takeaway for us: supports the residual target, and suggests adding features built from each stock's recent residual-return path (residual reversal and residual momentum).
15. [PUB] Jiang, J., Kelly, B., & Xiu, D. (2023). "(Re-)Imag(in)ing Price Trends." *Journal of Finance* 78(6): 3193-3249. DOI 10.1111/jofi.13268. Working paper: SSRN 3756587.
    - Link: https://doi.org/10.1111/jofi.13268 ; https://papers.ssrn.com/abstract=3756587 — [SSRN](https://papers.ssrn.com/abstract=3756587), [Yale](https://economics.yale.edu/research/re-imagining-price-trends)
    - Finding: a CNN trained on price-chart images predicts short-horizon returns, and the effect wanes with longer holding. The closest classical competitors are TREND and WSTR (weekly short-term reversal). Patterns learned on US data transfer to foreign markets.
    - Takeaway for us: shape-based price patterns carry short-horizon signal similar to reversal. The transfer result conflicts with our finding that training on 600 stocks hurt (-2.4 bps/day), so pretraining on a wide universe and then fine-tuning may work better than pooling.

### Inferences
- Our ensembles gain only 1-3 bps, which fits highly correlated base predictions. Before investing in more families, measure the pairwise correlation of daily cross-sectional predictions; diversity is what produced the ensemble gains in Krauss and Shwartz-Ziv.
- GBDT is the right base learner. The NN is more likely to add diversity if it gets different inputs, such as raw residual-return sequences (Guijarro-Ordonez et al.) or chart-like intraday paths (Jiang et al.), not the same 120 hand-made features.

### Gaps
- Primary-text effect sizes for Shwartz-Ziv & Armon were not verified.
- No paper was found that tests GBDT vs NN specifically on open-to-close (intraday-session) returns in large caps.

---

## Q3. Loss functions and targets for cross-sectional selection (ranking, classification vs regression, neutral targets, era-wise training, |r| weighting)

### Takeaway
Recent evidence favors objectives aligned with the decision over plain MSE regression: classification beats matched regression for portfolio construction (FAJ 2026), and learning-to-rank roughly tripled the Sharpe of cross-sectional momentum. Numerai-style practice adds two habits: per-era (per-day) evaluation, and neutralizing predictions or targets against features to cut feature risk. For our exact score, weighted sign classification with weights |r| is the matching objective, and the score contains a market-timing term that the beta-residual target ignores.

### Cited Findings
16. [PRE; venue unverified] Poh, D., Lim, B., Zohren, S., & Roberts, S. (2020). "Building Cross-Sectional Systematic Strategies by Learning to Rank." arXiv 2012.07149 (q-fin.TR).
    - Link: https://arxiv.org/abs/2012.07149 — [arXiv](https://arxiv.org/abs/2012.07149)
    - Venue: one search result says it appeared in a Portfolio Management Research journal in 2021, but the arXiv record lists no journal reference. Treat it as a preprint.
    - Finding: pairwise and listwise learning-to-rank (LTR) models replace "sort the regression or classifier output". On cross-sectional momentum they give about 3x the Sharpe ratio of traditional approaches. Follow-ups by the same group: arXiv 2105.10019 (FX, self-attention) and arXiv 2208.09968 (transfer ranking). [arXiv FX](https://export.arxiv.org/pdf/2105.10019)
    - Takeaway for us: test LightGBM's `lambdarank` or `rank_xendcg` objective with each day as one query group. It is a quick experiment on the existing stack.
17. [PUB] Bai, Y., & Pukthuanthong, K. (2026). "Machine Learning Classification and Portfolio Construction: Does the Loss Function Matter?" *Financial Analysts Journal* 82(4). DOI 10.1080/0015198X.2026.2726133. Published 7 Oct 2026.
    - Link: https://doi.org/10.1080/0015198X.2026.2726133 — [CFA Institute](https://rpc.cfainstitute.org/research/financial-analysts-journal/2026/machine-learning-classification)
    - Finding: classification beats matched regression across ML models. For a GBT+RF+NN stacking ensemble, the value-weighted Sharpe is 2.08 versus 1.39. The advantage grows with class granularity (more buckets) and survives subsamples and costs. Classification alphas survive controlling for regression, but not the reverse. The mechanism is sharper separation of return deciles.
    - Takeaway for us: try multi-class or ordinal targets (for example, residual-return quintiles per day) rather than only binary sign or regression.
18. [PRAC] Numerai documentation: Feature Neutral Correlation (FNC) and per-era scoring.
    - Link: https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation — [FNC docs](https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation), [Signals scoring definitions](https://docs.numer.ai/numerai-signals/scoring/definitions), [Office hours: target neutralization](https://docs.numer.ai/community/community-built-products/numerai-community-office-hours/office-hours-recaps/ohwa-s01e09)
    - Finding: FNC is the per-era Spearman correlation with the target after neutralizing predictions to a feature subset. FNCv4 in Signals neutralizes against standard factors plus features. High exposure to one feature makes performance depend on that feature's stability, so feature risk is tracked by the mean and std of each feature's per-era correlation with the target. A community recap describes era-by-era target neutralization: regress the target on features within each era and train on the residual.
    - Takeaway for us: evaluate daily IC mean/std (IC Sharpe) and per-feature daily-IC stability. Try partially neutralizing predictions against the most-exposed features, and check whether that raises the worst-month score.

Supporting evidence:
- A 2025 benchmark compares pointwise, pairwise and listwise losses for daily S&P 500 ranking with a Transformer. Its headline results were not retrievable from the abstract. — [arXiv 2510.14156 (Kwiatkowski & Chudziak, preprint)](https://arxiv.org/abs/2510.14156v1)

### Inferences
- **Matching loss to our score (derivation, not a cited result).** For a sign bet s in {-1,+1}, s*r = |r| * (+1 if sign correct, -1 if wrong). So maximizing E[s*r] is exactly maximizing |r|-weighted directional accuracy. The aligned objective is therefore binary cross-entropy on sign(r), with sample_weight = |r|, trained on the same return definition the score uses. The Kaggle Jane Street 2021 winner also credited sample weights (item 25). Clip extreme |r| when weighting, to avoid letting a few event days dominate.
- **The score is not market-neutral (derivation).** mean_i(s_i*r_i) = mean(s)*mean(r) + mean_i[(s_i - mean(s))*(r_i - mean(r))]. The second term is the cross-sectional selection skill that a beta-residual target learns. The first term is a market-timing term set by the net long/short balance of the predictions. With a residual target, the net tilt mean(s) is incidental.
  - Recommended diagnostic: decompose the daily score into these two parts.
  - Possible fixes: force a balanced book (rank and sign around the daily median), or model the timing component separately (for example, with pre-open TAIEX futures or US overnight signals). Then decide the tilt deliberately.
- Combining items 16-18: (1) a daily-grouped rank objective, (2) |r|-weighted classification on the residual-sign target, and (3) multi-class residual quintiles are three cheap, distinct objectives. Each also adds diversity to the bag.

### Gaps
- Poh et al.'s journal venue is not verified.
- The sample period and universe of the FAJ 2026 paper were not visible (paywalled).
- No academic paper was found that directly studies |r|-weighted classification for sign-bet scoring; the alignment above is a derivation.

---

## Q4. Validation and overfitting (PBO/CSCV, deflated Sharpe, Harvey-Liu haircuts, purged/embargoed CV, meta-labeling)

### Takeaway
PBO = 0.12 is encouraging, but it is only as honest as the set of trials fed into CSCV. Combine it with a Deflated Sharpe Ratio that uses the true number of trials, and with Harvey-Liu multiple-testing haircuts, which are severe for low Sharpe ratios. Use purging and an embargo at walk-forward boundaries. Arnott-Harvey-Markowitz stress that the only truly fresh sample is live data, so the post-Nov-13 period is the real test.

### Cited Findings
19. [PUB] Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). "The Probability of Backtest Overfitting." *Journal of Computational Finance* 20(4). DOI 10.21314/jcf.2016.322. Working paper: SSRN 2326253 (2013).
    - Link: https://papers.ssrn.com/abstract=2326253 ; https://www.risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting — [SSRN](https://papers.ssrn.com/abstract=2326253), [eScholarship PDF](https://escholarship.org/content/qt4w1110bb/qt4w1110bb.pdf), [Risk.net](https://www.risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting)
    - Dating conflict: SSRN lists the paper as "forthcoming 2015", while journal records give 2017, vol. 20(4).
    - Finding: proposes PBO, estimated by combinatorially symmetric cross-validation (CSCV), with relatively small estimation errors in examples.
    - Takeaway for us: rerun CSCV with every configuration we tried (all feature-set, target and model variants, including abandoned ones). PBO computed on a curated shortlist is biased downward.
20. [PUB] Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *Journal of Portfolio Management* 40(5): 94-107. DOI 10.3905/jpm.2014.40.5.094. Working paper: SSRN 2460551.
    - Link: https://papers.ssrn.com/abstract=2460551 — [SSRN](https://papers.ssrn.com/abstract=2460551)
    - Finding: the DSR raises the benchmark Sharpe according to the number of trials and adjusts for skewness and kurtosis. Correlated trials reduce the effective number of trials, which is hard to pin down. [MetricGate note](https://metricgate.com/docs/deflated-johnson-sharpe-ratio/)
    - Takeaway for us: report the DSR of the daily score series, with N set to the number of distinct experiments in `submissions/phase2/log.csv` or the experiment folders. Daily sign-bet P&L can be fat-tailed, so the kurtosis term matters.
21. [PUB] Harvey, C. R., & Liu, Y. (2015). "Backtesting." *Journal of Portfolio Management* 42(1), Fall 2015.
    - Link: https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF — [Duke PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF)
    - Finding: converts the Sharpe ratio to a t-stat and applies Bonferroni, Holm or BHY adjustments for multiple tests. The haircut is nonlinear and the flat 50% rule is a "serious mistake". Below an annual Sharpe of 0.4 the haircut is almost always above 50%; above 1.0 it is at most 25%. [CXO summary](https://www.cxoadvisory.com/?p=24128)
    - Takeaway for us: 13 bps/day is likely a high annualized Sharpe for a daily long/short book, so the haircut will be modest. Small increments (+1-2 bps from a new variant) are where multiple testing bites hardest.
22. [PUB, book] López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. ISBN 978-1-119-48208-6.
    - Link: https://toc.uni.li/FLMF049641.pdf (table of contents); ISBN record https://www.lehmanns.de/isbn/978-1-119-48208-6 — [TOC](https://toc.uni.li/FLMF049641.pdf), [ISBN listing](https://www.lehmanns.de/isbn/978-1-119-48208-6)
    - Contents: §7.3 explains why k-fold CV fails in finance; §7.4 covers purged k-fold CV, purging (§7.4.1) and embargo (§7.4.2); §3.6 covers meta-labeling; §12.4 covers combinatorial purged CV (CPCV).
    - Takeaway for us: (a) purge training rows whose feature or label windows overlap the test month, and embargo a few days after each fold; (b) CPCV yields a distribution of out-of-sample paths, which is more informative than one walk-forward path; (c) meta-labeling, a second model predicting whether the primary sign call is right, is mainly a sizing tool and fits poorly with our forced ±1 bets.

Supporting resource:
- [PUB] Arnott, R., Harvey, C. R., & Markowitz, H. (2019). "A Backtesting Protocol in the Era of Machine Learning." *Journal of Financial Data Science* 1(1): 64-74. DOI 10.3905/jfds.2019.1.064. Working paper: SSRN 3275654. — [SSRN](https://papers.ssrn.com/abstract=3275654), [Duke Scholars](https://scholars.duke.edu/publication/1518184)
  - Finding: a seven-part protocol. Form the hypothesis before looking at the data; do not treat ML as a black box; reward good science, not good backtests. Iterating "out-of-sample" tests across variants is itself overfitting, and only live data is truly fresh (per summaries). [Alpha Architect](https://alphaarchitect.com/protocol-to-prevent-quants-gone-wild/), [CXO](https://www.cxoadvisory.com/big-ideas/curbing-data-snooping/)

### Inferences
- **Recommended validation stack:**
  - (1) Walk-forward with a purge and a 1-5 trading-day embargo at each monthly boundary.
  - (2) CSCV/PBO over the full trial log.
  - (3) DSR with N = effective number of trials.
  - (4) Paired daily-score differences between a candidate and the baseline, with a block bootstrap (blocks of about 20 days), to judge whether +1-3 bps is real.
  - (5) A frozen, untouched live period (Nov 13 onward) used once.
- The daily open-to-close label does not overlap across days, so classic label-overlap leakage is small. Leakage is more likely through features: rolling normalizations fit on the full sample, or same-day information timestamped after the open. A purge and embargo still guard the monthly refit boundary.

### Gaps
- The Harvey-Liu volume and page numbers were not confirmed beyond "Fall 2015" (vol. 42(1) per the Duke-hosted article series).
- No source was found that applies PBO specifically to daily cross-sectional sign-bet scores.

---

## Q5. Text/LLM-based return prediction and whether news helps at the daily horizon

### Takeaway
LLM-scored news headlines predict next-day US returns, and LLM embeddings beat word-based methods across 16 markets. The effect is strongest in small stocks and on bad news, and it is fading as LLM adoption rises. For 50 large Taiwan caps traded open-to-close, most overnight news is likely priced at the open auction, so expected gains are modest and depend on fresh, intraday, or pre-open news with precise timestamps.

### Cited Findings
23. [PRE/WP] Lopez-Lira, A., & Tang, Y. (2023; latest arXiv v6, Oct 2025). "Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models." arXiv 2304.07619 (also on SSRN).
    - Link: https://arxiv.org/abs/2304.07619 — [arXiv v5](https://arxiv.org/abs/2304.07619v5), [arXiv v6 PDF](https://arxiv.org/pdf/2304.07619v6)
    - Finding: ChatGPT good/bad/neutral scores on headlines predict out-of-sample daily returns and subsume traditional sentiment methods; GPT-1, GPT-2 and BERT cannot. Predictability is stronger for smaller stocks and bad news, consistent with limits to arbitrage. In v6, strategy returns decline as LLM adoption rises.
    - The claims change across versions, so cite a specific version.
    - Takeaway for us: news edge concentrates where we are not (small caps) and is decaying. Large-cap Taiwan open-to-close is a weak use case.
24. [WP] Chen, Y., Kelly, B. T., & Xiu, D. (2022/2023). "Expected Returns and Large Language Models." Working paper.
    - Link: [Bohrium listing](https://www.bohrium.com/paper-details/expected-returns-and-large-language-models/1126027918523236353-2000000); [Wharton Jacobs Levy discussion slides (S. Z. Li)](https://jacobslevycenter.wharton.upenn.edu/wp-content/uploads/2024/09/ExpectedReturnAndLLM_Discussion_SophiaZhengziLi_NoPause.pdf); [Kelly's Wharton slides](https://jacobslevycenter.wharton.upenn.edu/wp-content/uploads/2024/09/Kelly-WhartonJL.pdf)
    - Finding: contextualized LLM embeddings of news text (ChatGPT, LLaMA, LLaMA 2, RoBERTa, BERT) predict returns better than word-based models (Word2vec, SESTM, LM dictionary), partly because word-based methods fail on negation.
      - Fresh-news strategies earn higher Sharpe ratios.
      - Returns respond slowly to news.
      - Coverage is 16 global equity markets and 13 languages, using Thomson Reuters news (per the discussion slides).
    - Takeaway for us: if news is tried, use embeddings (for example, of Chinese-language headlines) as GBDT features, filtered to news timestamped before 09:00 Taipei time. Expect the gain to concentrate in "fresh" news.

### Inferences
- The open-to-close horizon removes the overnight jump, which is where most headline information is absorbed. Any LLM signal has to work through intraday underreaction, which Chen-Kelly-Xiu's "slow response to news" finding supports in principle. For mega-caps this is likely small. Cost and benefit favor trying it last, after the target and objective changes in Q3.
- A cheaper proxy for news: an abnormal pre-open or overnight gap combined with volume or attention variables may capture much of the same information without NLP.

### Gaps
- The SSRN abstract ID for Chen-Kelly-Xiu could not be verified (SSRN returned 403; the Oxford page is retired). Its publication status is unknown.
- Whether Taiwan is among the 16 markets was not verified.
- No study was found that measures LLM news predictability for open-to-close (intraday-session) returns specifically.
- An ABFER 2024 discussion deck on "Large Language Models and Return Prediction in China" exists, but the underlying paper was not verified. [ABFER slides](https://abfer.org/media/abfer-events-2024/cmd/Large-Language-Models-and-Return-Prediction-in-China_slides_discuss_YinanSu.pdf)

---

## Q6. Lessons from public financial forecasting competitions (Jane Street, Optiver, Ubiquant, Numerai, M6)

### Takeaway
The best-documented lessons:
- Online or frequent refitting was the single largest gain in Jane Street 2024 (per one top write-up).
- In Jane Street 2021, the winner used a supervised-autoencoder MLP blended with XGBoost, plus noise augmentation and sample weights.
- Ensembling added little in both competitions.
- In the M6 competition (live, 100 assets), most participants could not reliably forecast relative performance or beat the market. Pooled crowd forecasts and risk models added value.

### Cited Findings
25. [PRAC] Kaggle Jane Street competitions, from secondary sources (the original Kaggle threads could not be fetched).
    - Jane Street Market Prediction (2020-21): 1st of 4,245 teams was Yirun Zhang, "Training Supervised Autoencoder with MLP" (Kaggle discussion 224348).
      - Method: a supervised autoencoder trained jointly with an MLP, with encoder features concatenated to the raw features, multitask targets, and the supervised autoencoder fit inside each CV fold to avoid label leakage.
      - Credited for the gains: Gaussian-noise augmentation and sample weights.
      - Final submission: blended with XGBoost.
      - Common practice across top write-ups: purged/embargoed time-series CV, seed × architecture ensembles with median blends, and auxiliary targets.
      - Sources: [research-note summary](https://vankyle00.github.io/trading-models/docs/concepts/02-jane-street-key-concepts.html); [Numerai forum replication](https://forum.numer.ai/t/autoencoder-and-multitask-mlp-on-new-dataset-from-kaggle-jane-street/4338)
    - Jane Street Real-Time Market Data Forecasting (2024-25):
      - Metric: sample-weighted zero-mean R² on responder_6. [HKUST course handout](https://aifin-hkust.github.io/project3/project3.JS_forecast.pdf)
      - E. Volkova's write-up: GRU over each day's sequence, four auxiliary responders, market-average and rolling features, and CV with a 200-date gap holdout.
      - Online learning with daily refits gave +0.008 CV. Feature work gave about +0.003, auxiliary targets about +0.002, and ensembling only +0.0007.
      - Her final placement and the overall winner were not verified.
      - Sources: [summary page](https://vankyle00.github.io/trading-models/docs/concepts/02-jane-street-key-concepts.html); [repo](https://github.com/evgeniavolkova/kagglejanestreet)
26. [PUB] Makridakis, S., Spiliotis, E., Hollyman, R., Petropoulos, F., Swanson, N., & Gaba, A. (2025). "The M6 Forecasting Competition: Bridging the Gap between Forecasting and Investment Decisions." *International Journal of Forecasting* 41(4): 1315-1354. DOI 10.1016/j.ijforecast.2024.11.002. Preprint: arXiv 2310.13357.
    - Link: https://doi.org/10.1016/j.ijforecast.2024.11.002 ; https://arxiv.org/abs/2310.13357 — [arXiv](https://arxiv.org/pdf/2310.13357), [RePEc](https://econpapers.repec.org/RePEc:eee:intfor:v:41:y:2025:i:4:p:1315-1354)
    - Setup: a live competition, Feb 2022-Feb 2023, on 100 assets, with about 100,000 submissions and $300K in prizes. [UNIC M6 page](https://www.unic.ac.cy/iff/research/forecasting/m-competitions/m6/)
    - Finding: participants struggled to forecast relative performance and to beat the market consistently. Submitted forecasts were only weakly linked to investment decisions. Information exchange, "wisdom of crowds" and risk models added value.
    - Companion paper: Maung & Swanson, IJF 41(4): 1355-1382, surveys financial forecasting models. [RePEc](https://econpapers.repec.org/RePEc:eee:intfor:v:41:y:2025:i:4:p:1355-1382)
    - Takeaway for us: a sober prior that relative-performance skill is rare and noisy, and a reason to judge improvements with paired tests (Q4).
- The Numerai per-era and neutralization practice is covered in item 18. — [FNC docs](https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation)

### Inferences
- **Refit cadence.** The clearest competition lesson for us is to retrain more often. In Jane Street 2024, daily refits outweighed every other component in the cited write-up. Our monthly walk-forward could test weekly or daily incremental updates: LightGBM continued training on the latest days, or a rolling window refit weekly, possibly with recency-weighted samples.
- **Auxiliary targets and augmentation.** Multitask or auxiliary targets and noise augmentation help NN members. For us the analogues are training jointly on related returns (overnight, close-to-close, first-hour, residual vs raw) and adding feature-noise augmentation to the MLP. This could raise the MLP's diversity relative to the GBDT.
- **Ensembling.** It added little in Jane Street 2024 (+0.0007) and adds only 1-3 bps for us. Ensemble gains appear small once the base model is good, so effort is better spent on targets, refit cadence and new data.

### Gaps
- The Optiver "Trading at the Close" (2023) 1st-place write-up could not be retrieved. Kaggle discussion pages render only titles to the fetch tool, and searches returned only lower-ranked or student write-ups. One student team used LightGBM with purged 5-fold CV (187/4,034). [slides](https://docs.google.com/presentation/d/1C6eS-og4hsXxU47HZJNA90A4Y6jZf_6M/htmlpresent)
- The Ubiquant Market Prediction (2022) winning solution was not found in any search; no claims are made.
- The official Jane Street 2024 winner and its method were not verified.
- The Jane Street 2020-21 utility-metric formula was not verified from a primary source.
