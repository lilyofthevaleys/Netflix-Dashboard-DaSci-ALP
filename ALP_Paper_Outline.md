# ALP Paper Outline — Netflix Mature-Content Classification

**Target venue format:** JUISI (https://journal.uc.ac.id/index.php/JUISI)
**Length:** 8–10 pages · **Turnitin similarity:** ≤ 25% · **GenAI:** allowed (disclose use)
**Structure follows CRISP-DM**, matching the notebook.

> How to use this: each `###` section below is a paper section. The *Write* bullets tell you what to put there; the *Pull from notebook* bullets tell you which cell/output to cite or screenshot. Large figures (correlation heatmap, full charts) go in the **Appendix**, not the body.

---

## Title & Authors
- **Working title:** *Predicting Mature Content on Netflix Using Logistic Regression, K-Nearest Neighbors, and Naive Bayes: A CRISP-DM Approach*
- Author names + ISB student IDs (max 3) + institution line.

## Abstract (≈150–200 words, 1 paragraph)
- Write last. State: problem (auto-flag mature titles), dataset (Netflix titles, n≈8,717 after cleaning), method (CRISP-DM; 3 classifiers), headline result (best model + accuracy/F1/ROC-AUC), and the practical takeaway.
- 4–6 **keywords**: data science; classification; CRISP-DM; content moderation; Naive Bayes; Netflix.

---

### 1. Introduction (≈1 page) → maps to *Business Understanding*
- **Write:** background on streaming-content maturity ratings and why automatic classification matters (parental controls, regional compliance, recommendation safety).
- State the **research problem** and **objective**: classify a title as mature (`TV-MA`, `R`, `NC-17`) vs non-mature.
- List **contributions** (a reproducible CRISP-DM pipeline; comparison of 3 taught classifiers; a deployed Streamlit app).
- **Pull from notebook:** Section 0 (Business Understanding) — problem, objective, success criteria, stakeholders.

### 2. Related Work / Literature Review (≈0.5–1 page)
- **Write:** 4–6 short citations on content classification / text-and-metadata classification / the three algorithms. Use course references (Provost & Fawcett 2013; Delen, Turban & Sharda 2018) plus 2–3 recent papers.
- Keep paraphrased and cited — this is the highest Turnitin-risk section, so write in your own words.

### 3. Methodology (≈2–3 pages) → *Data Understanding + Data Preparation + Modeling*
**3.1 Dataset**
- **Write:** source (UCI/Kaggle Netflix titles), size, columns, license. State the unit of analysis (one title = one row).
- **Pull:** Section 1–2 outputs (shape, dtypes, missing-value table).

**3.2 Data Understanding (EDA)**
- **Write:** key patterns — Movie vs TV split, release-year distribution, rating distribution, class balance (54% non-mature / 46% mature).
- **Pull:** Section 5 (univariate) + Section 6 (multivariate) charts; **put the correlation heatmap in the Appendix**.

**3.3 Data Preparation**
- **Write:** cleaning (duration-in-rating fix, duplicate removal, dropping `NR`/`UR`), target definition, the three derived features (`duration_value`, `main_country`, `main_genre`, `content_age`), missing-value strategy (median / `Unknown`), one-hot encoding with rare-category grouping, manual standardisation using **training statistics only** (no leakage).
- **Pull:** Sections 3, 4, 7. State final feature-matrix shape (n=8,717 × 82).

**3.4 Modeling**
- **Write:** the three algorithms (Logistic Regression, K-NN, Naive Bayes) with a 1–2 sentence intuition each + the equation if you want depth. State the 80/20 stratified split and `random_state=42` for reproducibility.
- **Pull:** Sections 8, 9.

**3.5 Evaluation Metrics**
- **Write:** define accuracy, precision, recall, F1, ROC-AUC, and the confusion matrix. Justify why **recall on the mature class** is the priority metric (false negative = mature shown as safe).

### 4. Results and Discussion (≈2 pages) → *Evaluation*
- **Write:** results table (below), declare the best model by F1, interpret the confusion matrix, and discuss the precision/recall trade-off in business terms.
- Discuss **limitations:** only metadata features (no script/subtitle text); `duration_value` mixes minutes and seasons; first-listed country/genre loses multi-label information.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Naive Bayes | 0.642 | 0.574 | **0.855** | **0.687** | 0.737 |
| Logistic Regression | 0.697 | 0.661 | 0.702 | 0.681 | 0.784 |
| K-Nearest Neighbors | **0.704** | 0.681 | 0.672 | 0.676 | **0.789** |

> Note the framing choice: Naive Bayes wins on **F1 and recall** (best for catching mature content), while K-NN wins on **accuracy and ROC-AUC**. State which you select and *why* — for a parental-control use case, recall-first argues for Naive Bayes. Re-run the notebook before final submission and paste the exact numbers, since they can shift slightly.

- **Pull:** Section 9 results table, Section 11 classification report + confusion matrix.

### 5. Deployment (≈0.5 page) → *Deployment*
- **Write:** describe the Streamlit app — sidebar inputs, prediction output, embedded EDA charts, Community Cloud hosting, and the monitoring/retraining plan.
- **Pull:** Section 12 + a screenshot of the running app.

### 6. Conclusion and Future Work (≈0.5 page)
- **Write:** restate objective, best result, and 3 concrete future improvements (add text features from `description`, multi-label genre encoding, try cross-validation / hyperparameter tuning).

### References
- JUISI/IEEE style. ≥ 8 references. Include the dataset citation and the course textbooks.

### Appendix
- Full correlation heatmap, full EDA charts, and (optional) key code snippets. Python code need **not** appear in the body.

---

## Pre-submission checklist
- [ ] 8–10 pages in JUISI template
- [ ] Turnitin ≤ 25% (paraphrase Related Work; cite everything)
- [ ] GenAI use disclosed if required
- [ ] Numbers in the Results table match a fresh notebook run
- [ ] Large figures moved to Appendix
- [ ] Streamlit app deployed + screenshot included
- [ ] Author list + IDs + teamwork roles
