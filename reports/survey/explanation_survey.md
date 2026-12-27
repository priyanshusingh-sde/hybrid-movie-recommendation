# Anonymous, Consent-Based Explanation Evaluation Survey (`n = 10–15` Classmates)

> **Purpose:** Evaluate whether truthful explanations shown by the CineHybrid demo improve **trust, understandability, perceived helpfulness, and willingness to explore** compared with no explanation.
> **Ethics & Privacy:** Completely **anonymous**, **voluntary**, **no PII collected** (no name, email, roll number, or IP stored), and **opt-out / withdraw anytime** prior to submission. Assign random participant codes (`P01`–`P15`).

---

## 1. Informed Consent Sheet (Shown Before Survey Starts)

**Study Title:** *Evaluating Truthful Explanations in a Hybrid Movie Recommendation Engine*
**Participation:** Voluntary; takes ~8–10 minutes. You may skip any question or stop at any time without penalty.
**Data Collected:** Only your anonymous participant code (`P01`–`P15`), self-reported movie-watching frequency, and 1–5 Likert ratings + optional short non-identifying comments on 4 explanation styles. **No names, emails, login credentials, or MovieLens IDs are linked to your answers.**
**Data Storage & Use:** Stored locally in `responses.csv` for aggregate final-year project analysis only (reported solely as group medians, means, and confidence intervals). Data is deleted after project grading unless anonymized aggregates appear in the thesis.

**Consent Checkbox (Required):**
- [ ] *I am 18 or older, I have read the information above, and I voluntarily consent to participate anonymously.*

---

## 2. Study Design (Within-Subjects, Counterbalanced)

Each participant views **4 recommended movies** from a live CineHybrid session (same recommender quality, **4 explanation conditions**, order rotated via Latin Square to avoid position bias):

| Condition Code | What Is Shown | Truthful Source |
| --- | --- | --- |
| `C0_none` | Title, year, genres, generated title card — **no explanation** | Control baseline |
| `C1_closest_liked` | *"Close to Star Wars: Episode VI (1983) (cosine 0.88)"* | `minilm_full` / `tfidf_title_plot` cosine |
| `C2_genres_tags` | *"Shares genres (Action, Adventure) & tags (action, fantasy)"* | Exact genre & pre-`2008Z` tag intersection |
| `C3_shap` | *"Strong latent-factor match (ALS) (+0.88 SHAP)"* | Native LightGBM `pred_contrib=True` |
| `C4_combined` *(optional)* | All 3 truthful reasons together (matches live app *"Why this movie?"* modal) | Combined live UI |

---

## 3. Questionnaire Items (5-Point Likert: `1 = Strongly Disagree` → `5 = Strongly Agree`)

Ask after **each** condition card:

1. **Understandability:** *"I clearly understand why this movie was recommended to me."* (`1–5`)
2. **Trust:** *"This explanation makes me trust the recommender's suggestion."* (`1–5`)
3. **Helpfulness:** *"This explanation helps me decide whether to watch or skip this movie."* (`1–5`)
4. **Persuasiveness / Discovery:** *"I would consider trying this movie even if I had not heard of it."* (`1–5`)
5. **Clarity / Non-jargon:** *"The wording is easy to read without technical knowledge."* (`1–5`)

Final preference questions (once per participant):
6. **Preferred condition:** *"Which explanation style did you prefer overall?"* (`C0` / `C1` / `C2` / `C3` / `C4`)
7. **Open feedback (optional, do NOT include identifying info):** *"What made an explanation helpful or confusing?"*

---

## 4. Analysis Plan (`analyze_survey.py`)
- Report **median, mean, and IQR** per condition across `n = 10–15` participants.
- Run **non-parametric Friedman test** across conditions (`C0`–`C3`), followed by **paired Wilcoxon signed-rank tests** vs. `C0_none` with **Holm-Bonferroni correction** (`α = 0.05`).
- Report exact `n` and treat results cautiously as **small-sample formative evidence** (not generalizable population claims).
- **Status:** Survey instrument & analysis script are **ready for classroom administration** (`0` responses collected yet — **no synthetic responses fabricated!**).
