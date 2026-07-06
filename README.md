# 🎬 Netflix Global Top 10 — Viewership Analysis (2021–2026)

An end-to-end data analysis project exploring five years of Netflix's weekly Top 10 rankings — covering data cleaning, feature engineering, exploratory data analysis, statistical hypothesis testing, and an interactive Power BI dashboard.

---

## 📌 Project Overview

Netflix publishes weekly Top 10 charts across Films and TV, in English and Non-English categories. This project cleans and enriches that raw weekly data to answer questions like:

- Do TV Series outperform Movies in viewership?
- Is there seasonality in what people watch?
- Does runtime length affect how long a title stays popular?
- Has overall viewership actually grown over the years?
- Are Movies vs TV Series watched differently across languages?

The analysis is backed by formal statistical tests (not just charts) so every insight below has a p-value behind it.

---

## 🗂️ Dataset

- **Source:** [Weekly Netflix Top 10 rankings](https://www.netflix.com/tudum/top10/most-popular)
- **Time range:** 2021–2026 (weekly intervals)
- **Rows:** ~10,440 (raw) → cleaned and deduplicated
- **Raw columns:** `week`, `category`, `weekly_rank`, `show_title`, `season_title`, `weekly_hours_viewed`, `runtime`, `weekly_views`, `cumulative_weeks_in_top_10`

### Engineered columns include:
`content_type`, `language`, `content_group` (Movie / TV_Show / Experimental), `structure_type`, `is_limited_series`, `runtime_bin`, `week_number`, `month`, `quarter`, `year`, `weeks_since_debut`, `rank_change`, `rank_volatility_4wk`, `peak_rank_achieved`, `decay_ratio_vs_peak`, `total_weeks_in_top10`, `hours_viewed_per_runtime_min`, `zscore_within_week`, `engagement_volume`, and more.

---

## 🧹 Data Cleaning Summary

| Step | Action | Reason |
|---|---|---|
| Dropped `weekly_views` | Column removed | ~39% missing, redundant with hours viewed / runtime |
| Whitespace stripped | All string columns trimmed | Raw export had inconsistent padding causing false duplicates |
| Runtime == 0 | Rows dropped | Data entry errors, not legitimate short content |
| Missing runtime | Imputed with **group-specific median** (Movie / TV_Show / Experimental) | A single global median would distort each content type's typical runtime |
| `category` column | Split into `content_type` + `language` via regex | Raw format was `"Films (English)"` — needed as separate filterable fields |
| `season_title` | Parsed into `structure_type`, `structure_number`, `is_limited_series` | Enables grouping by season/part/chapter structure |
| Outliers | Flagged (not removed) via IQR method, separately for Movies and TV Series | Preserves mega-hits for analysis instead of deleting valid extreme performers |

---

## 🔬 Feature Engineering Highlights

- **Rank dynamics:** week-over-week rank change, 4-week rank volatility, peak rank achieved
- **Lifecycle tracking:** weeks since debut, decay ratio vs. peak performance
- **Normalization:** hours viewed per runtime minute (fair Movie vs TV comparison), z-score and percentile rank within each week's cohort
- **Runtime binning:** Short / Medium / Long / Very Long, using domain-informed thresholds (0–1.5hr, 1.5–2hr, 2–2.5hr, 2.5hr+)
- **Interaction features:** content type × language, runtime bin × content type combos

---

## 📊 Key Insights

| # | Insight | Test Used | Result |
|---|---|---|---|
| 1 | TV Series draw ~2.5x more hours than Movies (median 16.7M vs 6.7M hrs) | Mann-Whitney U | ✅ Significant (p < 0.001) |
| 2 | Longer runtime correlates with higher viewership | Pearson & Spearman Correlation | ✅ Significant (ρ = 0.508, p < 0.001) |
| 3 | No significant year-over-year growth trend in total viewership | Linear Regression | ❌ Not significant (p = 0.71, R² = 0.04) |
| 4 | Language mix (English/Non-English) has shifted significantly across years | Chi-Square Test | ✅ Significant (p < 0.001) |
| 5 | December and January see significantly higher viewership (holiday effect) | ANOVA + Tukey HSD | ✅ Significant (p < 0.001) |
| 6 | A better peak rank strongly predicts longer Top-10 lifespan | Spearman Correlation | ✅ Significant (ρ = -0.754, p < 0.001) |
| 7 | Runtime bin significantly affects how long a title stays in the Top 10 | One-Way ANOVA | ✅ Significant (p < 0.001) |
| 8 | Content type and language are not independent — Experimental content skews Non-English | Chi-Square Test | ✅ Significant (p < 0.001) |
| 9 | Only ~8.5% of weekly entries qualify as "mega-hit" outliers | IQR Outlier Detection | Long-tail, hit-driven distribution confirmed |

> Full statistical output (test statistics, exact p-values) available in [`hypothesis_test_summary.csv`](./hypothesis_test_summary.csv).

---

## 📈 Power BI Dashboard

An interactive 4-page dashboard was built on top of the cleaned dataset:

1. **Overview** — KPI cards, total hours viewed trend, content type split over time
2. **Seasonality & Trends** — monthly seasonality, YoY comparison, quarterly trends, holiday period impact
3. **Title Performance** — rank trajectory per title, peak rank leaderboard, decay ratio visualization
4. **Language & Content Deep Dive** — language share, content type × language matrix, runtime bin performance

**Key DAX measures used:** `Total Hours Viewed`, `YoY Growth %`, `Peak Rank`, `Decay Ratio vs Peak`, `Total Weeks In Top10`, `% Non-English Share`, `Estimated Views`

*(Dashboard screenshots / `.pbix` file available in [`/powerbi`](./powerbi) folder.)*

---

## 🛠️ Tech Stack

- **Python:** pandas, numpy, matplotlib, seaborn, scipy, statsmodels
- **Power BI:** DAX, Power Query, data modeling
- **Statistical methods:** Chi-Square, Mann-Whitney U, One-Way ANOVA, Tukey HSD, Pearson/Spearman Correlation, Linear Regression

---



## 🚀 How to Run

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels openpyxl
python notebooks/netflix_analysis_polished.py
```

This will regenerate the cleaned dataset, all EDA charts, and the hypothesis test summary CSV.

---

## 📌 Limitations & Next Steps

- Runtime and viewership data reflect only titles that made the weekly Top 10 — this excludes the "long tail" of Netflix's full catalog, so findings apply specifically to hit-driven content, not overall platform behavior.
- Seasonal effects are based on aggregate months across years; a deeper time-series decomposition (trend/seasonal/residual) could refine this further.
- Future work: build a predictive model estimating a title's likely `total_weeks_in_top10` using early-week rank and viewership signals.

---

## 📄 License

This project is for educational/portfolio purposes. Netflix Top 10 data is publicly published by Netflix.
