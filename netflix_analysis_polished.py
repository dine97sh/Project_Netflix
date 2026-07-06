"""
====================================================================================
 NETFLIX GLOBAL TOP 10 DATASET — DATA CLEANING, FEATURE ENGINEERING, EDA & INSIGHTS
====================================================================================
Author: [Your Name]
Dataset: Weekly Netflix Top 10 rankings (2021-2026)

This script performs, in order:
  1. Data loading & cleaning
  2. Feature extraction from raw category/season strings
  3. Missing value handling (runtime imputation by content type)
  4. Outlier detection (mega-hit identification via IQR)
  5. Feature engineering (time-based, rank dynamics, normalization)
  6. Exploratory Data Analysis (distributions, trends, comparisons)
  7. Hypothesis testing (statistical significance behind each insight)

Run top to bottom. Each section is independent enough to re-run individually
once `df` has been built.
====================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

sns.set_style("whitegrid")
pd.set_option('display.max_columns', None)


# ====================================================================================
# SECTION 1: LOAD & INITIAL CLEAN
# ====================================================================================

# Load raw export (weekly rank data pulled from Netflix's public Top 10 reports)
df = pd.read_excel("raw_data.xlsx")   # <-- update path as needed

print(f"Raw shape: {df.shape}")
print(df.info())
print("\nMissing values per column:\n", df.isnull().sum())

# 'weekly_views' is mostly redundant with 'weekly_hours_viewed' / 'runtime' and has
# heavy missingness (39% null) — drop it rather than impute an unreliable derived metric.
df = df.drop(columns=['weekly_views'])

# Strip whitespace from all fields (raw export had inconsistent padding, which
# caused duplicate-looking categories like "Films (English) " vs "Films (English)")
df = df.map(lambda x: str(x).strip())

# Standardize column name and sort chronologically per title
df = (
    df.rename(columns={'week': 'date'})
      .sort_values(by=['show_title', 'date'], ignore_index=True)
)
df['date'] = pd.to_datetime(df['date'])

print(f"\nCleaned shape: {df.shape}")
print(f"Duplicate rows: {df.duplicated().sum()}")


# ====================================================================================
# SECTION 2: DATE-DERIVED FEATURES
# ====================================================================================

df['week_number'] = df['date'].dt.isocalendar().week
df['month'] = df['date'].dt.strftime('%b')   # 3-letter month abbreviation (Jan, Feb...)
df['quarter'] = df['date'].dt.quarter
df['year'] = df['date'].dt.year


# ====================================================================================
# SECTION 3: PARSE CATEGORY & SEASON INFO
# ====================================================================================

# Raw 'category' column looks like "Films (English)" or "TV (Non-English)".
# Split it into two clean, independently-filterable columns.
df[['content_type', 'language']] = df['category'].str.extract(r'^(Films|TV)\s*\((.*?)\)$')

# 'season_title' raw text looks like "Season 2", "Part 1", "Limited Series", etc.
# Extract the structural label (Season/Part/Chapter/Volume) and the numeric index.
df['structure_type'] = df['season_title'].str.extract(r'(Season|Part|Chapter|Vol|Volume)', expand=False)
df['structure_number'] = df['season_title'].str.extract(r'(\d+)', expand=False)
df['is_limited_series'] = df['season_title'].str.contains('Limited', case=False, na=False)

# Rows with no season info at all are movies (single-release, no "structure")
df['structure_type'] = df['structure_type'].fillna('Movie')

# Roll the granular structure_type up into a simpler top-level grouping for analysis.
# Anything that isn't a clean "Movie" or "Season" (e.g. Part/Chapter/Volume-based
# releases) is flagged as 'Experimental' since it doesn't fit the standard mold.
def simplify_structure(structure):
    if structure == 'Movie':
        return 'Movie'
    elif structure == 'Season':
        return 'TV_Show'
    else:
        return 'Experimental'

df['content_group'] = df['structure_type'].apply(simplify_structure)

print("\nContent group breakdown:")
print(df['content_group'].value_counts())


# ====================================================================================
# SECTION 4: TYPE CONVERSION
# ====================================================================================

df = df.astype({
    'weekly_rank': int,
    'weekly_hours_viewed': float,
    'runtime': float,
    'cumulative_weeks_in_top_10': int,
})


# ====================================================================================
# SECTION 5: HANDLE ZERO / MISSING RUNTIME
# ====================================================================================

# Runtime == 0 is a data entry error, not a legitimate value — drop those rows
# rather than impute, since we can't distinguish a true short clip from bad data.
zero_runtime_count = (df['runtime'] == 0).sum()
print(f"\nRows with runtime == 0 (dropped): {zero_runtime_count}")
df = df[df['runtime'] != 0]

# For remaining missing runtimes, impute using the MEDIAN runtime of that
# content group specifically — Movies, TV Shows, and Experimental titles have
# very different typical runtimes, so a single global median would distort each group.
runtime_medians = df.groupby('content_group')['runtime'].median()
print("\nMedian runtime by content group (used for imputation):")
print(runtime_medians)

for group, median_val in runtime_medians.items():
    mask = (df['content_group'] == group) & (df['runtime'].isna())
    df.loc[mask, 'runtime'] = median_val

print(f"\nRemaining missing runtime values: {df['runtime'].isna().sum()}")


# ====================================================================================
# SECTION 6: RUNTIME BINS
# ====================================================================================

bins = [0, 1.5, 2, 2.5, float('inf')]
labels = ['Short', 'Medium', 'Long', 'Very Long']
df['runtime_bin'] = pd.cut(df['runtime'], bins=bins, labels=labels)

print("\nRuntime bin distribution:")
print(df['runtime_bin'].value_counts())


# ====================================================================================
# SECTION 7: OUTLIER / MEGA-HIT DETECTION (IQR METHOD)
# ====================================================================================

df['weekly_hours_viewed_millions'] = df['weekly_hours_viewed'] / 1_000_000

def iqr_outlier_threshold(series):
    """Return the upper IQR fence (Q3 + 1.5*IQR) used to flag mega-hit outliers."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q3 + 1.5 * iqr

overall_threshold = iqr_outlier_threshold(df['weekly_hours_viewed_millions'])
df['is_mega_hit'] = df['weekly_hours_viewed_millions'] > overall_threshold

print(f"\nOverall mega-hit threshold: {overall_threshold:.2f}M hours/week")
print(f"Number of mega-hit rows: {df['is_mega_hit'].sum()} "
      f"({df['is_mega_hit'].mean()*100:.1f}% of all rows)")

# Mega-hit thresholds differ meaningfully by content group (TV shows naturally
# accumulate more hours since they have more runtime and multiple episodes),
# so compute group-specific thresholds too for fair "hit" classification.
for group in ['Movie', 'TV_Show']:
    subset = df.loc[df['content_group'] == group, 'weekly_hours_viewed_millions']
    threshold = iqr_outlier_threshold(subset)
    hit_count = (subset > threshold).sum()
    print(f"  {group}: threshold={threshold:.2f}M | mega-hit rows={hit_count}")


# ====================================================================================
# SECTION 8: FEATURE ENGINEERING — TIME & RANK DYNAMICS
# ====================================================================================

# Weeks since a title first appeared in the Top 10 (tracks lifecycle stage)
df['first_seen_week'] = df.groupby('show_title')['week_number'].transform('min')
df['weeks_since_debut'] = df['week_number'] - df['first_seen_week']

# Week-over-week momentum per title
df['hours_viewed_prev_week'] = df.groupby('show_title')['weekly_hours_viewed'].shift(1)
df['hours_viewed_wow_change'] = df['weekly_hours_viewed'] - df['hours_viewed_prev_week']
df['hours_viewed_wow_pct_change'] = df.groupby('show_title')['weekly_hours_viewed'].pct_change()

# Rank movement: positive = climbing the chart, negative = falling
df['prev_week_rank'] = df.groupby('show_title')['weekly_rank'].shift(1)
df['rank_change'] = df['prev_week_rank'] - df['weekly_rank']

# Rolling 4-week rank volatility — how stable/unstable a title's position is
df['rank_volatility_4wk'] = (
    df.groupby('show_title')['weekly_rank']
      .transform(lambda x: x.rolling(window=4, min_periods=2).std())
)

# Best rank a title ever achieved, and the week it happened
df['peak_rank_achieved'] = df.groupby('show_title')['weekly_rank'].transform('min')
peak_week_map = (
    df.loc[df.groupby('show_title')['weekly_rank'].idxmin(), ['show_title', 'week_number']]
      .rename(columns={'week_number': 'week_of_peak_rank'})
)
df = df.merge(peak_week_map, on='show_title', how='left')

# Normalized viewership: hours viewed per minute of runtime (fair Movie vs TV comparison)
df['hours_viewed_per_runtime_min'] = df['weekly_hours_viewed'] / df['runtime']
df['estimated_views'] = df['weekly_hours_viewed'] / df['runtime']

# How a title's weekly performance compares to everything else released that same week
df['zscore_within_week'] = (
    df.groupby('date')['weekly_hours_viewed']
      .transform(lambda x: (x - x.mean()) / x.std(ddof=0))
)
df['percentile_rank_within_week'] = (
    df.groupby('date')['weekly_hours_viewed'].rank(pct=True)
)

# Peak hours viewed & decay ratio (how far a title has faded from its best week)
df['peak_hours_viewed'] = df.groupby('show_title')['weekly_hours_viewed'].transform('max')
df['decay_ratio_vs_peak'] = df['weekly_hours_viewed'] / df['peak_hours_viewed']

# Total lifetime longevity in the Top 10 (final cumulative count per title)
df['total_weeks_in_top10'] = df.groupby('show_title')['cumulative_weeks_in_top_10'].transform('max')

# Interaction & volume features
df['content_type_language_combo'] = df['content_group'] + " | " + df['language']
df['runtime_bin_content_type_combo'] = df['runtime_bin'].astype(str) + " | " + df['content_group']
df['runtime_minutes'] = df['runtime'] * 60
df['engagement_volume'] = df['runtime'] * df['cumulative_weeks_in_top_10']

print(f"\nFinal engineered dataset shape: {df.shape}")


# ====================================================================================
# SECTION 9: SAVE CLEANED DATASET
# ====================================================================================

df.to_csv("netflix_cleaned_engineered.csv", index=False)
print("\nSaved cleaned & engineered dataset to netflix_cleaned_engineered.csv")


# ====================================================================================
# SECTION 10: EXPLORATORY DATA ANALYSIS
# ====================================================================================

# --- 10.1 Distribution of weekly hours viewed ---
plt.figure(figsize=(8, 5))
sns.histplot(df['weekly_hours_viewed_millions'], bins=30, kde=True)
plt.title("Distribution of Weekly Hours Viewed (Millions)")
plt.xlabel("Hours Viewed (Millions)")
plt.show()
print(f"Skew: {df['weekly_hours_viewed_millions'].skew():.2f} | "
      f"Kurtosis: {df['weekly_hours_viewed_millions'].kurt():.2f}")
# High positive skew confirms a long-tail, hit-driven distribution.

# --- 10.2 Outlier check via boxplot ---
plt.figure(figsize=(8, 2))
plt.boxplot(df['weekly_hours_viewed_millions'], vert=False)
plt.title("Outliers in Weekly Hours Viewed")
plt.show()

# --- 10.3 Movies vs TV Series comparison ---
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x='content_group', y='weekly_hours_viewed')
plt.yscale('log')
plt.title("Weekly Hours Viewed: Movies vs TV Series (log scale)")
plt.show()

# --- 10.4 Language share over time ---
lang_year = df.groupby(['year', 'language'])['weekly_hours_viewed'].sum().unstack()
lang_year_pct = lang_year.div(lang_year.sum(axis=1), axis=0) * 100
lang_year_pct.plot(kind='bar', stacked=True, figsize=(9, 5), colormap='Set2')
plt.title("Language Share of Total Hours Viewed by Year")
plt.ylabel("% Share")
plt.show()

# --- 10.5 Monthly seasonality ---
month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
monthly_avg = df.groupby('month')['weekly_hours_viewed'].mean().reindex(month_order)
plt.figure(figsize=(9, 5))
sns.barplot(x=monthly_avg.index, y=monthly_avg.values, hue=monthly_avg.index,
            palette='coolwarm', legend=False)
plt.title("Average Weekly Hours Viewed by Month")
plt.show()

# --- 10.6 Runtime vs viewership ---
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='runtime', y='weekly_hours_viewed', hue='content_group', alpha=0.4)
plt.title("Runtime vs Weekly Hours Viewed")
plt.show()

# --- 10.7 Peak rank vs longevity ---
title_summary = df.groupby('show_title').agg(
    peak_rank=('weekly_rank', 'min'),
    total_weeks=('cumulative_weeks_in_top_10', 'max'),
    total_hours=('weekly_hours_viewed', 'sum'),
    content_group=('content_group', 'first'),
    language=('language', 'first'),
).reset_index()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=title_summary, x='peak_rank', y='total_weeks', alpha=0.6)
plt.title("Peak Rank vs Total Weeks in Top 10 (per title)")
plt.xlabel("Peak Rank (lower = better)")
plt.ylabel("Total Weeks in Top 10")
plt.show()

# --- 10.8 Yearly viewership trend ---
yearly_total = df.groupby('year')['weekly_hours_viewed'].sum().reset_index()
plt.figure(figsize=(9, 5))
sns.lineplot(data=yearly_total, x='year', y='weekly_hours_viewed', marker='o')
plt.title("Total Hours Viewed by Year")
plt.show()

# --- 10.9 Runtime bin vs longevity ---
title_bin_df = title_summary.merge(
    df[['show_title', 'runtime_bin']].drop_duplicates(), on='show_title'
)
plt.figure(figsize=(8, 5))
sns.boxplot(data=title_bin_df, x='runtime_bin', y='total_weeks',
            order=['Short', 'Medium', 'Long', 'Very Long'])
plt.title("Total Weeks in Top 10 by Runtime Bin")
plt.show()

# --- 10.10 Correlation matrix of engineered numeric features ---
numeric_cols_for_corr = [
    'weekly_hours_viewed', 'runtime', 'weekly_rank', 'cumulative_weeks_in_top_10',
    'hours_viewed_per_runtime_min', 'rank_change', 'decay_ratio_vs_peak',
    'zscore_within_week', 'weeks_since_debut', 'engagement_volume'
]
correlation_matrix = df[numeric_cols_for_corr].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Matrix of Engineered Features")
plt.tight_layout()
plt.show()


# ====================================================================================
# SECTION 11: HYPOTHESIS TESTING
# ====================================================================================

results = []  # collect (insight, test_name, statistic, p_value) for the summary table

# --- H1: Has the language mix (English vs Non-English) shifted over the years? ---
# H0: language share is independent of year | H1: it depends on year
contingency_lang_year = pd.crosstab(
    df['year'], df['language'], values=df['weekly_hours_viewed'], aggfunc='sum'
)
chi2_1, p_1, _, _ = stats.chi2_contingency(contingency_lang_year.fillna(0))
print(f"\n[Chi-Square] Language share vs Year: chi2={chi2_1:.2f}, p={p_1:.5f}")
results.append(("Language share shift over years", "Chi-Square", chi2_1, p_1))

# --- H2: Do Movies and TV Series differ significantly in viewership? ---
movies = df.loc[df['content_group'] == 'Movie', 'weekly_hours_viewed'].dropna()
series = df.loc[df['content_group'] == 'TV_Show', 'weekly_hours_viewed'].dropna()

# Normality check first (large samples nearly always reject normality — expected here)
shapiro_movies = stats.shapiro(movies.sample(min(500, len(movies)), random_state=42))
shapiro_series = stats.shapiro(series.sample(min(500, len(series)), random_state=42))
print(f"[Shapiro-Wilk] Movies p={shapiro_movies.pvalue:.5f}, Series p={shapiro_series.pvalue:.5f}")

# Data is non-normal (heavily skewed) -> use Mann-Whitney U instead of a t-test
u_stat, u_p = stats.mannwhitneyu(movies, series, alternative='two-sided')
print(f"[Mann-Whitney U] Movies vs TV Series: U={u_stat:.2f}, p={u_p:.5f}")
print(f"  Median hours — Movies: {movies.median():,.0f} | TV Series: {series.median():,.0f}")
results.append(("Movies vs TV Series viewership", "Mann-Whitney U", u_stat, u_p))

# --- H3: Is there statistically significant month-to-month seasonality? ---
month_groups = [df.loc[df['month'] == m, 'weekly_hours_viewed'].dropna() for m in month_order]
f_stat_3, p_3 = stats.f_oneway(*month_groups)
print(f"[ANOVA] Seasonality across months: F={f_stat_3:.2f}, p={p_3:.5f}")
results.append(("Seasonality across months", "One-Way ANOVA", f_stat_3, p_3))

if p_3 < 0.05:
    tukey = pairwise_tukeyhsd(df['weekly_hours_viewed'], df['month'], alpha=0.05)
    print("\n[Tukey HSD Post-Hoc — which months differ]")
    print(tukey.summary())

# --- H4: Does runtime correlate with viewership? ---
pearson_r, pearson_p = stats.pearsonr(df['runtime'], df['weekly_hours_viewed'])
spearman_r, spearman_p = stats.spearmanr(df['runtime'], df['weekly_hours_viewed'])
print(f"[Pearson] runtime vs hours viewed: r={pearson_r:.3f}, p={pearson_p:.5f}")
print(f"[Spearman] runtime vs hours viewed: rho={spearman_r:.3f}, p={spearman_p:.5f}")
results.append(("Runtime vs viewership (linear)", "Pearson", pearson_r, pearson_p))
results.append(("Runtime vs viewership (monotonic)", "Spearman", spearman_r, spearman_p))

# --- H5: Do better peak ranks predict longer Top-10 lifespans? ---
spearman_r2, spearman_p2 = stats.spearmanr(title_summary['peak_rank'], title_summary['total_weeks'])
print(f"[Spearman] Peak rank vs total weeks in Top10: rho={spearman_r2:.3f}, p={spearman_p2:.5f}")
results.append(("Peak rank vs longevity", "Spearman", spearman_r2, spearman_p2))

# --- H6: Has total viewership significantly grown year over year? ---
slope, intercept, r_value, p_trend, std_err = stats.linregress(
    yearly_total['year'], yearly_total['weekly_hours_viewed']
)
print(f"[Linear Regression] Year vs Total Hours: slope={slope:,.0f}/yr, "
      f"R²={r_value**2:.3f}, p={p_trend:.5f}")
results.append(("YoY viewership growth trend", "Linear Regression", slope, p_trend))

# --- H7: Does runtime bin affect Top-10 longevity? ---
bin_groups = [title_bin_df.loc[title_bin_df['runtime_bin'] == b, 'total_weeks'].dropna()
              for b in ['Short', 'Medium', 'Long', 'Very Long']]
f_stat_7, p_7 = stats.f_oneway(*bin_groups)
print(f"[ANOVA] Runtime bin vs longevity: F={f_stat_7:.2f}, p={p_7:.5f}")
results.append(("Runtime bin vs longevity", "One-Way ANOVA", f_stat_7, p_7))

# --- H8: Is content type associated with language? ---
contingency_type_lang = pd.crosstab(df['content_group'], df['language'])
chi2_8, p_8, _, _ = stats.chi2_contingency(contingency_type_lang)
print(f"[Chi-Square] Content type vs Language: chi2={chi2_8:.2f}, p={p_8:.5f}")
print(contingency_type_lang)
results.append(("Content type vs language association", "Chi-Square", chi2_8, p_8))


# ====================================================================================
# SECTION 12: SUMMARY TABLE (for README / reporting)
# ====================================================================================

summary_df = pd.DataFrame(results, columns=["Insight", "Test Used", "Statistic", "p-value"])
summary_df["Significant (p<0.05)"] = summary_df["p-value"] < 0.05

print("\n\n=== HYPOTHESIS TEST SUMMARY ===")
print(summary_df.to_string(index=False))

summary_df.to_csv("hypothesis_test_summary.csv", index=False)
print("\nSaved summary table to hypothesis_test_summary.csv")
