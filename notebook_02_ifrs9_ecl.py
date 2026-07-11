# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend -- required for script mode
# %% [markdown]
# # Notebook 2: IFRS 9 Expected Credit Loss (ECL) Model
#
# Goal: Apply the PD model output from Notebook 1 to calculate Expected Credit Loss (ECL)
# under the IFRS 9 accounting standard using the formula:
#
#   ECL = PD x LGD x EAD
#
# | Component | Definition | Source |
# |---|---|---|
# | PD  | Probability of Default  | Logistic Regression (Notebook 1) |
# | LGD | Loss Given Default       | Fixed 45% (Basel II unsecured retail) |
# | EAD | Exposure at Default      | Loan amount (credit_amount) |
#
# IFRS 9 Context: Under IFRS 9, banks must recognize ECL on all financial assets.
# Stage 1 (performing): 12-month ECL. Stage 2/3: lifetime ECL.

# %% [markdown]
# ## 1. Load PD Scores from Notebook 1

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (11, 5)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

df = pd.read_csv('data/pd_scores_test_set.csv')
print(f"[OK] Loaded {len(df):,} customer PD scores from Notebook 1")
print(df.describe().round(4))

# %% [markdown]
# ## 2. IFRS 9 Stage Classification
#
# Banks classify loans into 3 stages based on credit quality:
# - Stage 1 (Performing)       : PD < 5%  --> recognize 12-month ECL
# - Stage 2 (Underperforming)  : 5% <= PD < 20% --> recognize lifetime ECL
# - Stage 3 (Non-Performing)   : PD >= 20% --> recognize lifetime ECL + impaired

# %%
def classify_stage(pd_score):
    if pd_score < 0.05:
        return 'Stage 1 (Performing)'
    elif pd_score < 0.20:
        return 'Stage 2 (Underperforming)'
    else:
        return 'Stage 3 (Non-Performing)'

df['ifrs9_stage'] = df['pd_score'].apply(classify_stage)

stage_summary = df['ifrs9_stage'].value_counts()
print("\nIFRS 9 Stage Classification:")
print("-" * 45)
for stage, count in stage_summary.items():
    pct = count / len(df)
    print(f"  {stage}: {count} loans ({pct:.1%})")
print("-" * 45)

# %% [markdown]
# ## 3. ECL Calculation: PD x LGD x EAD

# %%
LGD = 0.45   # Basel II standard for unsecured consumer credit
             # Note: In practice, LGD is modelled per product/collateral type.
             # A fixed 45% is used here as a conservative regulatory proxy.

print("ECL CALCULATION ASSUMPTIONS")
print("=" * 45)
print(f"  LGD (Loss Given Default)  : {LGD:.0%} -- Basel II unsecured retail floor")
print(f"  EAD (Exposure at Default) : credit_amount (loan face value proxy)")
print(f"  PD  (Probability Default) : Logistic Regression output (Notebook 1)")
print(f"  ECL Horizon               : 12-month (Stage 1 simplified)")
print("=" * 45)

df['lgd'] = LGD
df['ead'] = df['credit_amount']
df['ecl_amount'] = df['pd_score'] * df['lgd'] * df['ead']
df['ecl_rate']   = df['ecl_amount'] / df['ead']

print(f"\nECL Summary Statistics (Test Portfolio -- {len(df)} loans):")
print(f"  Total Portfolio Value (EAD) : DM {df['ead'].sum():>12,.0f}")
print(f"  Total ECL                   : DM {df['ecl_amount'].sum():>12,.0f}")
print(f"  Average ECL Rate            : {df['ecl_rate'].mean():.2%}")
print(f"  ECL / Total Portfolio       : {df['ecl_amount'].sum() / df['ead'].sum():.2%}")

# %% [markdown]
# ## 4. Portfolio ECL Analysis

# %%
# 4.1 ECL by IFRS 9 Stage
stage_analysis = df.groupby('ifrs9_stage').agg(
    num_loans=('loan_id', 'count'),
    total_ead=('ead', 'sum'),
    avg_pd=('pd_score', 'mean'),
    total_ecl=('ecl_amount', 'sum'),
    avg_ecl_rate=('ecl_rate', 'mean')
).reset_index()
stage_analysis['ecl_pct_of_portfolio'] = stage_analysis['total_ecl'] / df['ecl_amount'].sum()

print("\nECL Breakdown by IFRS 9 Stage:")
print("=" * 85)
print(f"{'Stage':<30} {'Loans':>6} {'Total EAD':>12} {'Avg PD':>8} {'Total ECL':>12} {'% of ECL':>10}")
print("-" * 85)
for _, row in stage_analysis.iterrows():
    print(f"{row['ifrs9_stage']:<30} {int(row['num_loans']):>6,} "
          f"{row['total_ead']:>12,.0f} {row['avg_pd']:>8.2%} "
          f"{row['total_ecl']:>12,.0f} {row['ecl_pct_of_portfolio']:>10.1%}")
print("=" * 85)

# %%
# 4.2 ECL Visualization Dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

stage_colors = {
    'Stage 1 (Performing)':      '#2ecc71',
    'Stage 2 (Underperforming)': '#f39c12',
    'Stage 3 (Non-Performing)':  '#e74c3c'
}
colors_ordered = [stage_colors.get(s, '#95a5a6') for s in stage_analysis['ifrs9_stage']]

short_labels = []
for s in stage_analysis['ifrs9_stage']:
    if 'Stage 1' in s:
        short_labels.append('Stage 1\n(Performing)')
    elif 'Stage 2' in s:
        short_labels.append('Stage 2\n(Under-\nperforming)')
    else:
        short_labels.append('Stage 3\n(Non-\nPerforming)')

# Chart 1: ECL by Stage
ax = axes[0, 0]
bars = ax.bar(short_labels, stage_analysis['total_ecl'], color=colors_ordered,
              width=0.5, edgecolor='white', linewidth=1.5)
ax.set_title('Total ECL by IFRS 9 Stage', fontweight='bold', fontsize=12)
ax.set_ylabel('ECL Amount (DM)')
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x:,.0f}'))
for bar, val in zip(bars, stage_analysis['total_ecl']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
            f'DM {val:,.0f}', ha='center', fontsize=9, fontweight='bold')

# Chart 2: ECL % Pie
ax = axes[0, 1]
ax.pie(stage_analysis['ecl_pct_of_portfolio'],
       labels=[f'{l}\n({p:.1%})' for l, p in
               zip(short_labels, stage_analysis['ecl_pct_of_portfolio'])],
       colors=colors_ordered, autopct='', startangle=90,
       wedgeprops={'edgecolor': 'white', 'linewidth': 2})
ax.set_title('ECL Contribution by Stage', fontweight='bold', fontsize=12)

# Chart 3: PD Distribution with Stage bands
ax = axes[1, 0]
ax.hist(df['pd_score'], bins=40, color='#3498db', alpha=0.7, edgecolor='white')
ax.axvspan(0, 0.05, alpha=0.15, color='#2ecc71', label='Stage 1 (<5%)')
ax.axvspan(0.05, 0.20, alpha=0.15, color='#f39c12', label='Stage 2 (5-20%)')
ax.axvspan(0.20, 1.0, alpha=0.15, color='#e74c3c', label='Stage 3 (>20%)')
ax.axvline(0.05, color='#2ecc71', linestyle='--', linewidth=1.5)
ax.axvline(0.20, color='#e74c3c', linestyle='--', linewidth=1.5)
ax.set_xlabel('Predicted PD Score', fontsize=11)
ax.set_ylabel('Number of Loans', fontsize=11)
ax.set_title('PD Score Distribution with IFRS 9 Stage Bands', fontweight='bold', fontsize=12)
ax.legend(fontsize=9)

# Chart 4: ECL vs Loan Size
ax = axes[1, 1]
stage_color_map = df['ifrs9_stage'].map(stage_colors)
ax.scatter(df['ead'], df['ecl_amount'], c=stage_color_map, alpha=0.5, s=20)
ax.set_xlabel('Loan Amount / EAD (DM)', fontsize=11)
ax.set_ylabel('ECL Amount (DM)', fontsize=11)
ax.set_title('ECL vs. Loan Size by IFRS 9 Stage', fontweight='bold', fontsize=12)
from matplotlib.patches import Patch
legend_patches = [Patch(color=c, label=s) for s, c in stage_colors.items()]
ax.legend(handles=legend_patches, fontsize=8, loc='upper left')

plt.suptitle('IFRS 9 ECL Portfolio Analysis Dashboard', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('images/05_ecl_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("Chart saved: images/05_ecl_dashboard.png")

# %% [markdown]
# ## 5. ECL Sensitivity Analysis
#
# Key validation step: how does ECL change if we adjust the LGD assumption?
# This demonstrates model parameter uncertainty -- important for stress testing.

# %%
lgd_scenarios  = [0.25, 0.35, 0.45, 0.55, 0.65]
scenario_names = ['LGD=25%\n(Conservative)', 'LGD=35%\n(Moderate-Low)',
                  'LGD=45%\n(Basel Baseline)', 'LGD=55%\n(Moderate-High)',
                  'LGD=65%\n(Stressed)']

total_ecl_scenarios = [
    float(np.dot(df['pd_score'].values, lgd * df['ead'].values))
    for lgd in lgd_scenarios
]

print("\nECL SENSITIVITY TO LGD ASSUMPTION")
print("=" * 55)
print(f"  {'LGD':<10} {'Total ECL (DM)':>18} {'ECL Rate':>10}")
print("-" * 55)
for lgd, ecl in zip(lgd_scenarios, total_ecl_scenarios):
    ecl_rate = ecl / df['ead'].sum()
    marker = " <- BASELINE" if lgd == 0.45 else ""
    print(f"  {lgd:.0%}       {ecl:>18,.0f} {ecl_rate:>10.2%}{marker}")
print("=" * 55)

fig, ax = plt.subplots(figsize=(10, 4))
bar_colors = ['#95a5a6', '#bdc3c7', '#3498db', '#e67e22', '#e74c3c']
bars = ax.bar(scenario_names, total_ecl_scenarios, color=bar_colors,
              width=0.55, edgecolor='white', linewidth=1.5)
ax.set_title('ECL Sensitivity to LGD Assumption', fontweight='bold', fontsize=13)
ax.set_ylabel('Total ECL (DM)')
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x:,.0f}'))
for bar, val in zip(bars, total_ecl_scenarios):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
            f'{val:,.0f}', ha='center', fontsize=9, fontweight='bold')
bars[2].set_edgecolor('#2c3e50')
bars[2].set_linewidth(2.5)

plt.tight_layout()
plt.savefig('images/06_sensitivity_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Chart saved: images/06_sensitivity_analysis.png")

# %%
print("\n" + "=" * 55)
print("   FINAL PORTFOLIO SUMMARY")
print("=" * 55)
print(f"   Test Portfolio Size    : {len(df):,} loans")
print(f"   Total EAD              : DM {df['ead'].sum():>12,.0f}")
print(f"   Total ECL (LGD=45%)   : DM {df['ecl_amount'].sum():>12,.0f}")
print(f"   Portfolio ECL Rate     : {df['ecl_amount'].sum()/df['ead'].sum():.2%}")
print("=" * 55)
print("\nStage Breakdown:")
for _, row in stage_analysis.iterrows():
    print(f"  {row['ifrs9_stage']}: {int(row['num_loans'])} loans"
          f" | ECL = DM {row['total_ecl']:,.0f} ({row['ecl_pct_of_portfolio']:.1%} of total)")
print("\n=== NOTEBOOK 2 COMPLETE ===")
print("All charts saved to images/ folder.")
print("\nKey results to paste into README:")
print(f"  Total EAD            : DM {df['ead'].sum():,.0f}")
print(f"  Total ECL            : DM {df['ecl_amount'].sum():,.0f}")
print(f"  Portfolio ECL Rate   : {df['ecl_amount'].sum()/df['ead'].sum():.2%}")
