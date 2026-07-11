# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend -- required for script mode
# %% [markdown]
# # Notebook 1: Exploratory Data Analysis & Probability of Default (PD) Model
#
# **Dataset**: German Credit Data (UCI / sklearn) -- 1,000 loan applicants, 20 features
# **Goal**: Build a Logistic Regression scorecard to predict loan default (PD)
# **Validation metrics**: ROC-AUC, Gini Coefficient, KS Statistic
#
# This analysis mirrors the workflow used in Basel II-compliant PD model development.

# %% [markdown]
# ## 1. Setup & Data Loading

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Plot style
plt.rcParams['figure.figsize'] = (10, 5)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
sns.set_palette("husl")

# Load German Credit Dataset (no download needed -- built into sklearn)
print("Loading dataset...")
raw = fetch_openml('credit-g', version=1, as_frame=True)
df = raw.frame.copy()

# Target: 1 = default (bad), 0 = non-default (good)
df['target'] = (df['class'] == 'bad').astype(int)
df = df.drop('class', axis=1)

print(f"[OK] Dataset loaded: {df.shape[0]:,} loans, {df.shape[1]-1} features")
print(f"[OK] Default rate: {df['target'].mean():.2%} ({df['target'].sum()} defaults out of {len(df):,})")

# %% [markdown]
# ## 2. Exploratory Data Analysis (EDA)

# %%
# 2.1 Target Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

counts = df['target'].value_counts()
colors = ['#2ecc71', '#e74c3c']
axes[0].bar(['Good (Non-Default)', 'Bad (Default)'], counts.values, color=colors, width=0.5, edgecolor='white')
axes[0].set_title('Loan Default Distribution', fontweight='bold', fontsize=13)
axes[0].set_ylabel('Number of Loans')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 5, f'{v} ({v/len(df):.1%})', ha='center', fontweight='bold')

axes[1].pie(counts.values, labels=['Good Credit\n(70%)', 'Bad Credit\n(30%)'],
            colors=colors, autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 11}, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title('Portfolio Default Rate', fontweight='bold', fontsize=13)

plt.suptitle('Target Variable Analysis -- German Credit Dataset', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('images/01_target_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Chart saved: images/01_target_distribution.png")

# %%
# 2.2 Key Feature Distributions
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# Credit amount by default status
ax = axes[0, 0]
for target_val, color, label in [(0, '#2ecc71', 'Good Credit'), (1, '#e74c3c', 'Default')]:
    subset = df[df['target'] == target_val]['credit_amount']
    ax.hist(subset, bins=30, alpha=0.6, color=color, label=label, edgecolor='white')
ax.set_title('Loan Amount by Default Status', fontweight='bold')
ax.set_xlabel('Credit Amount (DM)')
ax.set_ylabel('Count')
ax.legend()

# Age distribution
ax = axes[0, 1]
for target_val, color, label in [(0, '#2ecc71', 'Good Credit'), (1, '#e74c3c', 'Default')]:
    subset = df[df['target'] == target_val]['age']
    ax.hist(subset, bins=25, alpha=0.6, color=color, label=label, edgecolor='white')
ax.set_title('Age Distribution by Default Status', fontweight='bold')
ax.set_xlabel('Age (years)')
ax.set_ylabel('Count')
ax.legend()

# Duration distribution
ax = axes[1, 0]
for target_val, color, label in [(0, '#2ecc71', 'Good Credit'), (1, '#e74c3c', 'Default')]:
    subset = df[df['target'] == target_val]['duration']
    ax.hist(subset, bins=25, alpha=0.6, color=color, label=label, edgecolor='white')
ax.set_title('Loan Duration by Default Status', fontweight='bold')
ax.set_xlabel('Duration (months)')
ax.set_ylabel('Count')
ax.legend()

# Default rate by checking account status
ax = axes[1, 1]
default_by_checking = df.groupby('checking_status')['target'].mean().sort_values(ascending=False)
bars = ax.bar(range(len(default_by_checking)), default_by_checking.values * 100,
              color=['#e74c3c' if v > 0.3 else '#f39c12' if v > 0.2 else '#2ecc71'
                     for v in default_by_checking.values],
              edgecolor='white')
ax.set_xticks(range(len(default_by_checking)))
ax.set_xticklabels(default_by_checking.index, rotation=15, ha='right', fontsize=9)
ax.set_title('Default Rate by Checking Account Status', fontweight='bold')
ax.set_ylabel('Default Rate (%)')
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
for bar, val in zip(bars, default_by_checking.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1%}', ha='center', fontsize=9, fontweight='bold')

plt.suptitle('EDA: Key Feature Analysis', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('images/02_feature_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Chart saved: images/02_feature_analysis.png")

# %% [markdown]
# ## 3. Feature Engineering & Model Preparation

# %%
# 3.1 Encode Categorical Variables
df_model = df.copy()

num_cols = df_model.select_dtypes(include=['number']).columns.tolist()
num_cols = [c for c in num_cols if c != 'target']
cat_cols = df_model.select_dtypes(exclude=['number']).columns.tolist()

print(f"Numeric features ({len(num_cols)}): {num_cols}")
print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

le = LabelEncoder()
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col].astype(str))

print(f"\n[OK] Encoding complete. Final feature count: {df_model.shape[1] - 1}")

# %%
# 3.2 Train / Test Split (80/20, stratified)
X = df_model.drop('target', axis=1)
y = df_model['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} loans (default rate: {y_train.mean():.2%})")
print(f"Test set:     {X_test.shape[0]} loans (default rate: {y_test.mean():.2%})")
print(f"\n[OK] Stratified split preserves the ~30% default rate in both sets.")

# %% [markdown]
# ## 4. Probability of Default (PD) Model -- Logistic Regression
#
# Why Logistic Regression?
# Despite more complex alternatives (XGBoost, Neural Networks), Logistic Regression
# remains the industry standard for credit scorecards under Basel II/III because:
# (1) outputs are interpretable probabilities, (2) regulatory transparency requirements,
# and (3) monotonic relationships are easier to validate and audit.

# %%
# 4.1 Train the Model
model = LogisticRegression(
    C=0.5,          # Regularization -- prevents overfitting on small dataset
    max_iter=1000,
    random_state=42
)
model.fit(X_train_sc, y_train)

y_prob_train = model.predict_proba(X_train_sc)[:, 1]
y_prob_test  = model.predict_proba(X_test_sc)[:, 1]

print("[OK] Model trained.")
print(f"\nPD score distribution on test set:")
print(f"  Min PD:    {y_prob_test.min():.4f}")
print(f"  Median PD: {np.median(y_prob_test):.4f}")
print(f"  Max PD:    {y_prob_test.max():.4f}")

# %% [markdown]
# ## 5. Model Validation -- Credit Risk Metrics
#
# Key metrics used in Basel II PD model validation:
# - Gini Coefficient: Measures discriminatory power (higher = better; >30% is acceptable for retail)
# - KS Statistic: Maximum separation between default and non-default score distributions
# - ROC-AUC: Area under the Receiver Operating Characteristic curve

# %%
# 5.1 Calculate Validation Metrics

# ROC-AUC
auc = roc_auc_score(y_test, y_prob_test)

# Gini Coefficient (industry standard for credit model validation)
gini = 2 * auc - 1

# KS Statistic
df_ks = pd.DataFrame({'pd_score': y_prob_test, 'target': y_test.values})
df_ks = df_ks.sort_values('pd_score', ascending=False).reset_index(drop=True)
n_default     = df_ks['target'].sum()
n_non_default = len(df_ks) - n_default
df_ks['cum_default_rate']    = df_ks['target'].cumsum() / n_default
df_ks['cum_nondefault_rate'] = (1 - df_ks['target']).cumsum() / n_non_default
df_ks['ks']                  = abs(df_ks['cum_default_rate'] - df_ks['cum_nondefault_rate'])
ks_stat = df_ks['ks'].max()

print("=" * 45)
print("   PD MODEL VALIDATION RESULTS (Test Set)")
print("=" * 45)
print(f"   ROC-AUC Score    : {auc:.4f}")
print(f"   Gini Coefficient : {gini:.4f}  ({gini*100:.1f}%)")
print(f"   KS Statistic     : {ks_stat:.4f}  ({ks_stat*100:.1f}%)")
print("=" * 45)
print(f"\nInterpretation:")
print(f"   Gini {gini*100:.1f}% --> {'Good' if gini > 0.3 else 'Acceptable'} discriminatory power (Basel II threshold: 30%)")
print(f"   KS   {ks_stat*100:.1f}% --> Model separates defaults from non-defaults at peak decile")

# %%
# 5.2 Validation Charts
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# ROC Curve
ax = axes[0]
fpr, tpr, _ = roc_curve(y_test, y_prob_test)
ax.plot(fpr, tpr, color='#3498db', linewidth=2.5, label=f'Logistic Regression\n(AUC = {auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random Model')
ax.fill_between(fpr, tpr, alpha=0.1, color='#3498db')
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curve', fontweight='bold', fontsize=13)
ax.legend(fontsize=10)
ax.annotate(f'Gini = {gini:.3f}', xy=(0.6, 0.2), fontsize=11,
            bbox=dict(boxstyle='round', facecolor='#3498db', alpha=0.15))

# KS Chart
ax = axes[1]
pct = np.linspace(0, 100, len(df_ks))
ax.plot(pct, df_ks['cum_default_rate'].values * 100, color='#e74c3c',
        linewidth=2.5, label='Defaults')
ax.plot(pct, df_ks['cum_nondefault_rate'].values * 100, color='#2ecc71',
        linewidth=2.5, label='Non-Defaults')
ks_idx = df_ks['ks'].idxmax()
ks_pct = ks_idx / len(df_ks) * 100
ax.axvline(x=ks_pct, color='#9b59b6', linestyle='--', linewidth=1.5, alpha=0.8)
ax.annotate(f'KS = {ks_stat:.3f}', xy=(ks_pct + 2, 50), fontsize=11,
            color='#9b59b6', fontweight='bold')
ax.set_xlabel('% of Portfolio (sorted by PD score, high to low)', fontsize=10)
ax.set_ylabel('Cumulative % Captured', fontsize=11)
ax.set_title('KS Chart', fontweight='bold', fontsize=13)
ax.legend(fontsize=10)
ax.yaxis.set_major_formatter(mtick.PercentFormatter())

# PD Score Distribution
ax = axes[2]
ax.hist(y_prob_test[y_test == 0], bins=25, alpha=0.65, color='#2ecc71',
        label='Good Credit', edgecolor='white', density=True)
ax.hist(y_prob_test[y_test == 1], bins=25, alpha=0.65, color='#e74c3c',
        label='Default', edgecolor='white', density=True)
ax.set_xlabel('Predicted PD Score', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('PD Score Separation', fontweight='bold', fontsize=13)
ax.legend(fontsize=10)
ax.axvline(x=0.3, color='gray', linestyle='--', alpha=0.7)

plt.suptitle('PD Model Validation Dashboard', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('images/03_model_validation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Chart saved: images/03_model_validation.png")

# %%
# 5.3 Feature Importance (Scorecard Coefficients)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'coefficient': model.coef_[0],
    'abs_coefficient': np.abs(model.coef_[0])
}).sort_values('abs_coefficient', ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10, 5))
colors_fi = ['#e74c3c' if c > 0 else '#2ecc71' for c in feature_importance['coefficient']]
ax.barh(range(len(feature_importance)), feature_importance['coefficient'],
        color=colors_fi, edgecolor='white', height=0.65)
ax.set_yticks(range(len(feature_importance)))
ax.set_yticklabels(feature_importance['feature'], fontsize=10)
ax.set_xlabel('Logistic Regression Coefficient\n(Positive = increases default risk)', fontsize=11)
ax.set_title('Top 10 Features by Impact on Default Probability\n(Credit Scorecard Weights)',
             fontweight='bold', fontsize=13)
ax.axvline(x=0, color='black', linewidth=0.8)
ax.invert_yaxis()

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#e74c3c', label='Increases default risk'),
                   Patch(facecolor='#2ecc71', label='Reduces default risk')]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig('images/04_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Chart saved: images/04_feature_importance.png")

# %%
# Save test set predictions for use in Notebook 2
results_df = pd.DataFrame({
    'loan_id': range(len(y_test)),
    'credit_amount': X_test['credit_amount'].values,
    'duration': X_test['duration'].values,
    'age': X_test['age'].values,
    'pd_score': y_prob_test,
    'actual_default': y_test.values
})
results_df.to_csv('data/pd_scores_test_set.csv', index=False)
print(f"\n[OK] PD scores saved for {len(results_df)} customers --> data/pd_scores_test_set.csv")
print(f"\nSample output:")
print(results_df.head(8).to_string(index=False))
print("\n=== NOTEBOOK 1 COMPLETE ===")
print(f"Key results to paste into README:")
print(f"  ROC-AUC           : {auc:.3f}")
print(f"  Gini Coefficient  : {gini*100:.1f}%")
print(f"  KS Statistic      : {ks_stat*100:.1f}%")
