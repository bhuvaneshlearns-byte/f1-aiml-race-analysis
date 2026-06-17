"""
F1 Race Performance Analysis - AI/ML Project
DataCore Analytics - Intern Assignment
Bahrain GP 2024 Analysis
"""

# ============= PHASE 1: DATA COLLECTION & SETUP =============

import fastf1
import fastf1.plotting
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import warnings
warnings.filterwarnings('ignore')

# Create plots directory
os.makedirs('plots', exist_ok=True)

# Set seaborn style
sns.set_theme(style='darkgrid')

print("=" * 60)
print("F1 RACE PERFORMANCE ANALYSIS - BAHRAIN GP 2024")
print("=" * 60)

# Enable cache for faster subsequent runs
fastf1.Cache.enable_cache('f1_cache')

print("\n📊 PHASE 1: Loading F1 Data...")
print("-" * 40)

# Load the 2024 Bahrain GP race session
try:
    session = fastf1.get_session(2024, 'Bahrain', 'R')
    session.load()
    laps = session.laps
    print(f"✅ Data loaded successfully!")
    print(f"   Shape: {laps.shape}")
    print(f"   Columns: {len(laps.columns)} columns available")
except Exception as e:
    print(f"❌ Error loading data: {e}")
    print("   Please check your internet connection and try again.")
    exit(1)

print(f"\nFirst 5 rows preview:")
print(laps.head())

# ============= PHASE 2: DATA CLEANING =============

print("\n🧹 PHASE 2: Data Cleaning...")
print("-" * 40)

# Keep only required columns
required_cols = ['Driver', 'Team', 'LapNumber', 'LapTime', 'Sector1Time', 
                 'Sector2Time', 'Sector3Time', 'Compound', 'TyreLife', 
                 'SpeedI1', 'SpeedI2', 'SpeedFL', 'SpeedST']

available_cols = [col for col in required_cols if col in laps.columns]
print(f"Keeping {len(available_cols)} columns: {available_cols}")

laps_clean = laps[available_cols].copy()

# Store original shape
original_shape = laps_clean.shape
print(f"Before cleaning: {original_shape[0]} rows")

# Convert timedelta to seconds
time_columns = ['LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time']
for col in time_columns:
    if col in laps_clean.columns:
        if pd.api.types.is_timedelta64_dtype(laps_clean[col]):
            laps_clean[col] = laps_clean[col].dt.total_seconds()

# Remove null lap times and laps > 120 seconds
laps_clean = laps_clean.dropna(subset=['LapTime'])
laps_clean = laps_clean[laps_clean['LapTime'] <= 120]

# Remove null sector times
sector_cols = ['Sector1Time', 'Sector2Time', 'Sector3Time']
sector_cols_available = [col for col in sector_cols if col in laps_clean.columns]
laps_clean = laps_clean.dropna(subset=sector_cols_available)

# Reset index
laps_clean = laps_clean.reset_index(drop=True)

final_shape = laps_clean.shape
print(f"After cleaning: {final_shape[0]} rows")
print(f"Removed: {original_shape[0] - final_shape[0]} rows")

# ============= PHASE 3: EXPLORATORY DATA ANALYSIS =============

print("\n📈 PHASE 3: Exploratory Data Analysis...")
print("-" * 40)

# 3.1 Lap Time Distribution Histogram
fig, ax = plt.subplots(figsize=(12, 6))
sns.histplot(laps_clean['LapTime'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)

mean_time = laps_clean['LapTime'].mean()
median_time = laps_clean['LapTime'].median()

ax.axvline(mean_time, color='gold', linestyle='--', linewidth=2, label=f'Mean: {mean_time:.3f}s')
ax.axvline(median_time, color='teal', linestyle='--', linewidth=2, label=f'Median: {median_time:.3f}s')
ax.set_xlabel('Lap Time (seconds)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Lap Time Distribution - Bahrain GP 2024', fontsize=14)
ax.legend()
plt.tight_layout()
plt.savefig('plots/lap_distribution.png', dpi=150)
plt.close()
print("✅ Saved: plots/lap_distribution.png")

# 3.2 Boxplot by Tyre Compound
fig, ax = plt.subplots(figsize=(10, 6))

if 'Compound' in laps_clean.columns and len(laps_clean['Compound'].dropna()) > 0:
    compound_order = ['SOFT', 'MEDIUM', 'HARD']
    available_compounds = [c for c in compound_order if c in laps_clean['Compound'].unique()]
    
    if available_compounds:
        compound_colors = {'SOFT': 'red', 'MEDIUM': 'gold', 'HARD': 'grey'}
        palette = {c: compound_colors.get(c, 'blue') for c in available_compounds}
        sns.boxplot(data=laps_clean[laps_clean['Compound'].isin(available_compounds)], 
                    x='Compound', y='LapTime', palette=palette, ax=ax)
        ax.set_xlabel('Tyre Compound', fontsize=12)
        ax.set_ylabel('Lap Time (seconds)', fontsize=12)
        ax.set_title('Lap Time Distribution by Tyre Compound', fontsize=14)
        plt.tight_layout()
        plt.savefig('plots/compound_boxplot.png', dpi=150)
        plt.close()
        print("✅ Saved: plots/compound_boxplot.png")
    else:
        print("⚠️ No valid compounds found, skipping compound_boxplot")
else:
    print("⚠️ Compound column not available, skipping compound_boxplot")

# 3.3 Top 5 fastest drivers by average lap time
driver_avg = laps_clean.groupby('Driver')['LapTime'].mean().sort_values()
print("\n🏆 Top 5 Fastest Drivers (Average Lap Time):")
print(driver_avg.head(5).to_string())

# 3.4 Sector Analysis
sector_cols_existing = [col for col in ['Sector1Time', 'Sector2Time', 'Sector3Time'] if col in laps_clean.columns]
if len(sector_cols_existing) == 3:
    sector_avg = laps_clean.groupby('Driver')[sector_cols_existing].mean()
    sector_avg['Total'] = sector_avg.sum(axis=1)
    sector_avg_sorted = sector_avg.sort_values('Total').head(10)

    fig, ax = plt.subplots(figsize=(14, 8))
    x = range(len(sector_avg_sorted))
    width = 0.25

    ax.bar([i - width for i in x], sector_avg_sorted['Sector1Time'], width, label='Sector 1', color='skyblue')
    ax.bar(x, sector_avg_sorted['Sector2Time'], width, label='Sector 2', color='lightcoral')
    ax.bar([i + width for i in x], sector_avg_sorted['Sector3Time'], width, label='Sector 3', color='lightgreen')

    ax.set_xlabel('Driver', fontsize=12)
    ax.set_ylabel('Sector Time (seconds)', fontsize=12)
    ax.set_title('Average Sector Times by Driver (Top 10)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(sector_avg_sorted.index, rotation=45, ha='right')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/sector_comparison.png', dpi=150)
    plt.close()
    print("✅ Saved: plots/sector_comparison.png")
else:
    print("⚠️ Sector columns missing, skipping sector_comparison")

# 3.5 Speed Correlation Analysis
speed_cols = [col for col in ['SpeedST', 'SpeedI1', 'SpeedI2', 'SpeedFL'] if col in laps_clean.columns]
if speed_cols:
    speed_col = speed_cols[0]
    speed_data = laps_clean[[speed_col, 'LapTime', 'Compound']].dropna() if 'Compound' in laps_clean.columns else laps_clean[[speed_col, 'LapTime']].dropna()
    
    if len(speed_data) > 0:
        correlation = speed_data[speed_col].corr(speed_data['LapTime'])
        print(f"\n📊 Correlation between {speed_col} and LapTime: {correlation:.4f}")
        print(f"   Interpretation: {'Negative' if correlation < 0 else 'Positive'} correlation")

        fig, ax = plt.subplots(figsize=(12, 7))
        
        if 'Compound' in speed_data.columns:
            compound_colors = {'SOFT': 'red', 'MEDIUM': 'gold', 'HARD': 'grey'}
            for compound in speed_data['Compound'].unique():
                subset = speed_data[speed_data['Compound'] == compound]
                color = compound_colors.get(compound, 'blue')
                ax.scatter(subset[speed_col], subset['LapTime'], label=compound, alpha=0.6, color=color)
        else:
            ax.scatter(speed_data[speed_col], speed_data['LapTime'], alpha=0.6, color='steelblue')
        
        if len(speed_data) > 1:
            z = np.polyfit(speed_data[speed_col], speed_data['LapTime'], 1)
            p = np.poly1d(z)
            ax.plot(sorted(speed_data[speed_col]), p(sorted(speed_data[speed_col])), 'k--', alpha=0.8, label='Trend line')
        
        ax.set_xlabel(f'{speed_col} (km/h)', fontsize=12)
        ax.set_ylabel('Lap Time (seconds)', fontsize=12)
        ax.set_title(f'Speed vs Lap Time Correlation (r = {correlation:.3f})', fontsize=14)
        ax.legend()
        plt.tight_layout()
        plt.savefig('plots/speed_correlation.png', dpi=150)
        plt.close()
        print("✅ Saved: plots/speed_correlation.png")

# ============= PHASE 4: FEATURE ENGINEERING =============

print("\n🔧 PHASE 4: Feature Engineering...")
print("-" * 40)

# Create SectorBalance if sector columns exist
if all(col in laps_clean.columns for col in ['Sector1Time', 'Sector3Time']):
    laps_clean['SectorBalance'] = laps_clean['Sector1Time'] - laps_clean['Sector3Time']

# Bin TyreLife
if 'TyreLife' in laps_clean.columns:
    laps_clean['TyreAge_Bucket'] = pd.cut(laps_clean['TyreLife'], 
                                            bins=[0, 10, 25, 100], 
                                            labels=['Fresh', 'Used', 'Old'])

# Encode categorical variables
compound_dummies = pd.get_dummies(laps_clean['Compound'], prefix='Compound') if 'Compound' in laps_clean.columns else pd.DataFrame()
tyre_age_dummies = pd.get_dummies(laps_clean['TyreAge_Bucket'], prefix='TyreAge') if 'TyreAge_Bucket' in laps_clean.columns else pd.DataFrame()

# Encode Driver as numeric
le = LabelEncoder()
driver_encoded = le.fit_transform(laps_clean['Driver'])

# Define features X and target y
feature_cols = ['LapNumber', 'TyreLife', 'SectorBalance', 'SpeedI1', 'SpeedI2', 'SpeedFL', 'SpeedST']
available_features = [col for col in feature_cols if col in laps_clean.columns]

X_parts = {'Driver_Encoded': driver_encoded}
for col in available_features:
    X_parts[col] = laps_clean[col]

# Add dummies
for col in compound_dummies.columns:
    X_parts[col] = compound_dummies[col]
for col in tyre_age_dummies.columns:
    X_parts[col] = tyre_age_dummies[col]

X = pd.DataFrame(X_parts)
y = laps_clean['LapTime']

# Remove any rows with NaN
mask = ~(X.isna().any(axis=1) | y.isna())
X = X[mask]
y = y[mask]

print(f"Feature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")
print(f"Features: {list(X.columns)}")

# ============= PHASE 5: TRAIN RANDOM FOREST MODEL =============

print("\n🤖 PHASE 5: Training Random Forest Model...")
print("-" * 40)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Predictions
y_pred = rf_model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"📊 Model Performance:")
print(f"   MAE: {mae:.4f} seconds")
print(f"   RMSE: {rmse:.4f} seconds")
print(f"   R² Score: {r2:.4f}")

# Predicted vs Actual Plot
fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(y_test, y_pred, alpha=0.5, color='steelblue', edgecolors='black', linewidth=0.5)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel('Actual Lap Time (seconds)', fontsize=12)
ax.set_ylabel('Predicted Lap Time (seconds)', fontsize=12)
ax.set_title(f'Random Forest: Predicted vs Actual Lap Times (R² = {r2:.3f})', fontsize=14)
ax.legend()
plt.tight_layout()
plt.savefig('plots/predicted_vs_actual.png', dpi=150)
plt.close()
print("✅ Saved: plots/predicted_vs_actual.png")

# Feature Importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

fig, ax = plt.subplots(figsize=(10, 8))
top_features = feature_importance.head(10)
colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
ax.barh(top_features['feature'], top_features['importance'], color=colors)
ax.set_xlabel('Importance', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
ax.set_title('Top 10 Feature Importances', fontsize=14)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('plots/feature_importance.png', dpi=150)
plt.close()
print("✅ Saved: plots/feature_importance.png")

print("\n🏆 Top 5 Most Important Features:")
for i, row in feature_importance.head(5).iterrows():
    print(f"   {row['feature']}: {row['importance']:.4f}")

# ============= PHASE 6: ANOMALY DETECTION =============

print("\n⚠️ PHASE 6: Anomaly Detection...")
print("-" * 40)

# Detect anomalies per driver
anomalies = []
driver_stats = {}

for driver in laps_clean['Driver'].unique():
    driver_laps = laps_clean[laps_clean['Driver'] == driver]['LapTime']
    if len(driver_laps) > 3:
        median = driver_laps.median()
        std = driver_laps.std()
        driver_stats[driver] = {'median': median, 'std': std, 'count': len(driver_laps)}
        
        # Flag anomalies
        driver_anomalies = driver_laps[driver_laps > median + 2 * std]
        anomalies.extend([(driver, idx, lap_time) for idx, lap_time in driver_anomalies.items()])

# Add IsAnomaly column
laps_clean['IsAnomaly'] = False
for driver, idx, _ in anomalies:
    laps_clean.loc[idx, 'IsAnomaly'] = True

# Print per-driver summary
print("\n📋 Anomaly Detection Summary:")
top_drivers = driver_avg.head(3).index.tolist()
for driver in top_drivers:
    if driver in driver_stats:
        anomaly_count = len([a for a in anomalies if a[0] == driver])
        print(f"   {driver}: {anomaly_count} anomaly laps (Median: {driver_stats[driver]['median']:.3f}s, Std: {driver_stats[driver]['std']:.3f}s)")

# Plot anomalies for top 3 drivers
if len(top_drivers) >= 1:
    n_plots = min(3, len(top_drivers))
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots))

    if n_plots == 1:
        axes = [axes]
    
    for idx, driver in enumerate(top_drivers[:3]):
        driver_data = laps_clean[laps_clean['Driver'] == driver]
        ax = axes[idx]
        
        normal = driver_data[~driver_data['IsAnomaly']]
        anomaly = driver_data[driver_data['IsAnomaly']]
        
        if len(normal) > 0:
            ax.plot(normal['LapNumber'], normal['LapTime'], 'o-', color='steelblue', markersize=6, label='Normal Laps')
        if len(anomaly) > 0:
            ax.scatter(anomaly['LapNumber'], anomaly['LapTime'], color='red', s=150, marker='^', 
                      edgecolors='black', linewidth=1.5, label='Anomaly Laps', zorder=5)
        
        # Add median line
        if driver in driver_stats:
            ax.axhline(driver_stats[driver]['median'], color='gold', linestyle='--', 
                      label=f"Median: {driver_stats[driver]['median']:.3f}s")
            ax.axhline(driver_stats[driver]['median'] + 2*driver_stats[driver]['std'], 
                      color='orange', linestyle=':', label='+2σ Threshold')
        
        ax.set_xlabel('Lap Number', fontsize=10)
        ax.set_ylabel('Lap Time (seconds)', fontsize=10)
        ax.set_title(f'{driver} - Lap Time Progression', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Anomaly Detection - Laps Exceeding 2 Standard Deviations from Driver Median', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('plots/anomaly_detection.png', dpi=150)
    plt.close()
    print("✅ Saved: plots/anomaly_detection.png")

# ============= FINAL SUMMARY =============

print("\n" + "=" * 60)
print("✅ PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)
print(f"\n📁 Output files saved in 'plots/' folder:")
print("   - lap_distribution.png")
print("   - compound_boxplot.png")
print("   - sector_comparison.png")
print("   - speed_correlation.png")
print("   - predicted_vs_actual.png")
print("   - feature_importance.png")
print("   - anomaly_detection.png")
print(f"\n📊 Model Performance:")
print(f"   - R² Score: {r2:.4f}")
print(f"   - MAE: {mae:.3f} seconds")
print(f"   - RMSE: {rmse:.3f} seconds")
print("\n🏁 Ready for GitHub push!")