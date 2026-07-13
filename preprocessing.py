# ============================================================
# FinRisk AI — Credit Risk Classification using ML Algorithms
# FILE: preprocessing.py (FIXED)
# DATASET: UCI Credit Approval (690 rows, 16 columns A1-A16)
# TARGET: A16 → '+' (Approved=1), '-' (Rejected=0)
# BAI602 Machine Learning | VTU Semester 6
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

os.makedirs("data",   exist_ok=True)
os.makedirs("models", exist_ok=True)

print("=" * 60)
print("  Credit Risk Classification using ML Algorithms")
print("  Dataset: UCI Credit Approval")
print("=" * 60)

# ── STEP 1: Load Dataset ─────────────────────────────────────
print("\n[Step 1] Downloading dataset...")

URL = "https://raw.githubusercontent.com/PacktPublishing/Python-Feature-Engineering-Cookbook-Third-Edition/main/ch01-missing-data-imputation/credit_approval_uci.csv"

try:
    # Dataset has no headers, 16 columns (A1-A16)
    df = pd.read_csv(URL)
    
    # If columns are unnamed, assign them
    if 'Host' in str(df.columns[0]) or len(df.columns) != 16:
        print("⚠️  Dataset structure unexpected, downloading from alternative source...")
        # Alternative: Load directly from UCI
        from io import StringIO
        import urllib.request
        
        try:
            response = urllib.request.urlopen('https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data')
            content = response.read().decode('utf-8')
            df = pd.read_csv(StringIO(content), header=None)
        except:
            print("❌ Download failed. Please check your internet connection.")
            exit()
    
    # Assign column names if not present
    if len(df.columns) == 16:
        df.columns = [f'A{i}' for i in range(1, 17)]
    elif len(df.columns) != 16:
        print(f"⚠️  Expected 16 columns, got {len(df.columns)}")
        print(f"Columns: {list(df.columns)}")
        exit()
    
    print(f"  ✅ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Columns: {list(df.columns)}")
    
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit()

# Save raw copy
df.to_csv("data/credit_approval_raw.csv", index=False)
print(f"  ✅ Raw data saved")

# ── STEP 2: Inspect Dirty Data ───────────────────────────────
print("\n[Step 2] Inspecting missing values (dirty data)...")
print(f"  Columns with missing values:")
missing = df.isnull().sum()
if missing.sum() > 0:
    for col in missing[missing > 0].index:
        print(f"    {col}: {missing[col]} NaN ({missing[col]/len(df)*100:.1f}%)")
    print(f"  Total missing: {missing.sum()} values")
else:
    print(f"  No NaN values detected")

# ── STEP 3: Create Binary Target ─────────────────────────────
print("\n[Step 3] Creating target variable...")

# Target is in column A16: '+' = Approved (1), '-' = Rejected (0)
target_col = 'A16'

if target_col not in df.columns:
    print(f"❌ Target column '{target_col}' not found!")
    print(f"Available columns: {list(df.columns)}")
    exit()

print(f"  Target column: {target_col}")
print(f"  Unique values BEFORE mapping: {df[target_col].unique()}")

# Convert to binary
# Check what the actual values are
unique_vals = df[target_col].unique()
print(f"  Detected target values: {unique_vals}")

# Map properly - handle different formats
if '+' in unique_vals or '-' in unique_vals:
    df['target'] = (df[target_col] == '+').astype(int)
elif 1 in unique_vals or 0 in unique_vals:
    df['target'] = df[target_col].astype(int)
else:
    # Might be encoded as other values, use first unique as 0, second as 1
    df['target'] = (df[target_col] == unique_vals[1]).astype(int) if len(unique_vals) >= 2 else 0

# CRITICAL: Check if we have both classes BEFORE dropping target column
if len(df['target'].unique()) < 2:
    print(f"\n❌ ERROR: Only one class found in target!")
    print(f"   Target distribution: {df['target'].value_counts().to_dict()}")
    print(f"\n   This means the dataset is corrupted or incorrectly parsed.")
    print(f"   Original target values were: {df[target_col].unique()}")
    exit()

df.drop(columns=[target_col], inplace=True)

print(f"  ✅ Approved (1): {df['target'].sum()}")
print(f"  ✅ Rejected (0): {(df['target']==0).sum()}")

# ── STEP 4: Handle Missing Values ────────────────────────────
print("\n[Step 4] Handling missing values (Module 2)...")

# Numeric columns → fill with median
for col in df.select_dtypes(include=[np.number]).columns:
    if df[col].isnull().any():
        med = df[col].median()
        df[col].fillna(med, inplace=True)
        print(f"  '{col}' numeric → filled with median ({med:.2f})")

# Categorical columns → fill with mode
for col in df.select_dtypes(include='object').columns:
    if df[col].isnull().any():
        mode_val = df[col].mode()
        if len(mode_val) > 0:
            mode = mode_val[0]
            df[col].fillna(mode, inplace=True)
            print(f"  '{col}' categorical → filled with mode ('{mode}')")

print(f"  Missing after treatment: {df.isnull().sum().sum()}")

# ── STEP 5: Encode Categorical Columns ───────────────────────
print("\n[Step 5] Encoding categorical columns...")
le = LabelEncoder()
cat_count = 0
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col].astype(str))
    cat_count += 1
print(f"  Encoded {cat_count} categorical columns")

# ── STEP 6: Remove Outliers (IQR) ────────────────────────────
print("\n[Step 6] Removing outliers (IQR method, Module 2)...")
before = len(df)
for col in df.select_dtypes(include=[np.number]).columns:
    if col == 'target': 
        continue
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df  = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]
    
print(f"  Removed {before - len(df)} outlier rows | Remaining: {len(df)}")

# ── STEP 7: Feature Engineering ──────────────────────────────
print("\n[Step 7] Feature engineering (Module 2)...")
num_cols = [c for c in df.columns if c != 'target' and df[c].dtype in [np.float64, np.int64]]
if len(num_cols) >= 2:
    try:
        df['feature_ratio'] = (df[num_cols[0]] + 0.001) / (df[num_cols[1]] + 0.001)
        print(f"  Created: feature_ratio")
    except:
        print(f"  Could not create feature engineering")

# ── STEP 8: Scale Features ───────────────────────────────────
print("\n[Step 8] Scaling features (StandardScaler)...")
X = df.drop(columns=['target'])
y = df['target']

scaler   = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
print(f"  Scaled {X.shape[1]} features")

# ── STEP 9: Train / Val / Test Split ─────────────────────────
print("\n[Step 9] Splitting data (60/20/20)...")
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_scaled, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(X_tmp,    y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
print(f"  Train: {len(X_tr)} | Val: {len(X_val)} | Test: {len(X_te)}")

# ── STEP 10: Save ────────────────────────────────────────────
print("\n[Step 10] Saving files...")
df.to_csv("data/credit_approval_cleaned.csv", index=False)
X_tr.to_csv("data/X_train.csv",  index=False)
X_val.to_csv("data/X_val.csv",   index=False)
X_te.to_csv("data/X_test.csv",   index=False)
y_tr.to_csv("data/y_train.csv",  index=False)
y_val.to_csv("data/y_val.csv",   index=False)
y_te.to_csv("data/y_test.csv",   index=False)
joblib.dump(scaler,         "models/scaler.pkl")
joblib.dump(list(X.columns),"models/feature_names.pkl")
print("  ✅ All files saved")

print("\n✅ PREPROCESSING COMPLETE")
print(f"  Final shape : {df.shape}")
print(f"  Features    : {X.shape[1]}")
print(f"  Class split : Approved={y.sum()} | Rejected={(y==0).sum()}")
print("\n▶ Next: python train_models.py")