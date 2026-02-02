"""Minimal HPO runner for quick experiments.

Usage:
  python scripts/minimal_hpo.py --input data/train_latest.csv --label final_contract_tier_label --pdf-feats data/reports/credit_factors_wide.csv

This script performs a quick (deterministic) grid of a few parameter choices for LogisticRegression and RandomForest,
computes stratified 3-fold CV F1 scores and reports the best config per model.
"""
from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from typing import Optional


def run_minimal_hpo(input_csv: str, label_col: str, pdf_feats: Optional[str] = None):
    df = pd.read_csv(input_csv)
    if pdf_feats:
        pdf_df = pd.read_csv(pdf_feats)
        # merge on pdf_source == source if pdf_source exists in df
        if 'pdf_source' in df.columns and 'source' in pdf_df.columns:
            df = df.merge(pdf_df, how='left', left_on='pdf_source', right_on='source')
            if 'source' in df.columns:
                df = df.drop(columns=['source'])
        else:
            print('Warning: could not merge PDF features; missing pdf_source or source columns')

    if label_col not in df.columns:
        raise SystemExit(f"Label column {label_col} not in input data")

    y = df[label_col]
    X = df.drop(columns=[label_col, 'record_id'], errors='ignore')

    # select numeric columns only for simplicity
    X_num = X.select_dtypes(include=["number"]).fillna(0)
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X_num)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=123)

    results = {}

    # Logistic regression grid
    lr_params = [{'C': 0.1}, {'C': 1.0}, {'C': 10.0}]
    best_lr = (None, -1.0)
    for p in lr_params:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=p['C'], max_iter=1000, solver='liblinear'))
        scores = cross_val_score(model, X_imputed, y, cv=skf, scoring='f1_macro')
        mean = float(np.mean(scores))
        results[f"LogisticRegression_C_{p['C']}"] = mean
        if mean > best_lr[1]:
            best_lr = (p, mean)

    # Random forest grid
    rf_params = [{'n_estimators': 50, 'max_depth': 5}, {'n_estimators': 100, 'max_depth': 10}]
    best_rf = (None, -1.0)
    for p in rf_params:
        model = RandomForestClassifier(n_estimators=p['n_estimators'], max_depth=p['max_depth'], random_state=123)
        scores = cross_val_score(model, X_imputed, y, cv=skf, scoring='f1_macro')
        mean = float(np.mean(scores))
        results[f"RandomForest_n{p['n_estimators']}_d{p['max_depth']}"] = mean
        if mean > best_rf[1]:
            best_rf = (p, mean)

    summary = {
        'best_lr': {'params': best_lr[0], 'f1': best_lr[1]},
        'best_rf': {'params': best_rf[0], 'f1': best_rf[1]},
        'all': results
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--pdf-feats')
    args = parser.parse_args()
    run_minimal_hpo(args.input, args.label, args.pdf_feats)
