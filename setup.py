"""
Setup Script — runs data generation + model training once.
Called automatically by app.py on first launch if aop_models.pkl is missing.
"""

import os


def setup_if_needed():
    """Generate data and train models only if they don't already exist."""
    if os.path.exists("aop_models.pkl"):
        return  # already set up

    print("First launch — generating data and training models...")

    # Step 1: Generate synthetic data
    print("  → Generating synthetic NICU dataset...")
    from generate_data import generate_full_dataset
    dataset = generate_full_dataset(n_patients=20, duration_seconds=3600)
    dataset.to_csv("nicu_data.csv", index=False)
    print(f"    ✅ nicu_data.csv saved ({len(dataset):,} rows)")

    # Step 2: Train models
    print("  → Training 3 Random Forest models...")
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    HORIZONS = [30, 60, 120]
    FEATURES = ['HR', 'SpO2', 'RR']
    X = dataset[FEATURES]
    models = {}

    for h in HORIZONS:
        target = f'apnea_in_{h}s'
        y = dataset[target]
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        models[h] = model
        print(f"    ✅ {h}s model trained")

    joblib.dump(models, "aop_models.pkl")
    print("  → All models saved as aop_models.pkl")
    print("Setup complete!\n")


if __name__ == "__main__":
    setup_if_needed()
