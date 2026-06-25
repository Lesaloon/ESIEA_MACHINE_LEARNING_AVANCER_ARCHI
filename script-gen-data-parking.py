import numpy as np
import pandas as pd


def generate_parking_data(n_rows=5000, random_state=42):
    rng = np.random.default_rng(random_state)

    df = pd.DataFrame({
        "parking_id": rng.integers(1, 21, n_rows),
        "hour": rng.integers(0, 24, n_rows),
        "day_of_week": rng.integers(0, 7, n_rows),
        "temperature": rng.normal(17, 7, n_rows).round(1),
        "weather": rng.choice(["soleil", "pluie", "nuage", "orage"], n_rows),
        "event_nearby": rng.choice([0, 1], n_rows, p=[0.85, 0.15]),
        "parking_type": rng.choice(
            ["residentiel", "centre_ville", "touristique", "evenementiel"],
            n_rows,
            p=[0.35, 0.35, 0.20, 0.10]
        ),
        "entries_last_hour": rng.poisson(25, n_rows),
        "exits_last_hour": rng.poisson(22, n_rows),
    })

    rush_hour = ((df["hour"].between(8, 10)) | (df["hour"].between(17, 19))).astype(int)
    evening = df["hour"].between(20, 23).astype(int)

    type_effect = df["parking_type"].map({
        "residentiel": 5,
        "centre_ville": 18,
        "touristique": 10,
        "evenementiel": 8
    })

    weather_effect = df["weather"].map({
        "soleil": 7,
        "nuage": 2,
        "pluie": -5,
        "orage": -12
    })

    occupation = (
        40
        + 14 * rush_hour
        + 8 * evening
        + 20 * df["event_nearby"]
        + type_effect
        + weather_effect
        + 0.35 * df["entries_last_hour"]
        - 0.25 * df["exits_last_hour"]
        + rng.normal(0, 8, n_rows)
    )

    df["occupation_rate"] = np.clip(occupation, 0, 100).round(2)

    # Injection volontaire d'anomalies
    anomaly_idx = rng.choice(df.index, size=int(0.04 * n_rows), replace=False)
    df.loc[anomaly_idx, "occupation_rate"] = rng.choice([0, 100], size=len(anomaly_idx))
    df.loc[anomaly_idx, "entries_last_hour"] *= rng.integers(3, 7, len(anomaly_idx))

    return df


# Génération des données
df = generate_parking_data(n_rows=100000)

# Sauvegarde CSV
csv_file = "parking_dataset.csv"
df.to_csv(csv_file, index=False, encoding="utf-8")

print(f"Dataset sauvegardé dans : {csv_file}")
print(f"Nombre de lignes : {len(df)}")
print(df.head())