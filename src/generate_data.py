from pathlib import Path
import numpy as np
import pandas as pd


def generate_transactions(n_rows: int = 10000, seed: int = 42, output_path: str = "data/transactions.csv") -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    categories = ["Groceries", "Electronics", "Travel", "Dining", "Utilities", "Crypto_Exchange", "Luxury_Retail"]
    channels = ["UPI", "Card", "NetBanking", "Wire"]

    amounts = np.round(rng.lognormal(mean=6.5, sigma=0.9, size=n_rows), 2)
    category_col = rng.choice(categories, size=n_rows, p=[0.24, 0.14, 0.13, 0.20, 0.15, 0.06, 0.08])
    channel_col = rng.choice(channels, size=n_rows, p=[0.42, 0.30, 0.18, 0.10])
    account_age_days = rng.integers(5, 2500, size=n_rows)
    tx_count_24h = rng.poisson(lam=2.2, size=n_rows) + 1

    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    offsets_minutes = rng.integers(0, 60 * 24 * 120, size=n_rows)
    timestamps = [start_ts + pd.Timedelta(minutes=int(m)) for m in offsets_minutes]

    is_fraud = np.zeros(n_rows, dtype=int)
    fraud_idx = rng.choice(n_rows, size=int(n_rows * 0.04), replace=False)

    is_fraud[fraud_idx] = 1
    amounts[fraud_idx] = amounts[fraud_idx] * rng.uniform(3.5, 9.0, size=len(fraud_idx))
    amounts[fraud_idx] = np.round(amounts[fraud_idx], 2)
    tx_count_24h[fraud_idx] = tx_count_24h[fraud_idx] + rng.integers(5, 14, size=len(fraud_idx))
    account_age_days[fraud_idx] = rng.integers(1, 45, size=len(fraud_idx))

    df = pd.DataFrame({
        "transaction_id": [f"TXN_{100000 + i}" for i in range(n_rows)],
        "timestamp": timestamps,
        "amount": amounts,
        "merchant_category": category_col,
        "channel": channel_col,
        "account_age_days": account_age_days,
        "tx_count_24h": tx_count_24h,
        "is_fraud": is_fraud,
    })

    dup_rows = df.sample(n=35, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    missing_amt_idx = rng.choice(len(df), size=60, replace=False)
    df.loc[missing_amt_idx, "amount"] = np.nan

    missing_cat_idx = rng.choice(len(df), size=45, replace=False)
    df.loc[missing_cat_idx, "merchant_category"] = None

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    return df


if __name__ == "__main__":
    data = generate_transactions()
    print(f"Generated {len(data)} rows -> data/transactions.csv")