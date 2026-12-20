"""Flow-feature datasets for the IDS.

The paper trains on CICIDS-2017. That dataset is several GB, so by default
this module synthesises flows with CICIDS-style features: benign traffic from
three application profiles, five known attack classes, and one "zero-day"
class (a Slowloris-like low-rate HTTP attack) that the signature IDS never
sees during training. Four pure-noise columns let the improved random forest
show its feature pruning.

To use the real dataset instead, put the CICIDS-2017 "MachineLearningCVE"
CSV files in a folder and pass it to load_cicids2017().
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "flow_duration_log", "fwd_packets", "bwd_packets", "fwd_pkt_len_mean",
    "bwd_pkt_len_mean", "pkt_len_std", "flow_iat_mean_log", "flow_iat_std_log",
    "syn_flag_ratio", "ack_flag_ratio", "rst_flag_ratio", "psh_flag_ratio",
    "bytes_per_s_log", "packets_per_s_log", "dst_port_entropy", "fwd_bwd_ratio",
    "init_win_bytes_log", "payload_entropy",
    "noise_1", "noise_2", "noise_3", "noise_4",
]
BENIGN = "BENIGN"
ZERO_DAY = "Slowloris (zero-day)"
KNOWN_ATTACKS = ["DoS Hulk", "DDoS", "PortScan", "SSH-Patator", "Bot"]

# Per-class mean of the 18 informative features; noise columns are appended later.
_PROFILES = {
    "benign_web":    [5.5, 12, 14, 420, 900, 380, 3.8, 4.2, .05, .90, .02, .30, 9.5, 2.8, .3, .9, 9.6, 6.8],
    "benign_stream": [8.5, 40, 120, 120, 1300, 520, 3.2, 3.6, .01, .97, .01, .10, 12.5, 3.6, .1, .3, 10.4, 7.6],
    "benign_iot":    [3.0, 4, 3, 90, 80, 30, 5.5, 4.8, .10, .80, .03, .45, 6.0, 1.6, .2, 1.3, 8.0, 4.5],
    "DoS Hulk":      [4.2, 7, 5, 300, 1600, 650, 2.6, 3.4, .14, .78, .08, .55, 11.2, 4.6, .2, 1.4, 9.3, 6.9],
    "DDoS":          [3.8, 6, 4, 330, 1500, 610, 2.4, 3.1, .15, .76, .09, .58, 11.0, 4.9, .4, 1.5, 9.0, 6.7],
    "PortScan":      [0.9, 1, 1, 2, 4, 3, 1.2, 0.6, .95, .10, .80, .01, 7.5, 6.9, 3.6, 1.0, 6.8, 0.6],
    "SSH-Patator":   [5.8, 16, 20, 160, 260, 120, 4.0, 4.0, .07, .91, .03, .40, 8.6, 2.7, .1, .8, 9.6, 7.2],
    "Bot":           [3.6, 5, 4, 110, 110, 45, 5.3, 4.8, .10, .82, .03, .45, 6.4, 1.7, .3, 1.2, 8.2, 4.9],
    ZERO_DAY:        [9.6, 3, 2, 35, 20, 12, 7.4, 3.0, .12, .88, .01, .92, 3.4, 0.4, .0, 1.5, 9.2, 3.8],
}
_SPREAD = np.array([.9, .5, .5, .35, .35, .4, .6, .6, .5, .12, .6, .35, .6, .45, .6, .35, .1, .12])


def _sample(profile: str, n: int, rng: np.random.Generator) -> np.ndarray:
    mu = np.array(_PROFILES[profile], dtype=float)
    # Multiplicative spread for counts/sizes, additive for log and ratio features.
    x = mu * np.exp(rng.normal(0, _SPREAD * 0.8, size=(n, mu.size)))
    for j in (0, 6, 7, 12, 13, 16):
        x[:, j] = mu[j] + rng.normal(0, _SPREAD[j] * 1.4, n)
    x[:, 8:12] = np.clip(x[:, 8:12], 0, 1)
    noise = rng.normal(0, 1, size=(n, 4))
    return np.hstack([x, noise])


def synthetic_flows(n_benign: int = 9000, n_per_attack: int = 900, n_zero_day: int = 900,
                    seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts, labels = [], []
    for prof, share in (("benign_web", .5), ("benign_stream", .2), ("benign_iot", .3)):
        k = int(n_benign * share)
        parts.append(_sample(prof, k, rng))
        labels += [BENIGN] * k
    for atk in KNOWN_ATTACKS:
        parts.append(_sample(atk, n_per_attack, rng))
        labels += [atk] * n_per_attack
    parts.append(_sample(ZERO_DAY, n_zero_day, rng))
    labels += [ZERO_DAY] * n_zero_day
    df = pd.DataFrame(np.vstack(parts), columns=FEATURES)
    df["label"] = labels
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def split_known_unknown(df: pd.DataFrame, test_frac: float = 0.3, seed: int = 7,
                        stream_frac: float = 0.0):
    """Train on benign + known attacks only; the test set also holds the zero-day.

    Returns (train, test, zero_day_pool, stream). `stream` is live traffic for the
    phase-3 simulation, taken out of the training rows so that the IDS is never
    simulated on flows it was trained on. It is empty when stream_frac is 0."""
    rng = np.random.default_rng(seed)
    is_test = rng.random(len(df)) < test_frac
    train = df[~is_test & (df.label != ZERO_DAY)]
    test = df[is_test]
    zero_day_pool = df[~is_test & (df.label == ZERO_DAY)]  # traffic the honeypot will see
    in_stream = rng.random(len(train)) < stream_frac
    train, stream = train[~in_stream], train[in_stream]
    return tuple(d.reset_index(drop=True) for d in (train, test, zero_day_pool, stream))


def load_cicids2017(folder: str | Path, zero_day_label: str = "Infiltration",
                    max_rows: int | None = 400_000, seed: int = 7) -> pd.DataFrame:
    """Load CICIDS-2017 MachineLearningCVE CSVs into the same frame layout
    (numeric columns + 'label'); `zero_day_label` is renamed to ZERO_DAY."""
    frames = [pd.read_csv(p, low_memory=False) for p in sorted(Path(folder).glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Label": "label"})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df["label"] = df["label"].astype(str).str.strip().replace({zero_day_label: ZERO_DAY})
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    num = df.drop(columns=["label"]).select_dtypes("number")
    num = num.loc[:, num.std() > 0]
    out = np.sign(num) * np.log1p(num.abs())
    out["label"] = df["label"].values
    return out.reset_index(drop=True)
