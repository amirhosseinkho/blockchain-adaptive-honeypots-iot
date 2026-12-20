"""Bi-stage intrusion detection (paper Sec. V-C).

Stage 1, signature IDS: an Improved Random Forest (IRF, Alg. 2) ranks
features by tree-accuracy-weighted importance (Eq. 1), prunes weak ones
(weights below mean - 2*std of the unimportant pool), promotes features that
beat the weakest important one (Eq. 2) and grows the forest by delta-Z trees
(Eqs. 3-6). It labels each flow normal, malicious or suspicious by comparing
it with the known classes.

Stage 2, anomaly IDS: suspicious flows go to a "DCRNN" -- a CNN feature
extractor on the flow rendered as a small grey-scale image (Eq. 7) followed by
a GRU (Eq. 8-10) and a softmax -- which decides normal vs malicious.
"""
import math

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from .data import BENIGN

NORMAL, MALICIOUS, SUSPICIOUS = "normal", "malicious", "suspicious"


class ImprovedRandomForest:
    def __init__(self, z0: int = 40, important_frac: float = 0.4, min_unimportant: int = 2,
                 max_passes: int = 6, p_good_important: float = 0.9, p_good_unimportant: float = 0.3,
                 theta_malicious: float = 0.7, theta_normal: float = 0.8, ood_quantile: float = 0.995,
                 min_weight: float = 0.08, seed: int = 7):
        self.z0 = z0
        self.min_weight = min_weight
        self.important_frac = important_frac
        self.min_unimportant = min_unimportant
        self.max_passes = max_passes
        self.pu, self.pg = p_good_important, p_good_unimportant
        self.theta_malicious = theta_malicious
        self.theta_normal = theta_normal
        self.ood_quantile = ood_quantile
        self.seed = seed
        self.history: list[dict] = []

    def _forest(self, X, y, n_trees):
        return RandomForestClassifier(n_estimators=n_trees, max_features="sqrt", n_jobs=-1,
                                      random_state=self.seed).fit(X, y)

    def _feature_weights(self, forest, X_val, y_val, n_features):
        """Eq. 1: w(k) = sum_T W_T(k)*acc_T / max_k sum_T W_T(k)*acc_T."""
        acc = np.array([(forest.classes_[t.predict(X_val).astype(int)] == y_val).mean()
                        for t in forest.estimators_])
        imp = np.array([t.feature_importances_ for t in forest.estimators_])
        w = (imp * acc[:, None]).sum(0)
        out = np.zeros(n_features)
        out[: w.size] = w / w.max()
        return out

    def fit(self, X, y, feature_names):
        X, y = np.asarray(X, float), np.asarray(y)
        # A class with a single flow cannot be stratified (it happens on real CICIDS-2017),
        # so for the split only, such flows count as the most common class.
        names, counts = np.unique(y, return_counts=True)
        strata = np.where(np.isin(y, names[counts < 2]), names[counts.argmax()], y)
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=strata,
                                                    random_state=self.seed)
        cols = list(range(X.shape[1]))
        n_trees = self.z0
        forest = self._forest(X_tr[:, cols], y_tr, n_trees)
        w = self._feature_weights(forest, X_val[:, cols], y_val, len(cols))
        order = np.argsort(-w)
        h0 = max(1, int(round(self.important_frac * len(cols))))
        important = [cols[i] for i in order[:h0]]
        unimportant = [cols[i] for i in order[h0:]]
        weight = dict(zip(cols, w))

        for n in range(self.max_passes):
            if len(unimportant) < self.min_unimportant:   # Alg. 2 loop guard g_n >= f
                break
            uw = np.array([weight[k] for k in unimportant])
            alpha, beta = uw.mean(), uw.std()
            # alpha - 2*beta is often negative on a wide pool, so a small floor
            # (relative to the strongest feature, whose weight is 1) keeps the rule useful.
            cut = max(alpha - 2 * beta, self.min_weight)
            removed = [k for k in unimportant if weight[k] < cut]
            unimportant = [k for k in unimportant if k not in removed]
            floor = min(weight[j] for j in important)
            promoted = [k for k in unimportant if weight[k] >= floor]           # Eq. 2
            unimportant = [k for k in unimportant if k not in promoted]
            d_h, d_g = len(promoted), -(len(removed) + len(promoted))           # Eqs. 3-4
            g = max(len(unimportant), 1)
            # Eqs. 5-6 leave P and the split probabilities unspecified; this keeps their
            # shape (more trees when the important pool grows) with fixed p_u, p_g.
            d_z = math.ceil(n_trees * (self.pu * d_h + self.pg * abs(d_g)) / (g + len(important)))
            important += promoted
            cols = sorted(important + unimportant)
            n_trees += d_z
            self.history.append({"pass": n + 1, "removed": [feature_names[k] for k in removed],
                                 "promoted": [feature_names[k] for k in promoted],
                                 "n_features": len(cols), "n_trees": n_trees})
            if not removed and not promoted:
                break
            forest = self._forest(X_tr[:, cols], y_tr, n_trees)
            weight.update(zip(cols, self._feature_weights(forest, X_val[:, cols], y_val, len(cols))))

        self.cols = cols
        self.feature_names = [feature_names[k] for k in cols]
        self.n_trees = n_trees
        self.forest = self._forest(X[:, cols], y, n_trees)
        # Similarity to known classes: distance to each class centroid in standardised space.
        self.scaler = StandardScaler().fit(X[:, cols])
        Z = self.scaler.transform(X[:, cols])
        self.centroids, self.radius = {}, {}
        for c in np.unique(y):
            d = np.linalg.norm(Z[y == c] - Z[y == c].mean(0), axis=1)
            self.centroids[c] = Z[y == c].mean(0)
            self.radius[c] = np.quantile(d, self.ood_quantile)
        return self

    def predict_proba(self, X):
        return self.forest.predict_proba(np.asarray(X, float)[:, self.cols])

    def classify(self, X):
        """Return (verdict per flow, predicted class per flow)."""
        X = np.asarray(X, float)
        proba = self.predict_proba(X)
        cls = self.forest.classes_[proba.argmax(1)]
        conf = proba.max(1)
        Z = self.scaler.transform(X[:, self.cols])
        in_dist = np.array([np.linalg.norm(z - self.centroids[c]) <= self.radius[c] for z, c in zip(Z, cls)])
        verdict = np.full(len(X), SUSPICIOUS, dtype=object)
        verdict[(cls == BENIGN) & (conf >= self.theta_normal) & in_dist] = NORMAL
        verdict[(cls != BENIGN) & (conf >= self.theta_malicious) & in_dist] = MALICIOUS
        return verdict, cls


class DCRNN(nn.Module):
    """CNN feature extractor + GRU over the rows of the feature map + softmax."""

    def __init__(self, side: int, hidden: int = 64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        )
        self.gru = nn.GRU(input_size=32 * side, hidden_size=hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, img):                   # img: (B, 1, side, side)
        f = self.cnn(img)                     # (B, 32, side, side)
        seq = f.permute(0, 2, 1, 3).flatten(2)  # rows as time steps: (B, side, 32*side)
        _, h = self.gru(seq)
        return self.fc(h[-1])


class AnomalyIDS:
    def __init__(self, epochs: int = 12, lr: float = 2e-3, seed: int = 7):
        self.epochs, self.lr, self.seed = epochs, lr, seed

    def _images(self, X):
        """Rescale features to 0..255 and lay them out as a side x side image."""
        X = (np.asarray(X, float) - self.lo) / (self.hi - self.lo + 1e-9)
        X = np.clip(X, 0, 1) * 255
        pad = self.side * self.side - X.shape[1]
        X = np.hstack([X, np.zeros((len(X), pad))]) / 255.0
        return torch.tensor(X, dtype=torch.float32).view(-1, 1, self.side, self.side)

    def _outliers(self, X_benign, n, rng):
        """Outlier exposure: benign flows with a random subset of features pushed
        far outside the benign range, labelled malicious. Teaches the classifier
        that 'unlike normal traffic' is suspicious even for attacks it never saw."""
        base = X_benign[rng.integers(0, len(X_benign), n)].copy()
        mu, sd = X_benign.mean(0), X_benign.std(0) + 1e-9
        for row in base:
            k = rng.integers(2, max(3, X_benign.shape[1] // 3))
            cols = rng.choice(X_benign.shape[1], k, replace=False)
            row[cols] = mu[cols] + rng.choice([-1, 1], k) * rng.uniform(3, 6, k) * sd[cols]
        return base

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X, y = np.asarray(X, float), np.asarray(y)
        benign = X[y == BENIGN]
        X = np.vstack([X, self._outliers(benign, len(benign) // 2, rng)])
        labels = np.r_[(y != BENIGN).astype(int), np.ones(len(benign) // 2, int)]
        self.lo, self.hi = np.quantile(X, .005, axis=0), np.quantile(X, .995, axis=0)
        self.side = math.ceil(math.sqrt(X.shape[1]))
        target = torch.tensor(labels)
        imgs = self._images(X)
        self.model = DCRNN(self.side)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        # Balance benign vs attack so the anomaly stage does not just learn the prior.
        pos = target.float().mean().item()
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([pos, 1 - pos]) * 2)
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(imgs))
            for i in range(0, len(imgs), 256):
                idx = perm[i:i + 256]
                opt.zero_grad()
                loss = loss_fn(self.model(imgs[idx]), target[idx])
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def malicious_score(self, X):
        self.model.eval()
        if len(X) == 0:
            return np.zeros(0)
        return torch.softmax(self.model(self._images(X)), 1)[:, 1].numpy()


class BiStageIDS:
    def __init__(self, sids: ImprovedRandomForest, aids: AnomalyIDS, threshold: float = 0.5):
        self.sids, self.aids, self.threshold = sids, aids, threshold

    def detect(self, X):
        """Final verdict per flow plus which stage decided it."""
        X = np.asarray(X, float)
        verdict, cls = self.sids.classify(X)
        stage = np.full(len(X), 1)
        sus = verdict == SUSPICIOUS
        if sus.any():
            score = self.aids.malicious_score(X[sus])
            verdict[sus] = np.where(score >= self.threshold, MALICIOUS, NORMAL)
            stage[sus] = 2
        return verdict, stage, cls


def binary_metrics(is_attack, flagged) -> dict:
    is_attack, flagged = np.asarray(is_attack, bool), np.asarray(flagged, bool)
    tp = int((is_attack & flagged).sum())
    tn = int((~is_attack & ~flagged).sum())
    fp = int((~is_attack & flagged).sum())
    fn = int((is_attack & ~flagged).sum())
    rate = lambda a, b: a / b if b else 0.0
    return {
        "accuracy": rate(tp + tn, tp + tn + fp + fn),
        "detection_rate": rate(tp, tp + fn),
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, tp + fn),
        "fnr": rate(fn, tp + fn),
        "fpr": rate(fp, fp + tn),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
