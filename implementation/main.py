"""End-to-end reproduction of "Blockchain Meets Adaptive Honeypots: A Trust-Aware
Approach to Next-Gen IoT Security" (Otoum, Asad, Nayak, IEEE TNSE 2026).

Phase 1  blockchain-based authentication (Alg. 1) + attacks + tamper test
Phase 2  bi-stage IDS: Improved Random Forest -> DCRNN (Alg. 2, Eqs. 1-10)
Phase 3  trust evaluation, heap-based live migration (MTD), virtual honeypots
         with BLISS-signed, chain-anchored logs, and signature feedback (Alg. 3-4)

Run:  python main.py                 (synthetic CICIDS-style flows)
      python main.py --cicids DIR    (real CICIDS-2017 MachineLearningCVE CSVs)
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from bcids.auth import KeyGenerator, Credential, make_rules  # noqa: E402
from bcids.blockchain import Blockchain, SimClock, Validator, wall_ms  # noqa: E402
from bcids.bliss import ToyBLISS  # noqa: E402
from bcids.data import (BENIGN, FEATURES, ZERO_DAY, load_cicids2017, split_known_unknown,  # noqa: E402
                        synthetic_flows)
from bcids.honeypot import VirtualHoneypot  # noqa: E402
from bcids.ids import (MALICIOUS, NORMAL, SUSPICIOUS, AnomalyIDS, BiStageIDS,  # noqa: E402
                       ImprovedRandomForest, binary_metrics)
from bcids.trust import EdgeServer, GlobalEdge, update_trust  # noqa: E402

OUT = Path(__file__).parent / "results"


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def build_chain(n_validators=4, n_byzantine=1, block_size=8, key_lifetime=3600.0):
    clock = SimClock()
    chain = Blockchain(clock, block_size=block_size)
    kg = KeyGenerator(chain, key_lifetime_s=key_lifetime)
    rules = make_rules(kg)
    chain.validators = [Validator(f"GW{i + 1}", rules, byzantine=i >= n_validators - n_byzantine)
                        for i in range(n_validators)]
    return clock, chain, kg


def register_population(kg, n_devices, n_users, rng):
    creds = []
    for i in range(n_devices):
        c, _ = kg.register(f"D{i + 1:02d}", rng.bytes(32), ":".join(f"{b:02x}" for b in rng.bytes(6)))
        creds.append(c)
    for i in range(n_users):
        c, _ = kg.register(f"U{i + 1:02d}", rng.bytes(32), ":".join(f"{b:02x}" for b in rng.bytes(6)),
                           user_id=f"user-{i + 1:02d}")
        creds.append(c)
    return creds


# --------------------------------------------------------------------------- phase 1
def phase_authentication(rng):
    header("PHASE 1  Blockchain-based authentication (Alg. 1)")
    clock, chain, kg = build_chain()
    creds = register_population(kg, 50, 50, rng)
    print(f"validators: {[v.name + (' (Byzantine)' if v.byzantine else '') for v in chain.validators]}"
          f"  quorum = {chain.quorum}/{len(chain.validators)}")
    print(f"registered {len(chain.registry)} entities (50 IoT devices, 50 users)")

    latencies, accepted = [], 0
    captured = None
    for c in creds:
        req = c.auth_request(b"sensor reading", clock.now())
        decision, ms = wall_ms(chain.submit, req)
        latencies.append(ms)
        accepted += decision["accepted"]
        captured = captured or req
        clock.advance(0.05)
    print(f"legitimate requests accepted: {accepted}/{len(creds)}"
          f"  (mean consensus latency {np.mean(latencies):.3f} ms)")

    victim = creds[0]
    attacks = []

    def attempt(name, tx, expect_reject=True):
        d = chain.submit(tx)
        attacks.append({"attack": name, "accepted": d["accepted"], "approvals": d["approvals"],
                        "reason": d["reason"], "correct": d["accepted"] != expect_reject})

    # 1. Unregistered (rogue) device
    rogue = Credential("D99", rng.bytes(32), "de:ad:be:ef:00:01", None, os.urandom(32), clock.now() + 3600)
    attempt("Rogue / unregistered device", rogue.auth_request(b"x", clock.now()))
    # 2. Impersonation: cloned ID + MAC, but no PUF and no K_pr
    clone = Credential(victim.entity_id, rng.bytes(32), victim.mac, None, os.urandom(32), victim.expires)
    attempt("Impersonation (cloned ID+MAC, no PUF)", clone.auth_request(b"x", clock.now()))
    # 3. Key forgery: attacker learned all attributes but not K_pr
    forged = Credential(victim.entity_id, victim.puf, victim.mac, None, os.urandom(32), victim.expires)
    attempt("Forged key (attributes stolen, no K_pr)", forged.auth_request(b"x", clock.now()))
    # 4. Replay of a captured legitimate request
    attempt("Replay of captured request", copy.deepcopy(captured))
    # 5. Fuzzing: random bytes in EN(k_tg), with a matching tag id so the AEAD check decides
    fuzz = victim.auth_request(b"x", clock.now())
    junk = rng.bytes(64)
    fuzz["payload"]["en_tag"] = junk.hex()
    fuzz["payload"]["tag_id"] = hashlib.sha256(junk).hexdigest()
    attempt("Fuzzing EN(k_tg)", fuzz)
    # 6. Delayed replay (stale timestamp)
    old = victim.auth_request(b"x", clock.now())
    clock.advance(120)
    attempt("Delayed replay (120 s old)", old)
    # 7. Expired key
    short, _ = kg.register("D77", rng.bytes(32), "aa:bb:cc:dd:ee:ff")
    short.expires = clock.now() + 10
    chain.registry["D77"]["expires"] = short.expires
    clock.advance(30)
    attempt("Expired key lifetime", short.auth_request(b"x", clock.now()))
    # 8. Replay of a fresh request under a made-up tag id
    fresh = victim.auth_request(b"x", clock.now())
    chain.submit(fresh)
    altered = copy.deepcopy(fresh)
    altered["payload"]["tag_id"] = "0" * 64
    attempt("Replay with altered tag id", altered)
    # 9. Legitimate request after all that, Byzantine validator still voting against it
    attempt("Legitimate request (control)", creds[5].auth_request(b"ok", clock.now()), expect_reject=False)

    for a in attacks:
        verdict = "ACCEPTED" if a["accepted"] else "REJECTED"
        print(f"  {a['attack']:<42s} {verdict:<9s} votes {a['approvals']}/4  ({a['reason']})")

    chain.mine()
    ok, bad = chain.verify_chain()
    print(f"chain: {chain.stats()}  integrity OK = {ok}")
    tampered = copy.deepcopy(chain)
    tampered.chain[3].transactions[0]["payload"]["commitment"] = "0" * 64
    t_ok, t_bad = tampered.verify_chain()
    print(f"tamper test: edited one REGISTER commitment in block 3 -> integrity OK = {t_ok}, "
          f"first bad block = {t_bad}")

    # Consensus cost vs number of validators
    scaling = []
    for n in (4, 7, 10, 13, 16):
        clk, ch, k = build_chain(n_validators=n, n_byzantine=(n - 1) // 3)
        cs = register_population(k, 60, 0, np.random.default_rng(n))
        t0 = time.perf_counter()
        for c in cs:
            ch.submit(c.auth_request(b"m", clk.now()))
        ms = (time.perf_counter() - t0) * 1000 / len(cs)
        scaling.append({"validators": n, "byzantine": (n - 1) // 3, "ms_per_auth": round(ms, 3),
                        "tx_per_s": round(1000 / ms, 1)})
    print("consensus scaling:", scaling)
    return {
        "legit_accepted": accepted, "legit_total": len(creds),
        "mean_latency_ms": round(float(np.mean(latencies)), 3),
        "attacks": attacks, "chain": chain.stats(), "tamper_detected": not t_ok,
        "tamper_block": t_bad, "scaling": scaling,
    }


# --------------------------------------------------------------------------- phase 2
def evaluate(name, flagged, test, stage=None):
    m = binary_metrics(test.label != BENIGN, flagged)
    per_class = pd.Series(flagged).groupby(test.label.values).mean().round(4).to_dict()
    m.update({"name": name, "per_class": per_class})
    if stage is not None:
        m["stage2_share"] = round(float((stage == 2).mean()), 4)
    return m


def detect_cost_us(ids, X, repeat=15):
    """Median detection time per flow in microseconds (one run is too noisy to compare)."""
    ids.detect(X)                                              # warm-up
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        ids.detect(X)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1e6 / len(X)


def phase_ids(train, test, feats):
    header("PHASE 2  Bi-stage IDS: Improved RF (signatures) -> DCRNN (anomalies)")
    X, y = train[feats].values, train.label.values
    Xt = test[feats].values
    print(f"train: {len(train)} flows ({(y != BENIGN).sum()} attacks, zero-day excluded)  "
          f"test: {len(test)} flows ({(test.label != BENIGN).sum()} attacks, "
          f"{(test.label == ZERO_DAY).sum()} zero-day)")

    rf = RandomForestClassifier(100, random_state=7, n_jobs=-1).fit(X, y)
    t0 = time.perf_counter()
    irf = ImprovedRandomForest().fit(X, y, feats)
    t_irf = time.perf_counter() - t0
    print(f"IRF: {len(feats)} -> {len(irf.cols)} features, {irf.z0} -> {irf.n_trees} trees "
          f"({t_irf:.1f}s)")
    for h in irf.history:
        print(f"   pass {h['pass']}: removed {h['removed']} promoted {h['promoted']} "
              f"-> {h['n_features']} features, {h['n_trees']} trees")
    t0 = time.perf_counter()
    aids = AnomalyIDS().fit(X, y)
    print(f"DCRNN trained ({time.perf_counter() - t0:.1f}s)")
    ids = BiStageIDS(irf, aids)

    results = []
    results.append(evaluate("RF only (all features)", rf.predict(Xt) != BENIGN, test))
    irf_cls = irf.forest.classes_[irf.predict_proba(Xt).argmax(1)]
    results.append(evaluate("IRF only (SIDS)", irf_cls != BENIGN, test))
    results.append(evaluate("DCRNN only (AIDS)", aids.malicious_score(Xt) >= 0.5, test))
    verdict, stage, _ = ids.detect(Xt)
    us_per_flow = detect_cost_us(ids, Xt)
    results.append(evaluate("Bi-stage IRF->DCRNN", verdict == MALICIOUS, test, stage))
    for r in results:
        print(f"  {r['name']:<26s} acc {r['accuracy']:.4f}  DR {r['detection_rate']:.4f}  "
              f"prec {r['precision']:.4f}  FNR {r['fnr']:.4f}  FPR {r['fpr']:.4f}  "
              f"zero-day DR {r['per_class'].get(ZERO_DAY, 0):.3f}")
    s1, _ = irf.classify(Xt)
    print("stage-1 verdicts per class:\n" + pd.crosstab(test.label, s1).to_string())
    print(f"bi-stage cost: {us_per_flow:.1f} us/flow; share of flows sent to DCRNN: "
          f"{results[-1]['stage2_share']}")
    return ids, results, {"irf_history": irf.history, "irf_features": irf.feature_names,
                          "irf_trees": irf.n_trees, "us_per_flow": round(us_per_flow, 2)}


# --------------------------------------------------------------------------- phase 3
def phase_adaptive(ids, train, test, stream, zero_day_stream, feats, rng, rounds=12):
    header("PHASE 3  Trust evaluation, heap-based live migration (MTD), virtual honeypots")
    clock, chain, kg = build_chain(block_size=4)
    signer = ToyBLISS(seed=11)
    storage_key = os.urandom(32)
    servers = [
        EdgeServer("LE1", "mec-A", 16, 6, 2, services=["telemetry"]),
        EdgeServer("LE2", "mec-A", 16, 4, 1, services=["video"]),
        EdgeServer("LE3", "mec-A", 16, 7, 3, services=["e-health"]),
        EdgeServer("LE4", "mec-B", 24, 8, 2, services=["smart-grid"]),
        EdgeServer("LE5", "mec-B", 24, 10, 4, services=["v2x"]),
        EdgeServer("LE6", "mec-B", 24, 5, 1, services=["industrial"]),
    ]
    ge = GlobalEdge(servers)
    honeypots: dict[str, VirtualHoneypot] = {}
    attackers = [f"10.66.0.{i}" for i in range(1, 11)]     # 10 malicious nodes
    # Live traffic comes from `stream`, flows the IDS was not trained on. `train` is only
    # used to retrain the SIDS, and `test` stays untouched for the final evaluation.
    benign_pool = stream[stream.label == BENIGN]
    pools = {c: stream[stream.label == c] for c in train.label.unique() if (stream.label == c).any()}
    known = [c for c in ("DoS Hulk", "Bot", "DDoS") if c in pools]
    known += [c for c in pools if c not in known and c != BENIGN]
    targets = {"LE3": [ZERO_DAY, known[0]], "LE5": known[1:3] or known[:1]}
    zd_ptr = 0
    sig_count = 0
    timeline, trust_log, migrations = [], [], []
    extra_train = []

    def draw_zero_day(n):
        nonlocal zd_ptr
        part = zero_day_stream.iloc[zd_ptr:zd_ptr + n]
        zd_ptr += n
        return part

    def attack_flows(name, n):
        return [draw_zero_day(n) if c == ZERO_DAY else
                pools[c].sample(n, replace=len(pools[c]) < n, random_state=int(rng.integers(1e9)))
                for c in targets.get(name, [])]

    for r in range(1, rounds + 1):
        clock.advance(10)
        row = {"round": r}
        if r == 9:                           # second wave: the zero-day retargets LE1
            targets["LE1"] = [ZERO_DAY]
        intensity = 0 if r < 3 else min(5 * (r - 2), 15)   # attack ramps up from round 3
        if r >= 9:
            intensity = min(5 * (r - 8), 15)
        for es in servers:
            if es.honeypot:
                continue
            flows = [benign_pool.sample(60, random_state=int(rng.integers(1e9)))]
            atk = attack_flows(es.name, intensity) if intensity else []
            df = pd.concat(flows + atk)
            verdict, stage, _ = ids.detect(df[feats].values)
            flagged = verdict == MALICIOUS
            attack_ratio = flagged.mean()
            update_trust(es, attack_ratio)
            zd = (df.label == ZERO_DAY).values
            if zd.any():
                row[f"{es.name}_zd"] = {"stage1": int((flagged & zd & (stage == 1)).sum()),
                                        "stage2": int((flagged & zd & (stage == 2)).sum()),
                                        "missed": int((~flagged & zd).sum())}
        # attackers keep hitting the original targets, now honeypots
        for name, hp in honeypots.items():
            parts = attack_flows(name, 15)
            if parts:
                hp_flows = pd.concat(parts)
                hp.engage(hp_flows[feats].values, list(rng.choice(attackers, len(hp_flows))))
        trust_log.append({"round": r, **{s.name: round(s.trust, 4) for s in servers},
                          "threshold": round(ge.threshold, 4)})
        for ev in ge.migrate_low_trust():
            ev["round"] = r
            migrations.append(ev)
            chain.submit({"type": "MIGRATION", "payload": {k: ev[k] for k in ("from", "to", "services", "round")}})
            hp = VirtualHoneypot(ev["from"], ge.servers[ev["from"]].config, chain, signer, storage_key)
            honeypots[ev["from"]] = hp
            print(f"round {r:2d}: {ev['from']} trust {ev['src_trust']} < tau_TH {ev['threshold']} -> "
                  f"services {ev['services']} migrated to {ev['to']} (heap {ev['heap_ranking']}); "
                  f"virtual honeypot {hp.name} deployed")
        # Feed honeypot captures that the SIDS cannot name back as new signatures.
        for hp in honeypots.values():
            new = hp.signatures()
            if len(new) >= 60 and not getattr(hp, "fed", False):
                v, _ = ids.sids.classify(new)
                unknown = new[v == SUSPICIOUS]
                hp.fed = True
                if len(unknown) < 20:
                    print(f"round {r:2d}: {hp.name} captured {len(new)} flows; SIDS already names "
                          f"{len(new) - len(unknown)} of them -> no new signature needed")
                    continue
                sig_count += 1
                label = f"HP signature #{sig_count} ({hp.name})"
                extra_train.append(pd.DataFrame(unknown, columns=feats).assign(label=label))
                X = pd.concat([train] + extra_train)
                ids.sids = ImprovedRandomForest().fit(X[feats].values, X.label.values, feats)
                print(f"round {r:2d}: {hp.name} captured {len(new)} flows; {len(unknown)} unrecognised "
                      f"-> new class '{label}', SIDS retrained")
        timeline.append(row)

    audits = {name: hp.audit() for name, hp in honeypots.items()}
    print("honeypot log audit:", audits)
    tampered_audit = None
    hp = next((h for h in honeypots.values() if h.log_store), None)
    if hp:
        entry = hp.log_store[0]
        entry["ciphertext"] = entry["ciphertext"][:-2] + ("00" if entry["ciphertext"][-2:] != "00" else "11")
        tampered_audit = hp.audit()
        print(f"after tampering one stored log entry of {hp.name}: {tampered_audit}")
    print(f"chain: {chain.stats()}  integrity OK = {chain.verify_chain()[0]}")

    # Re-evaluate on the untouched test set with the honeypot-enriched SIDS.
    Xt = test[feats].values
    verdict, stage, _ = ids.detect(Xt)
    us_per_flow = detect_cost_us(ids, Xt)
    after = evaluate("Bi-stage + honeypot feedback", verdict == MALICIOUS, test, stage)
    after["us_per_flow"] = round(us_per_flow, 2)
    print(f"  {after['name']:<26s} acc {after['accuracy']:.4f}  DR {after['detection_rate']:.4f}  "
          f"prec {after['precision']:.4f}  FNR {after['fnr']:.4f}  FPR {after['fpr']:.4f}  "
          f"zero-day DR {after['per_class'].get(ZERO_DAY, 0):.3f}  stage-2 share {after['stage2_share']}  cost {us_per_flow:.1f} us/flow")
    s1, _ = ids.sids.classify(Xt)
    zd = (test.label == ZERO_DAY).values
    zd_stage1 = float((s1[zd] == MALICIOUS).mean())
    print(f"zero-day caught already at stage 1: {zd_stage1:.3f}")
    return {"timeline": timeline, "trust": trust_log, "migrations": migrations, "audits": audits,
            "tampered_audit": tampered_audit, "after_feedback": after, "zero_day_stage1": zd_stage1,
            "chain": chain.stats()}


# --------------------------------------------------------------------------- figures
def figures(res):
    OUT.mkdir(exist_ok=True)
    ids = res["ids"] + [res["adaptive"]["after_feedback"]]
    names = [r["name"] for r in ids]
    metrics = ["accuracy", "detection_rate", "precision", "fnr"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.16
    for i, r in enumerate(ids):
        ax.bar(np.arange(4) + i * w, [r[m] for m in metrics], w, label=r["name"])
    ax.set_xticks(np.arange(4) + 2 * w, ["Accuracy", "Detection rate", "Precision", "False-negative rate"])
    ax.set_ylim(0, 1.28)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.set_title("IDS configurations on the test set (includes an unseen zero-day class)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ids_comparison.png", dpi=160)

    classes = list(ids[0]["per_class"].keys())
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, r in enumerate([ids[0], ids[3], ids[4]]):
        ax.bar(np.arange(len(classes)) + i * 0.27, [r["per_class"][c] for c in classes], 0.27, label=r["name"])
    ax.set_xticks(np.arange(len(classes)) + 0.27, classes, rotation=15)
    ax.set_ylabel("share flagged malicious")
    ax.legend(fontsize=8)
    ax.set_title("Per-class flag rate (BENIGN = false-positive rate)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_per_class.png", dpi=160)

    tr = pd.DataFrame(res["adaptive"]["trust"]).set_index("round")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c in [c for c in tr.columns if c.startswith("LE")]:
        ax.plot(tr.index, tr[c], marker="o", label=c)
    ax.plot(tr.index, tr["threshold"], "k--", label="tau_TH (average)")
    for i, m in enumerate(res["adaptive"]["migrations"]):
        ax.axvline(m["round"], color="red", alpha=.25)
        ax.annotate(f"{m['from']}->{m['to']}", (m["round"] + 0.08, 0.05 + 0.12 * (i % 2)), fontsize=8)
    ax.set_xlabel("round")
    ax.set_ylabel("trust")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, ncol=4)
    ax.set_title("Edge-server trust and live migrations")
    fig.tight_layout()
    fig.savefig(OUT / "fig_trust.png", dpi=160)

    sc = pd.DataFrame(res["auth"]["scaling"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sc.validators, sc.ms_per_auth, marker="o")
    ax.set_xlabel("validators (n = 3f + 1)")
    ax.set_ylabel("ms per authentication")
    ax.set_title("Consensus cost of Alg. 1")
    fig.tight_layout()
    fig.savefig(OUT / "fig_consensus.png", dpi=160)
    plt.close("all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cicids", help="folder with CICIDS-2017 MachineLearningCVE CSVs")
    ap.add_argument("--zero-day-label", default="Infiltration")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sys.stdout = Tee(OUT / "run_log.txt")
    rng = np.random.default_rng(args.seed)

    if args.cicids:
        df = load_cicids2017(args.cicids, args.zero_day_label)
        feats = [c for c in df.columns if c != "label"]
        train, test, zd_pool, stream = split_known_unknown(df, seed=args.seed, stream_frac=0.15)
        source = f"CICIDS-2017 from {args.cicids}"
    else:
        df = synthetic_flows(seed=args.seed)
        feats = FEATURES
        train, test, zd_pool, _ = split_known_unknown(df, seed=args.seed)
        stream = synthetic_flows(seed=args.seed + 1000)      # fresh flows, independent of train and test
        stream = stream[stream.label != ZERO_DAY].reset_index(drop=True)
        source = "synthetic CICIDS-style flows"
    print(f"dataset: {source}; {len(df)} flows; classes: {df.label.value_counts().to_dict()}")

    res = {"dataset": source}
    res["auth"] = phase_authentication(rng)
    ids, res["ids"], res["irf"] = phase_ids(train, test, feats)
    res["adaptive"] = phase_adaptive(ids, train, test, stream, zd_pool, feats, rng)
    figures(res)
    with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"\nwrote {OUT.name}/metrics.json and figures")


if __name__ == "__main__":
    main()
