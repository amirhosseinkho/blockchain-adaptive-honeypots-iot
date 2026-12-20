"""On-demand virtual high-interaction honeypot (paper Sec. V-D 3, Eq. 20, Alg. 4).

When a low-trust LE is vacated, a honeypot with the same configuration takes
its place. Traffic still aimed at it is recorded as attack patterns (omega).
Each log entry is signed with BLISS (integrity, non-repudiation), encrypted
with AES-GCM before storage (confidentiality; the paper calls the BLISS step
"encryption", but BLISS is a signature scheme), and its hash is anchored on
the blockchain so the log cannot be altered later without detection. The
captured patterns become new signatures for the signature IDS.
"""
import json
import os

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .blockchain import Blockchain, canonical, sha256
from .bliss import ToyBLISS


class VirtualHoneypot:
    def __init__(self, impersonates: str, config: str, chain: Blockchain, signer: ToyBLISS,
                 storage_key: bytes):
        self.name = f"HP-{impersonates}"
        self.impersonates = impersonates
        self.config = config
        self.chain = chain
        self.signer = signer
        self.storage_key = storage_key
        self.captured: list[np.ndarray] = []
        self.log_store: list[dict] = []    # encrypted log file L_f

    def engage(self, flows: np.ndarray, src_ips: list[str]) -> None:
        """Attacker flows aimed at the impersonated LE land here."""
        self.captured.extend(flows)
        for i in range(0, len(flows), 50):
            batch = flows[i:i + 50]
            omega = canonical({
                "honeypot": self.name,
                "ts": self.chain.clock.now(),
                "sources": sorted(set(src_ips[i:i + 50])),
                "pattern_mean": np.round(batch.mean(0), 3).tolist(),
                "n_flows": len(batch),
            })
            z, c, _ = self.signer.sign(omega)                                  # BLISS signature
            record = json.dumps({"omega": omega.decode(), "z": z.tolist(), "c": c.tolist()}).encode()
            nonce = os.urandom(12)
            ct = AESGCM(self.storage_key).encrypt(nonce, record, self.name.encode())
            entry = {"log_id": sha256(ct), "nonce": nonce.hex(), "ciphertext": ct.hex()}
            self.log_store.append(entry)
            self.chain.submit({"type": "LOG_ANCHOR", "payload": {
                "log_id": entry["log_id"], "honeypot": self.name, "omega_hash": sha256(omega)}})

    def audit(self) -> dict:
        """Check every stored log entry: on-chain anchor, decryption, BLISS signature."""
        ok = 0
        for e in self.log_store:
            ct = bytes.fromhex(e["ciphertext"])
            anchor = self.chain.anchors.get(sha256(ct))
            try:
                rec = json.loads(AESGCM(self.storage_key).decrypt(bytes.fromhex(e["nonce"]), ct,
                                                                  self.name.encode()))
            except Exception:
                continue
            omega = rec["omega"].encode()
            sig_ok = self.signer.verify(omega, np.array(rec["z"]), np.array(rec["c"]))
            if anchor and anchor["omega_hash"] == sha256(omega) and sig_ok:
                ok += 1
        return {"entries": len(self.log_store), "verified": ok}

    def signatures(self) -> np.ndarray:
        return np.array(self.captured)
