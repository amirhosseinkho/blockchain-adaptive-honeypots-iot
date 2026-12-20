"""Blockchain-based authentication of IoT devices and users (paper Sec. V-B, Alg. 1).

Registration: an entity gives the Key Generator (KG) its PUF response, device
ID, MAC address (and user ID for users). KG derives the secret key K_pr and
writes a REGISTER transaction holding only a commitment to the attributes and
a fingerprint of K_pr. Validators (edge gateways) receive K_pr in their sealed
key store, as permissioned-chain nodes provisioned by KG.

Authentication: the entity generates a random tag k_tg, encrypts it with K_pr
(EN(k_tg)), and submits {EN(k_tg), key lifetime k_L, timestamp, message hash}
as an AUTH transaction. Validators accept it only if the entity is registered,
its key has not expired, the timestamp is fresh, the attribute commitment
matches, the tag id really is the hash of EN(k_tg) and was never used before, and
EN(k_tg) authenticates under K_pr.

The paper uses the Deoxys AEAD (DAA). Deoxys is not in standard Python crypto
libraries, so AES-256-GCM, another AEAD with the same interface, stands in.
"""
import hashlib
import hmac
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .blockchain import Blockchain, canonical, sha256

FRESHNESS_WINDOW_S = 30.0


def attribute_commitment(entity_id: str, puf: bytes, mac: str, user_id: str | None) -> str:
    return sha256(canonical({"id": entity_id, "puf": puf.hex(), "mac": mac, "uid": user_id}))


class KeyGenerator:
    def __init__(self, chain: Blockchain, key_lifetime_s: float = 3600.0):
        self.chain = chain
        self.master = os.urandom(32)
        self.key_lifetime_s = key_lifetime_s
        self.sealed_keys: dict[str, bytes] = {}  # shared with validators only

    def register(self, entity_id: str, puf: bytes, mac: str, user_id: str | None = None):
        info = canonical({"id": entity_id, "mac": mac, "uid": user_id}) + puf
        k_pr = HKDF(algorithm=SHA256(), length=32, salt=self.master, info=info).derive(b"K_pr")
        expires = self.chain.clock.now() + self.key_lifetime_s
        tx = {
            "type": "REGISTER",
            "payload": {
                "entity_id": entity_id,
                "kind": "user" if user_id else "device",
                "commitment": attribute_commitment(entity_id, puf, mac, user_id),
                "key_fp": sha256(k_pr),
                "expires": expires,
            },
        }
        self.sealed_keys[entity_id] = k_pr
        decision = self.chain.submit(tx)
        return Credential(entity_id, puf, mac, user_id, k_pr, expires), decision


class Credential:
    """What a legitimate entity holds after registration."""

    def __init__(self, entity_id, puf, mac, user_id, k_pr, expires):
        self.entity_id = entity_id
        self.puf = puf
        self.mac = mac
        self.user_id = user_id
        self.k_pr = k_pr
        self.expires = expires

    def auth_request(self, message: bytes, now: float) -> dict:
        tag = os.urandom(16)                      # k_tg
        nonce = os.urandom(12)
        aad = canonical({"id": self.entity_id, "ts": now, "msg": sha256(message)})
        en_tag = AESGCM(self.k_pr).encrypt(nonce, tag, aad)  # EN(k_tg)
        return {
            "type": "AUTH",
            "payload": {
                "entity_id": self.entity_id,
                "commitment": attribute_commitment(self.entity_id, self.puf, self.mac, self.user_id),
                "nonce": nonce.hex(),
                "en_tag": en_tag.hex(),
                "tag_id": hashlib.sha256(en_tag).hexdigest(),
                "k_lifetime": self.expires,
                "ts": now,
                "msg_hash": sha256(message),
            },
        }


def make_rules(kg: KeyGenerator) -> dict:
    """Checks every honest validator runs (Alg. 1 lines 5-13)."""

    def check_register(tx, chain: Blockchain):
        p = tx["payload"]
        if p["entity_id"] in chain.registry:
            return False, "duplicate registration"
        if p["key_fp"] != sha256(kg.sealed_keys.get(p["entity_id"], b"")):
            return False, "key not issued by KG"
        return True, "registered"

    def check_auth(tx, chain: Blockchain):
        p = tx["payload"]
        reg = chain.registry.get(p["entity_id"])
        if reg is None:
            return False, "unknown entity"
        now = chain.clock.now()
        # Alg. 1 writes "if k_L < timestamp"; a key is valid while k_L is still ahead of now.
        if reg["expires"] <= now:
            return False, "key lifetime expired"
        if abs(now - p["ts"]) > FRESHNESS_WINDOW_S:
            return False, "stale timestamp"
        if not hmac.compare_digest(p["commitment"], reg["commitment"]):
            return False, "attribute (PUF/MAC/ID) mismatch"
        # tag_id comes from the sender, so recompute it: otherwise a captured request
        # could be replayed under a made-up tag_id.
        if p["tag_id"] != hashlib.sha256(bytes.fromhex(p["en_tag"])).hexdigest():
            return False, "tag id does not match EN(k_tg)"
        if p["tag_id"] in chain.used_tags:
            return False, "replayed tag"
        k_pr = kg.sealed_keys[p["entity_id"]]
        aad = canonical({"id": p["entity_id"], "ts": p["ts"], "msg": p["msg_hash"]})
        try:
            AESGCM(k_pr).decrypt(bytes.fromhex(p["nonce"]), bytes.fromhex(p["en_tag"]), aad)
        except Exception:
            return False, "EN(k_tg) failed to authenticate"
        return True, "authenticated"

    def check_anchor(tx, chain: Blockchain):
        p = tx["payload"]
        if p["log_id"] in chain.anchors:
            return False, "log already anchored"
        return True, "anchored"

    def check_record(tx, chain: Blockchain):
        return True, "recorded"

    return {
        "REGISTER": check_register,
        "AUTH": check_auth,
        "LOG_ANCHOR": check_anchor,
        "MIGRATION": check_record,
    }
