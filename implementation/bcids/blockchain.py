"""Permissioned blockchain used by the framework (paper Sec. V-B, Fig. 2).

Blocks carry a Merkle root over their transactions and are chained by the
SHA-256 hash of the previous block header. Transactions are accepted by a
PBFT-style vote: with n validators (edge gateways) tolerating f Byzantine
ones, a transaction needs at least 2f+1 approving votes.
"""
import hashlib
import json
import time
from dataclasses import dataclass, field


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def tx_hash(tx: dict) -> str:
    return sha256(canonical(tx))


def merkle_root(hashes: list[str]) -> str:
    if not hashes:
        return sha256(b"")
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [sha256((level[i] + level[i + 1]).encode()) for i in range(0, len(level), 2)]
    return level[0]


class SimClock:
    """Simulated wall clock so key-lifetime and replay tests are deterministic."""

    def __init__(self, start: float = 1_700_000_000.0):
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@dataclass
class Block:
    index: int
    timestamp: float
    prev_hash: str
    proposer: str
    transactions: list
    votes: list = field(default_factory=list)
    merkle_root: str = ""
    hash: str = ""

    def header(self) -> dict:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "prev_hash": self.prev_hash,
            "merkle_root": self.merkle_root,
            "proposer": self.proposer,
            "votes": sorted(self.votes),
        }

    def seal(self) -> None:
        self.merkle_root = merkle_root([tx_hash(t) for t in self.transactions])
        self.hash = sha256(canonical(self.header()))


class Validator:
    """A consensus node. `rules` maps a transaction type to a checker
    (tx, chain) -> (ok, reason). A Byzantine validator inverts its vote."""

    def __init__(self, name: str, rules: dict, byzantine: bool = False):
        self.name = name
        self.rules = rules
        self.byzantine = byzantine

    def vote(self, tx: dict, chain: "Blockchain") -> tuple[bool, str]:
        rule = self.rules.get(tx["type"])
        ok, reason = rule(tx, chain) if rule else (True, "no rule")
        if self.byzantine:
            return (not ok), f"byzantine flip of '{reason}'"
        return ok, reason


class Blockchain:
    def __init__(self, clock: SimClock, block_size: int = 8):
        self.clock = clock
        self.block_size = block_size
        self.validators: list[Validator] = []
        self.chain: list[Block] = []
        self.pending: list[dict] = []
        # World state derived from accepted transactions.
        self.registry: dict[str, dict] = {}
        self.used_tags: set[str] = set()
        self.anchors: dict[str, dict] = {}
        genesis = Block(0, clock.now(), "0" * 64, "genesis", [{"type": "GENESIS"}])
        genesis.seal()
        self.chain.append(genesis)

    @property
    def quorum(self) -> int:
        n = len(self.validators)
        f = (n - 1) // 3
        return 2 * f + 1

    def submit(self, tx: dict) -> dict:
        """Run consensus on one transaction; returns the decision record."""
        votes = [(v.name, *v.vote(tx, self)) for v in self.validators]
        approvals = [name for name, ok, _ in votes if ok]
        accepted = len(approvals) >= self.quorum
        honest_reasons = [r for (name, ok, r), v in zip(votes, self.validators) if not v.byzantine]
        decision = {
            "accepted": accepted,
            "approvals": len(approvals),
            "quorum": self.quorum,
            "reason": honest_reasons[0] if honest_reasons else "",
        }
        if accepted:
            tx = dict(tx, _approvals=approvals)
            self._apply(tx)
            self.pending.append(tx)
            if len(self.pending) >= self.block_size:
                self.mine()
        return decision

    def _apply(self, tx: dict) -> None:
        p = tx["payload"]
        if tx["type"] == "REGISTER":
            self.registry[p["entity_id"]] = p
        elif tx["type"] == "AUTH":
            self.used_tags.add(p["tag_id"])
        elif tx["type"] == "LOG_ANCHOR":
            self.anchors[p["log_id"]] = p

    def mine(self) -> Block | None:
        if not self.pending:
            return None
        prev = self.chain[-1]
        proposer = self.validators[len(self.chain) % len(self.validators)].name
        approvals = sorted({a for t in self.pending for a in t["_approvals"]})
        block = Block(len(self.chain), self.clock.now(), prev.hash, proposer, self.pending, approvals)
        block.seal()
        self.chain.append(block)
        self.pending = []
        return block

    def verify_chain(self) -> tuple[bool, int | None]:
        """Recompute every Merkle root and header hash; return the first bad index."""
        for i, block in enumerate(self.chain):
            root = merkle_root([tx_hash(t) for t in block.transactions])
            if root != block.merkle_root or sha256(canonical(block.header())) != block.hash:
                return False, i
            if i and block.prev_hash != self.chain[i - 1].hash:
                return False, i
        return True, None

    def stats(self) -> dict:
        return {
            "blocks": len(self.chain),
            "transactions": sum(len(b.transactions) for b in self.chain),
            "registered": len(self.registry),
            "anchors": len(self.anchors),
        }


def wall_ms(fn, *args, repeat: int = 1):
    """Average wall-clock duration of fn(*args) in milliseconds."""
    t0 = time.perf_counter()
    out = None
    for _ in range(repeat):
        out = fn(*args)
    return out, (time.perf_counter() - t0) * 1000 / repeat
