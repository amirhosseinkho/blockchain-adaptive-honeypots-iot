"""Trust evaluation and trust-aware live migration (paper Sec. V-D 1-2, Alg. 3).

The global edge server (GE) keeps a trust value per local edge server (LE),
updated from the IDS verdicts on traffic each LE receives (Eq. 11). LEs below
the average trust (tau_TH) are "low-trust"; their services move to a
high-trust LE with the same configuration, chosen by a heap keyed on a
fitness that rewards CPU availability and trust and penalises load (Eqs.
12-19). This is the moving-target-defence step.
"""
import heapq
from dataclasses import dataclass, field


@dataclass
class EdgeServer:
    name: str
    config: str               # e.g. OS image + service stack; migration needs a match
    cpu_capacity: int
    running: int
    waiting: int
    trust: float = 0.8        # In_tau
    services: list = field(default_factory=list)
    honeypot: bool = False

    @property
    def cpu_available(self) -> float:   # RA_CPU, as a fraction of capacity
        return max(self.cpu_capacity - self.running, 0) / self.cpu_capacity

    @property
    def load(self) -> float:            # Eq. 13: waiting tasks relative to free CPU
        return self.waiting / max(self.cpu_capacity - self.running, 1)


def update_trust(es: EdgeServer, attack_ratio: float, theta: float = 0.25) -> float:
    """Eq. 11, tau = In_tau +/- (1 - In_tau)*theta, scaled by evidence strength.

    Rewards use the paper's (1 - tau) term, so trust saturates near 1. As
    written, the same term would make penalties vanish for trusted servers, so
    penalties are proportional to tau instead.
    """
    if attack_ratio > 0.05:
        es.trust -= es.trust * theta * min(attack_ratio * 4, 1.0)
    else:
        es.trust += (1 - es.trust) * theta * 0.3
    es.trust = min(max(es.trust, 0.0), 1.0)
    return es.trust


def fitness(es: EdgeServer, w_cpu=0.4, w_trust=0.4, w_load=0.2) -> float:
    return w_cpu * es.cpu_available + w_trust * es.trust - w_load * min(es.load, 1.0)


def heap_select(candidates: list[EdgeServer]) -> tuple[EdgeServer | None, list]:
    """Alg. 3: build a max-heap on fitness; the root is the migration target if it
    meets every objective (fitness >= average, trust >= tau_TH, load <= average)."""
    if not candidates:
        return None, []
    avg_fv = sum(fitness(c) for c in candidates) / len(candidates)
    avg_load = sum(c.load for c in candidates) / len(candidates)
    heap = [(-fitness(c), c.name, c) for c in candidates]
    heapq.heapify(heap)
    ranking = [(name, round(-f, 3)) for f, name, _ in sorted(heap)]
    while heap:
        neg_fv, _, root = heapq.heappop(heap)
        if -neg_fv >= avg_fv and root.load <= avg_load + 1e-9:
            return root, ranking
    return max(candidates, key=fitness), ranking


class GlobalEdge:
    def __init__(self, servers: list[EdgeServer]):
        self.servers = {s.name: s for s in servers}

    @property
    def threshold(self) -> float:      # tau_TH: average trust of the LEs
        live = [s for s in self.servers.values() if not s.honeypot]
        return sum(s.trust for s in live) / len(live)

    def migrate_low_trust(self) -> list[dict]:
        events = []
        th = self.threshold
        # The paper migrates as soon as trust < tau_TH. Some LE is nearly always a little below
        # the average, so a 0.1 margin avoids migrating healthy servers.
        low = [s for s in self.servers.values() if not s.honeypot and s.trust < th - 0.1]
        for src in low:
            high = [s for s in self.servers.values()
                    if not s.honeypot and s.trust >= th and s.config == src.config and s is not src]
            dst, ranking = heap_select(high)
            if dst is None:
                continue
            moved = list(src.services)
            dst.services += moved
            dst.running = min(dst.running + src.running, dst.cpu_capacity)
            src.services, src.running, src.waiting = [], 0, 0
            src.honeypot = True        # the vacated LE is replaced by a virtual honeypot
            events.append({"from": src.name, "to": dst.name, "services": moved,
                           "src_trust": round(src.trust, 3), "threshold": round(th, 3),
                           "heap_ranking": ranking})
        return events
