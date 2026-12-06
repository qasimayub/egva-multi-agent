"""Token-serialized reservation agents with peer-sharded crop leases.

The transport is an in-process simulation of reliable point-to-point messages.
Only the holder of the token may write leases or change its local reservation.
"""

from collections import Counter, defaultdict
from itertools import combinations, takewhile
from math import exp, fsum
from random import Random
from time import perf_counter

from conditional_reservations import reserve_backups

DECENTRALIZED = ("decentralized_br", "decentralized_blll")
CENTRALIZED = ("conditional_individual", "conditional_exhaustive", "conditional_blll")
TOLERANCE = 1e-12


class PrefixGame:
    """Frozen conditional potential and a path index for each possible crop."""

    def __init__(self, paths, buffered, slots, cutoff):
        self.paths = tuple(paths.items())
        self.buffered = frozenset(buffered)
        self.slots = slots
        self.cutoff = cutoff
        self.index = defaultdict(list)
        candidates = set()
        for path, weight in self.paths:
            missing = [crop for crop in path if crop not in self.buffered]
            if weight > 0:
                candidates.update(missing[:slots])
            for index, crop in enumerate(path):
                self.index[crop].append((path[:index], path[index + 1:], weight))
        self.candidates = tuple(sorted(candidates))
        self.initial_prefix = self.prefix_value(self.buffered)

    def prefix_value(self, ready):
        return fsum(weight * sum(1 for _ in takewhile(ready.__contains__, path))
                    for path, weight in self.paths)

    def value(self, crops):
        reservations = frozenset(crops) - {None}
        return self.prefix_value(self.buffered | reservations) - self.initial_prefix - self.cutoff * len(reservations)

    def gain(self, crop, ready):
        """Raw marginal prefix gain. ready reports only buffer and other slots."""
        gain = 0.0
        for before, after, weight in self.index.get(crop, ()):
            if all(ready(tile) for tile in before):
                length = 1 + sum(1 for _ in takewhile(ready, after))
                gain += weight * length
        return gain

    def optimum(self, incumbent):
        best = frozenset(incumbent) - {None}
        best_value = self.value(best)
        tested = 0
        for size in range(min(self.slots, len(self.candidates)) + 1):
            for choice in combinations(self.candidates, size):
                tested += 1
                value = self.value(choice)
                if value > best_value + TOLERANCE:
                    best, best_value = frozenset(choice), value
        return best, best_value, tested


def acceptance(delta, beta):
    # This form avoids overflow even for very high inverse temperatures.
    if delta >= 0:
        return 1 / (1 + exp(-beta * delta))
    odds = exp(beta * delta)
    return odds / (1 + odds)


class Peer:
    """Owns one reservation and the lease directory entries for its crop shard."""

    def __init__(self, index, game, network, seed):
        self.id = index
        self.game = game
        self.network = network
        self.random = Random(seed)
        self.current = None
        self.checkpoint = None
        self.view = {}
        self.learned = set()
        self.leases = {}
        self.subscribers = defaultdict(set)
        self.revisions = 0
        self.proposals = 0

    def receive(self, sender, event, crop, owner):
        if event == "subscribe":
            self.subscribers[crop].add(sender)
            return self.leases.get(crop)
        if event == "reservation":
            self.view[crop] = owner
            if owner is not None and owner != self.id:
                self.learned.add((crop, owner))
            return None
        if event == "checkpoint":
            self.checkpoint = self.current
            return None
        if event not in ("claim", "release"):
            raise ValueError(f"Unexpected peer event: {event!r}")
        if sender != self.network.holder:
            raise RuntimeError("Only the token holder can change a lease.")
        if event == "claim":
            if crop in self.leases:
                return False
            self.leases[crop] = sender
        else:
            if self.leases.get(crop) != sender:
                raise RuntimeError("A peer attempted to release a lease it does not own.")
            del self.leases[crop]
        self.network.set_shard_activity(self.id, bool(self.leases))
        self.network.announce(self.id, crop, self.leases.get(crop), self.subscribers[crop])
        return True

    def owner(self, crop):
        shard = self.network.shards.get(crop)
        if shard is None:
            return None
        if shard == self.id:
            return self.leases.get(crop)
        if self.network.communication == "dependency" and crop not in self.view:
            if not self.network.shard_may_hold_reservations(shard):
                return None
            owner = self.network.send(self.id, shard, "subscribe", crop, reply=True)
            self.receive(self.id, "reservation", crop, owner)
        return self.view.get(crop)

    def raw_gain(self, crop):
        return self.game.gain(crop, lambda tile: tile in self.game.buffered
                              or (tile != self.current and self.owner(tile) is not None))

    def utility(self, crop):
        return 0.0 if crop is None else self.raw_gain(crop) - self.game.cutoff

    def switch(self, proposal):
        if proposal == self.current:
            return
        if proposal is not None and not self.network.send(
                self.id, self.network.shards[proposal], "claim", proposal, reply=True):
            raise RuntimeError("Token-serialized reservation unexpectedly collided.")
        if self.current is not None:
            self.network.send(self.id, self.network.shards[self.current], "release", self.current, reply=True)
        self.current = proposal
        self.revisions += 1

    def best_response(self, initialize=False):
        incumbent = self.utility(self.current)
        best, best_utility = self.current, incumbent
        if not initialize and best_utility < -TOLERANCE:
            best, best_utility = None, 0.0
        for crop in self.game.candidates:
            if crop == self.current:
                continue
            gain = self.raw_gain(crop)
            utility = gain - self.game.cutoff
            if initialize:
                improves = gain > 0 and utility >= 0 and (best is None or utility > best_utility)
            else:
                improves = utility > best_utility + TOLERANCE
            if improves and self.owner(crop) is None:
                best, best_utility = crop, utility
        self.switch(best)
        return best_utility - incumbent

    def blll(self, beta):
        self.proposals += 1
        proposal = self.random.choice((None, *self.game.candidates))
        if proposal == self.current or (proposal is not None and self.owner(proposal) is not None):
            return 0.0
        delta = self.utility(proposal) - self.utility(self.current)
        if self.random.random() < acceptance(delta, beta):
            self.switch(proposal)
            return delta
        return 0.0


class PeerNetwork:
    """Reliable in-process delivery. The token selects a peer, not its action."""

    def __init__(self, game, communication, random):
        self.communication = communication
        self.holder = None
        self.active_shards = 0
        self.messages = Counter()
        self.random = random
        self.shards = {crop: index % game.slots for index, crop in enumerate(game.candidates)}
        self.peers = [Peer(index, game, self, random.getrandbits(64)) for index in range(game.slots)]
        self.recipients = range(game.slots)

    def send(self, sender, target, event, crop=None, owner=None, *, reply=False):
        if sender != target:
            self.messages[event] += 1 + int(reply)
        return self.peers[target].receive(sender, event, crop, owner)

    def announce(self, shard, crop, owner, subscribers):
        recipients = subscribers if self.communication == "dependency" else self.recipients
        for target in recipients:
            self.send(shard, target, "reservation", crop, owner)

    def set_shard_activity(self, shard, active):
        bit = 1 << shard
        self.active_shards = (self.active_shards | bit) if active else (self.active_shards & ~bit)

    def shard_may_hold_reservations(self, shard):
        # This bitset rides the existing token and contains no crop IDs or owners.
        return bool(self.active_shards & (1 << shard))

    def turn(self, peer, *, initialize=False, beta=None):
        if self.holder is not None and self.holder != peer.id:
            self.messages["token"] += 1
        self.holder = peer.id
        return peer.best_response(initialize) if beta is None else peer.blll(beta)

    def checkpoint(self):
        for peer in self.peers:
            self.send(self.holder, peer.id, "checkpoint")


def peer_reservations(game, method, communication, proposals, beta, seed):
    network = PeerNetwork(game, communication, Random(seed))
    if method == "decentralized_br":
        while True:
            before = sum(peer.revisions for peer in network.peers)
            for peer in network.peers:
                network.turn(peer)
            if before == sum(peer.revisions for peer in network.peers):
                break
        reservations = tuple(peer.current for peer in network.peers)
    else:
        # The ordered warm start is itself selected and announced by the peers.
        current = sum(network.turn(peer, initialize=True) for peer in network.peers)
        best = current
        network.checkpoint()
        for _ in range(proposals):
            current += network.turn(network.random.choice(network.peers), beta=beta)
            if current > best + TOLERANCE:
                best = current
                network.checkpoint()
        reservations = tuple(peer.checkpoint for peer in network.peers)
        if abs(game.value(reservations) - best) > 1e-9:
            raise RuntimeError("Token payoff and peer checkpoint disagree.")
    return reservations, {
        "messages": dict(network.messages),
        "peer_messages": sum(network.messages.values()),
        "revisions": sum(peer.revisions for peer in network.peers),
        "proposals": sum(peer.proposals for peer in network.peers),
        "occupancy_entries": sum(len(peer.view) for peer in network.peers),
        "remote_reservation_entries": sum(len(peer.learned) for peer in network.peers),
    }


def central_reservations(game, method, proposals, beta, seed):
    greedy = reserve_backups(dict(game.paths), game.buffered, game.slots, game.cutoff)
    current = [tile for tile, _ in greedy] + [None] * (game.slots - len(greedy))
    revisions = len(greedy)
    tested = 0
    if method == "conditional_individual":
        while True:
            before = revisions
            for slot, crop in enumerate(current):
                ready = (set(current) - {None, crop}) | game.buffered
                value = lambda tile: 0.0 if tile is None else game.gain(tile, ready.__contains__) - game.cutoff
                best, best_value = crop, value(crop)
                for option in (None, *game.candidates):
                    if option not in ready and (gain := value(option)) > best_value + TOLERANCE:
                        best, best_value = option, gain
                if best != crop:
                    current[slot] = best
                    revisions += 1
            if before == revisions:
                break
    elif method == "conditional_exhaustive":
        optimum, _, tested = game.optimum(current)
        remaining = tuple(sorted(optimum - set(current)))
        removed = sum(tile is not None and tile not in optimum for tile in current)
        revisions += max(removed, len(remaining))
        additions = iter(remaining)
        current = [tile if tile in optimum else next(additions, None) for tile in current]
    elif method == "conditional_blll":
        schedule = Random(seed)
        sources = [Random(schedule.getrandbits(64)) for _ in range(game.slots)]
        best, best_value = current.copy(), game.value(current)
        for _ in range(proposals):
            index = schedule.randrange(game.slots)
            rng = sources[index]
            candidate = rng.choice((None, *game.candidates))
            if candidate == current[index] or (candidate is not None and candidate in current):
                continue
            proposal = current.copy()
            proposal[index] = candidate
            value = game.value(proposal)
            if rng.random() < acceptance(value - game.value(current), beta):
                current = proposal
                revisions += 1
                if value > best_value + TOLERANCE:
                    best, best_value = current.copy(), value
        current = best
    return tuple(current), {
        "messages": {}, "peer_messages": 0, "revisions": revisions,
        "proposals": proposals if method == "conditional_blll" else 0,
        "enumerated_sets": tested, "occupancy_entries": 0, "remote_reservation_entries": 0,
    }


def coordinate(paths, buffered, slots, cutoff, method, *, communication="dependency",
               proposals=256, beta=12.0, seed=0, measure_optimum=False):
    if method not in (*DECENTRALIZED, *CENTRALIZED, "conditional_batch"):
        raise ValueError(f"Unknown reservation method: {method!r}")
    if communication not in ("dependency", "broadcast"):
        raise ValueError(f"Unknown communication mode: {communication!r}")
    if slots < 0 or proposals < 0 or not 0 <= beta < float("inf"):
        raise ValueError("Slots, proposal count, and inverse temperature must be finite and nonnegative.")
    start = perf_counter()
    game = PrefixGame(paths, buffered, slots, cutoff)
    if slots <= 0:
        chosen, stats = (), {"messages": {}, "peer_messages": 0, "revisions": 0,
                             "proposals": 0, "occupancy_entries": 0, "remote_reservation_entries": 0}
    elif method in DECENTRALIZED:
        chosen, stats = peer_reservations(game, method, communication, proposals, beta, seed)
    else:
        chosen, stats = central_reservations(game, method, proposals, beta, seed)
    stats["coordination_s"] = perf_counter() - start
    stats["potential"] = game.value(chosen)
    if measure_optimum:
        _, optimum, tested = game.optimum(chosen)
        stats["optimality_gap"] = max(0.0, optimum - stats["potential"])
        stats["audit_sets"] = tested
    return chosen, stats
