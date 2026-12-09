# Intent-Aware Adaptive Shuffle (IAAS)
# Copyright (C) 2026 Lunarion31
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
Weighted shuffle with:
  - long-term weights (complete +15, skip +2), batched halving decay
  - effective weight = weight faded by time since last play (3-day half-life),
    used for both track selection and blacklist selection
  - a hard cooldown window (recently played songs can't come back)
  - a reshuffle blacklist: a mid-session shuffle blacklists part of the rejected
    queue; it survives exactly one cold start and expires after 24h regardless
  - exact weighted sampling without replacement (Efraimidis-Spirakis), no rejection loop
  - JSON-safe state export/import keyed by stable track IDs
"""

import math
import random
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Optional

_rng = random.SystemRandom()  # backed by os.urandom


@dataclass(eq=False)  # identity-based equality/hash within a process; persistence uses id
class Song:
    id: str
    title: str = ""
    weight: float = 0.0
    last_played: Optional[float] = None  # epoch seconds

    @property
    def played(self):
        return self.last_played is not None


class Shuffler:
    def __init__(
        self,
        songs,
        k=15.0,                     # selection softness; higher = weights matter less
        reshuffle_k=8.0,            # harsher k for queues built by a mid-session reshuffle
        complete_penalty=15.0,
        skip_penalty=2.0,
        threshold=45.0,             # weight that counts as "heavy"
        heavy_fraction=0.6,         # share of played songs that must be heavy to trigger halving
        cooldown_fraction=0.1,
        cooldown_max=25,
        half_life=3 * 86400,        # effective weight halves every 3 days since last play
        played_blacklist=0.5,       # share of already-played queue songs blacklisted on reshuffle
        upcoming_blacklist=0.175,   # share of upcoming queue songs blacklisted on reshuffle
        deterministic_share=0.3,    # of each blacklist quota, this much is the stalest songs
        blocked_cap=0.5,            # cooldown + blacklist never block more than this share
        blacklist_ttl=24 * 3600,
        idle_reset=2 * 3600,        # cold start after this much idle time clears the cooldown
        clock=time.time,
    ):
        self.songs = list(songs)
        if not self.songs:
            raise ValueError("need at least one song")
        self.by_id = {s.id: s for s in self.songs}
        if len(self.by_id) != len(self.songs):
            raise ValueError("duplicate song ids")

        self.k = k
        self.reshuffle_k = reshuffle_k
        self.complete_penalty = complete_penalty
        self.skip_penalty = skip_penalty
        self.threshold = threshold
        self.heavy_fraction = heavy_fraction
        self.half_life = half_life
        self.played_blacklist = played_blacklist
        self.upcoming_blacklist = upcoming_blacklist
        self.deterministic_share = deterministic_share
        self.blocked_cap = blocked_cap
        self.blacklist_ttl = blacklist_ttl
        self.idle_reset = idle_reset
        self.clock = clock

        n = len(self.songs)
        window = max(1, min(int(n * cooldown_fraction), cooldown_max, n - 1)) if n > 1 else 0
        self.recent = deque(maxlen=window)
        self.blacklist = OrderedDict()   # song -> time added (oldest first)
        self.blacklist_created = None
        self.last_activity = None

    # ---------- scoring ----------

    def effective_weight(self, song, now):
        """Weight faded by time since last play. Today's 60 stays 60; a 60 from two weeks ago is ~2."""
        if not song.played:
            return 0.0
        age = max(0.0, now - song.last_played)
        return song.weight * 0.5 ** (age / self.half_life)

    def _selection_weight(self, song, k, now):
        # Same curve as before (1 / (1 + w/k)), now used as a sampling weight, not a coin flip.
        return 1.0 / (1.0 + self.effective_weight(song, now) / k)

    # ---------- picking ----------

    def _blocked(self):
        return set(self.recent) | set(self.blacklist)

    def _build_queue(self, length, k):
        """
        Weighted sampling without replacement (Efraimidis-Spirakis): each eligible song
        gets key log(u)/w, take the top `length`. Exact at every position in the queue,
        no retry loop, no uniform fallback.

        Best-effort length: if fewer songs are eligible than requested, returns fewer.
        The blacklist is never relaxed to pad a queue; ask again later for more.
        """
        now = self.clock()
        blocked = self._blocked()
        eligible = [s for s in self.songs if s not in blocked]
        keyed = []
        for s in eligible:
            w = self._selection_weight(s, k, now)
            u = 1.0 - _rng.random()          # (0, 1], avoids log(0)
            keyed.append((math.log(u) / w, s))
        keyed.sort(key=lambda t: t[0], reverse=True)
        return [s for _, s in keyed[:length]]

    # ---------- the two entry points ----------

    def cold_start(self, length=50):
        """App just opened. Normal algorithm; honors a fresh blacklist once, then drops it."""
        now = self.clock()
        if self.last_activity is None or now - self.last_activity > self.idle_reset:
            self.recent.clear()
        if self.blacklist_created is None or now - self.blacklist_created > self.blacklist_ttl:
            self.blacklist.clear()
        queue = self._build_queue(length, self.k)
        self.blacklist.clear()           # it only survives this one cold-start shuffle
        self.blacklist_created = None
        self.last_activity = now
        return queue

    def reshuffle(self, played_in_queue, upcoming, length=50):
        """Shuffle pressed mid-session: user is tired of the current queue."""
        now = self.clock()
        self._blacklist_from(played_in_queue, self.played_blacklist, now)
        self._blacklist_from(upcoming, self.upcoming_blacklist, now)
        self._enforce_cap()
        self.blacklist_created = now
        self.last_activity = now
        return self._build_queue(length, self.reshuffle_k)

    # ---------- blacklist ----------

    def _blacklist_from(self, candidates, fraction, now):
        candidates = [s for s in dict.fromkeys(candidates) if s not in self.blacklist]
        quota = round(len(candidates) * fraction)
        if quota <= 0:
            return
        _rng.shuffle(candidates)  # random tie-breaking before the stable sort
        candidates.sort(key=lambda s: self.effective_weight(s, now), reverse=True)
        fixed = math.ceil(quota * self.deterministic_share)
        chosen = candidates[:fixed]
        rest = candidates[fixed:]
        chosen += _rng.sample(rest, min(quota - fixed, len(rest)))
        for s in chosen:
            self.blacklist[s] = now

    def _enforce_cap(self):
        """Invariant: |cooldown ∪ blacklist| <= blocked_cap * library. Evicts oldest blacklist entries."""
        limit = max(0, int(len(self.songs) * self.blocked_cap))
        while self.blacklist and len(self._blocked()) > limit:
            self.blacklist.popitem(last=False)

    # ---------- feedback ----------

    def record(self, song, completed):
        """Call when a song stops playing (finished or skipped)."""
        now = self.clock()
        # Fold the time decay into the stored weight before adding the penalty, so
        # `weight` always means "weight as of last_played". Otherwise a song binged
        # long ago snaps back to its full old weight the moment it plays again.
        penalty = self.complete_penalty if completed else self.skip_penalty
        song.weight = self.effective_weight(song, now) + penalty
        song.last_played = now
        self.recent.append(song)
        self.last_activity = now
        self._enforce_cap()              # cooldown just grew; keep the cap a real invariant
        self._maybe_decay()

    def _maybe_decay(self):
        played = [s for s in self.songs if s.played]
        if not played:
            return
        heavy = sum(1 for s in played if s.weight >= self.threshold)
        if heavy / len(played) >= self.heavy_fraction:
            for s in played:
                s.weight /= 2

    # ---------- persistence ----------

    def export_state(self):
        """JSON-safe snapshot. Store this; object identity doesn't survive a restart."""
        return {
            "version": 1,
            "songs": {s.id: {"weight": s.weight, "last_played": s.last_played} for s in self.songs},
            "recent": [s.id for s in self.recent],
            "blacklist": [[s.id, t] for s, t in self.blacklist.items()],
            "blacklist_created": self.blacklist_created,
            "last_activity": self.last_activity,
        }

    def import_state(self, state):
        """Restore a snapshot. Unknown IDs (deleted tracks) are dropped; new tracks start fresh."""
        for sid, data in state.get("songs", {}).items():
            s = self.by_id.get(sid)
            if s:
                s.weight = data.get("weight", 0.0)
                s.last_played = data.get("last_played")
        self.recent.clear()
        self.recent.extend(self.by_id[i] for i in state.get("recent", []) if i in self.by_id)
        self.blacklist = OrderedDict(
            (self.by_id[i], t) for i, t in state.get("blacklist", []) if i in self.by_id
        )
        self.blacklist_created = state.get("blacklist_created")
        self.last_activity = state.get("last_activity")
        self._enforce_cap()


if __name__ == "__main__":
    import json

    t = [1_000_000.0]
    clock = lambda: t[0]

    def library():
        return [Song(id=f"t{i:02d}", title=f"track {i:02d}") for i in range(40)]

    sh = Shuffler(library(), clock=clock)

    # 0. replaying an old song carries only its decayed weight forward
    sh0 = Shuffler(library(), clock=clock)
    old = sh0.by_id["t00"]
    old.weight, old.last_played = 60, t[0] - 14 * 86400
    sh0.record(old, completed=True)
    print(f"old song replayed: weight {old.weight:.1f} (decayed ~2.4 + 15)")
    assert abs(old.weight - (60 * 0.5 ** (14 / 3) + 15)) < 1e-9

    # 1. effective weight in selection: A (heavy today) vs B (heavy two weeks ago)
    a, b = sh.by_id["t00"], sh.by_id["t01"]
    a.weight = b.weight = 60
    a.last_played, b.last_played = t[0], t[0] - 14 * 86400
    print(f"A sel weight {sh._selection_weight(a, sh.k, t[0]):.2f}, "
          f"B sel weight {sh._selection_weight(b, sh.k, t[0]):.2f}")
    assert sh._selection_weight(b, sh.k, t[0]) > 3 * sh._selection_weight(a, sh.k, t[0])

    # normal session + reshuffle
    queue = sh.cold_start(length=20)
    for s in queue[:8]:
        sh.record(s, completed=_rng.random() < 0.7)
        t[0] += 200
    new_queue = sh.reshuffle(played_in_queue=queue[:8], upcoming=queue[8:], length=20)
    assert not set(new_queue) & sh._blocked()

    # 2. cap holds after more plays
    for s in new_queue:
        sh.record(s, completed=True)
        t[0] += 200
        assert len(sh._blocked()) <= int(40 * sh.blocked_cap)
    print("cap held through", len(new_queue), "plays")

    # 3. best-effort length
    big = sh.reshuffle(played_in_queue=new_queue, upcoming=[], length=100)
    print(f"asked for 100, got {len(big)} (eligible pool is smaller, blacklist not relaxed)")
    assert len(set(big)) == len(big)

    # 4. persistence across a real "restart"
    state = json.loads(json.dumps(sh.export_state()))
    bl_ids = {s.id for s in sh.blacklist}
    t[0] += 8 * 3600
    sh2 = Shuffler(library(), clock=clock)   # brand-new objects, old ones gone
    sh2.import_state(state)
    q2 = sh2.cold_start(length=20)
    assert not {s.id for s in q2} & bl_ids, "blacklist should survive the restart + one cold start"
    assert not sh2.blacklist
    print("restart ok: blacklist honored once from saved state, then cleared")

    # 6. distribution check: no uniform fallback skew at the tail
    sh3 = Shuffler(library(), clock=clock)
    heavy = sh3.by_id["t05"]
    heavy.weight, heavy.last_played = 90, t[0]
    hits = sum(heavy in sh3._build_queue(30, sh3.k) for _ in range(5000))
    print(f"heavy song made a 30-of-40 queue {hits / 5000:.0%} of the time")