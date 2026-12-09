# Intent-Aware Adaptive Shuffle (IAAS)

Reference implementation: `shuffler.py` (Python 3, standard library only).

## 1. Overview

Intent-Aware Adaptive Shuffle (IAAS) is a stateful music queue generation algorithm that combines weighted random sampling without replacement, time-dependent playback penalties, repetition suppression, and intent-sensitive queue rejection.

Unlike conventional shuffle, IAAS distinguishes between initiating a listening session and requesting a new queue during active playback. It adapts to listening fatigue using behavioral signals alone, without requiring content analysis, external metadata, or machine learning.

The shuffler builds weighted random queues that push recently and heavily played songs down without ever removing them for good. All randomness comes from `random.SystemRandom`, which is backed by `os.urandom`.

It handles two user intents through two entry points:

| Intent | Entry point | What it assumes |
| --- | --- | --- |
| Opening the app to listen | `cold_start()` | No current queue. Long-term history is the only signal. |
| Pressing shuffle mid-session | `reshuffle()` | The user rejected the current queue. Part of it gets blacklisted, and the new queue leans harder toward fresh songs. |

Four mechanisms act on different timescales:

| Mechanism | Timescale | Job |
| --- | --- | --- |
| Cooldown | Last 10% of the playlist, at most 25 songs | Hard block on immediate repeats |
| Blacklist | One cold start, or 24 hours | Respect an explicit "I'm bored of this" |
| Effective weight | 3-day half-life | Let overplayed songs recover over time |
| Halving decay | Triggered when 60% of played songs are heavy | Keep raw weights from growing without bound |

## 2. Data model

### Song

A dataclass with identity-based equality (`eq=False`), so songs can be stored in sets and deques by object within a running process. Persistence uses `id`, never object identity.

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | `str` | Stable track ID. Must be unique in the library. |
| `title` | `str` | Display only |
| `weight` | `float` | Accumulated play penalty, starts at 0 |
| `last_played` | `float` or `None` | Epoch seconds of the last play. `None` = never played. |
| `played` | property | `last_played is not None` |

### Shuffler state

| State | Type | Meaning |
| --- | --- | --- |
| `songs`, `by_id` | `list`, `dict` | The library and an ID lookup |
| `recent` | `deque` with fixed `maxlen` | Cooldown window of the most recent plays |
| `blacklist` | `OrderedDict[Song, float]` | Reshuffle blacklist, song to time added, oldest first |
| `blacklist_created` | `float` or `None` | When the blacklist was last added to |
| `last_activity` | `float` or `None` | Last play, cold start, or reshuffle |
| `clock` | callable | Time source, defaults to `time.time`. Injectable for tests. |

## 3. Weights

### Play penalties

`record(song, completed)` is called whenever a song stops playing:

- Finished: `weight += 15`
- Skipped: `weight += 2`
- `last_played = now`, the song is appended to the cooldown deque, and the blocking cap and halving check both run.

### Effective weight

Raw weight measures total exposure, not current fatigue. Every decision (track selection and blacklist selection) uses the effective weight instead:

```
w_eff = weight * 0.5 ** (seconds_since_last_play / half_life)      # half_life = 3 days
```

A never-played song has `w_eff = 0`.

| Song | Raw weight | Last played | Effective weight |
| --- | --- | --- | --- |
| A | 60 | Today | 60 |
| B | 60 | 3 days ago | 30 |
| C | 60 | 14 days ago | ~2.4 |

### Halving decay

After each play, the shuffler counts played songs with raw weight >= 45. If those make up 60% or more of all played songs, every played song's weight is halved.

- Only played songs count toward the 60%, so a large library full of untouched tracks can still trigger it.
- Halving keeps the songs in the same relative order while bounding growth. The time fade handles most short-term recovery, and the halving mostly catches long binges.

## 4. Queue construction

### Selection weight

Each eligible song's sampling weight is:

```
p = 1 / (1 + w_eff / k)
```

`k` controls how much weight matters. It is 15 for cold starts and 8 for reshuffles, so a reshuffle pushes harder toward fresh songs.

| w_eff | p at k = 15 | p at k = 8 |
| --- | --- | --- |
| 0 | 1.00 | 1.00 |
| 15 | 0.50 | 0.35 |
| 45 | 0.25 | 0.15 |
| 90 | 0.14 | 0.08 |

### Sampling without replacement (Efraimidis–Spirakis)

1. Eligible songs = library minus (cooldown ∪ blacklist).
2. For each eligible song, draw `u` uniformly from (0, 1] and compute `key = ln(u) / p`.
3. Sort by key, descending, and take the top `length`.

This gives exact weighted sampling without replacement in one pass. There's no retry loop and no fallback to uniform selection, so the last position in a queue follows the same distribution logic as the first. A song can't appear twice in one queue.

Queue length is best-effort. If fewer songs are eligible than requested, the queue comes back shorter. The blacklist is never relaxed to pad a queue, and the player should request another batch when it runs low.

## 5. Cooldown

- Window size: `max(1, min(floor(0.1 * N), 25, N - 1))` for a library of N songs (0 if N = 1). The window is always smaller than the library, so it can never block every song.
- A `deque(maxlen=window)` drops the oldest entry automatically. There's no separate reset step.
- Songs in the cooldown can't be selected at all. This is a hard block, not a weight.
- On a cold start, the cooldown is cleared if the last activity was more than 2 hours ago. Otherwise last night's plays would block this morning's queue.

## 6. Reshuffle blacklist

### What goes in

When `reshuffle(played_in_queue, upcoming)` is called:

| Source | Share blacklisted | Reason |
| --- | --- | --- |
| Songs already played from the current queue | 50% | "I've heard these, I'm tired of them" |
| Upcoming songs in the current queue | 17.5% | "This queue looks boring." They were only seen, not heard. |

### How songs are chosen (per source)

1. Drop duplicates and songs already blacklisted.
2. `quota = round(len(candidates) * share)`
3. Shuffle the candidates so ties break randomly, then stable-sort by effective weight, descending.
4. The top `ceil(quota * 0.3)` go in deterministically. These are the stalest songs.
5. The rest of the quota is a random sample from the remaining candidates.

The deterministic core catches the obvious offenders. The random fringe keeps the same heavy songs from being blacklisted every single time while lighter songs never are.

### Blocking cap

The invariant is `|cooldown ∪ blacklist| <= 50%` of the library. A song in both counts once. The cap is enforced after every reshuffle, after every `record()`, and on state import. When it's exceeded, the oldest blacklist entries are evicted first.

### Lifetime

- `blacklist_created` is set on every reshuffle.
- The next `cold_start()` honors the blacklist only if it is under 24 hours old.
- After that one cold-start queue is built, the blacklist is cleared either way.
- Further reshuffles add to it, subject to the cap.

## 7. Session flow

### `cold_start(length=50)`

1. If idle for more than 2 hours (or no prior activity), clear the cooldown.
2. If the blacklist is older than 24 hours (or absent), clear it.
3. Build the queue with `k = 15`, excluding cooldown and blacklist.
4. Clear the blacklist and set `last_activity = now`.

### `reshuffle(played_in_queue, upcoming, length=50)`

1. Blacklist 50% of `played_in_queue` and 17.5% of `upcoming` (section 6).
2. Enforce the cap.
3. Stamp `blacklist_created` and `last_activity`.
4. Build the queue with `k = 8`.

### `record(song, completed)`

1. Add the penalty and set `last_played`.
2. Push the song onto the cooldown.
3. Enforce the cap.
4. Run the halving check.

Telling the modes apart in a client: if no queue exists, or the app was idle for a while, call `cold_start`. If the user presses shuffle while a queue is active, call `reshuffle`.

## 8. Persistence

`export_state()` returns a JSON-safe dict, and `import_state(state)` restores it onto a fresh `Shuffler` built from the current library.

```json
{
  "version": 1,
  "songs": { "<id>": { "weight": 30.0, "last_played": 1765238400.0 } },
  "recent": ["<id>", "..."],
  "blacklist": [["<id>", 1765238400.0], "..."],
  "blacklist_created": 1765238400.0,
  "last_activity": 1765239000.0
}
```

- IDs that no longer exist (deleted tracks) are dropped on import.
- Tracks not in the saved state start fresh (weight 0, never played).
- The cap is re-enforced after import.
- Save after every `record`, `cold_start`, and `reshuffle`, or at minimum on app background or exit.

## 9. Parameters

| Parameter | Default | Effect |
| --- | --- | --- |
| `k` | 15 | Selection softness on cold start. Higher means weights matter less. |
| `reshuffle_k` | 8 | Selection softness on reshuffle |
| `complete_penalty` | 15 | Weight added for a finished song |
| `skip_penalty` | 2 | Weight added for a skip |
| `threshold` | 45 | Raw weight that counts as "heavy" for halving |
| `heavy_fraction` | 0.6 | Share of played songs that must be heavy to trigger halving |
| `cooldown_fraction` | 0.1 | Cooldown size as a share of the library |
| `cooldown_max` | 25 | Cooldown size ceiling |
| `half_life` | 3 days | Time for effective weight to halve |
| `played_blacklist` | 0.5 | Share of played queue songs blacklisted on reshuffle |
| `upcoming_blacklist` | 0.175 | Share of upcoming queue songs blacklisted on reshuffle |
| `deterministic_share` | 0.3 | Share of each blacklist quota taken from the stalest songs |
| `blocked_cap` | 0.5 | Max share of the library blocked by cooldown + blacklist |
| `blacklist_ttl` | 24 h | Max age of a blacklist honored on cold start |
| `idle_reset` | 2 h | Idle time after which a cold start clears the cooldown |
| `clock` | `time.time` | Time source |

## 10. Complexity

For a library of N songs:

| Operation | Cost |
| --- | --- |
| `cold_start` / `reshuffle` queue build | O(N log N): one key per eligible song plus a sort |
| Blacklist selection | O(m log m) for m candidates from the old queue |
| `record` | O(N): the halving check scans played songs |
| Cap enforcement | O(N) per eviction (rebuilds the blocked set) |

This is fine for personal libraries in the tens of thousands of songs. For much larger libraries, the halving check can keep a running count of heavy songs, and the queue build can use `heapq.nlargest(length, ...)` for O(N log length).

## 11. Known limitations and tuning notes

- **Skips are weak signals.** At +2, a song you skip constantly still recovers quickly. If you want "disliked" to be a separate concept from "overplayed," track skips in their own counter instead of raising the skip penalty.
- **The halving check uses raw weight**, not effective weight. A library where everything was binged long ago can still trigger halving. That's harmless (it just shrinks stale weights further), but it's worth knowing.
- **Tiny libraries.** With fewer than about 10 songs, the cooldown is 1 and the 50% cap dominates. Behavior is correct but close to plain random.
- **Clock changes.** Timestamps are wall-clock epoch seconds. A device clock jumping backwards makes `seconds_since_last_play` negative, which is clamped to 0 (the song counts as just played). Clock jumps forward make everything look old.
- **Concurrency.** `Shuffler` is not thread-safe. Call it from one thread, or wrap it in a lock.
- **Tuning order.** Adjust `k` first (overall feel), then `half_life` (how quickly favorites return), then the blacklist shares. The other parameters rarely need changing.

## License

Copyright (C) 2026 Lunarion31. Licensed under the GNU GPL v3.0. See [LICENSE](LICENSE).