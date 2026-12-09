"""Shortest Path Blitz solver: grouped Dijkstra per source with early stop.

Design (winner patterns from the leaderboard study):
1. Grouped Dijkstra per source + early stop: queries are grouped by source,
   one Dijkstra run per distinct source, stopping as soon as every target of
   that source is settled.
2. Packed-key heap: the heap holds a single integer (dist << 15 | node)
   (N <= 25000 < 2**15), so no tuples are compared or allocated in the heap;
   edges are likewise packed as (weight << 15 | node).
3. Generation-stamp distances: dist[] is reused across sources with a
   seen[] stamp array, so there is no O(N) initialisation per source; a
   want[] stamp array marks each source's targets. Fast path for M == 0,
   repeated query pairs are answered once, s == t is 0 without a search,
   and input is parsed with map(int, data.split()).
4. v2: query pairs are deduplicated into a set of integer pair-keys
   (pk = s * N + t) and grouped by sorting the ints, not (s, t, pk)
   tuples: sorting ints is much faster than sorting tuples, and the
   grouping loop derives s = pk // N, t = pk - s * N. Measured
   ~11% faster in total than v1 over the 9-case local suite
   (median-sum ~557 ms vs ~629 ms), practice and chain both improved.

File I/O (per the rules): reads the single /input/<id>.in file and writes
/output/<id>.out. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the
directories; stdin/stdout are used only as a local-test fallback when no
/input directory exists. Standard library only; imports os and sys only.
Exact integers throughout (answers can exceed 2**53); no floats anywhere.
"""

import os
import sys
from heapq import heappush, heappop


def solve(data):
    a = list(map(int, data.split()))
    n, m, q = a[0], a[1], a[2]
    if m == 0:
        out = []
        idx = 3
        for _ in range(q):
            out.append('0' if a[idx] == a[idx + 1] else '-1')
            idx += 2
        return '\n'.join(out) + '\n'

    # Adjacency: packed ints (weight << 15 | node), built from slices.
    eidx = 3
    end = eidx + 3 * m
    us = a[eidx:end:3]
    vs = a[eidx + 1:end:3]
    ws = a[eidx + 2:end:3]
    adj = [[] for _ in range(n)]
    for u, v, w in zip(us, vs, ws):
        adj[u].append((w << 15) | v)

    # Dedup query pairs into integer pair-keys (pk = s * n + t, which
    # sorts by (s, t)); group the unique pairs by source via sorted ints.
    qkeys = []
    seen_pair = set()
    idx = end
    for _ in range(q):
        s = a[idx]
        t = a[idx + 1]
        idx += 2
        pk = s * n + t
        qkeys.append(pk)
        seen_pair.add(pk)
    uniq = sorted(seen_pair)

    ans = {}
    dist = [0] * n
    seen = [0] * n
    want = [0] * n
    want_pk = [0] * n
    stamp = 0
    push = heappush
    pop = heappop
    i = 0
    total = len(uniq)
    while i < total:
        s = uniq[i] // n
        j = i
        while j < total and uniq[j] // n == s:
            j += 1
        targets = uniq[i:j]
        i = j
        if len(targets) == 1 and targets[0] - s * n == s:
            ans[targets[0]] = 0
            continue
        stamp += 1
        for pk in targets:
            t = pk - s * n
            want[t] = stamp
            want_pk[t] = pk
        seen[s] = stamp
        dist[s] = 0
        heap = [s]
        remaining = len(targets)
        while heap:
            key = pop(heap)
            d = key >> 15
            u = key & 32767
            # Popped nodes were stamped when pushed, so only the distance
            # can be stale.
            if dist[u] != d:
                continue
            if want[u] == stamp:
                ans[want_pk[u]] = d
                remaining -= 1
                if remaining == 0:
                    break
            for e in adj[u]:
                nd = d + (e >> 15)
                v = e & 32767
                if nd < dist[v] or seen[v] != stamp:
                    seen[v] = stamp
                    dist[v] = nd
                    push(heap, (nd << 15) | v)
        if remaining:
            for pk in targets:
                if pk not in ans:
                    ans[pk] = -1
    return '\n'.join(map(str, map(ans.__getitem__, qkeys))) + '\n'


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    in_path = None
    cid = None
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    for nm in names:
        if nm.endswith('.in'):
            in_path = os.path.join(in_dir, nm)
            cid = nm[:-3]
            break
    if in_path is None:
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open(in_path, 'rb') as f:
        data = f.read()
    out = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, cid + '.out'), 'w') as f:
        f.write(out)


if __name__ == '__main__':
    main()
