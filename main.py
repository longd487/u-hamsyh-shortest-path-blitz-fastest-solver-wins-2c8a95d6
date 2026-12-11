# Shortest Path Blitz solver: one Dijkstra per distinct query source,
# early-stopped once that source's targets are settled. When every edge
# weight is small and there are few sources, a Dial bucket queue replaces
# the binary heap. Distances are exact Python ints (answers can pass 2^53).
import os
from heapq import heappush, heappop

INF = float('inf')
DIAL_MAX = 256  # use Dial buckets when the largest edge weight is at most this


def main():
    ind = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    outd = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    names = os.listdir(ind)
    name = names[0]
    if len(names) > 1:
        for cand in names:
            if cand.endswith('.in'):
                name = cand
                break
    with open(os.path.join(ind, name), 'rb') as f:
        data = f.read()

    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]

    adj = [[] for _ in range(n)]
    maxw = 0
    for u, v, w in zip(nums[3:3 + 3 * m:3], nums[4:3 + 3 * m:3],
                       nums[5:3 + 3 * m:3]):
        if u != v:  # a self-loop can never shorten a path (w >= 0)
            adj[u].append((v, w))
            if w > maxw:
                maxw = w

    # group queries by source, then by target: {s: {t: [answer indices]}}
    base = 3 + 3 * m
    groups = {}
    for k, (s, t) in enumerate(zip(nums[base::2], nums[base + 1::2])):
        g = groups.get(s)
        if g is None:
            groups[s] = {t: [k]}
        else:
            idxs = g.get(t)
            if idxs is None:
                g[t] = [k]
            else:
                idxs.append(k)

    ans = [''] * q
    push, pop = heappush, heappop
    # Fresh distance list per source when that is cheap; otherwise reuse one
    # list and reset only the nodes a search touched.
    fresh = n * len(groups) <= 300000
    # Dial's per-source bucket array only pays off when searches are long;
    # with many sources (tiny searches) the heap wins even for small weights.
    dial = maxw <= DIAL_MAX and len(groups) <= 32
    dist = [INF] * n

    for s, targets in groups.items():
        remaining = set(targets)
        if dial:
            if fresh:
                dist = [INF] * n
                touched = None
            else:
                touched = [s]
            dist[s] = 0
            size = maxw + 1
            buckets = [[] for _ in range(size)]
            buckets[0].append(s)
            d = 0
            pending = 1
            while pending:
                b = buckets[d % size]
                if not b:
                    d += 1
                    continue
                while b:
                    u = b.pop()
                    pending -= 1
                    if dist[u] != d:
                        continue
                    if u in remaining:
                        remaining.discard(u)
                        if not remaining:
                            pending = 0
                            break
                    for v, w in adj[u]:
                        nd = d + w
                        if nd < dist[v]:
                            if touched is not None and dist[v] == INF:
                                touched.append(v)
                            dist[v] = nd
                            buckets[nd % size].append(v)
                            pending += 1
                d += 1
        elif fresh:
            dist = [INF] * n
            dist[s] = 0
            touched = None
            pq = [(0, s)]
            while pq:
                d, u = pop(pq)
                if d != dist[u]:
                    continue
                if u in remaining:
                    remaining.discard(u)
                    if not remaining:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(pq, (nd, v))
        else:
            touched = [s]
            dist[s] = 0
            pq = [(0, s)]
            while pq:
                d, u = pop(pq)
                if d != dist[u]:
                    continue
                if u in remaining:
                    remaining.discard(u)
                    if not remaining:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        if dist[v] == INF:
                            touched.append(v)
                        dist[v] = nd
                        push(pq, (nd, v))
        for t, idxs in targets.items():
            dv = dist[t]
            txt = '-1' if dv == INF else str(dv)
            for idx in idxs:
                ans[idx] = txt
        if touched is not None:
            for u in touched:
                dist[u] = INF

    out_name = name.rsplit('.', 1)[0] + '.out' if '.' in name else name + '.out'
    with open(os.path.join(outd, out_name), 'w') as f:
        f.write('\n'.join(ans))
        f.write('\n')


main()
