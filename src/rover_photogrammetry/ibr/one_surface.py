"""The full 3D model as ONE surface: the near terrain, joined at its rim to the far land and the sky (1.2.1).

Until 1.2.0 the model was two meshes: the near terrain (to 40 m, the real triangles) and a shell "horizon" that began
inside the terrain (35 m), carried a back layer and was drawn behind everything.  Where the two lay within centimeters
of each other the headset showed a black line; where the terrain had an opening the shell's back or nothing showed
(Christian, 11 Dec 2026: "There should be NO shell at all"; 22 Dec: "Use the real mesh as far as you can.  Make sure
there is no gap at the cut").

Here the far surface (the panorama's center depth on its grid of directions: the block's mesh seen from the pivot)
is cut where the terrain ends and sewn to the terrain's rim, edge for edge:

* every triangle of the near terrain is kept as it is (the real mesh, as far as it goes), but for those that stand wholly
  above the station's skyline (:func:`land_faces`; the mesh swells into the sky over a near crest);
* of the far surface only the front layer beyond the rim is kept - nothing of it lies over the terrain, and it has no
  back layer;
* the strip between is sewn with triangles that use the rim's own vertices and edges and the far side's own vertices
  and edges (:func:`zip_loops`): no edge of the join is left with one triangle, and no vertex of one side lies in the
  middle of an edge of the other (the cause of hairline cracks).

Real ground is in pieces.  Behind a crest the terrain goes on as a piece of its own, with a crack to the rest, or lies a
hand's breadth over or under it; beyond the rim, the ground up to the next crest has a step in depth all round it.  So the
borders of both sides are walked piece by piece (:func:`border_walks`), pieces outside the rim or inside an opening are joined
to it by bridges (:func:`splice`), and what lies between is closed: on the ground plan for the terrain, as the mast sees it for
the far side (:func:`fill_in_space`, :func:`least_surface`).  Where two pieces of the terrain overlap nothing is sewn
(:func:`second_sheets`).

Where the rim is a crest, the first far ground the mast saw is far beyond it: the sewn triangles then span ground
nobody measured.  They are right from the mast and a ramp from elsewhere; their number and the longest are in the
record (``invented``).  The measured terrain to 100 m (the mesh step, a later pass) shortens them.

:func:`check` is the guard, and it does not trust the construction: it welds the finished model by position and counts
the edges with one triangle (an opening: the black background shows) and how much of the terrain another surface covers (two
surfaces: the black line at 30 m).

numpy, and scipy where it is named; nothing here reads or writes a station's files (:mod:`rover_photogrammetry.ibr.shell` does)."""
from __future__ import annotations

import bisect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = 1
INVENTED_FROM_M = 2.0           # a sewn triangle with an edge longer than this spans ground the mast did not see
PART_MIN_M2 = 0.5               # a smaller border that goes round its own triangles is not told from an opening by which way it goes
RIM_MIN_R_M = 5.0               # a loop that winds about the mast nearer than this is not the terrain's rim


def weld(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(``inv`` (n,) the welded index of each vertex, ``first`` (k,) one vertex of each welded one) - vertices with
    the same three float values are one (the terrain's are doubled along its texture's seams)."""
    V = np.ascontiguousarray(np.asarray(V, np.float32))
    V = V + np.float32(0.0)                                      # -0.0 and 0.0 are the same place
    _, first, inv = np.unique(V.view([("", V.dtype)] * 3).ravel(), return_index=True, return_inverse=True)
    return inv.ravel().astype(np.int64), first.astype(np.int64)


def _edges(F: np.ndarray) -> np.ndarray:
    return np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])


def boundary_edges(F: np.ndarray) -> Tuple[np.ndarray, int]:
    """(the directed edges that belong to one triangle only, in that triangle's order; the number of edges with more
    than two triangles).  Triangles with a repeated vertex are left out."""
    F = np.asarray(F, np.int64)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    e = _edges(F)
    key = np.sort(e, axis=1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    return e[idx[cnt == 1]], int((cnt > 2).sum())


def pieces(W: np.ndarray) -> np.ndarray:
    """The number of the piece each triangle belongs to: triangles joined by an edge are in one piece, those that touch at a vertex are
    not."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    W = np.asarray(W, np.int64)
    n = len(W)
    if not n:
        return np.zeros(0, np.int64)
    u, side = np.unique(np.sort(_edges(W), axis=1), axis=0, return_inverse=True)
    m = n + len(u)
    _, k = connected_components(coo_matrix((np.ones(3 * n, np.int8), (np.tile(np.arange(n), 3), n + side.ravel())), shape=(m, m)), directed=False)
    return np.unique(k[:n], return_inverse=True)[1].ravel()


def border_walks(W: np.ndarray) -> List[Tuple[np.ndarray, int, int]]:
    """The borders of a mesh as closed walks: [(vertices in order, one triangle on it, how many of its edges go the way their
    triangles do less how many go against it)].

    At a vertex the walk turns through the triangles there until it comes to the next open edge, so it stays on its own side of the
    surface whatever touches it at that vertex.  Where a mended hole left an edge with three triangles two of them are taken as neighbors
    (two that go opposite ways if there are) and the edge is open to the third; so the walks always close."""
    W = np.asarray(W, np.int64)
    m = len(W)
    if not m:
        return []
    e = _edges(W)                                                # side s: triangle s % m, its edge s // m
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    start = np.r_[0, np.cumsum(cnt)]
    mate = np.full(3 * m, -1, np.int64)
    two = start[:-1][cnt == 2]
    mate[order[two]], mate[order[two + 1]] = order[two + 1], order[two]
    up = e[:, 0] == key[:, 0]
    for g in np.flatnonzero(cnt > 2):
        s = order[start[g]:start[g + 1]].tolist()
        a, b = [q for q in s if up[q]], [q for q in s if not up[q]]
        while len(a) + len(b) > 1:
            p, q = (a.pop(), b.pop()) if a and b else (a.pop(), a.pop()) if a else (b.pop(), b.pop())
            mate[p], mate[q] = q, p
    open_sides = np.flatnonzero(mate < 0)
    done = np.zeros(3 * m, bool)
    tri, mt = W.tolist(), mate
    out: List[Tuple[np.ndarray, int, int]] = []
    for s0 in open_sides.tolist():
        if done[s0]:
            continue
        s, v = s0, int(e[s0, 1])
        path, own = [int(e[s0, 0])], 0
        while not done[s]:
            done[s] = True
            own += 1 if tri[s % m][(s // m + 1) % 3] == v else -1
            path.append(v)
            q = s
            while True:                                          # round the vertex v, triangle by triangle, to the next open edge
                f, k = q % m, q // m
                i = tri[f].index(v)
                q = f + m * (i if i != k else (i + 2) % 3)
                if mt[q] < 0:
                    break
                q = int(mt[q])
            s = q
            f, k = s % m, s // m
            v = tri[f][(k + 1) % 3] if tri[f][k] == v else tri[f][k]
        out.append((np.asarray(path[:-1], np.int64), s0 % m, own))
    return out


def fill_loop(uv2: np.ndarray) -> np.ndarray:
    """Triangles (k, 3) of indices into a simple closed polygon ``uv2`` (n, 2), by cutting ears, the shortest cuts first; no vertex is
    added.  The triangles go round the way the polygon does.  Where a polygon is not simple the best corner is cut all the same, so
    every edge of the polygon gets exactly one triangle whatever its shape."""
    P = np.asarray(uv2, np.float64)
    n = len(P)
    if n < 3:
        return np.zeros((0, 3), np.int64)
    area = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    if area < 0:                                                 # the same work on the mirrored polygon
        P = P * np.array([1.0, -1.0])
    idx = np.arange(n)
    T: List[np.ndarray] = []

    def cross(o, a, b):
        return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])

    while len(idx) > 3:
        m = len(idx)
        ia, ic = np.roll(idx, 1), np.roll(idx, -1)
        A, B, C = P[ia], P[idx], P[ic]
        turn = cross(A, B, C)
        ear = turn > 0
        inner = np.flatnonzero(~ear)                             # only a vertex where the polygon turns inward can lie in an ear
        k = np.flatnonzero(ear)
        if len(inner) and len(k):
            Q = P[idx[inner]][None]
            a, b, c = A[k][:, None], B[k][:, None], C[k][:, None]
            hit = (cross(a, b, Q) >= 0) & (cross(b, c, Q) >= 0) & (cross(c, a, Q) >= 0)
            own = (idx[inner][None] == ia[k][:, None]) | (idx[inner][None] == ic[k][:, None])
            same = ((Q == a) | (Q == c)).all(axis=2)             # a second copy of the ear's own corner (the polygon touches itself)
            k = k[~(hit & ~own & ~same).any(axis=1)]
        if not len(k):                                           # not simple: the corner that turns out most, cut all the same
            k = np.array([int(np.argmax(turn))])
        cut = np.zeros(m, bool)
        for j in k[np.argsort(np.hypot(*(C[k] - A[k]).T), kind="stable")]:
            if not (cut[j - 1] or cut[(j + 1) % m]) and m - int(cut.sum()) > 3:
                cut[j] = True
        T.append(np.stack([ia[cut], idx[cut], ic[cut]], axis=1))
        idx = idx[~cut]
    T.append(idx[None])
    return np.concatenate(T).astype(np.int64)


LEAST_MOST = 400                # least_surface works on loops of at most this many points at once (its work grows with the third power)
LEAST_EDGE_M = 0.02             # ... and counts a meter of a cut's length as this many m2, so that among equal surfaces the short cuts win


def least_surface(P: np.ndarray) -> np.ndarray:
    """Triangles (k, 3) with the least surface that close a loop of points in space (n, 3); no vertex is added, they go round the way
    the loop does, and every edge of the loop gets exactly one.  For a loop most of which is a crack between two sheets, whose edges
    run side by side, cross and cross back, so that on no plane it is a simple polygon.  (Every triangulation is weighed, by the
    usual recursion over the parts between two points.)  A loop of more than LEAST_MOST points is cut first, at the narrowest place
    that leaves a quarter of it on either side."""
    P = np.asarray(P, np.float64)
    out: List[Tuple[int, int, int]] = []
    todo = [np.arange(len(P))]
    while todo:
        q = todo.pop()
        n = len(q)
        if n < 3:
            continue
        A = P[q]
        if n > LEAST_MOST:
            m, best = n // 4, (np.inf, 0, 0)
            for i in range(n - m):
                j = np.arange(i + m, min(n, i + n - m + 1))
                d = np.linalg.norm(A[j] - A[i], axis=1)
                k = int(d.argmin())
                if d[k] < best[0]:
                    best = (float(d[k]), i, int(j[k]))
            _, i, j = best
            todo += [q[i:j + 1], np.r_[q[j:], q[:i + 1]]]
            continue
        begin, end = np.zeros((n, n)), np.zeros((n, n))          # the least weight of the part of m steps that begins, ends at a point
        cut = np.zeros((n, n), np.int64)
        for m in range(2, n):
            i = np.arange(n - m)
            j = i + m
            a = A[i[:, None] + np.arange(1, m)[None]] - A[i][:, None]
            b = (A[j] - A[i])[:, None]
            x = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
            y = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
            z = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            w = begin[i][:, 1:m] + end[j][:, m - 1:0:-1] + 0.5 * np.sqrt(x * x + y * y + z * z)
            k = w.argmin(axis=1)
            begin[i, m] = end[j, m] = w[i, k] + LEAST_EDGE_M * np.linalg.norm(b[:, 0], axis=1)
            cut[i, m] = k + 1
        parts = [(0, n - 1)]
        while parts:
            i, j = parts.pop()
            if j - i > 1:
                k = i + int(cut[i, j - i])
                out.append((int(q[i]), int(q[k]), int(q[j])))
                parts += [(i, k), (k, j)]
    return np.asarray(out, np.int64).reshape(-1, 3)


def fill_in_space(P: np.ndarray, way: float = 0.0, plan: Optional[np.ndarray] = None) -> np.ndarray:
    """Triangles (k, 3) that close a loop of points in space (n, 3), going round the way the loop does: :func:`fill_loop` on the ground
    plan (``plan``: on that one) where the loop is a simple polygon there, else :func:`least_surface`.  ``way``: which way round the
    loop goes on the plan (+1 or -1; 0: as its area says)."""
    P = np.asarray(P, np.float64)
    Q = P if plan is None else np.asarray(plan, np.float64)
    Q = np.stack([Q[:, 0], -Q[:, 2]], axis=1)
    T = fill_loop(Q)
    a = Q[T]
    area = 0.5 * ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
    s = float(area.sum())
    if abs(abs(s) - float(np.abs(area).sum())) <= 1e-6 * float(np.abs(area).sum()) and (way == 0 or np.sign(s) == np.sign(way)):
        return T
    return least_surface(P)


def azimuth(P: np.ndarray) -> np.ndarray:
    """Radians east of north of points about the pivot (x east, y up, z south)."""
    return np.arctan2(P[..., 0], -P[..., 2])


def view_plan(P: np.ndarray) -> np.ndarray:
    """The view from the mast laid out like a ground plan: points (n, 3) whose x and z stand for a direction, the nadir in the middle, the
    horizon at 90 and the zenith at 180 from it.  The far surface has one place in every direction, so what is said of the terrain on
    its ground plan (:func:`plan_area`, :func:`inside_plan`, :func:`splice`) can be said of the far surface on this one."""
    P = np.asarray(P, np.float64)
    q = 90.0 + np.degrees(np.arctan2(P[..., 1], np.hypot(P[..., 0], P[..., 2])))
    a = azimuth(P)
    return np.stack([q * np.sin(a), 0.0 * q, -q * np.cos(a)], axis=-1)


def view_places(P: np.ndarray) -> np.ndarray:
    """The directions of points as places on a sphere about the mast on which a degree is one long: what is closed there with the least
    surface (:func:`least_surface`) is closed as the mast sees it, whatever the distances."""
    P = np.asarray(P, np.float64)
    return P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-9) * np.degrees(1.0)


def turns(P: np.ndarray) -> float:
    """How often a closed chain of points goes round the mast axis (+1: north over east)."""
    az = azimuth(np.vstack([P, P[:1]]))
    d = np.diff(az)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(d.sum() / (2 * np.pi))


def plan_area(P: np.ndarray) -> float:
    """The signed area (m2) a closed chain of points encloses on the ground plan."""
    x, y = P[:, 0], -P[:, 2]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def inside_plan(Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Which of the points ``Q`` lie inside the closed chain ``P`` on the ground plan."""
    x, y = Q[:, 0][:, None], -Q[:, 2][:, None]
    ax, ay = P[:, 0][None], -P[:, 2][None]
    bx, by = np.roll(P[:, 0], -1)[None], -np.roll(P[:, 2], -1)[None]
    out = np.zeros(len(Q), bool)
    for s in range(0, len(Q), 512):
        k = slice(s, s + 512)
        up = (ay > y[k]) != (by > y[k])
        with np.errstate(divide="ignore", invalid="ignore"):
            at = ax + (y[k] - ay) * (bx - ax) / (by - ay)
        out[k] = (up & (x[k] < at)).sum(axis=1) % 2 == 1
    return out


def splice(loop: np.ndarray, others: List[np.ndarray], P: np.ndarray) -> np.ndarray:
    """One closed walk through ``loop`` and the loops ``others`` (vertex numbers; ``P`` their places): each is joined, the nearest first,
    by the shortest bridge, walked there and back, so nothing lies between a bridge and what it joins.  An outer loop (area > 0) has
    its open side on the right, an opening on the left."""
    from scipy.spatial import cKDTree

    def passing(c, w, at, way):
        """Of the places of vertex ``w`` in the walk ``c`` the one whose open side looks to the place ``at``."""
        k = np.flatnonzero(c == w)
        if len(k) == 1:
            return int(k[0])
        here = P[w]
        ang = lambda q: np.arctan2(-(P[q][..., 2] - here[2]), P[q][..., 0] - here[0])                    # noqa: E731
        a, b = ang(c[k - 1]), ang(c[(k + 1) % len(c)])
        d = np.arctan2(-(at[2] - here[2]), at[0] - here[0])
        if way < 0:
            a, b, d = -a, -b, -d
        two = 2 * np.pi
        ok = np.flatnonzero((d - a) % two <= (b - a) % two)
        return int(k[ok[0]]) if len(ok) else int(k[0])
    walk = np.asarray(loop, np.int64)
    way = np.sign(plan_area(P[walk])) or 1.0
    rest = [np.asarray(c, np.int64) for c in others]
    G = lambda c: P[c][:, [0, 2]]                                # noqa: E731 - places on the ground plan
    near = []                                                    # per loop left: (distance, place in the walk's vertex numbers, place in it)
    if rest:
        d0 = [cKDTree(G(walk)).query(G(c)) for c in rest]
        near = [(float(d.min()), int(walk[i[int(d.argmin())]]), int(d.argmin())) for d, i in d0]
    while rest:
        k = int(np.argmin([q[0] for q in near]))
        _, u, j = near.pop(k)
        c = rest.pop(k)
        v = int(c[j])
        beyond = P[v] if v != u else P[c].mean(axis=0)           # (a shared vertex: toward the middle of the other loop)
        at = passing(walk, u, beyond, way)
        ring = np.roll(c, -passing(c, v, P[u] if v != u else P[walk[at - 1]], np.sign(plan_area(P[c])) or 1.0))
        walk = np.r_[walk[:at + 1], ring[1:] if ring[0] == u else np.r_[ring, ring[:1]], walk[at:]]   # (a shared vertex: no bridge)
        tree = cKDTree(G(c))
        for m, q in enumerate(rest):                             # the loop just joined may be nearer to them
            d, i = tree.query(G(q))
            if d.min() < near[m][0]:
                near[m] = (float(d.min()), int(c[i[int(d.argmin())]]), int(d.argmin()))
    return walk


def rim_loop(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, Any]]:
    """The terrain's outer rim, its openings and a record.

    A real terrain is made of pieces: triangles joined by edges, with cracks between (behind a crest the ground goes on as a piece
    of its own).  The rim is a closed walk of vertices (indices into ``V``) that goes once round the mast: the outer border of the
    piece around it (:func:`border_walks`), in the direction of its own triangles, with every piece that lies outside it joined by a
    bridge (:func:`splice`).  The openings: the other borders beyond RIM_MIN_R_M from the mast, the pieces that lie in one joined to it
    in the same way, in the direction of the triangles around them.  Raises ValueError without a rim."""
    inv, first = weld(V)
    W = inv[np.asarray(F, np.int64)]
    W = W[(W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])]
    P = np.asarray(V, np.float64)[first]
    r = np.hypot(P[:, 0], P[:, 2])
    piece = pieces(W)
    walks = [(c if own >= 0 else c[::-1], int(piece[f])) for c, f, own in border_walks(W)]                # as most of its triangles go
    n_edges = int(sum(len(c) for c, _ in walks))
    found = [(float(r[c].mean()), i) for i, (c, _) in enumerate(walks) if len(c) >= 8 and abs(abs(turns(P[c])) - 1.0) < 0.01 and r[c].min() > RIM_MIN_R_M]
    if not found:
        raise ValueError("the terrain has no closed boundary loop round the mast - no rim to join the far land to")
    rim, main = walks.pop(max(found)[1])
    sgn = np.sign(plan_area(P[rim]))

    def turned(c, s):
        a = plan_area(P[c])
        return c if np.sign(a) == s or a == 0 else c[::-1]
    # the largest border of each other piece is its outside; the rest are openings, but for those that have their own triangles
    # inside: a part of a piece that hangs on it by a fold has a border of its own
    area = [abs(plan_area(P[c])) for c, _ in walks]
    outer: Dict[int, int] = {}
    for i, (c, k) in enumerate(walks):
        if k != main and (k not in outer or area[i] > area[outer[k]]):
            outer[k] = i
    outside = [(i, k, True) for k, i in outer.items()]
    outside += [(i, k, False) for i, (c, k) in enumerate(walks)
                if outer.get(k) != i and area[i] > PART_MIN_M2 and np.sign(plan_area(P[c])) == sgn]
    mid = P[W].mean(axis=1)
    A, B, C = (P[W[:, k]][:, [0, 2]] for k in range(3))
    size = 0.5 * np.abs((B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0]))

    def places(k, n=1000):                                       # where a piece lies: the middles of its triangles, evenly over its area
        f = order[at[k]:at[k + 1]]                               # (its border lies on its neighbors' borders)
        s = np.cumsum(size[f])
        return mid[f[np.searchsorted(s, (np.arange(n) + 0.5) / n * s[-1])] if len(f) > n and s[-1] > 0 else f]
    order = np.argsort(piece, kind="stable")
    at = np.searchsorted(piece[order], np.arange(int(piece.max()) + 2))
    beyond, within = [], []
    for i, k, whole in outside:
        c = walks[i][0]
        if r[c].max() <= RIM_MIN_R_M:
            continue
        q = places(k)
        if not whole:                                            # a part of a piece: those of its triangles inside the border
            q = q[inside_plan(q, P[c])]
            q = q if len(q) else P[c]
        (within if inside_plan(q, P[rim]).mean() > 0.5 else beyond).append((c, q, area[i]))
    taken = {i for i, _, _ in outside}
    holes = [i for i, (c, _) in enumerate(walks) if i not in taken and r[c].min() > RIM_MIN_R_M]
    lying: Dict[int, List[np.ndarray]] = {}                      # the pieces that lie in an opening: in the smallest that holds them
    box = {h: (P[walks[h][0]].min(axis=0)[[0, 2]], P[walks[h][0]].max(axis=0)[[0, 2]]) for h in holes}
    by_size = sorted(holes, key=lambda h: area[h])
    for c, q, a in within:
        lo, hi = q.min(axis=0)[[0, 2]], q.max(axis=0)[[0, 2]]
        for h in by_size:
            if area[h] > 0.5 * a and (box[h][0] <= lo).all() and (box[h][1] >= hi).all() and inside_plan(q, P[walks[h][0]]).mean() > 0.5:
                lying.setdefault(h, []).append(c)
                break
    walk = splice(rim, [turned(c, sgn) for c, _, _ in beyond], P)
    openings = [splice(turned(walks[h][0], -sgn), [turned(q, sgn) for q in lying.get(h, [])], P) for h in holes]
    _, many = boundary_edges(W)
    rec = {"vertices": int(len(rim)), "radius_m": [round(float(r[rim].min()), 3), round(float(r[rim].max()), 3)],
           "turns": round(turns(P[rim]), 3), "loops_round_the_mast": int(len(found)), "pieces": int(len(outer)) + 1, "parts": int(len(outside) - len(outer)),
           "pieces_beyond": int(len(beyond)), "openings": int(len(openings)),
           "open_edges_inside": int(n_edges - len(rim) - sum(len(c) for c, _, _ in beyond)), "edges_with_three_triangles": int(many)}
    return first[walk], [first[c] for c in openings], rec


def chain_of(P: np.ndarray, outer: bool = True) -> np.ndarray:
    """Of a closed loop of points round the mast (P (n, 3), going round once), the places in it that are the outermost at their
    azimuth (``outer=False``: the innermost), in the loop's order: a chain that never goes back in azimuth.  What lies between two
    of them that are not neighbors is a pocket of the loop (:func:`pockets`)."""
    P = np.asarray(P, np.float64)
    n = len(P)
    A = np.stack([P[:, 0], -P[:, 2]], axis=1)                    # azimuth = atan2(x, y)
    B = np.roll(A, -1, axis=0)
    r = np.hypot(A[:, 0], A[:, 1])
    az = np.arctan2(A[:, 0], A[:, 1])
    d = (np.roll(az, -1) - az + np.pi) % (2 * np.pi) - np.pi
    D = B - A
    num = A[:, 0] * D[:, 1] - A[:, 1] * D[:, 0]
    far = np.maximum(r, np.roll(r, -1)) if outer else np.minimum(r, np.roll(r, -1))
    on = np.zeros(n, bool)
    for s in range(0, n, 512):
        q = np.arange(s, min(n, s + 512))
        off = (az[q][:, None] - az[None] + np.pi) % (2 * np.pi) - np.pi                                 # from each edge's first point
        lo, hi = np.minimum(d, 0.0)[None], np.maximum(d, 0.0)[None]
        spans = (off >= lo - 1e-12) & (off <= hi + 1e-12)
        den = np.sin(az[q])[:, None] * D[None, :, 1] - np.cos(az[q])[:, None] * D[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            at = np.where(np.abs(den) > 1e-9, num[None] / den, far[None])
        best = np.where(spans, at, -np.inf).max(axis=1) if outer else np.where(spans, at, np.inf).min(axis=1)
        on[q] = r[q] >= best - 1e-6 * r[q] - 1e-6 if outer else r[q] <= best + 1e-6 * r[q] + 1e-6
    k = np.flatnonzero(on)
    if len(k) < 3:
        return np.arange(n)
    # in the loop's order the chain must not go back in azimuth: the longest part of it that does not (a place where two pieces
    # touch is walked twice, and only one of the two passes belongs to the chain)
    s = 1.0 if turns(P) > 0 else -1.0
    t = np.r_[0.0, np.cumsum(s * ((np.diff(az[k]) + np.pi) % (2 * np.pi) - np.pi))]
    ends: List[float] = []                                       # the least last azimuth of a chain of each length ...
    who, back = [], np.full(len(k), -1, np.int64)                # ... which place it ends at, and each place's predecessor
    for i, v in enumerate(t):
        j = bisect.bisect_right(ends, v + 1e-9)
        back[i] = who[j - 1] if j else -1
        if j == len(ends):
            ends.append(v)
            who.append(i)
        elif v < ends[j]:
            ends[j], who[j] = v, i
    keep, i = [], who[-1]
    while i >= 0:
        keep.append(int(k[i]))
        i = int(back[i])
    return np.asarray(keep[::-1], np.int64)


def pockets(loop: np.ndarray, P: np.ndarray, chain: np.ndarray, way: float, plan: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """The triangles (k, 3) of vertex numbers that close the pockets of a loop (``loop`` the vertex numbers, ``P`` their places) between
    the neighbors of ``chain`` (:func:`chain_of`), against the loop's direction; and the number of pockets.  ``way``: which way round
    a pocket goes on the ground plan, or on ``plan`` (against the loop's own way for the pockets of an outer rim, with it for those of
    an inner)."""
    n, out = len(loop), []
    for a, b in zip(chain, np.r_[chain[1:], chain[0] + n]):
        if b - a > 1:
            q = np.arange(a, b + 1) % n
            out.append(np.asarray(loop)[q][fill_in_space(P[q], way, None if plan is None else plan[q])][:, ::-1])
    return (np.concatenate(out) if out else np.zeros((0, 3), np.int64)), len(out)


CELL_M = 0.1                    # the ground plan's cells in :func:`ground`


def ground(P: np.ndarray, F: np.ndarray, radius: float, cell: float = CELL_M) -> Tuple[np.ndarray, np.ndarray]:
    """The highest and the lowest place of a mesh over each cell of the ground plan (x, z; -radius to radius): (top, low), -inf and inf
    where it has none."""
    P, F = np.asarray(P, np.float64), np.asarray(F, np.int64)
    m = int(np.ceil(2 * radius / cell))
    top, low = np.full(m * m, -np.inf, np.float32), np.full(m * m, np.inf, np.float32)
    A, B, C = (P[F[:, k]] for k in range(3))
    long = np.max([np.hypot((a - b)[:, 0], (a - b)[:, 2]) for a, b in ((A, B), (B, C), (C, A))], axis=0) if len(F) else np.zeros(0)
    n = np.clip(np.ceil(long / (0.7 * cell)), 1, 500).astype(np.int64)
    for k in np.unique(n):                                       # the middles of k * k small triangles in each
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        up, dn = i + j < k, i + j < k - 1
        a = np.r_[(i[up] + 1 / 3) / k, (i[dn] + 2 / 3) / k][None, :, None]
        b = np.r_[(j[up] + 1 / 3) / k, (j[dn] + 2 / 3) / k][None, :, None]
        f = np.flatnonzero(n == k)
        for s in np.array_split(f, max(1, len(f) * k * k // 1000000)):
            X = (A[s][:, None] * (1 - a - b) + B[s][:, None] * a + C[s][:, None] * b).reshape(-1, 3)
            u, v = np.floor((X[:, 0] + radius) / cell).astype(np.int64), np.floor((X[:, 2] + radius) / cell).astype(np.int64)
            ok = (u >= 0) & (u < m) & (v >= 0) & (v < m)
            c, y = (u * m + v)[ok], X[ok, 1].astype(np.float32)
            np.maximum.at(top, c, y)
            np.minimum.at(low, c, y)
    return top.reshape(m, m), low.reshape(m, m)


def _where(X: np.ndarray, radius: float, m: int, cell: float = CELL_M) -> Tuple[np.ndarray, np.ndarray]:
    return tuple(np.clip(np.floor((X[:, k] + radius) / cell).astype(np.int64), 0, m - 1) for k in (0, 2))


def over(P: np.ndarray, F: np.ndarray, there: np.ndarray, radius: float, cell: float = CELL_M) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What of the triangles lies over the cells marked in ``there`` (the grid of :func:`ground`), in small pieces: (their middles (n, 3),
    the triangle of each (n,), its area on the plan (n,)).  The triangles are halved until they are smaller than a cell, and a half
    that has no marked cell under it is let go, so a long triangle costs no more than what of it is over the terrain."""
    P, F = np.asarray(P, np.float64), np.asarray(F, np.int64)
    m = len(there)
    sums = np.zeros((m + 1, m + 1), np.int64)
    sums[1:, 1:] = np.cumsum(np.cumsum(there, axis=0), axis=1)
    out = [(np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0))]
    todo = [(P[F[s]], s) for s in np.array_split(np.arange(len(F)), max(1, len(F) // 100000)) if len(s)]
    while todo:
        T, f = todo.pop()
        lo = np.floor((T[:, :, [0, 2]].min(axis=1) + radius) / cell).astype(np.int64)
        hi = np.floor((T[:, :, [0, 2]].max(axis=1) + radius) / cell).astype(np.int64)
        near = (hi >= 0).all(axis=1) & (lo < m).all(axis=1)
        T, f, lo, hi = T[near], f[near], np.clip(lo[near], 0, m - 1), np.clip(hi[near], 0, m - 1) + 1
        some = sums[hi[:, 0], hi[:, 1]] - sums[lo[:, 0], hi[:, 1]] - sums[hi[:, 0], lo[:, 1]] + sums[lo[:, 0], lo[:, 1]] > 0
        T, f = T[some], f[some]
        if not len(f):
            continue
        side = np.stack([np.hypot(*(T[:, (k + 1) % 3] - T[:, k])[:, [0, 2]].T) for k in range(3)], axis=1)
        small = side.max(axis=1) <= cell
        if small.any():
            Q, q = T[small], f[small]
            X = Q.mean(axis=1)
            i, j = _where(X, radius, m, cell)
            k = there[i, j]
            a, b = Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]
            out.append((X[k], q[k], 0.5 * np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0])[k]))
        T, f, side = T[~small], f[~small], side[~small]
        if len(f):
            k, n = side.argmax(axis=1), np.arange(len(f))
            A, B, C = T[n, k], T[n, (k + 1) % 3], T[n, (k + 2) % 3]
            M = 0.5 * (A + B)
            half = np.concatenate([np.stack([A, M, C], axis=1), np.stack([M, B, C], axis=1)])
            both = np.r_[f, f]
            todo += [(half[s], both[s]) for s in np.array_split(np.arange(len(both)), max(1, len(both) // 300000))]
    return tuple(np.concatenate(c) for c in zip(*out))


def _inside(top: np.ndarray) -> np.ndarray:
    """The cells that have terrain, and so have all their neighbors."""
    from scipy.ndimage import minimum_filter
    return minimum_filter(np.isfinite(top).astype(np.uint8), 3).astype(bool)


SHEET_WIDTH_M = 0.2             # a sewn sheet over the terrain is left out when it is wider than this (twice its area over its border's length)
SHEET_HEIGHT_M = 0.5            # ... and no farther than this above or below it (an opening in a wall has the ground under it, not behind it)


def second_sheets(S: np.ndarray, P: np.ndarray, top: np.ndarray, low: np.ndarray, radius: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Which of the sewn triangles ``S`` (vertex numbers, ``P`` the places) make up sheets that lie close over or under the terrain (its
    :func:`ground` ``top`` and ``low``): (a mask, a record).

    Where two pieces of the terrain overlap (the ground behind a crest was meshed twice, a hand's breadth apart) the surface between
    their borders is a third sheet over ground that is there already, and it hides measured terrain from the mast.  Without it the edge
    of the upper piece has the lower one behind it, and no background."""
    out, rec = np.zeros(len(S), bool), {"sheets_left_out": 0, "m2_left_out": 0.0}
    if not len(S):
        return out, rec
    a, b = P[S[:, 1]] - P[S[:, 0]], P[S[:, 2]] - P[S[:, 0]]
    area = 0.5 * np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0])
    X, f, w = over(P, S, _inside(top), radius)
    c = _where(X, radius, len(top))
    w = w * (np.minimum(np.abs(X[:, 1] - top[c]), np.abs(X[:, 1] - low[c])) <= SHEET_HEIGHT_M)
    on = np.flatnonzero((np.bincount(f, w, len(S)) > 0.9 * area) & (area > 0))
    if not len(on):
        return out, rec
    e, sheet = _edges(S[on]), pieces(S[on])
    _, lab, cnt = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    side = cnt[lab.ravel()] == 1                                 # the sheets' borders
    length = np.hypot(*(P[e[side, 0]] - P[e[side, 1]])[:, [0, 2]].T)
    k = int(sheet.max()) + 1
    size = np.bincount(sheet, area[on], k)
    wide = 2 * size > SHEET_WIDTH_M * np.bincount(np.tile(sheet, 3)[side], length, k)
    out[on[wide[sheet]]] = True
    rec.update(sheets_left_out=int(wide.sum()), m2_left_out=round(float(size[wide].sum()), 1))
    return out, rec


WIDE_DEG = 1.5                  # a sewn triangle that spans more than this from the mast is halved


def finer(V: np.ndarray, uv: np.ndarray, S: np.ndarray, uv_of: Optional[Callable[[np.ndarray], np.ndarray]] = None,
          most_deg: float = WIDE_DEG) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The sewn triangles ``S`` halved, each at its widest side as seen from the mast, until none spans more than ``most_deg``: (V, uv,
    the triangles, the number in ``S`` each comes from).  The surface is the same; its picture is not: the texture's places are a
    function of the direction (``uv_of``), and a triangle that spans many degrees draws a straight line where that function bends.
    A side with a neighbor outside ``S`` is never halved (no vertex may lie in the middle of the neighbor's side); where such sides are
    wider than ``most_deg`` the triangles at them stay about as wide."""
    V, uv, S = np.asarray(V, np.float32), np.asarray(uv, np.float32), np.asarray(S, np.int64)
    of, held = np.arange(len(S)), None
    for _ in range(40):
        if not len(S):
            break
        u, lab, cnt = np.unique(np.sort(_edges(S), axis=1), axis=0, return_inverse=True, return_counts=True)
        side = lab.ravel().reshape(3, -1).T                      # the triangles' sides 01, 12, 20
        A, B = V[u[:, 0]].astype(np.float64), V[u[:, 1]].astype(np.float64)
        wide = np.degrees(np.arctan2(np.linalg.norm(np.cross(A, B), axis=1), (A * B).sum(axis=1)))
        if held is None:                                         # per vertex, the widest of the sides there that stay as they are
            held = np.zeros(len(V))
            for k in (0, 1):
                np.maximum.at(held, u[cnt != 2, k], wide[cnt != 2])
        n = np.arange(len(S))
        widest = side[n, wide[side].argmax(axis=1)]
        most = np.maximum(most_deg, 0.5 * (held[u[:, 0]] + held[u[:, 1]]))
        cut = np.zeros(len(u), bool)
        cut[widest[(wide > most)[widest] & (cnt[widest] == 2)]] = True
        if not cut.any():
            break
        while True:                                              # a triangle cut at another side is cut at its widest too
            k = cut[side].any(axis=1) & ~cut[widest] & (cnt[widest] == 2)
            if not k.any():
                break
            cut[widest[k]] = True
        a, b = np.linalg.norm(A[cut], axis=1)[:, None], np.linalg.norm(B[cut], axis=1)[:, None]
        M = (b * A[cut] + a * B[cut]) / np.maximum(a + b, 1e-12)                                       # the middle as the mast sees it
        new = np.full(len(u), -1, np.int64)
        new[cut] = len(V) + np.arange(len(M))
        V = np.vstack([V, M.astype(np.float32)])
        held = np.r_[held, 0.5 * (held[u[cut, 0]] + held[u[cut, 1]])]
        uv = np.vstack([uv, (np.asarray(uv_of(M), np.float32) if uv_of is not None else 0.5 * (uv[u[cut, 0]] + uv[u[cut, 1]])).astype(np.float32)])
        h = new[side]                                            # the new vertex on each side (-1: none)
        m = (h >= 0).sum(axis=1)
        turn = np.where(m == 1, (h >= 0).argmax(axis=1), np.where(m == 2, ((h < 0).argmax(axis=1) + 1) % 3, 0))
        k = (turn[:, None] + np.arange(3)[None]) % 3             # turned: one cut side first; of two, the uncut side last
        (a, b, c), (p, q, s) = np.take_along_axis(S, k, axis=1).T, np.take_along_axis(h, k, axis=1).T
        w = np.take_along_axis(wide[side], k, axis=1)
        first = w[:, 0] >= w[:, 1]                               # of two cut sides the wider one's middle joined to the corner across
        parts, whose = [S[m == 0]], [of[m == 0]]
        for g, tris in ((m == 1, ((a, p, c), (p, b, c))), ((m == 2) & first, ((p, b, q), (p, q, c), (a, p, c))),
                        ((m == 2) & ~first, ((p, b, q), (a, p, q), (a, q, c))), (m == 3, ((a, p, s), (p, b, q), (s, q, c), (p, q, s)))):
            for x in tris:
                parts.append(np.stack([y[g] for y in x], axis=1))
                whose.append(of[g])
        S, of = np.concatenate(parts), np.concatenate(whose)
    return V, uv, S, of


OVERHEAD_M = 0.5                # a far vertex this far above the terrain's highest point is overhead (the sky), not over it


FAR_PIECE_DEG2 = 0.1            # a piece of the far surface that is smaller than this from the mast is left out


def far_faces(SV: np.ndarray, SF: np.ndarray, layer: Optional[np.ndarray], rim_P: np.ndarray,
              top_y: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(a mask over ``SF``: the far surface's triangles to keep, the number of the piece of each triangle (0: the one that holds the zenith),
    a record).  Kept are those of the front layer with every vertex at or beyond the terrain's rim in that direction (so none over
    the terrain) or overhead (higher than ``top_y``, the terrain's highest point, + :data:`OVERHEAD_M`: the sky about the zenith), in
    pieces of FAR_PIECE_DEG2 or more: the ground beyond the rim up to the next crest has a step in depth all round it, and is a piece
    of its own."""
    SV = np.asarray(SV, np.float64)
    SF = np.asarray(SF, np.int64)
    az_r = azimuth(np.asarray(rim_P, np.float64))
    r_r = np.hypot(rim_P[:, 0], rim_P[:, 2])
    o = np.argsort(az_r)
    cut = np.interp(azimuth(SV), az_r[o], r_r[o], period=2 * np.pi)
    ok = np.hypot(SV[:, 0], SV[:, 2]) >= cut
    if top_y is not None:
        ok |= SV[:, 1] > float(top_y) + OVERHEAD_M
    if layer is not None:
        ok &= np.asarray(layer) == 0
    inv, _ = weld(SV)
    W = inv[SF]
    keep = ok[SF].all(axis=1) & (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])
    k = np.flatnonzero(keep)
    piece = np.full(len(SF), -1, np.int64)
    if not len(k):
        return keep, piece, {"pieces": 0, "left_out": 0, "deg2_left_out": 0.0}
    c = pieces(W[k])
    D = SV / np.maximum(np.linalg.norm(SV, axis=1), 1e-9)[:, None]
    T = D[SF[k]]
    size = np.bincount(c, 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)) * np.degrees(1.0) ** 2
    top = c[int(np.argmax(T[:, :, 1].max(axis=1)))]
    big = np.flatnonzero((size >= FAR_PIECE_DEG2) & (np.arange(len(size)) != top))
    number = np.full(len(size), -1, np.int64)
    number[np.r_[top, big]] = np.arange(len(big) + 1)
    piece[k] = number[c]
    keep[k] = piece[k] >= 0
    small = number < 0
    return keep, piece, {"pieces": int(len(big)) + 1, "left_out": int(small.sum()), "deg2_left_out": round(float(size[small].sum()), 2)}


def far_borders(P: np.ndarray, W: np.ndarray, piece: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, Any]]:
    """Of a far surface (welded triangles ``W``, ``P`` the places, ``piece`` as :func:`far_faces` numbers them) the border nearest the mast
    as one closed walk round it, and the openings.  What lies in the main piece's inner border or in an opening is joined to it by
    bridges (:func:`splice`), on the view from the mast; all go the way their triangles do."""
    A = view_plan(P)
    walks = [(c if own >= 0 else c[::-1], int(piece[f])) for c, f, own in border_walks(W)]
    round_it = [abs(abs(turns(P[c])) - 1.0) < 0.01 and len(c) >= 8 for c, _ in walks]
    mine = [i for i, (c, k) in enumerate(walks) if k == 0 and round_it[i]]
    if not mine:
        raise ValueError("the far surface has no closed inner boundary round the mast - nothing to join the terrain's rim to")
    inner = min(mine, key=lambda i: float(np.hypot(A[walks[i][0]][:, 0], A[walks[i][0]][:, 2]).mean()))      # (another may go round the zenith)
    area = [abs(plan_area(A[c])) for c, _ in walks]
    outer: Dict[int, int] = {}
    for i, (_, k) in enumerate(walks):
        if k and (k not in outer or area[i] > area[outer[k]]):
            outer[k] = i
    rings = {k for k, i in outer.items() if round_it[i]}         # a piece that goes round the mast itself is not an island
    holes = [i for i, (_, k) in enumerate(walks) if i != inner and i not in outer.values() and k not in rings]
    mid = A[W].mean(axis=1)
    lying: Dict[int, List[np.ndarray]] = {}
    zenith = {h for h in holes if np.hypot(A[walks[h][0]][:, 0], A[walks[h][0]][:, 2]).min() > 179.9}
    by_size = sorted((h for h in holes if h not in zenith), key=lambda h: area[h]) + [inner]             # (on this plan the zenith is all round)
    lost = 0
    for k, i in outer.items():
        if k in rings:
            continue
        f = np.flatnonzero(piece == k)
        q = mid[f[:: max(1, len(f) // 200)]]
        for h in by_size:
            if walks[h][1] != k and inside_plan(q, A[walks[h][0]]).mean() > 0.5:
                lying.setdefault(h, []).append(walks[i][0])
                break
        else:
            lost += 1
    sgn = np.sign(plan_area(A[walks[inner][0]])) or 1.0          # the inner border goes round its opening this way, so every opening does ...

    def turned(c, s):
        a = plan_area(A[c])
        return c if np.sign(a) == s or a == 0 else c[::-1]       # ... and an island the other way
    walk = splice(walks[inner][0], [turned(c, -sgn) for c in lying.get(inner, [])], A)
    out = [splice(turned(walks[h][0], sgn), [turned(c, -sgn) for c in lying.get(h, [])], A) for h in holes]
    return walk, out, {"islands": int(sum(len(v) for v in lying.values())), "rings_left_out": sorted(int(k) for k in rings), "islands_outside": int(lost)}


def _param(P: np.ndarray, sign: float) -> np.ndarray:
    """The turn of a closed chain about the mast from its first point, never going back: (n + 1,) from 0 to 2 pi."""
    az = azimuth(np.vstack([P, P[:1]]))
    d = (np.diff(az) + np.pi) % (2 * np.pi) - np.pi
    t = np.maximum.accumulate(np.r_[0.0, np.cumsum(sign * d)])
    return np.minimum(t, 2 * np.pi) if t[-1] >= 2 * np.pi - 1e-6 else t * (2 * np.pi / max(t[-1], 1e-9))


def zip_loops(rim: Sequence[int], far: Sequence[int], P_rim: np.ndarray, P_far: np.ndarray) -> np.ndarray:
    """The triangles (k, 3) that sew two closed loops round the mast: ``rim`` in the direction of the terrain's
    boundary edges, ``far`` in the direction of the far surface's.  Every edge of each loop gets exactly one
    triangle, traversed against the loop's direction (so the sewn strip faces the way both surfaces do)."""
    rim = np.asarray(rim, np.int64)
    far = np.asarray(far, np.int64)[::-1]                        # walked the way the rim goes
    P_far = np.asarray(P_far, np.float64)[::-1]
    P_rim = np.asarray(P_rim, np.float64)
    s = 1.0 if turns(P_rim) > 0 else -1.0
    j0 = int(np.argmin(np.abs((azimuth(P_far) - azimuth(P_rim[0]) + np.pi) % (2 * np.pi) - np.pi)))
    far, P_far = np.roll(far, -j0), np.roll(P_far, -j0, axis=0)
    a, b = _param(P_rim, s), _param(P_far, s)
    n, m = len(rim), len(far)
    T, i, j = [], 0, 0
    while i < n or j < m:
        if j >= m or (i < n and a[i + 1] <= b[j + 1]):
            T.append((rim[(i + 1) % n], rim[i], far[j % m]))
            i += 1
        else:
            T.append((far[j], far[(j + 1) % m], rim[i % n]))
            j += 1
    return np.asarray(T, np.int64)


CLOSE_FROM_M = 35.0             # an opening of the terrain that reaches this far out is closed too: until 1.2.0 the shell, which began
#                                 there, showed through it


def join(tV: np.ndarray, tF: np.ndarray, tuv: np.ndarray, sV: np.ndarray, sF: np.ndarray, suv: np.ndarray,
         layer: Optional[np.ndarray] = None, uv_of: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Dict[str, Any]:
    """The one surface of a terrain part (``tV``, ``tF``, ``tuv`` on the disc) and a far surface on the same texture.

    The terrain's rim runs in and out where the ground behind a crest was not seen.  The far side is sewn to the outermost
    places of the rim at each azimuth (:func:`chain_of`), so no sewn triangle lies over the terrain; the pockets between are closed
    on their own, and so are the terrain's openings that reach beyond CLOSE_FROM_M, but for what of that lies over the terrain
    (:func:`second_sheets`).  ``uv_of``: the texture's places of points in the model's frame (:func:`rover_photogrammetry.ibr.shell.disc_uv`).

    Returns {"V", "F", "uv", "part" (per triangle: 0 terrain, 1 the sewn strip, 2 far, 3 a closed opening or pocket of the far side,
    4 a closed pocket or opening of the terrain), "record"}.  The terrain's vertices and triangles come first and are unchanged."""
    tV, sV = np.asarray(tV, np.float32), np.asarray(sV, np.float32)
    tF, sF = np.asarray(tF, np.int64), np.asarray(sF, np.int64)
    rim, inside, rrec = rim_loop(tV, tF)
    Pr = tV[rim].astype(np.float64)
    reach = float(np.hypot(Pr[:, 0], Pr[:, 2]).max()) + 1.0
    top, low = ground(tV, tF, reach)
    ch = chain_of(Pr)
    sgn = 1.0 if turns(Pr) < 0 else -1.0                         # north over east is clockwise on the plan: an outer loop's area is negative
    pockT, n_pock = pockets(rim, Pr, ch, -sgn)
    closed_T, n_closed, left_inside = [], 0, 0
    for c in inside:
        P = tV[c].astype(np.float64)
        if len(c) >= 3 and np.hypot(P[:, 0], P[:, 2]).max() >= CLOSE_FROM_M:
            closed_T.append(c[fill_in_space(P, -sgn)][:, ::-1])
            n_closed += 1
        else:
            left_inside += len(c)
    insideF = np.concatenate(closed_T).reshape(-1, 3) if closed_T else np.zeros((0, 3), np.int64)
    top_y = float(tV[np.unique(tF)][:, 1].max())
    keep, piece, frec = far_faces(sV, sF, layer, Pr[ch], top_y)
    fF, piece = sF[keep], piece[keep]
    used = np.unique(fF)
    new = np.full(len(sV), -1, np.int64)
    new[used] = np.arange(len(used)) + len(tV)
    V = np.vstack([tV, sV[used]])
    uv = np.vstack([np.asarray(tuv, np.float32), np.asarray(suv, np.float32)[used]])
    fF = new[fF]
    # the far side's borders, on its own welded vertices
    inv, first = weld(V[len(tV):])
    W = inv[fF - len(tV)]
    inner, holes, brec = far_borders(V[len(tV):][first].astype(np.float64), W, piece)
    first = first + len(tV)
    inner, holes = first[inner], [first[c] for c in holes]
    if len(brec["rings_left_out"]):
        fF = fF[~np.isin(piece, brec["rings_left_out"])]
    if turns(Pr) * turns(V[inner].astype(np.float64)) > 0:       # the far side faces the other way
        fF, inner, holes = fF[:, ::-1], inner[::-1], [c[::-1] for c in holes]
    closed_far = []                                              # an opening in the far surface (the slit at a step in depth): closed in
    for c in holes:                                              # the mast's view, without a new vertex, against the border's direction
        X = V[c].astype(np.float64)
        D = view_places(X)
        if np.ptp(D, axis=0).max() < 0.1:                        # the zenith, where the grid's rows end in one place
            k = np.arange(1, len(c) - 1)
            T = np.stack([0 * k, k, k + 1], axis=1)
        else:
            T = fill_in_space(D, 0.0, view_plan(X))
        closed_far.append(c[T][:, ::-1])
    Pi = V[inner].astype(np.float64)
    ci = chain_of(Pi, outer=False)
    farT, n_far_pock = pockets(inner, view_places(Pi), ci, float(np.sign(plan_area(Pi))), view_plan(Pi))
    farT = np.concatenate(closed_far + [farT])
    Z = zip_loops(rim[ch], inner[ci], Pr[ch], Pi[ci])
    fill = np.vstack([pockT, insideF])
    double, urec = second_sheets(fill, V.astype(np.float64), top, low, reach)
    S = np.vstack([Z, fill[~double]])
    P = V.astype(np.float64)
    L = np.max([np.linalg.norm(P[S[:, a]] - P[S[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    kind = np.r_[np.ones(len(Z), np.uint8), np.full(len(S) - len(Z), 4, np.uint8), np.full(len(farT), 3, np.uint8)]
    S = np.vstack([S, farT])
    n_sewn = len(S)
    V, uv, S, of = finer(V, uv, S, uv_of)
    F = np.vstack([tF, S, fF])
    part = np.r_[np.zeros(len(tF), np.uint8), kind[of], np.full(len(fF), 2, np.uint8)]
    rrec.update(chain_vertices=int(len(ch)), pockets=int(n_pock), pocket_triangles=int(len(pockT)), openings_closed=int(n_closed),
                opening_triangles=int(len(insideF)), **urec, open_edges_inside=int(rrec["open_edges_inside"] - sum(len(c) for c in inside) + left_inside))
    rec = {"version": VERSION, "rim": rrec, "far": dict(frec, **brec), "far_triangles_kept": int(len(fF)), "far_triangles_dropped": int(len(sF) - len(fF)),
           "far_inner_boundary_vertices": int(len(inner)), "far_pockets": int(n_far_pock), "sewn_triangles": int(len(Z)), "made_finer": [int(n_sewn), int(len(S))],
           "invented": {"from_m": INVENTED_FROM_M, "triangles": int((L > INVENTED_FROM_M).sum()),
                        "longest_edge_m": round(float(L.max()), 2), "median_edge_m": round(float(np.median(L)), 3)},
           "far_openings_closed": int(len(holes)), "triangles": int(len(F))}
    return {"V": V, "F": F.astype(np.uint32), "uv": uv, "part": part, "record": rec}


SKYLINE_TOL_DEG = 0.01           # a vertex this near the skyline is on it


def skyline_height(P: np.ndarray, skyline_deg: Sequence[Optional[float]], step_deg: float) -> np.ndarray:
    """Degrees above (+) or below (-) the skyline of points about the pivot.  ``skyline_deg[k]`` is the skyline's
    elevation over the azimuths [k, k + 1) x ``step_deg`` east of north; between the bins' middles it is read as a
    line.  Bins without a value take their neighbors'."""
    sk = np.array([np.nan if v is None else float(v) for v in skyline_deg], float)
    ok = np.isfinite(sk)
    if not ok.any():
        raise ValueError("the skyline has no value")
    mid = (np.arange(len(sk)) + 0.5) * float(step_deg)
    P = np.asarray(P, np.float64)
    az = np.degrees(azimuth(P)) % 360.0
    el = np.degrees(np.arctan2(P[..., 1], np.hypot(P[..., 0], P[..., 2])))
    return el - np.interp(az, mid[ok], sk[ok], period=360.0)


def over_unseen(V: np.ndarray, F: np.ndarray, skyline_deg: Sequence[Optional[float]], step_deg: float, unseen: Sequence[int] = ()) -> List[Optional[float]]:
    """The skyline table with its bins that no frame saw (``unseen``: their numbers) raised to the terrain's own top there: the line comes
    down to the top of the picture in them, and the ground may go on above it (Sol1154: a slope the cameras cut off)."""
    out = list(skyline_deg)
    if not len(unseen):
        return out
    P = np.asarray(V, np.float64)[np.unique(np.asarray(F, np.int64))]
    k = np.floor(np.degrees(azimuth(P)) % 360.0 / float(step_deg)).astype(np.int64) % len(out)
    top = np.full(len(out), -90.0)
    np.maximum.at(top, k, np.degrees(np.arctan2(P[:, 1], np.hypot(P[:, 0], P[:, 2]))))
    for i in unseen:
        out[i] = max(-90.0 if out[i] is None else float(out[i]), float(top[i]))
    return out


def land_faces(V: np.ndarray, F: np.ndarray, skyline_deg: Sequence[Optional[float]], step_deg: float,
               tol_deg: float = SKYLINE_TOL_DEG) -> np.ndarray:
    """A mask over the terrain's triangles: those not wholly above the skyline.  What stands above it was made up: over a near crest the
    mesh swells into the sky (0.5 to 3 deg at eleven stations), and behind one a sheet of it can hang there (Sol0286, 12 deg)."""
    d = skyline_height(np.asarray(V, np.float32), skyline_deg, step_deg)
    return ~(d[np.asarray(F, np.int64)] > tol_deg).all(axis=1)


def cut_at_skyline(V: np.ndarray, F: np.ndarray, uv: np.ndarray, part: np.ndarray, skyline_deg: Sequence[Optional[float]],
                   step_deg: float, tol_deg: float = SKYLINE_TOL_DEG) -> Dict[str, Any]:
    """The model cut along the skyline: every triangle outside the terrain part (``part`` != 0) that has a vertex
    above and a vertex below the line is split there, so no triangle runs from land into sky (such triangles drew
    land colors in strips up the sky: the vertical wrinkles).  The surface is the same; only its triangles change.

    A split edge gets ONE new vertex place, found on the edge itself where it meets the line, and every triangle on
    that edge is split at it - no vertex is left in the middle of a neighbor's edge.  The terrain part is never
    split, so its vertices count as land whatever the line says (their number above it is in the record).

    Returns {"V", "F", "uv", "part", "sky" (per triangle: wholly on or above the line), "record"}."""
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int64)
    uv = np.asarray(uv, np.float32)
    part = np.asarray(part)
    d = skyline_height(V, skyline_deg, step_deg)
    sgn = np.where(d > tol_deg, 1, np.where(d < -tol_deg, -1, 0)).astype(np.int8)
    tv = np.zeros(len(V), bool)
    tv[np.unique(F[part == 0])] = True
    terrain_above = int((tv & (sgn > 0)).sum())
    inv, _ = weld(V)
    tw = np.zeros(int(inv.max()) + 1, bool)
    tw[inv[tv]] = True
    # The terrain is land, and so are copies of its vertices.  One that stands above the line is where the land ends: it counts as ON the
    # line (1.2.1.dev14).  Until then it counted as below it, and an edge from it up into the sky was split "where it meets the line",
    # a place such an edge does not have: the new vertex fell on the sky's end, and land was drawn up to there (Sol0477: 217 triangles).
    sgn[tw[inv] & (sgn > 0)] = 0
    fs = sgn[F]
    cross = (part != 0) & (fs.max(axis=1) > 0) & (fs.min(axis=1) < 0)
    newV: List[np.ndarray] = []
    newuv: List[np.ndarray] = []
    made: Dict[Tuple[int, int], int] = {}
    place: Dict[Tuple[int, int], np.ndarray] = {}
    P64 = V.astype(np.float64)

    def on_edge(a: int, b: int) -> int:
        """The vertex where the edge a-b meets the line (a above or below, b on the other side)."""
        key = (a, b) if a < b else (b, a)
        if key in made:
            return made[key]
        wa, wb = int(inv[a]), int(inv[b])
        lo, hi = (a, b) if wa < wb else (b, a)                   # the same place whichever copies of the ends are used
        wkey = (min(wa, wb), max(wa, wb))
        if wkey not in place:
            A, B = P64[lo], P64[hi]
            fa = float(skyline_height(A[None], skyline_deg, step_deg)[0])
            t0, t1 = 0.0, 1.0
            for _ in range(40):
                tm = 0.5 * (t0 + t1)
                fm = float(skyline_height((A + tm * (B - A))[None], skyline_deg, step_deg)[0])
                if (fm > 0) == (fa > 0):
                    t0 = tm
                else:
                    t1 = tm
            place[wkey] = np.array([0.5 * (t0 + t1)])
        t = float(place[wkey][0])
        newV.append((P64[lo] + t * (P64[hi] - P64[lo])).astype(np.float32))
        newuv.append((uv[lo].astype(np.float64) + t * (uv[hi].astype(np.float64) - uv[lo])).astype(np.float32))
        made[key] = len(V) + len(newV) - 1
        return made[key]

    outF: List[Tuple[int, int, int]] = []
    outp: List[int] = []
    for k in np.flatnonzero(cross):
        v, s = [int(x) for x in F[k]], [int(x) for x in sgn[F[k]]]
        if 0 in s:                                               # one vertex on the line, the others either side
            i = s.index(0)
            v0, v1, v2 = v[i], v[(i + 1) % 3], v[(i + 2) % 3]
            q = on_edge(v1, v2)
            tris = [(v0, v1, q), (v0, q, v2)]
        else:                                                    # one vertex alone on its side
            i = [j for j in range(3) if s[j] != s[(j + 1) % 3] and s[j] != s[(j + 2) % 3]][0]
            v0, v1, v2 = v[i], v[(i + 1) % 3], v[(i + 2) % 3]
            q1, q2 = on_edge(v0, v1), on_edge(v0, v2)
            tris = [(v0, q1, q2), (q1, v1, v2), (q1, v2, q2)]
        outF += tris
        outp += [int(part[k])] * len(tris)
    keep = ~cross
    F2 = np.vstack([F[keep], np.asarray(outF, np.int64).reshape(-1, 3)])
    part2 = np.r_[part[keep], np.asarray(outp, part.dtype)]
    V2 = np.vstack([V, np.asarray(newV, np.float32).reshape(-1, 3)])
    uv2 = np.vstack([uv, np.asarray(newuv, np.float32).reshape(-1, 2)])
    s2 = np.r_[sgn, np.zeros(len(newV), np.int8)]
    sky = (part2 != 0) & (s2[F2].max(axis=1) > 0)
    rec = {"triangles_split": int(cross.sum()), "vertices_added": int(len(newV)), "sky_triangles": int(sky.sum()),
           "land_triangles_outside_terrain": int(((part2 != 0) & ~sky).sum()), "terrain_vertices_above_the_skyline": terrain_above,
           "tol_deg": float(tol_deg)}
    return {"V": V2, "F": F2.astype(np.uint32), "uv": uv2, "part": part2, "sky": sky, "record": rec}


def skyline_check(V: np.ndarray, F: np.ndarray, part: np.ndarray, sky: np.ndarray, skyline_deg: Sequence[Optional[float]],
                  step_deg: float, tol_deg: float = 5 * SKYLINE_TOL_DEG) -> Dict[str, Any]:
    """The two guards of the skyline, counted on the finished model (not trusted from the cut):

    * ``across_skyline``: triangles outside the terrain with a vertex above the line and a vertex below it (land
      colors drawn up into the sky, sky drawn down into the land);
    * ``land_above_skyline``: triangles counted as land (not ``sky``) with a vertex above the line, and
      ``sky_below_skyline``: triangles counted as sky with a vertex below it.

    A vertex of the terrain part, or a copy of one, counts as land.  ``ok``: all three are 0."""
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int64)
    part, sky = np.asarray(part), np.asarray(sky, bool)
    d = skyline_height(V, skyline_deg, step_deg)
    inv, _ = weld(V)
    tw = np.zeros(int(inv.max()) + 1, bool)
    tw[inv[np.unique(F[part == 0])]] = True
    d = np.where(tw[inv], np.minimum(d, 0.0), d)
    df = d[F]
    out = {"across_skyline": int(((part != 0) & (df.max(axis=1) > tol_deg) & (df.min(axis=1) < -tol_deg)).sum()),
           "land_above_skyline": int(((part != 0) & ~sky & (df.max(axis=1) > tol_deg)).sum()),
           "sky_below_skyline": int((sky & (df.min(axis=1) < -tol_deg)).sum()), "tol_deg": float(tol_deg)}
    out["ok"] = not (out["across_skyline"] or out["land_above_skyline"] or out["sky_below_skyline"])
    return out


LET_OPEN_CELLS = 3              # check(): a side of a fill is on the terrain when it is within this many cells of it on the plan ...
LET_OPEN_M = 1.5                # ... and this near to it in height
OVER_TERRAIN_M2 = 100.0          # check(): this much of the terrain (of about 5,000 m2) may have another surface on it: along the cracks between
#                                 its pieces the fill lies a hand's breadth over their edges (10 to 65 m2); the old shell lay on 1,200


def check(V: np.ndarray, F: np.ndarray, part: Optional[np.ndarray] = None, names: Sequence[str] = ()) -> Dict[str, Any]:
    """What would show as a black line or patch, counted on the finished model (welded by position), whatever the join says of itself:

    * ``open_edges``: edges with one triangle (an opening), with ``open_edges_outside_terrain`` those whose triangle is not the
      terrain's - the join and the far side must have none, but for sides that lie on the terrain, where a second sheet was left out
      (:func:`second_sheets`): there it is behind them;
    * ``over_terrain_m2``: how much of the ground plan where the terrain is has another surface above it, or less than 5 cm under it:
      the measured ground is hidden there, or there are two surfaces;
    * ``horizon_mesh``: a mesh named "horizon" among ``names`` - the old shell.

    ``ok``: no such edge, no more than OVER_TERRAIN_M2, no such mesh."""
    from scipy.ndimage import maximum_filter, minimum_filter
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int64)
    inv, first = weld(V)
    W = inv[F]
    good = (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])
    W = W[good]
    _, lab, cnt = np.unique(np.sort(_edges(W), axis=1), axis=0, return_inverse=True, return_counts=True)
    one = cnt[lab.ravel()] == 1
    out: Dict[str, Any] = {"open_edges": int(one.sum()), "edges_with_three_triangles": int((cnt > 2).sum())}
    if part is not None:
        part = np.asarray(part)[good]
        P = V[first].astype(np.float64)
        T, N = W[part == 0], W[part != 0]
        r = np.hypot(P[:, 0], P[:, 2])
        reach = float(r[np.unique(T)].max()) + 1.0 if len(T) else 1.0
        high = float(P[np.unique(T), 1].max()) + OVERHEAD_M if len(T) else -np.inf
        top, low = ground(P, T, reach)
        side, whose = _edges(W), np.tile(part, 3)
        gaps = int((one & np.isin(whose, (2, 3))).sum())
        for owner, cells in ((1, 1), (4, LET_OPEN_CELLS)):       # an open side of the strip or of a fill: its ends and its middle on the
            high_near, low_near = maximum_filter(top, 2 * cells + 1), minimum_filter(low, 2 * cells + 1)                    # terrain?
            k = np.flatnonzero(one & (whose == owner))
            A, B = P[side[k, 0]], P[side[k, 1]]
            fine = np.ones(len(k), bool)
            for X in (A, B, 0.5 * (A + B)):
                c = _where(X, reach, len(top))
                fine &= np.minimum(np.abs(X[:, 1] - high_near[c]), np.abs(X[:, 1] - low_near[c])) <= LET_OPEN_M
            gaps += int((~fine).sum())
        out["open_edges_outside_terrain"] = gaps
        X, _, _ = over(P, N[P[N, 1].min(axis=1) <= high], _inside(top), reach)
        i, j = _where(X, reach, len(top))
        k = (X[:, 1] > top[i, j] - 0.05) & (X[:, 1] <= high)
        hid = np.zeros(top.shape, bool)
        hid[i[k], j[k]] = True
        out["over_terrain_m2"] = round(float(hid.sum()) * CELL_M ** 2, 1)
        out["terrain_m2"] = round(float(np.isfinite(top).sum()) * CELL_M ** 2, 1)
    out["horizon_mesh"] = any(str(n).lower() == "horizon" for n in names)
    out["ok"] = bool(out.get("open_edges_outside_terrain", out["open_edges"]) == 0 and out.get("over_terrain_m2", 0.0) <= OVER_TERRAIN_M2
                     and not out["horizon_mesh"])
    return out
