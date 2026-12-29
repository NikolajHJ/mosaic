"""links.py   Stitching frozen models of any kind by calculation. Every set of pairs gives one link between two spaces, calculated once and for itself. Links that share a space join into one, so any two
spaces can be compared, also those that nobody paired, and a new space needs nothing but its own pairs with any one that is there.

    web = Web(speech=X, english=H, scans=Z)                 all items there are of each space, paired or not; several descriptions of one side (encoders, layers): a list of tables
    web.pair("speech", "english", i, j, thing)              X[i[k]] belongs to H[j[k]]; thing, if it is known: pairs that show the same thing share a number (those that share an item belong together anyway)
    web.pair("scans", "english", i2, j2)
    S = nearest(web.score("speech", "scans", new_x, new_z)) how well every new x goes with every new z

A link scores two items as    log p(x, y) / p(x) p(y)  =  x'My - x'Nx x / 2 - y'Ny y / 2,    which is right for a bell-shaped world and a score for any other. Its directions come from canonical
correlation with a ridge on each side, and a direction along which left-out pairs correlate by r counts r / (1 - r^2) in M and r^2 / (1 - r^2) in Nx and Ny. A ridge depends on how loud every number is:
three measures are tried on each side, with five ridges, and all these forms are added with the weights, none negative, under which left-out partners surprise least (the InfoNCE loss): one convex problem.
No network is trained."""
import functools
import math
import os
import sys
import numpy as np, torch
from scipy.optimize import isotonic_regression, minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

__name__ = "links102"
DEV = os.environ.get("LINKS102_DEV") or ("cpu" if sys.platform == "win32" else ("cuda" if torch.cuda.is_available() else "cpu"))
FOLDS, AXES, JUDGES, HEARD, BLOCK = 5, 4096, 256, 2048, 8192     # parts of the pairs; own axes at most; pairs of a part that judge, and as many strangers; things that say how loud a number is; rows at a time
KEPT = (0.95, 0.75, 0.45, 0.15, 0.03)                            # smoothing: how many directions stay, as a share of those that the smaller side has
TOLD = (1.0, 1e1, 1e2, 1e3, 1e4)                                 # smoothing when one side foretells the other, in units of the mean variance
MEASURES = "own", "one", "part"                                  # how loud a number is, see Link.loud
JOINT = 0.3                                                      # a shared item lies in a bell of variance 1 / JOINT
several = lambda tables: [tables] if torch.is_tensor(tables) else list(tables)


class Space:
    """One side: its tables side by side, each centered and brought to one size. Its own axes, in which the known items have variance 1, are those of all items there are, paired or not."""

    def __init__(self, tables):
        tables = several(tables)
        some = [t[::1 + len(t) // 100000].to(DEV).double() for t in tables]
        self.size, self.mean = [t.var(0).sum().sqrt() for t in some], 0.0
        assert all(torch.isfinite(s) and s > 0 for s in self.size), "a table holds numbers that are not finite, or the same row everywhere"
        Z = self.rows(some)
        self.mean = Z.mean(0)
        Z = Z - self.mean
        few = len(Z) < Z.shape[1]                                                            # fewer items than numbers: the same axes from the products of the items with each other
        e, V = torch.linalg.eigh((Z @ Z.T if few else Z.T @ Z) / len(Z))
        k = min(AXES, int((e > 1e-9 * e[-1]).sum()))
        self.e, V = e[-k:].flip(0), V[:, -k:].flip(1)
        V = torch.nn.functional.normalize(Z.T @ V, dim=0) if few else V
        self.axes, self.numbers = V / self.e.sqrt(), V * self.e.sqrt()                       # an item's places are its numbers @ axes, and its numbers its places @ numbers'
        self.even = Z.square().mean(0).clamp_min(1e-9 * Z.square().mean()) ** -0.5           # as loud as this, every number has variance 1
        at = np.cumsum([0] + [t.shape[1] for t in tables])
        self.parts = [slice(None)] + [slice(a, b) for a, b in zip(at, at[1:])] * (len(tables) > 1)      # all tables together, and each alone
        self.open = few and k < AXES                                                         # then a new item does not lie in the span of the known ones
        self.own = torch.cat([(self.rows([t[r] for t in tables]) @ self.axes).float() for r in torch.arange(len(tables[0])).split(BLOCK)])

    def rows(self, tables):
        assert len(tables) == len(self.size), f"this space has {len(self.size)} tables, not {len(tables)}"
        return torch.cat([t.to(DEV).double() / s for t, s in zip(tables, self.size)], 1) - self.mean

    def __call__(self, tables):
        tables = several(tables)
        return torch.cat([self.rows([t[r] for t in tables]).float() for r in torch.arange(len(tables[0])).split(BLOCK)])

    def places(self, w, c):
        """numbers x own axes: where a new item lies among the known ones, to a measure in which the numbers c are as loud as w and the others silent."""
        if not self.open:
            return self.axes.float()
        T, out = w[:, None] * self.numbers[c] / self.e.sqrt(), torch.zeros_like(self.axes)
        t, R = torch.linalg.eigh(T.T @ T)
        t, R = t[t > 1e-9 * t[-1]], R[:, t > 1e-9 * t[-1]]
        out[c] = w[:, None] * (T @ (R / t) @ (R.T / self.e.sqrt()))
        return out.float()


class Form:
    """x'My - x'Nx x / 2 - y'Ny y / 2 with M = A C B', Nx = A Cx A' and Ny = B Cy B'. A and B hold directions, for known items by their places; new holds the same ones for new items, by their numbers."""

    def __init__(self, A, B, C, Cx, Cy, new=None):
        self.A, self.B, self.C, self.Cx, self.Cy, self.new = A, B, C, Cx, Cy, new

    def outside(self):
        return Form(*self.new, self.C, self.Cx, self.Cy)

    def score(self, x, y):
        p, q = x @ self.A, y @ self.B
        return p @ self.C @ q.T - ((p @ self.Cx) * p).sum(1)[:, None] / 2 - ((q @ self.Cy) * q).sum(1) / 2

    def turned(self):
        return Form(self.B, self.A, self.C.T, self.Cy, self.Cx, self.new and self.new[::-1])


def keeping(v, many):
    """The ridge that leaves this many directions. A direction of variance v counts v / (v + ridge)."""
    v, lo, hi = v.double().cpu().numpy(), 1e-9, 1e9
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if (v / (v + mid)).sum() > many else (lo, mid)
    return (lo * hi) ** 0.5


class Link:
    """What the pairs i, j of two spaces show. left: of every part one pair of every thing in it (n of them), then strangers on either side. forms: one without each part, and one from all pairs. knows: how surely
    it knows anything."""

    def __init__(self, X, Y, i, j, thing=None, right=None, more=None, measures=MEASURES):
        gen, i, j = torch.Generator().manual_seed(0), torch.as_tensor(i).cpu(), torch.as_tensor(j).cpu()
        self.label = thing = together(i, j, thing)
        things = int(thing.max()) + 1
        assert things >= FOLDS, f"a link needs pairs of at least {FOLDS} things"
        fold, right = (torch.randperm(things, generator=gen) % FOLDS)[thing], torch.ones(len(i)) if right is None else right
        count = right / torch.bincount(thing)[thing]                                         # every thing counts once
        self.X, self.Y, self.i, self.j, self.fold, self.right, self.left, self.wrong = X, Y, i, j, fold, right, [], 0.0
        order = torch.randperm(len(i), generator=gen)
        once = order[torch.full((things,), len(i)).scatter_reduce(0, thing[order], torch.arange(len(i)), "amin")]
        once = once[(torch.rand(len(i), generator=gen) < right)[once]]
        for f in range(FOLDS):
            r, ends = once[fold[once] == f], []
            r = r[torch.randperm(len(r), generator=gen)[:JUDGES]]
            for V, k in ((X.own, i), (Y.own, j)):
                far = torch.nonzero(torch.bincount(k[fold == f], minlength=len(V)) == 0).squeeze(1)
                ends.append(torch.cat([V[k[r]], V[far[torch.randperm(len(far), generator=gen)[:JUDGES]]]]))
            self.left.append((len(r), *ends))
        assert all(n for n, *_ in self.left), "too few pairs that are likely right"
        pairs = [paired(X.own, Y.own, i[r], j[r], count[r]) for r in (torch.nonzero(fold == f).squeeze(1) for f in range(FOLDS))]
        more = more or [(X.own[:0].double(), Y.own[:0].double())] * (FOLDS + 1)              # what else every form may learn from (options.py)
        rest = lambda f, side: torch.cat([p[side] for g, p in enumerate(pairs) if g != f] + [more[f][side]])
        show = torch.randperm(things, generator=gen)[:HEARD]                                 # things that say how loud a number is: the mean of all items that show the thing
        seat, part = torch.full((things,), -1), torch.zeros(things, dtype=torch.long)
        seat[show], part[thing] = torch.arange(len(show)), fold
        r = torch.nonzero(seat[thing] >= 0).squeeze(1)
        much = torch.zeros(len(show), dtype=torch.float64).index_add_(0, seat[thing[r]], count[r].double()).clamp_min(1e-12).sqrt()
        means = [torch.zeros(len(show), V.shape[1], dtype=torch.float64, device=DEV).index_add_(0, seat[thing[r]].to(DEV), V[k[r]].double() * (count[r].double() / much[seat[thing[r]]]).to(DEV)[:, None])
                 for V, k in ((X.own, i), (Y.own, j))]

        @functools.lru_cache(None)
        def told(f, side, ear):
            """How well the description ear of the other side tells every number of this side: the correlation with a ridge prediction for things that had no hand in it, each left out once. Without part f."""
            S, O, t = (X, Y)[side], (X, Y)[1 - side], part[show] != f
            Z, B = (v - v.mean(0) for v in (means[side][t] @ (S.even[:, None] * S.numbers).T, means[1 - side][t] @ (O.even[:, None] * O.numbers)[O.parts[ear]].T))
            e, U = torch.linalg.eigh(B @ B.T)
            e, U, best = e[e > 1e-9 * e[-1]], U[:, e > 1e-9 * e[-1]], None
            for ridge in TOLD:
                kept = e / (e + ridge * e.sum() / B.shape[1])
                own = (U.square() @ kept)[:, None] + 1 / len(B)                              # its say in what is foretold for it, by way of the regression and of the mean
                P = ((U * kept) @ (U.T @ Z) - own * Z) / (1 - own)                           # what the others say of each
                r = ((P * Z).sum(0) / (P.norm(dim=0) * Z.norm(dim=0)).clamp_min(1e-300)).clamp_min(1e-6)
                best = r if best is None or r.square().sum() > best.square().sum() else best
            return best + 1e-3 * best.max()

        def loud(f, side, table, ear, kind):
            """How loud the numbers of a table are in a measure. own: as they are. one: every number at variance 1. part: each as loud as the part of it that the other side can tell."""
            S = (X, Y)[side]
            return {"own": torch.ones_like, "one": lambda even: even, "part": lambda even: told(f, side, ear)}[kind](S.even)[S.parts[table]], S.parts[table]

        @functools.lru_cache(6 * (FOLDS + 1))
        def principal(f, side, k):
            """Principal axes of the pairs without part f in the measure k, and their variances, the longest 1. In double precision: beside the longest direction the smallest ridge is tiny."""
            w, c = loud(f, side, *k)
            T = (w[:, None] * (X, Y)[side].numbers[c]).T
            T = torch.linalg.qr(T.T, mode="r")[1].T if T.shape[1] > len(T) and len(i) > len(T) else T      # a smaller root of the same measure, where that saves work
            F = rest(f, side) @ T
            few = len(F) < F.shape[1]
            e, V = torch.linalg.eigh(F @ F.T if few else F.T @ F)
            keep = e > 1e-9 * e[-1]
            return (T @ (F.T @ (V[:, keep] / e[keep].sqrt()) if few else V[:, keep])).float(), (e[keep] / e[-1]).float()

        @functools.lru_cache(2 * FOLDS)
        def directions(f, one, two, share):
            """Canonical correlation with a ridge on each side that keeps this share of the directions: those of either side that go together, strongest first."""
            (A, a), (B, b) = principal(f, 0, one), principal(f, 1, two)
            a, b = ((v + keeping(v, share * min(len(a), len(b)))) ** -0.5 for v in (a, b))
            K = a[:, None] * ((rest(f, 0).float() @ A).T @ (rest(f, 1).float() @ B)) * b
            small = K.T if len(K) > K.shape[1] else K
            e, U = torch.linalg.eigh(small @ small.T)
            U = U[:, e > 1e-7 * e[-1]].flip(1)
            U, V = (small.T @ U, U) if small is not K else (U, small.T @ U)
            P, Q = A @ (a[:, None] * U), B @ (b[:, None] * V)
            return P / P.norm(dim=0), Q / Q.norm(dim=0)

        @functools.lru_cache(None)
        def shown(*form):
            """What the left-out pairs of every part show along the directions that were found without them."""
            found = [directions(f, *form) for f in range(FOLDS)]
            d = min(P.shape[1] for P, _ in found)
            along = [(x.float() @ P[:, :d], y.float() @ Q[:, :d]) for (P, Q), (x, y) in zip(found, pairs)]
            return [torch.stack([(p * q).sum(0), (p * p).sum(0), (q * q).sum(0)]) for p, q in along]

        def ready(f, *form):
            """Directions with their strengths: the correlations of left-out pairs, made to fall from one direction to the next. Part f made neither: it only helped to find the directions along which each other
            part was measured."""
            xy, xx, yy = sum(s for g, s in enumerate(shown(*form)) if g != f).double()
            r = torch.from_numpy(isotonic_regression((xy / (xx * yy).sqrt()).cpu().numpy(), increasing=False).x.copy()).to(DEV).clamp(0, 0.9999)
            P, Q = directions(f, *form)
            d = min(P.shape[1], len(r))
            return P[:, :d], Q[:, :d], (r / (1 - r * r))[:d].float(), (r * r / (1 - r * r))[:d].float()

        def says(*form):
            """What this form says of the left-out pairs of every part, asked from both sides."""
            tables = []
            for f, (n, x, y) in enumerate(self.left):
                P, Q, m, u = ready(f, *form)
                p, q = x @ P, y @ Q
                a, b = (p * p) @ u / 2, (q * q) @ u / 2
                tables += [(p[:n] * m) @ q.T - a[:n, None] - b, ((p * m) @ q[:n].T - a[:, None] - b[:n]).T]
            return even(tables)

        ear = lambda kind, other: other if kind == "part" else 0
        kinds = [(p, q, k, h) for p in range(len(X.parts)) for q in range(len(Y.parts)) if not p or not q for k in measures for h in measures]      # a table of one side alone only with everything of the other
        some, w, self.loss = add_up({t: says(*t) for t in (((p, ear(k, q), k), (q, ear(h, p), h), share) for p, q, k, h in kinds for share in KEPT)})
        self.sure = float(sum(w))                                                            # 0 if left-out pairs are told nothing: then any form will do
        used = [(v / self.sure, t) for v, t in zip(w, some) if v >= 1e-3 * max(w)] if self.sure else [(1.0, some[0])]
        self.best, self.forms = [(round(float(v), 2), *t) for v, t in used if v > 0.05], []
        for f in range(FOLDS + 1):
            P, Q, m, u = zip(*[ready(f, *t) for _, t in used])
            v = torch.cat([torch.full((len(k),), float(s), device=DEV) for (s, _), k in zip(used, m)])
            m, u = torch.diag(torch.cat(m) * v), torch.diag(torch.cat(u) * v)
            new = f == FOLDS and tuple(torch.cat([S.places(*loud(f, side, *t[side])) @ D for (_, t), D in zip(used, E)], 1) for side, (S, E) in enumerate(((X, P), (Y, Q))))
            self.forms.append(Form(torch.cat(P, 1), torch.cat(Q, 1), m, u, u, new or None))
        self.knows = gain(self.forms, self.left, self.sure)
        for f in (principal, directions, shown, told):                                       # their tables are large, and nobody asks again
            f.cache_clear()


class Web:
    def __init__(self, **spaces):
        self.spaces, self.links = {k: v if isinstance(v, Space) else Space(v) for k, v in spaces.items()}, {}

    def pair(self, a, b, i, j, thing=None, *, right=None):
        self.links.pop((b, a), None)                                                         # what was said of these two spaces before is replaced: give all pairs at once
        self.links[a, b] = Link(self.spaces[a], self.spaces[b], i, j, thing, right)
        return self.links[a, b]

    def link(self, a, b):
        return self.links[a, b] if (a, b) in self.links else self.links[b, a]

    def end(self, a, b):
        """The link of a and b, with b last."""
        return self.links[a, b].forms[-1] if (a, b) in self.links else self.links[b, a].forms[-1].turned()

    def form(self, a, b):
        """What the links say of a and b together: their own link and the ways through every space that both are linked with, or else all shortest chains. The way whose least sure link knows most surely speaks at
        full volume, every other in proportion. Longer chains are joined link by link, once from either end, and both results count half."""
        linked = {k: sorted({d for e in self.links for d in e if k in e and d != k}) for k in self.spaces}
        ways, open_ = [(a, b)] * (b in linked[a]) + [(a, h, b) for h in linked[a] if h in linked[b]], [(a,)]
        while not ways:
            open_ = [(*w, d) for w in open_ for d in linked[w[-1]] if d not in w]
            assert open_, f"nothing leads from {a} to {b}"
            ways = [w for w in open_ if w[-1] == b]
        sure, parts = {w: max(1e-9, min(self.link(p, q).knows for p, q in zip(w, w[1:]))) for w in ways}, []
        for w in sorted(ways, key=sure.get, reverse=True):
            links = [self.end(p, q) for p, q in zip(w, w[1:])]
            forms = [functools.reduce(joined, links)]
            if len(w) > 3:
                forms.append(functools.reduce(joined, [l.turned() for l in links[::-1]]).turned())
            parts += [(sure[w] / max(sure.values()) / len(forms), f) for f in forms]
        return added(parts).outside()

    def score(self, a, b, x, y):
        """How well every new x goes with every new y."""
        return self.form(a, b).score(self.spaces[a](x), self.spaces[b](y))


def added(parts):
    """The weighted sum of some forms: [(weight, form), ...]."""
    side, both = lambda sides: torch.cat(list(sides), 1), lambda name: torch.block_diag(*(w * getattr(f, name) for w, f in parts))
    return Form(side(f.A for _, f in parts), side(f.B for _, f in parts), both("C"), both("Cx"), both("Cy"), all(f.new for _, f in parts) and tuple(map(side, zip(*(f.new for _, f in parts)))))


def joined(one, two):
    """The links a - h and h - b as one link of a and b: the log of the mean of exp(both scores) over all places where h may lie, a bell of variance 1 / JOINT, less the same with the first link alone and with the
    second alone."""
    a, b, wide = one.C.double() @ one.B.T.double(), two.C.T.double() @ two.A.T.double(), JOINT * torch.eye(len(one.B), device=DEV, dtype=torch.float64)
    N1, N2 = (P.double() @ C.double() @ P.T.double() for P, C in ((one.B, one.Cy), (two.A, two.Cx)))
    both, first, second = (torch.linalg.inv(wide + N) for N in (N1 + N2, N1, N2))
    return Form(one.A, two.B, (a @ both @ b.T).float(), (a @ (first - both) @ a.T).float(), (b @ (second - both) @ b.T).float(), one.new and two.new and (one.new[0], two.new[1]))


def paired(X, Y, i, j, share):
    """The pairs, each with the root of its share. If there are more than numbers, as many rows that hold the same sums of products."""
    rows, d = torch.empty(0, X.shape[1] + Y.shape[1], dtype=torch.float64, device=DEV), X.shape[1]
    for r in torch.arange(len(i)).split(BLOCK):
        rows = torch.cat([rows, torch.cat([X[i[r]], Y[j[r]]], 1).double() * share[r].double().to(DEV)[:, None].sqrt()])
        if len(rows) > rows.shape[1]:
            rows = torch.linalg.qr(rows, mode="r")[1]
    return rows[:, :d], rows[:, d:]


def together(i, j, thing=None):
    """Which pairs show the same thing: those that share an item or a named thing, directly or through others. Else a pair could be learned from and left out at once."""
    n, names = len(i), [torch.unique(torch.as_tensor(k).cpu(), return_inverse=True)[1] for k in (i, j) + (() if thing is None else (thing,))]
    seat = np.concatenate([np.asarray(k) + at for k, at in zip(names, np.cumsum([n] + [int(k.max()) + 1 for k in names]))])
    size = int(seat.max()) + 1
    groups = torch.from_numpy(connected_components(coo_matrix((np.ones(len(seat)), (np.tile(np.arange(n), len(names)), seat)), (size, size)), directed=False)[1][:n]).long()
    name = torch.arange(n) if thing is None else names[-1]
    return torch.unique(torch.full((int(groups.max()) + 1,), n).scatter_reduce(0, groups, name, "amin")[groups], return_inverse=True)[1]


def even(tables):
    rows, columns = min(len(T) for T in tables), min(T.shape[1] for T in tables)
    return torch.stack([T[:rows, :columns] for T in tables])


def add_up(tried):
    """The weights, none negative, for all these forms under which left-out partners surprise least (the InfoNCE loss): one convex problem. Their sum costs what a single pair in all may say, so it stays finite
    where every partner is found."""
    T = torch.stack(list(tried.values()))                                                    # forms x parts x things x things
    flat, own, many = T.flatten(1), T.diagonal(dim1=2, dim2=3).sum((1, 2)).double().cpu().numpy(), T.shape[1] * T.shape[2]

    def ask(w):
        S = torch.tensordot(torch.tensor(w, dtype=T.dtype, device=DEV), T, 1)
        slope = (flat @ torch.softmax(S, 2).flatten()).double().cpu().numpy()
        return float((torch.logsumexp(S, 2) - S.diagonal(dim1=1, dim2=2)).double().mean()) + sum(w) / many, (slope - own + 1) / many
    w = minimize(ask, np.full(len(T), 0.3 / len(T)), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(T), options={"maxiter": 300}).x
    return list(tried), w, ask(w)[0] - sum(w) / many


def gain(forms, left, w):
    """What left-out pairs gain over chance, asked from both sides, in standard errors. w: the sum that the weights of the forms had, the factor under which left-out partners surprise least."""
    if not w:
        return 0.0
    tables = [(f.score(x[:n], y), f.score(x, y[:n]).T) for f, (n, x, y) in zip(forms, left)]
    each = torch.cat([sum(math.log(t.shape[1]) + w * t.diagonal() - torch.logsumexp(w * t, 1) for t in two).double() / 2 for two in tables])
    return float(each.mean() / (each.std() / len(each) ** 0.5).clamp_min(1e-12))


def nearest(S, k=10):
    """Every score less the mean of the k best of its row and of its column: no item is near to everything."""
    rows, columns = (S.topk(min(k, S.shape[d]), d).values.mean(d, keepdim=True) for d in (1, 0))
    return S - (rows + columns) / 2
