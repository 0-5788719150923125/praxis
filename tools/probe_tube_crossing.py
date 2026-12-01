"""The crossing of next/figure_eight.md, taken literally. Pure numpy, seconds.

Two tubes of radius R cross at right angles. Lane A flows west to east (+x), lane
B flows south to north (+y), and z is up. A sample is one disc of a tube. A car
is one cell of a disc: in lane A it has a south-north slot and a height, in lane
B a west-east slot and a height. Height is the only axis the lanes share. Cars that occupy the
same point at the same time destroy each other, and a destroyed car meets nothing
further on.

Prints: the shape of the overlap, how much of one disc is in contact as it
travels through, and where on the disc the survivors are.
"""

import numpy as np


def shape(R=1.0, n=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-R, R, (n, 3))
    x, y, z = p.T
    both = (x**2 + z**2 <= R**2) & (y**2 + z**2 <= R**2)
    sphere = (p**2).sum(1) <= R**2
    cube = (2 * R) ** 3
    return both.mean() * cube, sphere.mean() * cube, cube


def contact_area(x0, R=1.0):
    """Area of the disc of lane A at position x0 that lies inside lane B."""
    h = np.sqrt(max(R**2 - x0**2, 0.0))
    return 2 * (h * abs(x0) + R**2 * np.arcsin(h / R))


def collide(p, R=12, length=160, seed=0):
    """Random cars at density p in both lanes; returns each lane's survivors."""
    rng = np.random.default_rng(seed)
    side = 2 * R + 1
    u = np.arange(-R, R + 1)
    disc = (u[:, None] ** 2 + u[None, :] ** 2) <= R**2  # [slot, height]
    a = (rng.random((length, side, side)) < p) & disc
    b = (rng.random((length, side, side)) < p) & disc
    a0, b0 = a.copy(), b.copy()
    X, Y, Z = np.meshgrid(u, u, u, indexing="ij")
    inside = (X**2 + Z**2 <= R**2) & (Y**2 + Z**2 <= R**2)
    X, Y, Z = X[inside], Y[inside], Z[inside]
    # Sample s of lane A sits at x = s - offset + t; the same for lane B along y.
    offset = length + R
    corner = np.zeros((2, 2))  # collisions by half: [A early/late, B early/late]
    where = np.zeros(4)  # collisions by quarter of lane A's way through
    room = np.array([((X >= lo) & (X < hi)).sum() for lo, hi in
                     [(-R, -R / 2), (-R / 2, 0), (0, R / 2), (R / 2, R + 1)]], float)
    for t in range(length + 2 * side):
        sa = X - t + offset - 1
        sb = Y - t + offset - 1
        ok = (sa >= 0) & (sa < length) & (sb >= 0) & (sb < length)
        if not ok.any():
            continue
        ia = (sa[ok], Y[ok] + R, Z[ok] + R)  # lane A: slot is y
        ib = (sb[ok], X[ok] + R, Z[ok] + R)  # lane B: slot is x
        hit = a[ia] & b[ib]
        a[ia] &= ~hit
        b[ib] &= ~hit
        steady = (sa[ok] > 2 * side) & (sa[ok] < length - 2 * side)
        xs = X[ok][hit & steady]
        where += np.histogram(xs, bins=[-R, -R / 2, 0, R / 2, R + 1])[0]
        ys = Y[ok][hit & steady]
        for i, xin in enumerate([xs < 0, xs >= 0]):
            for j, yin in enumerate([ys < 0, ys >= 0]):
                corner[i, j] += (xin & yin).sum()
    core = slice(2 * side, length - 2 * side)  # samples that met a full stream
    return (a0[core], a[core], b0[core], b[core], u, where / where.sum(),
            room / room.sum(), corner / corner.sum())


def annihilate(a, b, sigma, R=3.0):
    """Cars that sit at their own value. ``a`` and ``b`` are [W, K, 2]: W
    consecutive depth samples of each lane, oldest first, K cars per sample, each
    car a point (across, height) on its disc. The W samples span the crossing, so
    one sample is 2R / W of travel. A car is blurred by ``sigma``, which sets how
    near a miss still counts. Encounters are worked through in the order they
    happen; what a car loses in one is not there for the next.

    Returns what is left of every car (1 = untouched, 0 = destroyed) and, for
    each encounter, where along lane A it happened and how much was destroyed.
    """
    W, K, _ = a.shape
    step = 2 * R / W
    pos = (np.arange(W)[::-1] - (W - 1) / 2) * step  # oldest sample leads
    sa = np.repeat(pos, K)
    sb = np.repeat(pos, b.shape[1])
    A = a.reshape(-1, 2)
    B = b.reshape(-1, 2)
    da = B[None, :, 0] - sa[:, None]  # travel lane A needs to reach the B car
    db = A[:, None, 0] - sb[None, :]  # travel lane B needs to reach the A car
    when = (da + db) / 2
    miss2 = (da - db) ** 2 / 2 + (A[:, None, 1] - B[None, :, 1]) ** 2
    x = sa[:, None] + when
    y = sb[None, :] + when
    inside = (x**2 + A[:, None, 1] ** 2 <= R**2) & (y**2 + B[None, :, 1] ** 2 <= R**2)
    match = np.exp(-miss2 / (4 * sigma**2)) * inside
    ia, ib = np.nonzero(match > 1e-3)
    order = np.argsort(when[ia, ib])
    left_a = np.ones(len(A))
    left_b = np.ones(len(B))
    log = []
    for i, j in zip(ia[order], ib[order]):
        hit = match[i, j] * min(left_a[i], left_b[j])
        left_a[i] -= hit
        left_b[j] -= hit
        log.append((x[i, j], hit))
    return left_a.reshape(W, K), left_b.reshape(W, -1), np.array(log)


def cloud(rng, W, K, R=3.0):
    """K cars per sample, scattered over the disc of radius R."""
    r = R * np.sqrt(rng.random((W, K)))
    th = 2 * np.pi * rng.random((W, K))
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)


def value_cars(blur, W=3, K=128, R=3.0, seed=0):
    """``blur`` is the car's blur as a share of the typical gap between cars."""
    rng = np.random.default_rng(seed)
    gap = R * np.sqrt(np.pi) / (2 * np.sqrt(K))
    sigma = blur * gap
    a = cloud(rng, W, K, R)
    out = {}
    out["same"] = annihilate(a, a.copy(), sigma, R)[0].mean()
    b = a[:, rng.permutation(K)]
    out["shuffled"] = annihilate(a, b, sigma, R)[0].mean()
    out["subtraction"] = np.linalg.norm(a - b) / np.linalg.norm(a)
    out["unrelated"] = annihilate(a, cloud(rng, W, K, R), sigma, R)[0].mean()
    extra = 16
    left = annihilate(a, a[:, : K - extra], sigma, R)[0]
    out["shared"] = left[:, : K - extra].mean()
    out["new"] = left[:, K - extra:].mean()
    out["out of step"] = annihilate(a, np.roll(a, 1, axis=0), sigma, R)[0].mean()
    nudged = a + rng.normal(0, 0.1 * gap, a.shape)
    out["nudged"] = annihilate(a, nudged, sigma, R)[0].mean()
    return out


if __name__ == "__main__":
    both, sphere, cube = shape()
    print("Shape of the overlap, for radius 1:")
    print(f"   sphere {sphere:.3f}   overlap {both:.3f} (exact 16/3 = 5.333)   cube {cube:.3f}")

    print("\nShare of one disc in contact as it travels through (0 = center):")
    xs = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
    print("   position " + " ".join(f"{x:+.2f}" for x in xs))
    print("   contact  " + " ".join(f"{contact_area(x) / np.pi:5.2f}" for x in xs))

    print("\nSurvivors on a disc of lane A (lane B flows south to north across it).")
    print("Rows: height on the disc. Columns: lane A's south-north slot, which is the\n      direction lane B travels.")
    for p in [0.05, 0.2]:
        a0, a, b0, b, u, where, room, corner = collide(p)
        R = u.max()
        cols = [(-R, -R // 2), (-R // 2, 0), (0, R // 2), (R // 2, R)]
        names = ["south", "", "", "north"]
        rows = [("top", 2 * R // 3, R), ("upper", R // 3, 2 * R // 3),
                ("middle", -R // 3, R // 3), ("lower", -2 * R // 3, -R // 3),
                ("bottom", -R, -2 * R // 3)]
        print(f"   density {p}: collisions by quarter of the way through, entry to exit: "
              + " ".join(f"{x:.2f}" for x in where)
              + "   (room available: " + " ".join(f"{x:.2f}" for x in room) + ")")
        print(f"   density {p}: collisions by corner (each holds 0.25 of the room):"
              f" both lanes entering {corner[0, 0]:.2f}, A entering B leaving {corner[0, 1]:.2f},"
              f" A leaving B entering {corner[1, 0]:.2f}, both leaving {corner[1, 1]:.2f}")
        print(f"   density {p}: share of cars that survive"
              f" (overall {a.sum() / a0.sum():.2f})")
        print("               " + "".join(f"{n:>10}" for n in names))
        for label, lo, hi in rows:
            zsel = (u >= lo) & (u <= hi)
            out = []
            for clo, chi in cols:
                usel = (u >= clo) & (u <= chi)
                start = a0[:, usel][:, :, zsel].sum()
                left = a[:, usel][:, :, zsel].sum()
                out.append(left / max(start, 1))
            print(f"   {label:<11} " + "".join(f"{x:>10.2f}" for x in out))

    print("\nCars that sit at their own value: share of lane A left after the crossing.")
    print("Blur is how fuzzy a car is, as a share of the typical gap between cars.")
    keys = ["same", "shuffled", "unrelated", "shared", "new", "out of step", "nudged"]
    print("   blur   " + "".join(f"{k:>13}" for k in keys))
    for blur in [1.0, 0.5, 0.25, 0.1, 0.03]:
        r = value_cars(blur)
        print(f"   {blur:<6} " + "".join(f"{r[k]:>13.2f}" for k in keys))
    print(f"   plain subtraction sees the shuffled cloud as a change of {r['subtraction']:.2f}")
    print("   same: both lanes hold one cloud. shuffled: same cloud, features reordered.")
    print("   shared/new: lane A is lane B plus 16 cars per sample; the two groups apart.")
    print("   out of step: same cloud one depth sample late. nudged: every car moved by")
    print("   a tenth of the typical gap.")
