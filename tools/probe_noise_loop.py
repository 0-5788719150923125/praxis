"""Three toys for next/figure_eight.md. Pure numpy, CPU, seconds.

C. (see ``crossing``) A loop that removes its overlap with its own earlier laps,
   against the same loop without that step.

A. A random recurrent net h' = tanh(g J h + sigma * xi). Largest Lyapunov
   exponent against the injected noise level. Positive = unstable (chaotic),
   negative = two copies fed the same noise converge to one trajectory.

B. A normalized loop holding one stored direction u with gain g:
   h' = normalize(W h + sigma * xi), W = g u u^T + (I - u u^T).
   Start from pure noise. Overlap with u at equilibrium against the closed form
   a*^2 = 1 - sigma^2 / (g^2 - 1), and zero below the threshold.
"""

import numpy as np


def lyapunov(g, sigma, d=400, steps=3000, burn=300, seed=0):
    rng = np.random.default_rng(seed)
    J = rng.normal(0, 1 / np.sqrt(d), (d, d))
    h = rng.normal(0, 1, d)
    v = rng.normal(0, 1, d)
    v /= np.linalg.norm(v)
    total = 0.0
    for t in range(steps):
        h = np.tanh(g * J @ h + sigma * rng.normal(0, 1, d))
        v = (1 - h**2) * (g * J @ v)
        n = np.linalg.norm(v)
        v /= n
        if t >= burn:
            total += np.log(n)
    return total / (steps - burn)


def twin_distance(g, sigma, d=400, steps=600, seed=0):
    """Two different starts, the same noise. Final distance per unit."""
    rng = np.random.default_rng(seed)
    J = rng.normal(0, 1 / np.sqrt(d), (d, d))
    a = rng.normal(0, 1, d)
    b = rng.normal(0, 1, d)
    for _ in range(steps):
        xi = sigma * rng.normal(0, 1, d)
        a = np.tanh(g * J @ a + xi)
        b = np.tanh(g * J @ b + xi)
    return np.linalg.norm(a - b) / np.sqrt(d)


def overlap(g, sigma, d=2000, steps=400, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.normal(0, 1, d)
    u /= np.linalg.norm(u)
    h = rng.normal(0, 1, d)
    h /= np.linalg.norm(h)
    tail = []
    for t in range(steps):
        wh = h + (g - 1) * (u @ h) * u
        h = wh + sigma * rng.normal(0, 1 / np.sqrt(d), d)
        h /= np.linalg.norm(h)
        if t >= steps - 100:
            tail.append(abs(u @ h))
    return float(np.mean(tail))


def crossing(mode, sigma, d=1000, laps=40, seed=0):
    """Toy C. Five stored directions with different gains. Each lap applies the
    weights and adds noise. At the crossing the new state meets earlier laps and
    whatever they share is removed (mode "prev2": the last two laps, "all": every
    earlier lap, "plain": no crossing). Returns, per stored direction, how much
    of it lies in the span of the first n lap states, the size of what survived
    each crossing, and the lap at which nothing survived (None if never).
    """
    rng = np.random.default_rng(seed)
    gains = np.array([3.0, 2.5, 2.0, 1.6, 1.3])
    U, _ = np.linalg.qr(rng.normal(0, 1, (d, len(gains))))
    h = rng.normal(0, 1, d)
    h /= np.linalg.norm(h)
    H = [h]
    survived = []
    ended = None
    for n in range(laps):
        w = h + U @ ((gains - 1) * (U.T @ h))
        w = w + sigma * rng.normal(0, 1 / np.sqrt(d), d)
        if mode != "plain":
            past = H[-2:] if mode == "prev2" else H
            for _ in range(2):  # twice, for numerical orthogonality
                for p in past:
                    w = w - (w @ p) * p
        norm = np.linalg.norm(w)
        survived.append(norm)
        if norm < 1e-8:
            ended = n + 1
            break
        h = w / norm
        H.append(h)
    capture = {}
    for n in (3, 6, 10, 20, 40):
        Q, _ = np.linalg.qr(np.stack(H[:n], axis=1))
        capture[n] = np.linalg.norm(Q.T @ U, axis=0)
    last = np.abs(U.T @ H[-1])
    return capture, survived, ended, last


if __name__ == "__main__":
    print("C. Five stored directions (gains 3.0 2.5 2.0 1.6 1.3), 1000 dims")
    for sigma in [0.0, 0.2, 0.5]:
        for mode in ["plain", "prev2", "all"]:
            capture, survived, ended, last = crossing(mode, sigma)
            print(f"   noise {sigma}  crossing={mode:<6} nothing survived at lap: {ended}")
            for n in (6, 10, 20, 40):
                if n in capture and n <= len(survived) + 1:
                    row = " ".join(f"{x:.2f}" for x in capture[n])
                    print(f"      span of first {n:>2} laps holds each direction: {row}")
            print("      last state alone holds:                 " + " ".join(f"{x:.2f}" for x in last))
            head = " ".join(f"{x:.2f}" for x in survived[:12])
            print(f"      size of what survived, laps 1-12: {head}")
    print()

    print("A. Largest Lyapunov exponent of h' = tanh(g J h + sigma xi)")
    sigmas = [0.0, 0.1, 0.3, 0.6, 1.0, 1.5, 2.5]
    print("   g    " + "".join(f"s={s:<6}" for s in sigmas))
    for g in [0.8, 1.5, 2.5]:
        row = [lyapunov(g, s) for s in sigmas]
        print(f"   {g:<4} " + "".join(f"{x:+.3f}  " for x in row))
    print("   twin distance after 600 steps (two starts, same noise)")
    for g in [1.5, 2.5]:
        row = [twin_distance(g, s) for s in sigmas]
        print(f"   {g:<4} " + "".join(f"{x:.4f}  " for x in row))

    print()
    print("B. Overlap with the stored direction, started from noise")
    print("   g     sigma  measured  closed-form")
    for g in [1.2, 1.5, 2.0]:
        for s in [0.0, 0.3, 0.6, 1.0, 1.5]:
            pred2 = 1 - s**2 / (g**2 - 1)
            pred = np.sqrt(pred2) if pred2 > 0 else 0.0
            print(f"   {g:<5} {s:<6} {overlap(g, s):.3f}     {pred:.3f}")
