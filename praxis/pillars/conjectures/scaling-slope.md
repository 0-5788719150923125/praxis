---
# The central conjecture, restated as a one-liner for the collected list. The
# comparison is against ordinary distributed codes, which trained networks
# already hold in part, and never against a strictly local code.
tag: Linear local codes, logarithmic composition
order: 10
cite: [kaplan2020, bengio2013, elhage2022]
---

A local code, one unit per pattern, costs resources linearly in $N$ patterns,
while a distributed code that composes them by interference costs only $\log N$.
These are the two ends of a scale, and ordinary networks already sit between
them, holding more features than they have units. That $K$ coefficients on an
orthonormal basis address exponentially many separated configurations is proved,
and proved for any distributed code, harmonic or otherwise, so it separates
nothing by itself. The conjecture is about where training lands: that a fixed
harmonic basis leaves a model nearer the distributed end than a matched model
that must learn its basis, so the coverage-versus-resources slope a basis buys
is measurable and basis-dependent. It is refuted if, at matched width and
budget, the harmonic model's code is no more distributed and its slope no
better. It also needs gradient descent to reach the distributed configurations,
and the spectrum to stay spread enough to hold them, since capacity saturates in
$K$ under a fixed envelope with bounded amplitudes.
