---
# The central conjecture, restated as a one-liner for the collected list.
tag: Linear consensus, logarithmic interference
order: 10
cite: [kaplan2020, bengio2013]
---

Learning a corpus as a consensus mean costs resources linearly in the patterns
expressed, while composing it by harmonic interference costs only
logarithmically, so the coverage-versus-resources slope a basis buys is
measurable and basis-dependent. The counting half is proved, and proved for
any distributed code rather than only a harmonic one - $K$ coefficients on an
orthonormal basis address exponentially many separated configurations - so it
separates nothing by itself. What it leaves to measure is the conjecture:
whether a consensus objective lands a model nearer a local code, with capacity
linear in patterns, than a fixed harmonic basis does; whether gradient descent
reaches the distributed configurations; and whether the spectrum stays spread
enough to hold them, since capacity saturates in $K$ under a fixed envelope
with bounded amplitudes.
