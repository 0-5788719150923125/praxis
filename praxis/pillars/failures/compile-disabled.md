---
date: 2026-02-22
title: "Guarding against a slow compile"
cause: mistake
---

# assumed

that a check for CPU training would only affect CPU training.

# happened

It read the device from the wrong kind of object, concluded that every machine
was a CPU, and turned compilation off everywhere. Nobody noticed for three
months.

# rules-out

every comparison of training speed between that date and May 26. A guard that
fails quietly is a setting.
