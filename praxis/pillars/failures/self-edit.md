---
date: 2026-11-04
title: "A model that edits its own weights per document"
cause: beaten
---

# assumed

that a small model could adapt to what it was reading by changing itself.

# happened

Fitting an edit to the text so far saved at most 0.05 bits per token. Leaving
the same text in the context window saved between 0.16 and 0.44.

# rules-out

gradient steps on the prefix as a substitute for attention. A learned editor was
never tried.
