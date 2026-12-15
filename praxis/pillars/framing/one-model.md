---
# The single model class.
---

\subsection{One model}

There is one model class. It is assembled, when it is constructed, from the
profiles the configuration names, and two runs that differ in their attention or
their head differ in one value of one configuration. The class is built on the
configuration and model interfaces of the Transformers
library~\cite{wolf2020transformers}, so tokenizers, generation and checkpoint
sharing follow conventions that already exist. A pretrained model from outside
the framework can be loaded in the same place; the registry then governs the
training around it, and an option that cannot apply to it fails with a named
error.
