---
# Section 8.2: difficulty as a property of the pairing between a problem and
# a solver. States its boundary: nothing about worst-case complexity
# classes.
section: observers
order: 20
requires:
  thread: blind_watchmaking
---

\subsection{Tractability is observer-relative}
\label{sec:tractability}

If the basis a model occupies decides what a structure costs to express
(Section~\ref{sec:scaling}), then difficulty is not a property of a problem
alone. It is a property of the pairing between a problem and a solver. Part of
this is not conjecture: the depth-separation results this paper imports exhibit
targets that one architecture represents at polynomial size and another only at
exponential size, though both can represent them in the limit. The same instance
is expensive in one representation and cheap in another. The hardness did not
vanish. It moved into the choice of basis.

Carried to observers, that is this paper's thesis in one line: for the bounded,
structured, approximate problems that real minds and real models face, what is
tractable depends on who is solving. Some observers hold a basis in which an
instance is smooth, and for them it is nearly free; others can only enumerate,
and are blocked not by the problem but by their own architecture, perspective,
or alignment. The watchmaker who cannot perceive the gear cannot build the
watch, however long he is given. The difficulty was never only in the watch.

The claim has a boundary. It says nothing about worst-case complexity classes,
which are defined over all inputs and all machines precisely so that the answer
does not depend on who is asking; a change of representation moves instances,
not classes. What it does say is measurable: for a family of problems, record
the scaling slope each architecture buys, and watch a single instance get
cheaper or dearer as the basis changes underneath it.
