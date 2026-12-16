---
title: "Retraction: Blind Watchmaking"
subtitle: Nothing in Training Was Asked to Notice
outline:
  - title: Introduction
    pull: [introduction]
  - title: What Is Retracted
    label: claims
    pull: [claims]
  - title: Why Nothing Was Noticed
    label: unnoticed
    pull:
      - condition
      - title: It could not be told apart
        label: indifference
        pull: [unnoticed-basis, basis-evidence]
      - title: There was a way around it
        label: detour
        pull: [unnoticed-detour]
      - title: The information was already gone
        label: discarded
        pull: [unnoticed-discarded, discarded-evidence]
      - title: Anything would have done
        label: control
        pull: [unnoticed-control]
  - title: The Question to Ask First
    label: question
    pull: [question]
  - title: Interference
    label: interference
    pull: [hours]
  - title: Limits
    label: retraction-limits
    pull: [limits]
  - title: Conclusion
    pull: [conclusion]
appendix:
  - title: The Framework
    label: survives
    pull: [survives, one-registry, one-model, components-list, living-paper]
  - title: The Run in Hand
    label: run
    pull:
      - run
      - harmonic-head
      - harmonic-codec-bytelatent
      - title: A periodic activation
        pull: [activation]
      - attention
      - title: Depth as a loop
        pull: [loop]
      - training-as-configuration
  - title: The Proof That Did Not Help
    label: capacity
    pull: [capacity-and-its-limit]
  - current-experiment
  - title: The Ledger
    label: ledger
    pull: [ledger]
closing: [form]
pillars:
  - runs
  - datasets
  - framing
  - spectrum
  - halting
  - ghostmax
  - inlines
  - optimization
  - census
  - failures
  - interference
---

# abstract

We formally retract this research paper, out of complete shame in our failure to
show what it claimed. \textit{Blind Watchmaking: Harmonic Latent Spaces and the
Geometry of Bias and Variance} argued that a model given the right geometry, a
fixed basis of waves, would learn more from less. It made seven conjectures. Six
were never tested, and the seventh failed its first test.

What we can defend is the reason it went nowhere. A structure built into a model
matters only if something in training would get worse without it. Ours kept
failing that condition in the same four ways: training could not tell the
structure from its alternatives, or had a way around it, or needed information
we had already thrown away, or did just as well with a random substitute. For
the first we give a proof. Under gradient descent or Muon, every complete
orthonormal basis trains to the same model, so being made of waves could never
have been the advantage. The rest we show with experiments that lost to
something simpler.

All four ways were in print before we started. We paid for them again, with one
graphics card, mostly at night, and what we have to show for it is one question
to ask before building anything.

# introduction

This paper used to be fifty pages long. It proposed that a language model should
be built on a fixed set of waves, because waves combine, and a few of them in
combination can stand for a great many things. Every conjecture in it named the
observation that would refute it. Then it stopped, as though naming a test were
the same as running one.

We retract it. We would also like to say why it failed, because the reason is
more useful than the paper was.

The usual story about a failed idea is that it was wrong. Ours mostly were not
wrong. Waves do combine. Codes do have coarse and fine levels. Memories can be
merged. What we never asked was why \emph{training} should care. Gradient
descent improves whatever reduces the loss and is indifferent to everything
else, and a structure it is indifferent to is decoration, however true the
mathematics behind it. We spent two years adding decoration.

The odds were available the whole time. When sixteen researchers reimplemented
the published modifications to the Transformer in one codebase, most did not
meaningfully improve performance~\cite{narang2021transformer}, and those were
the ones good enough to publish. In large fields, attention settles on work that
is already well cited, and new work rarely joins it~\cite{chu2021slowed}. In
November 2026, while we were testing our loops, a proof of the Riemann
hypothesis was released: 17.4 million lines~\cite{takamatsu2026pruned}, credited
to a mathematician and a language model~\cite{banks2026alpoge}, its human audit
still pending~\cite{hassanat2026atlas}. The most famous open problem in
mathematics now has a proof too long for anyone to have read. We had one
consumer graphics card.

So this is a paper about losing, and it makes an argument.
Section~\ref{sec:claims} says what is withdrawn. Section~\ref{sec:unnoticed}
gives four ways to build something that training will never notice, each with
the experiment that taught us and the earlier work that could have.
Section~\ref{sec:question} turns them into a question. The framework, the model
and the full ledger of \paperFailureCount{} failures are in the appendices.

One disclosure. The prose here was drafted by a language model from our notes,
logs and commit history, at the author's direction. It belongs to the same
family as the model credited with that proof. It did not solve our problem
either.

# claims

Table~\ref{tab:retracted} lists the seven conjectures and everything we had in
support of each. Every one named its own test. We ran one of them, the fifth. It
came back flat, after which we found a real fault in the probe, rewrote the test,
and never finished the new one. A reader should be suspicious of anyone who finds
the flaw in a test after losing to it.

\begin{table}[H]
\centering \footnotesize
\begin{tabular}{@{}p{0.55\linewidth}p{0.39\linewidth}@{}}
\hline
We said & We had \\
\hline
A model built on waves covers more patterns for less than one that must learn
its own basis. & A proof that holds for every basis, and two curves drawn by
hand. \\
Bias and variance sit on separate axes of such a model, so both can fall
together. & Two sets of parameters. \\
A model born with the right waves has nothing left to grok. & Someone else's
result~\cite{nanda2023grokking}. \\
A looped state winds up, then returns to its basis in jumps. & An analogy with
fossils~\cite{eldredge1972}. \\
Information gathers at the edges of the context. & A flat line. \\
Architectures of equal size differ in what training can reach. & Theorems about
something else~\cite{telgarsky2016}. \\
Good sparse subnetworks can be built in, with no pruning. & The plumbing. \\
\hline
\end{tabular}
\caption{What is withdrawn. Six of the seven are unsupported, which is worse than
wrong, because being wrong would have been a result.}
\label{tab:retracted}
\end{table}

# condition

A structure built into a model is noticed by training only if the loss would be
higher without it, and higher along some direction a gradient can follow. That
sounds too obvious to state. Table~\ref{tab:beaten} is what happened when we did
not state it.

\begin{table}[H]
\centering \footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lp{0.18\linewidth}rp{0.24\linewidth}r@{}}
\hline
We built & Measured in & Ours & Something simpler & Score \\
\hline
A vocabulary on a loop & nats/token & 5.19 & an ordinary readout & 4.21 \\
Oscillators that interfere & bits/character & 4.11 & the same, uncoupled &
3.92 \\
A loop that crosses itself & bits/byte & 2.845 & a plain loop & 2.698 \\
\quad the same, on a toy task & seeds solved & 25/36 & random destruction & 22/36
\\
Weights edited per document & bits saved/token & 0.05 & the text left in view & 0.16-0.44 \\
A reward for exact matches & judge's bits/byte & 2.15 & a lower temperature &
1.49 \\
Waves for arithmetic & examples needed & 40\% & a plain table & 40\% \\
\hline
\end{tabular}
\caption{What we built against the simplest thing that did the same job. Lower
is better except for seeds solved and bits saved. The one row we lead, we lead by
three seeds in 36. Dates and details are in Appendix~\ref{sec:ledger}.}
\label{tab:beaten}
\end{table}

Every idea in the left column had a reason to work. None of the reasons
mentioned training. They fail in four ways.

# basis-evidence

Nothing in Proposition~\ref{prf:proof-basis-indifference} is about waves. The
same holds for wavelets, for noise, and for whatever basis we might have fallen
in love with next. We had even proved half of it ourselves without noticing. The
original paper's main theorem says that a few waves can address exponentially
many patterns, and it uses nothing about waves except that they are orthogonal
(Appendix~\ref{sec:capacity}).

We checked it directly. A small network was trained on addition modulo 29
through three different bases, started at matching points. After 300 steps of
gradient descent with momentum, or of Muon, the outputs agreed to eleven decimal
places. Under AdamW, which rescales every coordinate separately and so can see
the axes, the outputs differed, and the losses still landed within 0.002 of one
another. In our earlier and larger test, also with AdamW, waves, shuffled waves,
random vectors and a learned table all began to generalize at about the same
step.

A loss can be blind in the same way. We once rewarded the head for concentrating
its spectrum in a few strong frequencies. The reward counted frequencies and had
no opinion about which, so about 80\% of the spectrum went dark, as requested,
and the model answered everything with one repeated tag.

This was known. Ng showed in 2004 that a learner indifferent to rotation needs
examples in proportion to the number of irrelevant
features~\cite{ng2004feature}, and Li, Zhang and Arora used the same symmetry to
explain why a convolutional network, whose structure a rotation would destroy,
can learn from far fewer examples than a fully connected
one~\cite{li2021convolutional}.

# discarded-evidence

The same thing happened to a memory. A full cache was supposed to keep more by
blending its entries. It kept about one fact per slot, the same as throwing the
rest away, and a cue that arrived later changed nothing. Once two memories have
been merged into one state, everything downstream is a function of that state,
and no question asked afterward can separate them. Processing cannot restore
information it was not given~\cite{cover2006elements}.

This was known. Gu and colleagues, translating without an order between words,
noted in 2018 that a model which draws each word independently cannot allow both
\textit{Danke sch\"on} and \textit{Vielen Dank} without also allowing
\textit{Danke Dank}~\cite{gu2018nonautoregressive}. Ours had the same problem in
English.

# question

Each of the four can be caught early, and catching it is cheap. Before building
a structure into a model, ask \textbf{what would get worse if it were missing},
and then check the answer four times:

\begin{enumerate}[noitemsep] \item Replace the structure with a random one of
the same size. If the model trains the same, the structure says nothing. \item
Find the other paths from the input to the output. If one of them can do the
job, it will. \item At each step, write down what the next step can still see.
What is missing there is gone for good. \item Run the random version even when
yours wins. Especially then. \end{enumerate}

None of this is new either. Leaving out the ablation that would identify where a
gain comes from was named as a trend in the field's papers in
2018~\cite{lipton2018troubling}. We would add only that the ablation should come
first. Run at the end, it tells you what you wasted.

\paragraph{What is left of the waves.} The first check also says where a fixed
basis could still matter. It has to rule something out. On modular addition, a
harmonic basis cut down to eight waves solved the task at all four sizes we
tried. A random basis cut to the same size scored zero on held-out pairs at all
four, and so did the same eight waves with their tokens shuffled. Here the
structure was noticed, because the model had to live inside it and it happened
to fit. A prior helps by what it forbids, and a complete basis forbids nothing.

The harmonic head (Appendix~\ref{sec:run}) also falls outside the proposition,
since it multiplies the features and leaves their coordinates alone. Whether
anything in training would miss it is the question we should have begun with. It
is the part of this project we still love, which is the best reason not to take
our word for it.

# hours

The question can be asked of a person. What gets worse if this is missing?

\paperHoursFigure

Rent gets worse, quickly. So do a job and a semester. Research does not, or not
by any date that anyone enforces, and so it receives whatever the others leave.
Figure~\ref{fig:hours} shows what that was: \paperCommitNight{}\% of the
\paperCommitTotal{} commits behind this work were made between nine at night and
five in the morning, and \paperCommitOffice{}\% during weekday office hours. A
single daily wave accounts for \paperCommitMode{}\% of the pattern. We had been
looking for a clean harmonic in the models.

This is an illustration, and nothing in Section~\ref{sec:unnoticed} proves
anything about people. But we suspect we know why six of seven conjectures were
never tested, and it is the same reason the model hardly used its waves. Nothing
that mattered that week got worse without them.

# limits

Defeat is not evidence, and a retraction can overclaim as easily as a paper can.

\begin{itemize}[noitemsep] \item \textbf{Scale.} Our models had from a few
thousand to a few million parameters. Something that lost here may win at a size
we cannot afford. \item \textbf{The proposition is narrow.} It covers a complete
basis followed by a trained linear layer, under optimizers that treat all
directions alike. AdamW does not, and an incomplete basis is another matter.
\item \textbf{The four ways are ours.} They sort the failures we had. We do not
claim that every failed idea fails by one of them, and several entries in the
ledger were plain bugs. \item \textbf{Small samples.} Most rows of
Table~\ref{tab:beaten} come from small models and one or a few seeds.
\end{itemize}

# conclusion

We set out to show that the geometry of a model decides what it can learn. It
can, when the geometry takes something away that training would otherwise have
used. Ours took nothing away. It sat in the model being true.

Ng explained the first of our failures in 2004, dropout the last in 2014, and
Bowman and Gu the two between by 2018. We could have read four papers. A failure
read in someone else's paper is a fact, though, and the same failure met at two
in the morning, on the only graphics card we have, is knowledge. We cannot
recommend the exchange rate.

The framework is public~\cite{praxis2025} and it works. The ledger will get
longer.

The plural has been a convention. There is one author. I chose this for fear of
being the mean. In the vocabulary of the paper I am retracting, that is a
preference for variance, and variance is what I got.

# survives

The framework works, in the narrow sense that everything below can be counted
from the code that built this document.

# run

This appendix was selected by the configuration of the run this build reports,
\runOneLabel{}. It says what the run builds. None of it is evidence that any of
it helps.

# form

\clearpage \thispagestyle{empty} \begin{center} {\Large Retraction} \\[0.4em]
{\small This page is yours.} \end{center}

\vspace{1.5em} {\setlength{\parskip}{1.6em}\setlength{\parindent}{0pt}

We formally retract \hrulefill,

out of \hrulefill.

We built \hrulefill

\hrulefill

Without it, training would have got worse at \hrulefill

\hrulefill

A random one of the same size did \hrulefill

What survives is \hrulefill

\hrulefill

Signed \hrulefill \quad Date \rule{8em}{0.4pt}}
