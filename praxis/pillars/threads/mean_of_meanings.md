---
# Replaces the earlier `fair_judgment` draft (2026-12-16). Data and code:
# tools/probe_contextualization.py; results in
# build/probe_logs/contextualization/sweep.jsonl. Cites the contextualization
# framework of a professor the author knows; not to be committed before he has
# read it.
title: The Mean of Meanings
subtitle: A Yardstick for Contextualization in Language Models
outline:
  - title: Regression Towards Mediocrity
    label: mediocrity
    pull: [introduction]
  - title: The Yardstick
    label: yardstick
    pull: [yardstick]
  - title: The Spectrum
    label: spectrum
    pull: [spectrum]
  - title: Measurements
    label: measurements
    pull: [measurements]
  - title: A Field That Should Barely Move
    label: field
    pull: [field]
  - title: Limits
    label: meaning-limits
    pull: [limits]
  - title: Conclusion
    pull: [conclusion]
pillars: [framing, contextualization]
---

# abstract

A word's static embedding is approximately the frequency-weighted mean of
its senses, and a contextual language model moves each occurrence of the word
away from that mean, layer by layer. We measure the movement with one number
per layer, the contextualization index $C$: the share of a word's
representational variance that the word's identity leaves unexplained, which
is one minus the adjusted $\eta^2$ of word identity. Education research
defines contextualization as the connection of content to context, places
knowledge on a spectrum from decontextualized to overcontextualized, and has
asked for a universally applicable metric of where a learning experience falls
on it. For a learner whose representations can be read, $C$ is such a metric.
Measured on Word-in-Context at every layer of ten pretrained models, $C$ tracks
how well a layer separates word senses (median within-model rank correlation
0.92), and in all ten models it locates an interior optimum for retrieving a
sense across contexts, with retrieval falling on both sides of it, as the
spectrum predicts. The optimum differs between models, from $C = 0.33$ to
$0.53$, and the four encoders agree on 0.50 to 0.52. Through training, $C$
first falls as a model learns to keep each word, then rises as it learns to use
context. The same statistic reads a claim that a harmonic output field mostly
stays the same across inputs: on one live run, 40\% of the field's energy moves
with its input.

# introduction

In 1886 Francis Galton compared the heights of adult children with the heights
of their parents. The children of unusually tall or unusually short parents
were, on average, closer to the population mean than their parents had been.
He called the effect regression towards mediocrity~\cite{galton1886regression},
and the line he fitted to show it gave regression its name. The effect belongs
to prediction under uncertainty. When one standardized variable is predicted
from another by least squares, the prediction is the input multiplied by their
correlation, so it always lies at least as close to the mean as the input did.
The less the input says, the closer the guess stays to the mean.

A word seen without context is the extreme case. Its static embedding has to
serve every sense the word has, and to a good approximation it is the
frequency-weighted mean of vectors for those senses~\cite{arora2018linear}.
The English word \emph{mean} is an example by itself: three unrelated words,
for intending (Old English \emph{m\={\ae}nan}), for common or low (Old English
\emph{gem\={\ae}ne}), and for the middle (from Latin \emph{medianus}, the root
of \emph{median}), share one spelling and therefore one static vector. A
contextual language model starts each occurrence of a word from a single
embedding and moves it, layer by layer, toward the sense its sentence gives
it.

This paper measures how far. For one layer of one model, the measure $C$ is
the share of a word's representational variance that the word's identity does
not explain (Section~\ref{sec:yardstick}). It is a classical
analysis-of-variance statistic, one minus the adjusted $\eta^2$ of word
identity, and it needs nothing but hidden states and a list of words.

Education research has a name for what $C$ measures. Contextualization is
``the degree to which content and context are connected through
experience''~\cite{giamellaro2017yardstick}. The paper that proposed it as a
measurable variable placed knowledge on a spectrum from decontextualized to
overcontextualized, and closed by observing that ``the field would benefit
from a more defined and universally applicable metric to reliably gauge
contextualization across the spectrum.'' A later meta-analysis of 80 studies
found that contextualized science instruction raised cognitive outcomes
($g = 0.74$), and did not detect differences between levels of
contextualization, which it coded as categories~\cite{giamellaro2026contextualized}.
For a learner whose internal representations can be read, $C$ places each
layer on that spectrum as a number. Section~\ref{sec:spectrum} states which of
the spectrum's predictions $C$ can test, and Section~\ref{sec:measurements}
tests them.

Section~\ref{sec:measurements} measures $C$ at every layer of ten pretrained
language models and along the training of one. Sense separation rises with $C$
within every model. Sense retrieval, which needs both the word and its sense,
peaks at an interior $C$ in every model and falls on both sides, which is the
spectrum's prediction that both ends fail. Where that peak sits differs between
models, so $C$ places a layer on the spectrum without naming one best point for
all learners. Section~\ref{sec:field} applies the same statistic to a model of
a different kind, and Section~\ref{sec:meaning-limits} lists what $C$ cannot
see.

One disclosure. The prose and the measurement code were drafted by a language
model, at the author's direction, from a conversation with the author.

# yardstick

Take one layer of one model. Let $h_i \in \mathbb{R}^D$ be its hidden state at
occurrence $i$ of a target word, averaged over the word's subword tokens, and
let $w(i)$ be the word. Standardize each of the $D$ dimensions by its mean and
standard deviation over all occurrences; without this, one to three rogue
dimensions dominate both the variance and the cosine similarity of transformer
representations~\cite{timkey2021rogue}. With $\mu_w$ the mean of word $w$'s
standardized occurrences, $N$ occurrences and $K$ words,
\[
C \;=\; \frac{\sum_i \lVert h_i - \mu_{w(i)} \rVert^2 \,/\, (N-K)}{\sum_i \lVert h_i \rVert^2 \,/\, (N-1)}.
\]
The numerator is the variance within words and the denominator the total
variance, each over its degrees of freedom, so $C$ is one minus the adjusted
$\eta^2$ of word identity in a one-way analysis of variance.

The word mean $\mu_w$ is the least-squares prediction of an occurrence's
representation from the word alone: the regression of the representation on
the word. $C$ is the share of variance that this regression leaves unexplained,
which is the share that came from the context. At $C = 0$ every occurrence of
a word has the same representation, which is what a static embedding is. At
$C = 1$ knowing the word says nothing about its representation.

The statistic is close to measures already in use. Self-similarity and maximum
explainable variance~\cite{ethayarajh2019contextual} showed that upper layers
of BERT, ELMo and GPT-2 are highly context-specific, and a decomposition of
contextual embeddings into within-token and between-token variance showed the
within share growing with depth in six transformers~\cite{yamagiwa2025norm}.
Separately, layer-wise studies of lexical semantics find word similarity and
word senses best represented in lower or middle layers, with the last layer
worse~\cite{vulic2020probing,chronis2020bishop,teglia2025senses}. Those studies
plot performance against layer index. This paper puts $C$ on the horizontal
axis, which lets layers of different models, and of one model at different
points in training, be placed on one scale.

# spectrum

The framework that proposed contextualization as a measurable variable places
knowledge on a spectrum~\cite{giamellaro2017yardstick}. At one end is
decontextualized, or academically contextualized, knowledge: a student who has
memorized $F = ma$, can name it as Newton's second law, and cannot apply it to
a problem. Whitehead called such knowledge inert: ideas ``merely received into
the mind without being utilised, or tested, or thrown into fresh
combinations''~\cite{whitehead1929aims}. At the other end is overcontextualized
knowledge: a driver who knows that a car speeds up when it coasts downhill,
and that a crash at higher speed does more damage, and who cannot recognize
these as one transferable relationship. In the middle, abstract knowledge is
situated in authentic contexts and ``the abstractions become contextualized.''

Read through $C$, the two ends are failures by definition. At $C = 0$ a
representation cannot separate the senses of a word, since every occurrence is
the same vector. At $C = 1$ it cannot recognize a word across contexts, since
nothing distinguishes the word's occurrences from any other word's. What the
definition leaves open is everything a measurement can test: where between the
ends trained models sit, whether their lexical performance tracks $C$, and
whether performance peaks before $C$ reaches its end. A translator that
rewrote text into an unambiguous language, one symbol per sense, would let
every symbol sit at $C = 0$, with all of the contextualization moved into the
translator that chose the symbol.

Two tasks read the two failures. \emph{Sense separation} uses the
Word-in-Context dataset (WiC)~\cite{pilehvar2019wic}, whose items are pairs of
sentences containing one word, labeled as the same or a different sense. A
layer separates senses to the degree that the cosine between the word's two
representations is higher for same-sense pairs, read as the area under the ROC
curve (AUC; 0.5 is chance). A representation that gives every occurrence of a
word the same vector scores exactly 0.5. Because
both sentences contain the same word, this task cannot see the
overcontextualized end. \emph{Sense retrieval} can: for each same-sense pair,
rank the partner occurrence among the occurrences of every word in the
dataset by cosine, and report the mean reciprocal rank (MRR). A static
embedding ties the partner with every occurrence of its word; a representation
with no word left in it ranks the partner among all occurrences. Retrieval
needs the word kept and the sense found, the middle of the spectrum.

# measurements

\textbf{Setup.} WiC has 7,466 sentence pairs. Their sentences hold 10,056
distinct occurrences of 2,345 target lemmas. $C$ is computed over the 793
lemmas with at least four occurrences (6,813 occurrences); sentences from the
test split enter only there, without their labels. Sense separation is scored
on the 6,066 labeled pairs of the training and validation splits, and sense
retrieval ranks the partner in each of the 3,033 same-sense pairs, in both
directions, among all 10,055 other occurrences. Hidden states are averaged over
a word's subword tokens. Decoder-only models receive a beginning-of-sequence
token, so that no target sits at the first position, and see only the words to
the left of the target. Ten pretrained models were measured at every layer:
GPT-2 small, medium and large~\cite{radford2019language}, Pythia 160M, 410M and
1B~\cite{biderman2023pythia}, BERT base and large~\cite{devlin2019bert}, and
RoBERTa base and large~\cite{liu2019roberta}, along with Pythia 160M at six
earlier points in its training. The code is
\texttt{tools/probe\_contextualization.py}; every number comes from one pass
over the data on one consumer graphics card.

\textbf{Hypotheses.} Three were written into the code before the results were
read. (H1) Sense separation peaks at an interior layer and falls on both sides
of the peak. (H2) The value of $C$ at each model's peak varies less across
models than the peak's relative depth does. (H3) Sense retrieval peaks at an
interior $C$. H1 and H2 were fixed before any run; H3 was added after a first
run on GPT-2 small and BERT base, once it was clear that sense separation
cannot see the overcontextualized end.

\begin{figure}[H] \centering \begin{tikzpicture} \begin{axis}[name=sep, width=0.46\linewidth, height=5.4cm, xlabel={$C$}, xmin=0.1, xmax=0.8, tick label style={font=\footnotesize}, label style={font=\small}, legend columns=4, legend style={font=\scriptsize, at={(1.17,-0.32)}, anchor=north, cells={anchor=west}, column sep=4pt}, ylabel={sense separation (AUC)}] \addplot[red!75!black, thick, solid] coordinates {(0.311,0.563) (0.199,0.568) (0.192,0.571) (0.256,0.595) (0.330,0.612) (0.385,0.622) (0.414,0.626) (0.440,0.631) (0.461,0.632) (0.490,0.634) (0.531,0.636) (0.580,0.634) (0.611,0.636)}; \addplot[red!75!black, thick, dashed] coordinates {(0.282,0.562) (0.194,0.571) (0.160,0.566) (0.190,0.579) (0.245,0.594) (0.314,0.608) (0.367,0.617) (0.402,0.624) (0.428,0.630) (0.449,0.632) (0.464,0.634) (0.473,0.638) (0.477,0.638) (0.476,0.638) (0.478,0.639) (0.487,0.638) (0.497,0.637) (0.511,0.636) (0.529,0.637) (0.550,0.638) (0.567,0.640) (0.589,0.640) (0.611,0.641) (0.631,0.643) (0.641,0.643)}; \addplot[red!75!black, thick, dotted] coordinates {(0.320,0.566) (0.217,0.571) (0.185,0.570) (0.185,0.576) (0.200,0.581) (0.220,0.588) (0.247,0.598) (0.280,0.607) (0.310,0.612) (0.341,0.620) (0.374,0.627) (0.403,0.633) (0.430,0.638) (0.447,0.643) (0.468,0.645) (0.490,0.646) (0.507,0.647) (0.519,0.648) (0.525,0.648) (0.532,0.647) (0.528,0.646) (0.525,0.643) (0.527,0.643) (0.527,0.641) (0.534,0.640) (0.541,0.640) (0.551,0.639) (0.566,0.639) (0.579,0.638) (0.588,0.639) (0.599,0.639) (0.611,0.640) (0.624,0.641) (0.639,0.642) (0.650,0.642) (0.659,0.643) (0.659,0.643)}; \addplot[orange!85!black, thick, solid] coordinates {(0.239,0.550) (0.282,0.582) (0.351,0.593) (0.425,0.608) (0.552,0.634) (0.548,0.637) (0.559,0.636) (0.559,0.642) (0.577,0.645) (0.582,0.646) (0.617,0.644) (0.642,0.643) (0.656,0.640)}; \addplot[orange!85!black, thick, dashed] coordinates {(0.237,0.549) (0.227,0.573) (0.283,0.587) (0.331,0.599) (0.376,0.608) (0.423,0.620) (0.491,0.634) (0.520,0.642) (0.542,0.647) (0.539,0.651) (0.547,0.652) (0.545,0.655) (0.520,0.650) (0.517,0.650) (0.523,0.650) (0.513,0.647) (0.523,0.643) (0.532,0.643) (0.555,0.644) (0.575,0.646) (0.603,0.649) (0.619,0.647) (0.638,0.649) (0.661,0.647) (0.661,0.653)}; \addplot[orange!85!black, thick, dotted] coordinates {(0.267,0.552) (0.257,0.570) (0.314,0.580) (0.386,0.597) (0.460,0.614) (0.503,0.622) (0.535,0.632) (0.549,0.638) (0.546,0.640) (0.538,0.639) (0.529,0.639) (0.528,0.638) (0.541,0.639) (0.566,0.642) (0.616,0.643) (0.653,0.645) (0.660,0.649)}; \addplot[blue!70!black, thick, solid] coordinates {(0.206,0.545) (0.284,0.611) (0.337,0.646) (0.395,0.675) (0.464,0.702) (0.517,0.734) (0.569,0.745) (0.604,0.749) (0.645,0.759) (0.689,0.762) (0.722,0.767) (0.733,0.767) (0.740,0.752)}; \addplot[blue!70!black, thick, dashed] coordinates {(0.214,0.544) (0.283,0.599) (0.312,0.615) (0.327,0.624) (0.381,0.660) (0.418,0.691) (0.459,0.719) (0.483,0.735) (0.491,0.745) (0.488,0.748) (0.507,0.752) (0.555,0.753) (0.595,0.757) (0.627,0.758) (0.656,0.764) (0.673,0.772) (0.691,0.773) (0.711,0.771) (0.724,0.769) (0.735,0.770) (0.748,0.776) (0.744,0.777) (0.752,0.777) (0.764,0.773) (0.750,0.749)}; \addplot[teal!80!black, thick, solid] coordinates {(0.255,0.557) (0.345,0.606) (0.438,0.659) (0.522,0.710) (0.582,0.737) (0.627,0.752) (0.645,0.755) (0.656,0.759) (0.675,0.762) (0.681,0.770) (0.695,0.782) (0.708,0.789) (0.661,0.774)}; \addplot[teal!80!black, thick, dashed] coordinates {(0.285,0.559) (0.286,0.579) (0.336,0.608) (0.360,0.629) (0.376,0.652) (0.397,0.680) (0.436,0.704) (0.469,0.726) (0.501,0.748) (0.530,0.758) (0.568,0.766) (0.590,0.767) (0.615,0.764) (0.629,0.769) (0.640,0.772) (0.652,0.775) (0.655,0.774) (0.650,0.774) (0.645,0.774) (0.640,0.777) (0.626,0.776) (0.627,0.785) (0.643,0.785) (0.657,0.783) (0.581,0.750)}; \addlegendentry{GPT-2 small} \addlegendentry{GPT-2 medium} \addlegendentry{GPT-2 large} \addlegendentry{Pythia 160M} \addlegendentry{Pythia 410M} \addlegendentry{Pythia 1B} \addlegendentry{BERT base} \addlegendentry{BERT large} \addlegendentry{RoBERTa base} \addlegendentry{RoBERTa large} \end{axis} \begin{axis}[at={(sep.east)}, anchor=west, xshift=1.3cm, width=0.46\linewidth, height=5.4cm, xlabel={$C$}, xmin=0.1, xmax=0.8, tick label style={font=\footnotesize}, label style={font=\small}, ylabel={sense retrieval (MRR)}] \addplot[red!75!black, thick, solid] coordinates {(0.311,0.395) (0.199,0.450) (0.192,0.460) (0.256,0.472) (0.330,0.483) (0.385,0.480) (0.414,0.479) (0.440,0.478) (0.461,0.469) (0.490,0.458) (0.531,0.435) (0.580,0.394) (0.611,0.375)}; \addplot[red!75!black, thick, dashed] coordinates {(0.282,0.404) (0.194,0.442) (0.160,0.444) (0.190,0.462) (0.245,0.475) (0.314,0.482) (0.367,0.486) (0.402,0.488) (0.428,0.487) (0.449,0.484) (0.464,0.483) (0.473,0.480) (0.477,0.480) (0.476,0.478) (0.478,0.475) (0.487,0.470) (0.497,0.464) (0.511,0.457) (0.529,0.445) (0.550,0.432) (0.567,0.421) (0.589,0.403) (0.611,0.386) (0.631,0.374) (0.641,0.366)}; \addplot[red!75!black, thick, dotted] coordinates {(0.320,0.396) (0.217,0.437) (0.185,0.446) (0.185,0.457) (0.200,0.464) (0.220,0.472) (0.247,0.481) (0.280,0.486) (0.310,0.491) (0.341,0.494) (0.374,0.497) (0.403,0.500) (0.430,0.497) (0.447,0.499) (0.468,0.496) (0.490,0.492) (0.507,0.488) (0.519,0.485) (0.525,0.481) (0.532,0.477) (0.528,0.477) (0.525,0.476) (0.527,0.473) (0.527,0.468) (0.534,0.464) (0.541,0.456) (0.551,0.449) (0.566,0.437) (0.579,0.426) (0.588,0.417) (0.599,0.407) (0.611,0.397) (0.624,0.386) (0.639,0.375) (0.650,0.365) (0.659,0.358) (0.659,0.355)}; \addplot[orange!85!black, thick, solid] coordinates {(0.239,0.352) (0.282,0.446) (0.351,0.456) (0.425,0.458) (0.552,0.432) (0.548,0.432) (0.559,0.415) (0.559,0.420) (0.577,0.410) (0.582,0.405) (0.617,0.363) (0.642,0.345) (0.656,0.344)}; \addplot[orange!85!black, thick, dashed] coordinates {(0.237,0.354) (0.227,0.444) (0.283,0.460) (0.331,0.465) (0.376,0.474) (0.423,0.478) (0.491,0.468) (0.520,0.464) (0.542,0.459) (0.539,0.461) (0.547,0.457) (0.545,0.458) (0.520,0.464) (0.517,0.461) (0.523,0.455) (0.513,0.459) (0.523,0.451) (0.532,0.441) (0.555,0.415) (0.575,0.397) (0.603,0.373) (0.619,0.356) (0.638,0.348) (0.661,0.328) (0.661,0.339)}; \addplot[orange!85!black, thick, dotted] coordinates {(0.267,0.356) (0.257,0.445) (0.314,0.457) (0.386,0.473) (0.460,0.476) (0.503,0.478) (0.535,0.478) (0.549,0.477) (0.546,0.476) (0.538,0.475) (0.529,0.474) (0.528,0.472) (0.541,0.458) (0.566,0.445) (0.616,0.411) (0.653,0.390) (0.660,0.367)}; \addplot[blue!70!black, thick, solid] coordinates {(0.206,0.427) (0.284,0.508) (0.337,0.526) (0.395,0.537) (0.464,0.546) (0.517,0.553) (0.569,0.544) (0.604,0.530) (0.645,0.507) (0.689,0.476) (0.722,0.448) (0.733,0.434) (0.740,0.415)}; \addplot[blue!70!black, thick, dashed] coordinates {(0.214,0.426) (0.283,0.492) (0.312,0.504) (0.327,0.512) (0.381,0.532) (0.418,0.550) (0.459,0.560) (0.483,0.564) (0.491,0.568) (0.488,0.568) (0.507,0.569) (0.555,0.563) (0.595,0.547) (0.627,0.530) (0.656,0.524) (0.673,0.523) (0.691,0.501) (0.711,0.479) (0.724,0.464) (0.735,0.448) (0.748,0.434) (0.744,0.429) (0.752,0.417) (0.764,0.405) (0.750,0.401)}; \addplot[teal!80!black, thick, solid] coordinates {(0.255,0.404) (0.345,0.486) (0.438,0.514) (0.522,0.543) (0.582,0.541) (0.627,0.530) (0.645,0.524) (0.656,0.520) (0.675,0.501) (0.681,0.498) (0.695,0.489) (0.708,0.484) (0.661,0.520)}; \addplot[teal!80!black, thick, dashed] coordinates {(0.285,0.398) (0.286,0.454) (0.336,0.483) (0.360,0.500) (0.376,0.526) (0.397,0.553) (0.436,0.574) (0.469,0.583) (0.501,0.592) (0.530,0.589) (0.568,0.586) (0.590,0.576) (0.615,0.563) (0.629,0.556) (0.640,0.545) (0.652,0.538) (0.655,0.532) (0.650,0.532) (0.645,0.535) (0.640,0.536) (0.626,0.540) (0.627,0.540) (0.643,0.525) (0.657,0.515) (0.581,0.545)}; \end{axis} \end{tikzpicture} \caption{Each line is one model, traced through its layers from the embedding layer upward; the horizontal axis is the contextualization index $C$ of each layer. (a)~Sense separation on WiC rises with $C$ through most of every model. (b)~Sense retrieval peaks at an interior $C$ in every model and falls on both sides. The short leftward hook at the start of each GPT-2 line is its embedding layer (Section~\ref{sec:meaning-limits}).} \label{fig:meaning-curves} \end{figure}

\textbf{Sense separation tracks $C$.} Within every model, the layers with more
contextualization separate senses better: across each model's layers, the rank
correlation between $C$ and AUC lies between 0.58 and 0.98, with a median of
0.92 (Figure~\ref{fig:meaning-curves}a). H1 holds only weakly. Separation peaks
below the last layer in seven of the ten models, and the fall after the peak is
at most 0.035 AUC; in GPT-2 small, GPT-2 medium and Pythia 1B the last layer is
the best (Table~\ref{tab:meaning-models}). Within the range of $C$ these models
reach, more contextualization costs sense separation almost nothing.

\textbf{Sense retrieval peaks in the middle.} H3 holds in all ten models.
Retrieval peaks at $C$ between 0.33 and 0.53 and falls on both sides: from the
peak to the embedding layer by 0.084 to 0.194 MRR, and from the peak to the
last layer by 0.023 to 0.168 (Figure~\ref{fig:meaning-curves}b). A
representation that keeps too much of the word cannot find the sense, and one
that keeps too little cannot find the word. This is the shape the spectrum
predicts.

\begin{table}[H] \centering \small \setlength{\tabcolsep}{4pt} \resizebox{\linewidth}{!}{\begin{tabular}{lrcccccccccc} \hline & & & \multicolumn{3}{c}{sense separation (AUC)} & \multicolumn{5}{c}{sense retrieval (MRR)} \\ model & layers & $C$ range & best & at $C$ & fall to last & best & at $C$ & at depth & fall to first & fall to last \\ \hline GPT-2 small & 12 & 0.19--0.61 & 0.636 & 0.61 & 0.000 & 0.483 & 0.33 & 0.33 & 0.088 & 0.108 \\ GPT-2 medium & 24 & 0.16--0.64 & 0.643 & 0.64 & 0.000 & 0.488 & 0.40 & 0.29 & 0.084 & 0.122 \\ GPT-2 large & 36 & 0.18--0.66 & 0.648 & 0.53 & 0.005 & 0.500 & 0.40 & 0.31 & 0.104 & 0.145 \\ Pythia 160M & 12 & 0.24--0.66 & 0.646 & 0.58 & 0.006 & 0.458 & 0.42 & 0.25 & 0.106 & 0.114 \\ Pythia 410M & 24 & 0.23--0.66 & 0.655 & 0.55 & 0.002 & 0.478 & 0.42 & 0.21 & 0.124 & 0.139 \\ Pythia 1B & 16 & 0.26--0.66 & 0.649 & 0.66 & 0.000 & 0.478 & 0.53 & 0.38 & 0.122 & 0.111 \\ BERT base & 12 & 0.21--0.74 & 0.767 & 0.73 & 0.015 & 0.553 & 0.52 & 0.42 & 0.126 & 0.138 \\ BERT large & 24 & 0.21--0.76 & 0.777 & 0.74 & 0.028 & 0.569 & 0.51 & 0.42 & 0.143 & 0.168 \\ RoBERTa base & 12 & 0.26--0.71 & 0.789 & 0.71 & 0.015 & 0.543 & 0.52 & 0.25 & 0.139 & 0.023 \\ RoBERTa large & 24 & 0.29--0.66 & 0.785 & 0.64 & 0.035 & 0.592 & 0.50 & 0.33 & 0.194 & 0.048 \\ \hline \end{tabular}} \caption{Each pretrained model at its best layer for each task. Depth is the layer's index over the model's layer count; the falls are from the best layer to the embedding layer (first) and to the last layer.} \label{tab:meaning-models} \end{table}

\textbf{There is no single optimum.} H2 fails for retrieval: the $C$ at each
model's retrieval peak varies across models (standard deviation 0.065) as much
as the peak's relative depth does (0.067). It passes for sense separation
(0.071 against 0.191), mostly because separation peaks at or near the top of
every model, where the models reach similar values of $C$. One regularity
appeared that no hypothesis predicted, so it is reported as an observation: the
four encoders, BERT and RoBERTa at both sizes, all peak in retrieval at $C$
between 0.50 and 0.52, at relative depths between 0.25 and 0.42. The six
decoders peak lower and spread wider, between 0.33 and 0.53.

\textbf{Over training.} Table~\ref{tab:meaning-training} follows Pythia 160M
through training. At initialization $C$ is already between 0.48 and 0.61 at
every layer, while sense separation is barely above chance (AUC 0.56): a
randomly initialized network averages each position with the positions before
it, and $C$ counts that averaging as context. Over the first 2,000 steps $C$
falls in the lower layers (at layer 3, from 0.56 to 0.32) while both tasks
improve, as the model learns to keep each word. After that $C$ rises again
(layer 3 ends at 0.42), sense separation keeps improving, and retrieval levels
off. The $C$ at which retrieval peaks moves with it, from 0.32 to 0.42.

\begin{table}[H] \centering \small \begin{tabular}{rccccc} \hline training step & $C$ at layer 3 & $C$ range & best AUC & best MRR & $C$ at best MRR \\ \hline 0 & 0.56 & 0.48--0.61 & 0.561 & 0.351 & 0.55 \\ 64 & 0.57 & 0.48--0.63 & 0.563 & 0.350 & 0.53 \\ 512 & 0.51 & 0.47--0.60 & 0.593 & 0.368 & 0.54 \\ 2,000 & 0.32 & 0.30--0.58 & 0.621 & 0.437 & 0.32 \\ 8,000 & 0.33 & 0.26--0.61 & 0.636 & 0.455 & 0.33 \\ 32,000 & 0.37 & 0.24--0.63 & 0.641 & 0.462 & 0.37 \\ 143,000 & 0.42 & 0.24--0.66 & 0.646 & 0.458 & 0.42 \\ \hline \end{tabular} \caption{Pythia 160M through training, all 13 layers at each step.} \label{tab:meaning-training} \end{table}

\textbf{During training.} The same reads run inside Praxis at every validation,
on a fixed subset of WiC: 256 lemmas chosen by a fixed hash, each with four
labeled pairs, for 1,572 occurrences and 1,024 pairs
(\texttt{praxis/metrics/context\_probe.py}). Across every layer of the ten
models, $C$ on the subset agrees with $C$ on the full set (correlation 0.999,
mean absolute difference 0.013), and retrieval peaks at the same layer in seven
of the ten. Retrieval scores run higher on the subset, because each partner
competes with fewer occurrences. On the subset the four encoders again peak in
retrieval at nearly one value of $C$, between 0.48 and 0.50, and the six decoders
between 0.36 and 0.43. Figure~\ref{fig:meaning-probe} places the models on the
subset, so that a run in progress can be read against them.

\begin{figure}[H] \centering \begin{tikzpicture} \begin{axis}[width=0.62\linewidth, height=5.6cm, xlabel={$C$}, ylabel={sense retrieval (MRR)}, xmin=0.1, xmax=0.8, tick label style={font=\footnotesize}, label style={font=\small}, legend style={font=\scriptsize, at={(1.03,0.5)}, anchor=west, cells={anchor=west}}] \addplot[red!75!black, thin, solid] coordinates {(0.287,0.465) (0.185,0.516) (0.179,0.539) (0.245,0.552) (0.318,0.557) (0.374,0.557) (0.403,0.559) (0.430,0.559) (0.450,0.547) (0.480,0.533) (0.518,0.511) (0.569,0.481) (0.601,0.459)}; \addlegendentry{GPT-2} \addplot[red!75!black, thin, dashed, forget plot] coordinates {(0.258,0.474) (0.181,0.514) (0.148,0.513) (0.179,0.538) (0.233,0.550) (0.301,0.554) (0.355,0.561) (0.391,0.564) (0.419,0.564) (0.440,0.557) (0.456,0.556) (0.464,0.551) (0.468,0.554) (0.467,0.549) (0.469,0.544) (0.479,0.544) (0.489,0.541) (0.503,0.531) (0.521,0.523) (0.543,0.511) (0.559,0.501) (0.581,0.486) (0.602,0.470) (0.621,0.457) (0.632,0.447)}; \addplot[red!75!black, thin, dotted, forget plot] coordinates {(0.295,0.463) (0.206,0.502) (0.173,0.513) (0.174,0.529) (0.190,0.534) (0.211,0.544) (0.237,0.550) (0.270,0.556) (0.300,0.564) (0.331,0.565) (0.364,0.571) (0.393,0.573) (0.420,0.570) (0.438,0.569) (0.459,0.563) (0.482,0.558) (0.498,0.550) (0.511,0.546) (0.518,0.544) (0.524,0.543) (0.521,0.543) (0.518,0.543) (0.519,0.544) (0.520,0.537) (0.526,0.532) (0.533,0.524) (0.543,0.517) (0.558,0.508) (0.572,0.498) (0.581,0.488) (0.591,0.482) (0.603,0.471) (0.616,0.465) (0.631,0.453) (0.642,0.444) (0.651,0.438) (0.649,0.434)}; \addplot[orange!85!black, thin, solid] coordinates {(0.219,0.405) (0.270,0.530) (0.341,0.534) (0.415,0.543) (0.543,0.517) (0.540,0.521) (0.552,0.503) (0.552,0.506) (0.569,0.493) (0.575,0.487) (0.607,0.439) (0.633,0.412) (0.651,0.412)}; \addlegendentry{Pythia} \addplot[orange!85!black, thin, dashed, forget plot] coordinates {(0.215,0.405) (0.215,0.521) (0.272,0.534) (0.320,0.542) (0.363,0.549) (0.410,0.549) (0.479,0.546) (0.508,0.542) (0.531,0.541) (0.529,0.540) (0.538,0.536) (0.537,0.535) (0.513,0.541) (0.512,0.536) (0.518,0.531) (0.506,0.529) (0.517,0.521) (0.524,0.509) (0.548,0.488) (0.568,0.470) (0.595,0.451) (0.610,0.434) (0.629,0.431) (0.652,0.411) (0.655,0.429)}; \addplot[orange!85!black, thin, dotted, forget plot] coordinates {(0.241,0.406) (0.244,0.513) (0.301,0.539) (0.374,0.561) (0.445,0.559) (0.489,0.559) (0.524,0.557) (0.539,0.558) (0.539,0.557) (0.530,0.555) (0.523,0.552) (0.521,0.552) (0.535,0.540) (0.560,0.521) (0.610,0.491) (0.647,0.480) (0.655,0.458)}; \addplot[blue!70!black, thin, solid] coordinates {(0.193,0.474) (0.271,0.553) (0.323,0.583) (0.378,0.604) (0.446,0.619) (0.498,0.634) (0.548,0.631) (0.585,0.616) (0.625,0.587) (0.668,0.553) (0.701,0.524) (0.713,0.514) (0.722,0.499)}; \addlegendentry{BERT} \addplot[blue!70!black, thin, dashed, forget plot] coordinates {(0.202,0.469) (0.270,0.536) (0.299,0.550) (0.316,0.556) (0.369,0.588) (0.402,0.610) (0.444,0.620) (0.469,0.621) (0.476,0.624) (0.474,0.627) (0.490,0.634) (0.536,0.632) (0.575,0.629) (0.605,0.614) (0.632,0.600) (0.649,0.601) (0.667,0.584) (0.687,0.561) (0.699,0.542) (0.710,0.528) (0.723,0.519) (0.719,0.513) (0.728,0.511) (0.740,0.495) (0.733,0.488)}; \addplot[teal!80!black, thin, solid] coordinates {(0.239,0.478) (0.332,0.563) (0.422,0.597) (0.502,0.635) (0.563,0.628) (0.606,0.626) (0.625,0.617) (0.635,0.615) (0.651,0.599) (0.658,0.598) (0.670,0.589) (0.685,0.581) (0.640,0.613)}; \addlegendentry{RoBERTa} \addplot[teal!80!black, thin, dashed, forget plot] coordinates {(0.269,0.472) (0.275,0.529) (0.320,0.553) (0.344,0.576) (0.363,0.607) (0.385,0.629) (0.424,0.649) (0.456,0.654) (0.484,0.661) (0.514,0.659) (0.554,0.657) (0.574,0.655) (0.599,0.646) (0.612,0.634) (0.623,0.625) (0.633,0.619) (0.636,0.619) (0.631,0.619) (0.626,0.621) (0.621,0.621) (0.606,0.627) (0.607,0.630) (0.623,0.612) (0.639,0.604) (0.568,0.618)}; \paperContextRunPlot \end{axis} \end{tikzpicture} \caption{Sense retrieval against $C$ on the probe set that Praxis reads at every validation, for the same ten models (solid, dashed and dotted lines are the smallest to largest size of each family). When a training run built this copy of the paper, that run is the black line, one point per depth at its last validation.} \label{fig:meaning-probe} \end{figure}

\textbf{What was said and what comes next.} $C$ is measured against the word
the model was just given. A model trained to predict also builds the opposite
reference, a belief state: a summary of the prefix that suffices to predict
what follows, which next-latent prediction trains for
directly~\cite{nextlat2025}. The same statistic, grouped two other ways, reads
how far a layer has moved from one toward the other. At four evenly spaced
positions in each probe sentence, about 6,100 positions per model, a
position's state is grouped by its own token (the current share) and by the
token that follows it (the next share), each an adjusted $\eta^2$ over the
same standardized features. The embedding layer already has a next share of
0.04 to 0.08, because a token says something about its successor. In all six
decoders the next share then rises with depth, to between 0.12 and 0.16 at or
one layer below the last, while the current share falls from 0.96 or more to
about 0.5. The four encoders see the following token in their input and are
trained to recover the token itself. Their next share stays between 0.04 and
0.10 at every layer, their current share falls further, to between 0.22 and
0.37 at its lowest, and in three of the four it rises again in the last
layers. In Pythia 160M the next share at the last layer reaches 0.15 by step
512, while the current share there is still 0.77, and ends training at 0.13.
Text does not determine its next token, so the next share has a ceiling below
1 that belongs to the text; these readings compare models on one text and do
not measure the distance to that ceiling.

# field

The same statistic reads a claim this project made earlier about a different
kind of model. Its language models can end in a harmonic head: a learned
standing wave over positions and features, built from plane waves with frozen
phases and learned amplitudes, that multiplies the final hidden states. The
field has two parts. A static part, a single amplitude grid, is identical for
every input; it was described as the time-invariant part of the spectrum, the
amplitudes shared across all inputs. An input-conditional part shifts the
amplitudes for each context. The expectation behind the design was that the
field would mostly stay the same across inputs, with a small deviation
carrying each context.

The head already reports the quantity that settles this. Over a bank of 32
recent contexts it evaluates the field for each, takes their mean as the
shared field and their spread around it as the moving part, and logs the
moving part's share of the field's energy. That is $C$, with one ``word'' (the
field) and the contexts as its occurrences; with a single group there is no
global mean to remove. On the run serving the project's public dashboard (a
byte-level model trained on a four-core CPU, run \texttt{a1529c987}), the share
starts at zero, since the conditional part is initialized to nothing,
and at step 3,125 reads 0.40, having peaked at 0.48. Sixty percent of the
field is shared across inputs. The field does mostly stay the same, by a
modest margin. GPT-2 reaches the same value around its middle layers, though
the two are computed over different groups and only the scale is shared. One
run of a small model, early in training, is one reading; it
settles nothing.

# limits

$C$ measures how much a representation moves with its context, and says
nothing about whether the movement concerns meaning. Pythia 160M at
initialization is the clearest case: $C$ is near 0.5 at every layer and sense
separation is near chance. The embedding layers of the three GPT-2 models are a
smaller one: their learned position embeddings make the same word's vector
differ by where it sits, so $C$ is higher there than in the next two layers
while both tasks are near their worst. Even at the embedding layer $C$ is above
zero in every model, because inflected forms of one lemma and their subword
splits have different vectors. The tasks are what show that, in trained models,
most of the movement $C$ measures concerns sense.

The measurements cover English only, short dictionary-style sentences, and the
2,345 WiC lemmas, of which the 793 with at least four occurrences enter $C$. Occurrences are grouped by
lemma, so inflected forms of a word count as one word. The models are small,
at most one billion parameters, and the decoder-only ones see only the words
to the left of each target. Both tasks read cosine similarity; a trained
probe could place the optimum elsewhere.

The education framework supplies the definition and the predictions; the
measurements say nothing about students. $C$ needs only a vector for each
occurrence of a word and the word's identity, so it applies to any system
whose responses to one word in different settings can be recorded as vectors:
a model's states, and equally embeddings of what students write about a
concept in different settings, or ratings and recordings collected for the
purpose. A trained network can serve as a place to test the measure before a
study with students, and to state the study's predictions in advance, for
instance that transfer to a new setting is best at an intermediate $C$. It
cannot replace the study. The universal approximation theorem guarantees that
a large enough network can reproduce any continuous relation between inputs
and outputs. It says nothing about how the network arranges its states while
doing so, and $C$ is a property of that arrangement: a component that varies
with context, in a direction the next layer ignores, changes $C$ without
changing a single output. A network that answered exactly as a student does
could still sit anywhere on the spectrum.

# conclusion

Galton's children were pulled toward the mean because their parents' heights
said only part of what there was to know about them. A word without context is
pulled to the mean of its meanings for the same reason, and a language model's
layers move it back out. $C$ measures how far, on one scale for every model.
In ten models, the layers that had moved furthest separated senses best, and
the layers that could still find a sense in a new sentence sat in the middle,
where the word was kept and its context was used. That middle can be measured,
and it is not in the same place for every model.
