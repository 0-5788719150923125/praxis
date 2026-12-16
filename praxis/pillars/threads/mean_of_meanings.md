---
# The alternate paper (2026-12-16; cut down the same day). Data and code:
# tools/probe_contextualization.py; results in build/probe_logs/contextualization/
# (sweep.jsonl for the ten models, heldout.jsonl for the four later ones). Cites
# the contextualization framework of a professor the author knows; not to be
# committed before he has read it.
title: The Mean of Meanings
subtitle: How Far Language Models Move a Word from Its Mean
outline:
  - title: Regression Towards Mediocrity
    label: mediocrity
    pull: [introduction]
  - title: The Index
    label: yardstick
    pull: [yardstick]
  - title: The Spectrum
    label: spectrum
    pull: [spectrum]
  - title: Measurements
    label: measurements
    pull: [measurements]
  - title: Harmonic Models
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
away from that mean, layer by layer. We measure the movement with the
contextualization index $C$, the share of a word's representational variance
that the word's identity leaves unexplained: one minus the adjusted $\eta^2$
of word identity. Education research places knowledge on a spectrum from
decontextualized to overcontextualized and holds that knowledge at either end
fails to transfer. Measured at every layer of fourteen pretrained language
models, the ability to find a word's sense in a new sentence peaks at an
intermediate $C$ and falls on both sides in every one. Where the peak sits differs between
models, from $C = 0.33$ to $0.53$, so $C$ places a layer on the spectrum
without naming one best point. $C$ alone cannot tell movement that concerns
meaning from movement that does not, and whether the spectrum of
representations and the spectrum of learning experiences are one scale is
left open.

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
it. The measure $C$ of Section~\ref{sec:yardstick} says how far: the share of
a word's representational variance that the word's identity does not explain.

Education research has a name for this kind of movement. Contextualization is
``the degree to which content and context are connected through
experience''~\cite{giamellaro2017yardstick}. The paper that proposed it as a
measurable variable placed knowledge on a spectrum from decontextualized to
overcontextualized, and closed by observing that ``the field would benefit
from a more defined and universally applicable metric to reliably gauge
contextualization across the spectrum.'' A later meta-analysis of 80 studies
found that contextualized science instruction raised cognitive outcomes
($g = 0.74$), and did not detect differences between levels of
contextualization, which it coded as categories~\cite{giamellaro2026contextualized}.

Language models are learners whose representations can be read directly,
which makes them a place to try a candidate measure before anyone tries it on
people. This paper offers $C$ as a candidate and tests the prediction of the
spectrum that a model can test: that both ends fail to transfer. It holds in
all fourteen models measured (Section~\ref{sec:measurements}). The models do not
share one optimum. Section~\ref{sec:field} applies the statistic to a claim
this project made about a harmonic output layer, and
Section~\ref{sec:meaning-limits} lists what $C$ cannot see, including the
distance between this measurement and a classroom.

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
axis, which places layers of different models on one scale. The quantity
itself is close to self-similarity; what the paper adds is task performance
read against it.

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
whether performance peaks before $C$ reaches its end.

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

\textbf{Setup.} WiC has 7,466 sentence pairs, whose sentences hold 10,056
distinct occurrences of 2,345 target lemmas. $C$ is computed over the 793
lemmas with at least four occurrences (6,813 occurrences). Sense separation is
scored on the 6,066 labeled pairs of the training and validation splits, and
sense retrieval ranks the partner in each of the 3,033 same-sense pairs, in
both directions, among all 10,055 other occurrences. Decoder-only models
receive a beginning-of-sequence token, so that no target sits at the first
position, and see only the words to the left of the target. Ten pretrained
models were measured at every layer: GPT-2 small, medium and
large~\cite{radford2019language}, Pythia 160M, 410M and
1B~\cite{biderman2023pythia}, BERT base and large~\cite{devlin2019bert}, and
RoBERTa base and large~\cite{liu2019roberta}. The code is
\texttt{tools/probe\_contextualization.py}.

\textbf{Hypotheses.} Three were written into the code before the results were
read. (H1) Sense separation peaks at an interior layer and falls on both sides
of the peak. (H2) The value of $C$ at each model's peak varies less across
models than the peak's relative depth does. (H3) Sense retrieval peaks at an
interior $C$ and falls on both sides. H1 and H2 were fixed before any run; H3
was added after a first run on GPT-2 small and BERT base, once it was clear
that sense separation cannot see the overcontextualized end.

\begin{figure}[H] \centering \begin{tikzpicture} \begin{axis}[name=sep, width=0.46\linewidth, height=5.4cm, xlabel={$C$}, xmin=0.1, xmax=0.8, tick label style={font=\footnotesize}, label style={font=\small}, legend columns=4, legend style={font=\scriptsize, at={(1.17,-0.32)}, anchor=north, cells={anchor=west}, column sep=4pt}, ylabel={sense separation (AUC)}] \addplot[red!75!black, thick, solid] coordinates {(0.311,0.563) (0.199,0.568) (0.192,0.571) (0.256,0.595) (0.330,0.612) (0.385,0.622) (0.414,0.626) (0.440,0.631) (0.461,0.632) (0.490,0.634) (0.531,0.636) (0.580,0.634) (0.611,0.636)}; \addplot[red!75!black, thick, dashed] coordinates {(0.282,0.562) (0.194,0.571) (0.160,0.566) (0.190,0.579) (0.245,0.594) (0.314,0.608) (0.367,0.617) (0.402,0.624) (0.428,0.630) (0.449,0.632) (0.464,0.634) (0.473,0.638) (0.477,0.638) (0.476,0.638) (0.478,0.639) (0.487,0.638) (0.497,0.637) (0.511,0.636) (0.529,0.637) (0.550,0.638) (0.567,0.640) (0.589,0.640) (0.611,0.641) (0.631,0.643) (0.641,0.643)}; \addplot[red!75!black, thick, dotted] coordinates {(0.320,0.566) (0.217,0.571) (0.185,0.570) (0.185,0.576) (0.200,0.581) (0.220,0.588) (0.247,0.598) (0.280,0.607) (0.310,0.612) (0.341,0.620) (0.374,0.627) (0.403,0.633) (0.430,0.638) (0.447,0.643) (0.468,0.645) (0.490,0.646) (0.507,0.647) (0.519,0.648) (0.525,0.648) (0.532,0.647) (0.528,0.646) (0.525,0.643) (0.527,0.643) (0.527,0.641) (0.534,0.640) (0.541,0.640) (0.551,0.639) (0.566,0.639) (0.579,0.638) (0.588,0.639) (0.599,0.639) (0.611,0.640) (0.624,0.641) (0.639,0.642) (0.650,0.642) (0.659,0.643) (0.659,0.643)}; \addplot[orange!85!black, thick, solid] coordinates {(0.239,0.550) (0.282,0.582) (0.351,0.593) (0.425,0.608) (0.552,0.634) (0.548,0.637) (0.559,0.636) (0.559,0.642) (0.577,0.645) (0.582,0.646) (0.617,0.644) (0.642,0.643) (0.656,0.640)}; \addplot[orange!85!black, thick, dashed] coordinates {(0.237,0.549) (0.227,0.573) (0.283,0.587) (0.331,0.599) (0.376,0.608) (0.423,0.620) (0.491,0.634) (0.520,0.642) (0.542,0.647) (0.539,0.651) (0.547,0.652) (0.545,0.655) (0.520,0.650) (0.517,0.650) (0.523,0.650) (0.513,0.647) (0.523,0.643) (0.532,0.643) (0.555,0.644) (0.575,0.646) (0.603,0.649) (0.619,0.647) (0.638,0.649) (0.661,0.647) (0.661,0.653)}; \addplot[orange!85!black, thick, dotted] coordinates {(0.267,0.552) (0.257,0.570) (0.314,0.580) (0.386,0.597) (0.460,0.614) (0.503,0.622) (0.535,0.632) (0.549,0.638) (0.546,0.640) (0.538,0.639) (0.529,0.639) (0.528,0.638) (0.541,0.639) (0.566,0.642) (0.616,0.643) (0.653,0.645) (0.660,0.649)}; \addplot[blue!70!black, thick, solid] coordinates {(0.206,0.545) (0.284,0.611) (0.337,0.646) (0.395,0.675) (0.464,0.702) (0.517,0.734) (0.569,0.745) (0.604,0.749) (0.645,0.759) (0.689,0.762) (0.722,0.767) (0.733,0.767) (0.740,0.752)}; \addplot[blue!70!black, thick, dashed] coordinates {(0.214,0.544) (0.283,0.599) (0.312,0.615) (0.327,0.624) (0.381,0.660) (0.418,0.691) (0.459,0.719) (0.483,0.735) (0.491,0.745) (0.488,0.748) (0.507,0.752) (0.555,0.753) (0.595,0.757) (0.627,0.758) (0.656,0.764) (0.673,0.772) (0.691,0.773) (0.711,0.771) (0.724,0.769) (0.735,0.770) (0.748,0.776) (0.744,0.777) (0.752,0.777) (0.764,0.773) (0.750,0.749)}; \addplot[teal!80!black, thick, solid] coordinates {(0.255,0.557) (0.345,0.606) (0.438,0.659) (0.522,0.710) (0.582,0.737) (0.627,0.752) (0.645,0.755) (0.656,0.759) (0.675,0.762) (0.681,0.770) (0.695,0.782) (0.708,0.789) (0.661,0.774)}; \addplot[teal!80!black, thick, dashed] coordinates {(0.285,0.559) (0.286,0.579) (0.336,0.608) (0.360,0.629) (0.376,0.652) (0.397,0.680) (0.436,0.704) (0.469,0.726) (0.501,0.748) (0.530,0.758) (0.568,0.766) (0.590,0.767) (0.615,0.764) (0.629,0.769) (0.640,0.772) (0.652,0.775) (0.655,0.774) (0.650,0.774) (0.645,0.774) (0.640,0.777) (0.626,0.776) (0.627,0.785) (0.643,0.785) (0.657,0.783) (0.581,0.750)}; \addlegendentry{GPT-2 small} \addlegendentry{GPT-2 medium} \addlegendentry{GPT-2 large} \addlegendentry{Pythia 160M} \addlegendentry{Pythia 410M} \addlegendentry{Pythia 1B} \addlegendentry{BERT base} \addlegendentry{BERT large} \addlegendentry{RoBERTa base} \addlegendentry{RoBERTa large} \end{axis} \begin{axis}[at={(sep.east)}, anchor=west, xshift=1.3cm, width=0.46\linewidth, height=5.4cm, xlabel={$C$}, xmin=0.1, xmax=0.8, tick label style={font=\footnotesize}, label style={font=\small}, ylabel={sense retrieval (MRR)}] \addplot[red!75!black, thick, solid] coordinates {(0.311,0.395) (0.199,0.450) (0.192,0.460) (0.256,0.472) (0.330,0.483) (0.385,0.480) (0.414,0.479) (0.440,0.478) (0.461,0.469) (0.490,0.458) (0.531,0.435) (0.580,0.394) (0.611,0.375)}; \addplot[red!75!black, thick, dashed] coordinates {(0.282,0.404) (0.194,0.442) (0.160,0.444) (0.190,0.462) (0.245,0.475) (0.314,0.482) (0.367,0.486) (0.402,0.488) (0.428,0.487) (0.449,0.484) (0.464,0.483) (0.473,0.480) (0.477,0.480) (0.476,0.478) (0.478,0.475) (0.487,0.470) (0.497,0.464) (0.511,0.457) (0.529,0.445) (0.550,0.432) (0.567,0.421) (0.589,0.403) (0.611,0.386) (0.631,0.374) (0.641,0.366)}; \addplot[red!75!black, thick, dotted] coordinates {(0.320,0.396) (0.217,0.437) (0.185,0.446) (0.185,0.457) (0.200,0.464) (0.220,0.472) (0.247,0.481) (0.280,0.486) (0.310,0.491) (0.341,0.494) (0.374,0.497) (0.403,0.500) (0.430,0.497) (0.447,0.499) (0.468,0.496) (0.490,0.492) (0.507,0.488) (0.519,0.485) (0.525,0.481) (0.532,0.477) (0.528,0.477) (0.525,0.476) (0.527,0.473) (0.527,0.468) (0.534,0.464) (0.541,0.456) (0.551,0.449) (0.566,0.437) (0.579,0.426) (0.588,0.417) (0.599,0.407) (0.611,0.397) (0.624,0.386) (0.639,0.375) (0.650,0.365) (0.659,0.358) (0.659,0.355)}; \addplot[orange!85!black, thick, solid] coordinates {(0.239,0.352) (0.282,0.446) (0.351,0.456) (0.425,0.458) (0.552,0.432) (0.548,0.432) (0.559,0.415) (0.559,0.420) (0.577,0.410) (0.582,0.405) (0.617,0.363) (0.642,0.345) (0.656,0.344)}; \addplot[orange!85!black, thick, dashed] coordinates {(0.237,0.354) (0.227,0.444) (0.283,0.460) (0.331,0.465) (0.376,0.474) (0.423,0.478) (0.491,0.468) (0.520,0.464) (0.542,0.459) (0.539,0.461) (0.547,0.457) (0.545,0.458) (0.520,0.464) (0.517,0.461) (0.523,0.455) (0.513,0.459) (0.523,0.451) (0.532,0.441) (0.555,0.415) (0.575,0.397) (0.603,0.373) (0.619,0.356) (0.638,0.348) (0.661,0.328) (0.661,0.339)}; \addplot[orange!85!black, thick, dotted] coordinates {(0.267,0.356) (0.257,0.445) (0.314,0.457) (0.386,0.473) (0.460,0.476) (0.503,0.478) (0.535,0.478) (0.549,0.477) (0.546,0.476) (0.538,0.475) (0.529,0.474) (0.528,0.472) (0.541,0.458) (0.566,0.445) (0.616,0.411) (0.653,0.390) (0.660,0.367)}; \addplot[blue!70!black, thick, solid] coordinates {(0.206,0.427) (0.284,0.508) (0.337,0.526) (0.395,0.537) (0.464,0.546) (0.517,0.553) (0.569,0.544) (0.604,0.530) (0.645,0.507) (0.689,0.476) (0.722,0.448) (0.733,0.434) (0.740,0.415)}; \addplot[blue!70!black, thick, dashed] coordinates {(0.214,0.426) (0.283,0.492) (0.312,0.504) (0.327,0.512) (0.381,0.532) (0.418,0.550) (0.459,0.560) (0.483,0.564) (0.491,0.568) (0.488,0.568) (0.507,0.569) (0.555,0.563) (0.595,0.547) (0.627,0.530) (0.656,0.524) (0.673,0.523) (0.691,0.501) (0.711,0.479) (0.724,0.464) (0.735,0.448) (0.748,0.434) (0.744,0.429) (0.752,0.417) (0.764,0.405) (0.750,0.401)}; \addplot[teal!80!black, thick, solid] coordinates {(0.255,0.404) (0.345,0.486) (0.438,0.514) (0.522,0.543) (0.582,0.541) (0.627,0.530) (0.645,0.524) (0.656,0.520) (0.675,0.501) (0.681,0.498) (0.695,0.489) (0.708,0.484) (0.661,0.520)}; \addplot[teal!80!black, thick, dashed] coordinates {(0.285,0.398) (0.286,0.454) (0.336,0.483) (0.360,0.500) (0.376,0.526) (0.397,0.553) (0.436,0.574) (0.469,0.583) (0.501,0.592) (0.530,0.589) (0.568,0.586) (0.590,0.576) (0.615,0.563) (0.629,0.556) (0.640,0.545) (0.652,0.538) (0.655,0.532) (0.650,0.532) (0.645,0.535) (0.640,0.536) (0.626,0.540) (0.627,0.540) (0.643,0.525) (0.657,0.515) (0.581,0.545)}; \end{axis} \end{tikzpicture} \caption{Each line is one model, traced through its layers from the embedding layer upward; the horizontal axis is the contextualization index $C$ of each layer. (a)~Sense separation on WiC rises with $C$ through most of every model. (b)~Sense retrieval peaks at an interior $C$ in every model and falls on both sides. The short leftward hook at the start of each GPT-2 line is its embedding layer (Section~\ref{sec:meaning-limits}).} \label{fig:meaning-curves} \end{figure}

\textbf{Both ends fail.} H3 holds in all ten models. Retrieval peaks at $C$
between 0.33 and 0.53 and falls on both sides: from the peak to the embedding
layer by 0.084 to 0.194 MRR, and from the peak to the last layer by 0.023 to
0.168 (Figure~\ref{fig:meaning-curves}b). A representation that keeps too much
of the word cannot find the sense, and one that keeps too little cannot find
the word. Four more models, measured afterwards on the 1,572-occurrence subset
of Section~\ref{sec:field}, show the same shape: Qwen2.5
0.5B~\cite{qwen2025qwen25}, SmolLM2 360M~\cite{allal2025smollm2}, ELECTRA
base~\cite{clark2020electra} and ModernBERT base~\cite{warner2024modernbert}
peak at $C$ between 0.40 and 0.52, and fall by at least 0.12 MRR on each side.

\textbf{Sense separation rises with $C$.} Across each model's layers, the rank
correlation between $C$ and AUC lies between 0.58 and 0.98, with a median of
0.92 (Figure~\ref{fig:meaning-curves}a). Part of this is built in: a layer
has to vary a word's representation before it can separate the word's senses.
H1 holds only weakly. Separation peaks below the last layer in seven of the
ten models, by at most 0.035 AUC, and in three the last layer is the best
(Table~\ref{tab:meaning-models}).

\begin{table}[H] \centering \small \setlength{\tabcolsep}{4pt} \resizebox{\linewidth}{!}{\begin{tabular}{lrcccccccccc} \hline & & & \multicolumn{3}{c}{sense separation (AUC)} & \multicolumn{5}{c}{sense retrieval (MRR)} \\ model & layers & $C$ range & best & at $C$ & fall to last & best & at $C$ & at depth & fall to first & fall to last \\ \hline GPT-2 small & 12 & 0.19--0.61 & 0.636 & 0.61 & 0.000 & 0.483 & 0.33 & 0.33 & 0.088 & 0.108 \\ GPT-2 medium & 24 & 0.16--0.64 & 0.643 & 0.64 & 0.000 & 0.488 & 0.40 & 0.29 & 0.084 & 0.122 \\ GPT-2 large & 36 & 0.18--0.66 & 0.648 & 0.53 & 0.005 & 0.500 & 0.40 & 0.31 & 0.104 & 0.145 \\ Pythia 160M & 12 & 0.24--0.66 & 0.646 & 0.58 & 0.006 & 0.458 & 0.42 & 0.25 & 0.106 & 0.114 \\ Pythia 410M & 24 & 0.23--0.66 & 0.655 & 0.55 & 0.002 & 0.478 & 0.42 & 0.21 & 0.124 & 0.139 \\ Pythia 1B & 16 & 0.26--0.66 & 0.649 & 0.66 & 0.000 & 0.478 & 0.53 & 0.38 & 0.122 & 0.111 \\ BERT base & 12 & 0.21--0.74 & 0.767 & 0.73 & 0.015 & 0.553 & 0.52 & 0.42 & 0.126 & 0.138 \\ BERT large & 24 & 0.21--0.76 & 0.777 & 0.74 & 0.028 & 0.569 & 0.51 & 0.42 & 0.143 & 0.168 \\ RoBERTa base & 12 & 0.26--0.71 & 0.789 & 0.71 & 0.015 & 0.543 & 0.52 & 0.25 & 0.139 & 0.023 \\ RoBERTa large & 24 & 0.29--0.66 & 0.785 & 0.64 & 0.035 & 0.592 & 0.50 & 0.33 & 0.194 & 0.048 \\ \hline \end{tabular}} \caption{Each pretrained model at its best layer for each task. Depth is the layer's index over the model's layer count; the falls are from the best layer to the embedding layer (first) and to the last layer.} \label{tab:meaning-models} \end{table}

\textbf{There is no single optimum.} H2 fails for retrieval: the $C$ at each
model's retrieval peak varies across models (standard deviation 0.065) as much
as the peak's relative depth does (0.067). It passes for sense separation
(0.071 against 0.191), mostly because separation peaks at or near the top of
every model, where the models reach similar values of $C$. As a guide to which
layer of a new model to read for word senses, $C$ does no better than relative
depth.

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
modest margin. One run of a small model, early in training, is one reading; it
settles nothing.

The sense reads of Section~\ref{sec:measurements} also run inside the
project's training loop at every validation, on a fixed subset of WiC: 256
lemmas chosen by a fixed hash, with four labeled pairs each, for 1,572
occurrences (\texttt{praxis/metrics/context\_probe.py}). Across all layers of
the ten models, $C$ on the subset agrees with $C$ on the full set (correlation
0.999). Figure~\ref{fig:meaning-probe} places those models on the subset, so
that a harmonic model in training can be read against them.

\begin{figure}[H] \centering \begin{tikzpicture} \begin{axis}[width=0.62\linewidth, height=5.6cm, xlabel={$C$}, ylabel={sense retrieval (MRR)}, xmin=0.1, xmax=0.8, tick label style={font=\footnotesize}, label style={font=\small}, legend style={font=\scriptsize, at={(1.03,0.5)}, anchor=west, cells={anchor=west}}] \addplot[red!75!black, thin, solid] coordinates {(0.287,0.465) (0.185,0.516) (0.179,0.539) (0.245,0.552) (0.318,0.557) (0.374,0.557) (0.403,0.559) (0.430,0.559) (0.450,0.547) (0.480,0.533) (0.518,0.511) (0.569,0.481) (0.601,0.459)}; \addlegendentry{GPT-2} \addplot[red!75!black, thin, dashed, forget plot] coordinates {(0.258,0.474) (0.181,0.514) (0.148,0.513) (0.179,0.538) (0.233,0.550) (0.301,0.554) (0.355,0.561) (0.391,0.564) (0.419,0.564) (0.440,0.557) (0.456,0.556) (0.464,0.551) (0.468,0.554) (0.467,0.549) (0.469,0.544) (0.479,0.544) (0.489,0.541) (0.503,0.531) (0.521,0.523) (0.543,0.511) (0.559,0.501) (0.581,0.486) (0.602,0.470) (0.621,0.457) (0.632,0.447)}; \addplot[red!75!black, thin, dotted, forget plot] coordinates {(0.295,0.463) (0.206,0.502) (0.173,0.513) (0.174,0.529) (0.190,0.534) (0.211,0.544) (0.237,0.550) (0.270,0.556) (0.300,0.564) (0.331,0.565) (0.364,0.571) (0.393,0.573) (0.420,0.570) (0.438,0.569) (0.459,0.563) (0.482,0.558) (0.498,0.550) (0.511,0.546) (0.518,0.544) (0.524,0.543) (0.521,0.543) (0.518,0.543) (0.519,0.544) (0.520,0.537) (0.526,0.532) (0.533,0.524) (0.543,0.517) (0.558,0.508) (0.572,0.498) (0.581,0.488) (0.591,0.482) (0.603,0.471) (0.616,0.465) (0.631,0.453) (0.642,0.444) (0.651,0.438) (0.649,0.434)}; \addplot[orange!85!black, thin, solid] coordinates {(0.219,0.405) (0.270,0.530) (0.341,0.534) (0.415,0.543) (0.543,0.517) (0.540,0.521) (0.552,0.503) (0.552,0.506) (0.569,0.493) (0.575,0.487) (0.607,0.439) (0.633,0.412) (0.651,0.412)}; \addlegendentry{Pythia} \addplot[orange!85!black, thin, dashed, forget plot] coordinates {(0.215,0.405) (0.215,0.521) (0.272,0.534) (0.320,0.542) (0.363,0.549) (0.410,0.549) (0.479,0.546) (0.508,0.542) (0.531,0.541) (0.529,0.540) (0.538,0.536) (0.537,0.535) (0.513,0.541) (0.512,0.536) (0.518,0.531) (0.506,0.529) (0.517,0.521) (0.524,0.509) (0.548,0.488) (0.568,0.470) (0.595,0.451) (0.610,0.434) (0.629,0.431) (0.652,0.411) (0.655,0.429)}; \addplot[orange!85!black, thin, dotted, forget plot] coordinates {(0.241,0.406) (0.244,0.513) (0.301,0.539) (0.374,0.561) (0.445,0.559) (0.489,0.559) (0.524,0.557) (0.539,0.558) (0.539,0.557) (0.530,0.555) (0.523,0.552) (0.521,0.552) (0.535,0.540) (0.560,0.521) (0.610,0.491) (0.647,0.480) (0.655,0.458)}; \addplot[blue!70!black, thin, solid] coordinates {(0.193,0.474) (0.271,0.553) (0.323,0.583) (0.378,0.604) (0.446,0.619) (0.498,0.634) (0.548,0.631) (0.585,0.616) (0.625,0.587) (0.668,0.553) (0.701,0.524) (0.713,0.514) (0.722,0.499)}; \addlegendentry{BERT} \addplot[blue!70!black, thin, dashed, forget plot] coordinates {(0.202,0.469) (0.270,0.536) (0.299,0.550) (0.316,0.556) (0.369,0.588) (0.402,0.610) (0.444,0.620) (0.469,0.621) (0.476,0.624) (0.474,0.627) (0.490,0.634) (0.536,0.632) (0.575,0.629) (0.605,0.614) (0.632,0.600) (0.649,0.601) (0.667,0.584) (0.687,0.561) (0.699,0.542) (0.710,0.528) (0.723,0.519) (0.719,0.513) (0.728,0.511) (0.740,0.495) (0.733,0.488)}; \addplot[teal!80!black, thin, solid] coordinates {(0.239,0.478) (0.332,0.563) (0.422,0.597) (0.502,0.635) (0.563,0.628) (0.606,0.626) (0.625,0.617) (0.635,0.615) (0.651,0.599) (0.658,0.598) (0.670,0.589) (0.685,0.581) (0.640,0.613)}; \addlegendentry{RoBERTa} \addplot[teal!80!black, thin, dashed, forget plot] coordinates {(0.269,0.472) (0.275,0.529) (0.320,0.553) (0.344,0.576) (0.363,0.607) (0.385,0.629) (0.424,0.649) (0.456,0.654) (0.484,0.661) (0.514,0.659) (0.554,0.657) (0.574,0.655) (0.599,0.646) (0.612,0.634) (0.623,0.625) (0.633,0.619) (0.636,0.619) (0.631,0.619) (0.626,0.621) (0.621,0.621) (0.606,0.627) (0.607,0.630) (0.623,0.612) (0.639,0.604) (0.568,0.618)}; \paperContextRunPlot \end{axis} \end{tikzpicture} \caption{Sense retrieval against $C$ on the probe set that Praxis reads at every validation, for the ten models of Section~\ref{sec:measurements} (solid, dashed and dotted lines are the smallest to largest size of each family). When a training run built this copy of the paper, that run is the black line, one point per depth at its last validation.} \label{fig:meaning-probe} \end{figure}

# limits

$C$ measures how much a representation moves with its context, and says
nothing about whether the movement concerns meaning. Pythia 160M at
initialization is the clearest case: $C$ lies between 0.48 and 0.61 at every
layer while sense separation is barely above chance (AUC 0.56), because a
randomly initialized network averages each position with the positions before
it, and $C$ counts that averaging as context. The embedding layers of the
three GPT-2 models are a smaller case: their learned position embeddings make
the same word's vector differ by where it sits, so $C$ is higher there than in
the next two layers while both tasks are near their worst. Even at the
embedding layer $C$ is above zero in every model, because inflected forms of
one lemma and their subword splits have different vectors. Only the tasks show
that, in trained models, most of the movement $C$ measures concerns sense.

The measurements cover English only, short dictionary-style sentences, and the
2,345 WiC lemmas, of which the 793 with at least four occurrences enter $C$.
Occurrences are grouped by lemma, so inflected forms of a word count as one
word. The models are small, at most one billion parameters. Both tasks read
cosine similarity; a trained probe could place the optimum elsewhere.

The spectrum classifies learning experiences: how a curriculum connects
content to context. $C$ classifies representations. Calling both
contextualization is an analogy, and whether it holds, whether an experience
further along the spectrum leaves a learner's representations at a different
$C$, is a question for a study with students. $C$ needs only a vector for each
occurrence of a word and the word's identity, so such a study could compute
it, for instance from embeddings of what students write about one concept in
different settings. A trained network can serve as a place to test the
measure and to state a study's predictions in advance. It cannot replace the
study.

The universal approximation theorem does not close that gap. It guarantees
that a large enough network can reproduce any continuous relation between
inputs and outputs, and says nothing about how the network arranges its states
while doing so. $C$ is a property of that arrangement: a component that varies
with context, in a direction the next layer ignores, changes $C$ without
changing a single output. A network that answered exactly as a student does
could sit anywhere on the spectrum.

# conclusion

Galton's children were pulled toward the mean because their parents' heights
said only part of what there was to know about them. A word without context is
pulled to the mean of its meanings for the same reason, and a language model's
layers move it back out. $C$ measures how far, on one scale for every model.
In fourteen models, the layers that could still find a word's sense in a new
sentence sat in the middle, where the word was kept and its context was used.
Where that middle lies differs between models, and whether it corresponds to
the middle of the education spectrum is the question this measurement can
pose and cannot answer.
