---
# The run being written up against its recent predecessors, read from run logs
# by praxis/pillars/runs.py and datasets.py. The switch holds the whole section
# back until that pillar has data.
---

\ifpaperRuns
\section{Current Experiment}
\label{sec:current}

\emph{This appendix is generated.} The figure is built from training logs by the
framework's own paper build; the paper itself is a template that build
populates. The chart leads with the most recently launched experiment that has
logged validation data, and fixes the y-metric to that run's family - here
\paperMetricName{}, as of the last export (\paperUpdated). Only experiments that
report the \emph{same} metric are drawn alongside it; the rest are listed as
omitted below. This is the smallest living slice of the document: one metric,
the current experiment against its compatible predecessors.

\ifx\paperCurrentNote\empty\else
    \par\smallskip\noindent\emph{Note:} \paperCurrentNote
\fi

\begin{figure}[h]
    \centering
    \begin{tikzpicture}
        \begin{axis}[
                width=0.86\linewidth, height=6cm,
                xlabel={Training step}, ylabel={\paperMetricYlabel},
                legend pos=north east, grid=both, grid style={gray!18},
                tick label style={font=\footnotesize}, label style={font=\small},
                legend style={font=\footnotesize, fill opacity=0.85},
            ]
            \paperValPlots
        \end{axis}
    \end{tikzpicture}
    \caption{\paperMetricName{} across the \paperRunCount{} most recent
    experiments with comparable validation curves; the current experiment,
    \runOneLabel{}, is drawn in bold. Bold marks \emph{which run this build is
    reporting on}, not which run scores best. The curves end wherever each run
    stopped, so they are at different points along their own training, and their
    endpoints are not a ranking. Generated from run logs - metrics that are not
    comparable across families (token loss vs.\ byte bits-per-byte vs.\
    codec/CALM BrierLM) are excluded by construction, so the curves on this axis
    mean the same thing.}
    \label{fig:current}
\end{figure}

The current experiment, \runOneLabel{}, reached \paperMetricName{}
\runOneFinal{} by step \runOneSteps{} - the value at the point this build was
taken, not a converged result, and not a claim against the other curves, which
stopped at step counts of their own. The structural figures elsewhere in this
paper are read from this same run, so they are likewise a snapshot of a run in
progress rather than of a settled model; that is what makes them a live reading
and also what limits what they can be asked to prove. Recent experiments whose
families report a different validation metric are omitted rather than plotted on
an incomparable axis: \paperSkipped{}.

\paperDatasetsTable
\fi
