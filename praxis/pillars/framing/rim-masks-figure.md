---
# fig:masks: where the learning pressure falls, as three attention masks
# (causal, this run's, bidirectional). The middle panel is the run's own:
# ghostmax adds a zero-valued key at the head of every row (column 0, white,
# shifting the causal triangle right by one), and dropoff zeroes the value of
# the window's newest position, the tip cell (praxis/attention/
# self_attention.py). Dropoff is a detail of one panel, so it is the
# \ifpaperDropoff switch and not a second fragment.
section: rim
order: 20
requires:
  thread: blind_watchmaking
  uses_ghostmax: [true]
---

\begin{figure}[t]
  \centering
  \begin{tikzpicture}[x=0.34cm, y=0.34cm]
    \tikzset{
      attend/.style={fill=blue!70},
      masked/.style={fill=white},
      cb/.style={draw=black!30, line width=0.2pt},
    }
    \begin{scope}
      \foreach \r in {0,...,7}{
        \foreach \c in {0,...,7}{
          \ifnum\c>\r \fill[masked] (\c,-\r) rectangle (\c+1,-\r-1);
          \else \fill[attend] (\c,-\r) rectangle (\c+1,-\r-1);\fi
          \draw[cb] (\c,-\r) rectangle (\c+1,-\r-1);
        }
      }
      \node[font=\scriptsize,rotate=90] at (-1.0,-4.0) {query $i$};
      \node[font=\scriptsize] at (4.0,0.8) {key $j$};
      \node[font=\footnotesize] at (4.0,-9.4) {causal (GPT)};
      \node[font=\scriptsize,text=black!55] at (4.0,-10.4) {interior-running};
    \end{scope}
    \begin{scope}[shift={(11,0)}]
      \foreach \r in {0,...,7}{
        \foreach \c in {0,...,8}{
          \ifnum\c=0 \fill[masked] (\c,-\r) rectangle (\c+1,-\r-1);
          \else
            \pgfmathtruncatemacro{\k}{\c-1}
            \ifnum\k>\r \fill[masked] (\c,-\r) rectangle (\c+1,-\r-1);
            \else \fill[attend] (\c,-\r) rectangle (\c+1,-\r-1);\fi
          \fi
          \draw[cb] (\c,-\r) rectangle (\c+1,-\r-1);
        }
      }
      \ifpaperDropoff
        \fill[masked] (8,-7) rectangle (9,-8);
        \draw[cb] (8,-7) rectangle (9,-8);
      \fi
      \node[font=\scriptsize,text=black!55] at (0.5,0.8) {ghost};
      \node[font=\footnotesize] at (4.5,-9.4) {\ifpaperDropoff outer (ours)\else
        ghostmax\fi};
      \node[font=\scriptsize,text=black!55] at (4.5,-10.4) {\ifpaperDropoff
        learns the rim\else anchored at the head\fi};
    \end{scope}
    \begin{scope}[shift={(23,0)}]
      \foreach \r in {0,...,7}{
        \foreach \c in {0,...,7}{
          \fill[attend] (\c,-\r) rectangle (\c+1,-\r-1);
          \draw[cb] (\c,-\r) rectangle (\c+1,-\r-1);
        }
      }
      \foreach \r in {2,5}{
        \foreach \c in {0,...,7}{
          \fill[masked] (\c,-\r) rectangle (\c+1,-\r-1);
          \draw[cb] (\c,-\r) rectangle (\c+1,-\r-1);
        }
      }
      \node[font=\footnotesize] at (4.0,-9.4) {bidirectional (BERT)};
      \node[font=\scriptsize,text=black!55] at (4.0,-10.4) {interior-filling};
    \end{scope}
  \end{tikzpicture}
  \caption{Where the learning pressure falls, read as an attention mask (rows =
  query position $i$, columns = key position $j$; a blue cell means $i$ attends
  to $j$). \textbf{Causal (GPT)} is lower-triangular: every position predicts
  the next from its past, so pressure runs along the interior.
  \textbf{Bidirectional (BERT)} is the full square with a few interior query
  rows held out as masked targets (the white bands): pressure fills the
  interior. \ifpaperDropoff\textbf{Outer (ours)} keeps the whole causal triangle
  and adds two sinks: the ghost, a zero-valued key prepended to every row (the
  white column at the left) that any query can fall back to, and dropoff at the
  tip (the white corner), which zeroes the value of the window's newest position
  so it cannot simply be copied. The objective is anchored at the edges of the
  window rather than its middle: it learns the rim.\else\textbf{Ghostmax} (this
  run) keeps the whole causal triangle and adds the ghost, a zero-valued key
  prepended to every row (the white column at the left, shifting the triangle
  right by one) that any query can fall back to, so attention is anchored at the
  head of the window. The outer reading would add a second sink at the tip,
  which this run does not build.\fi}
  \label{fig:masks}
\end{figure}
