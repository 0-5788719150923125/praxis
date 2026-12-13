---
# The shared body of the multi-token section: the "short curve" reading and
# the fox figure. Gated on ANY mtp_type (the intro fragment mtp-draft.yml
# opens the subsection; a per-mechanism paragraph at order 14 sits between).
# The figure reading (user-corrected several times, keep it): depth k
# predicts t+k for EVERY t (training), and at inference the stack advances K
# per step - each row is a successive MTP STEP re-deriving the full sequence,
# slid K left, never a fragment. Spaces stay as byte-wide white teeth (pure
# entropy, the patch boundaries); density is per-patch (heavy at the patch
# head, decaying through the tail) and deepens per step; a fixed K-wide
# window shows the stream sliding through, K per step; wiggly strands tie
# every EARLIER view to the first token of the final one (phase-locking - the
# final row is what they resolve into, so it draws no strand). Claims stay
# inside what the run measures (per-depth draft acceptance, plus each
# mechanism's own depth-distinctness readout), with the falsifier named -
# the paper's standard. The prose is K-generic; the figure is an explicit
# K=4 schematic. The caption is deliberately COMPACT (a reading guide only,
# the argument lives in the body): the long form overflowed the text block
# and collided with the page-number footer.
section: harmonic
order: 15
requires:
  mtp_type: "*"
---

The reason this belongs in the present section is what it does to the unit
of prediction. The received picture of Figure~\ref{fig:density}'s top panel
lands one position-local loss everywhere - the uniform-density assumption
restated as supervision. With $K$ losses read off one state, the objective
couples the window: the loss at the window's tip propagates backward into
the representation at $t$, and what the head emits is a short curve over
$K$ future positions rather than $K$ independent point estimates. And the
draft depths are not $K$-byte gadgets bolted to the tip. Depth $k$
predicts position $t{+}k$ for every $t$ at once, so each depth's output is
the full sequence again, shifted by $k$: the $K$ slots are $K$ near-copies
of the sequence, sharing representation by construction - all of them read
the same trunk, whatever the bank above does with its depths - and
distinguished chiefly by their shift. At inference tempo the stack moves
$K$ at a time: each step commits a $K$-wide column and re-derives the
whole view from its new head, and a single byte still traces a diagonal
through the succession of views - re-predicted at every pass, each pass
bolstering or refuting the one before it. The hypothesis, stated plainly:
this is multi-scale timeseries modeling - full-sequence views at $K$-byte
strides, heavily shared, each depth free to settle anywhere between the
window's granularity and the sequence's span, in exactly the sense the
unbounded-latent program is continuous~\cite{calm2025} - and the per-depth
distinctness the head preserves is the room each depth has to choose
its scale. And every view stays tied to the head - the first token, the
hum the whole corpus shares - so the depths are phase-locked: every
feature contributes to every representation.

Figure~\ref{fig:mtp-window} redraws the fox strip as this head reads it -
not $K$-byte fragments cut from the sequence but the whole sequence
re-derived step after step, slid $K$ at a time - and the strip now keeps
its spaces: byte-latent patching cuts on them, so each space stays in the
lattice as a tooth, a byte-wide cell holding no content, pure entropy.
Density is drawn per patch - heaviest at a patch's first byte, where the
information arrives, decaying through its predictable tail - the
characters float leftward off their cells the way the density figure
floats them, and each step runs denser than the last as context
accumulates. The reading closes
with its own instrument: if each step is a genuine re-approximation,
density inside the window is once again a shape rather than a constant,
and that shape is already measured - the per-depth draft-acceptance
profile, the expected accepted-run length that sets the achievable
speedup, is the within-window analogue of the density curve, logged per
head. The failure mode is equally concrete: a flat acceptance profile
alongside a collapsed depth-distinctness readout
(the transforms settled into one function; each mechanism logs its own)
would mean the depths bought nothing that independent heads lacked, and
both series are on the dashboard, so the claim arrives with its
refutation instrumented.

\begin{figure}[!tp] \centering \begin{tikzpicture}[x=0.36cm, y=0.44cm]
\tikzset{cb/.style={draw=black!30, line width=0.2pt},
tok/.style={font=\bfseries\scriptsize, text=white, inner sep=0pt},
}
\node[font=\scriptsize, text=black!55, anchor=west] at (0,1.45) {one sequence,
  drawn as a field of frequencies};
\draw[black!45, line width=0.5pt, domain=0:25, samples=460, smooth]
plot (\x, {0.55 + (0.08 + 0.24*exp(-(\x/3.5)^2) + 0.24*exp(-((25-\x)/1.4)^2)) *
  sin(mod(50*\x + 15*\x*\x, 360))});
\draw[black!45, line width=0.5pt, domain=0:6.1, samples=320, smooth]
plot ({-0.55 + (0.06 + 0.22*exp(-(\x/1.6)^2) + 0.22*exp(-((6.1-\x)/0.9)^2)) *
  sin(mod(120*\x + 45*\x*\x, 360))}, {-\x});
\foreach \c/\l/\r in
  {0/32/4,1/4/0,2/0/0,4/35/5,5/5/0,6/0/0,7/0/0,8/0/0,10/40/7,11/7/0,12/0/0,
   13/0/0,14/0/0,16/45/8,17/8/0,18/0/0,20/48/9,21/9/0,22/0/0,23/0/0,24/0/0}{
\shade[left color=blue!\l, right color=blue!\r] (\c,0) rectangle (\c+1,-1);
\draw[cb] (\c,0) rectangle (\c+1,-1); }
\foreach \ch/\px in
  {T/0.30,h/0.63,e/1.46,q/4.30,u/4.54,i/5.15,c/6.05,k/7.24,b/10.30,r/10.54,
   o/11.15,w/12.05,n/13.24,f/16.30,o/16.63,x/17.46,j/20.30,u/20.54,m/21.15,
   p/22.05,s/23.24}{
\node[tok] at (\px, -0.5) {\contour{black}{\ch}}; }
\foreach \c in {3,9,15,19}{
\fill[white] (\c,0) rectangle (\c+1,-1);
\draw[cb] (\c,0) rectangle (\c+1,-1); }
\foreach \c/\l/\r in
  {0/47/10,1/10/0,2/0/0,3/0/0,4/0/0,6/53/12,7/12/0,8/0/0,9/0/0,10/0/0,12/59/15,
   13/15/0,14/0/0,16/64/16,17/16/0,18/0/0,19/0/0,20/0/0}{
\shade[left color=blue!\l, right color=blue!\r] (\c,-1.7) rectangle (\c+1,-2.7);
\draw[cb] (\c,-1.7) rectangle (\c+1,-2.7); }
\foreach \ch/\px in
  {q/0.30,u/0.48,i/0.93,c/1.62,k/2.51,b/6.30,r/6.48,o/6.93,w/7.62,n/8.51,
   f/12.30,o/12.55,x/13.17,j/16.30,u/16.48,m/16.93,p/17.62,s/18.51}{
\node[tok] at (\px, -2.2) {\contour{black}{\ch}}; }
\foreach \c in {5,11,15}{
\fill[white] (\c,-1.7) rectangle (\c+1,-2.7);
\draw[cb] (\c,-1.7) rectangle (\c+1,-2.7); }
\foreach \c in {21,...,24}{ \draw[cb, dashed] (\c,-1.7) rectangle (\c+1,-2.7); }
\foreach \c/\l/\r in
  {0/0/0,2/65/18,3/18/2,4/2/0,5/0/0,6/0/0,8/72/20,9/20/3,10/3/0,12/77/22,
   13/22/3,14/3/0,15/0/0,16/0/0}{
\shade[left color=blue!\l, right color=blue!\r] (\c,-2.8) rectangle (\c+1,-3.8);
\draw[cb] (\c,-2.8) rectangle (\c+1,-3.8); }
\foreach \ch/\px in
  {k/0.30,b/2.30,r/2.42,o/2.72,w/3.18,n/3.77,f/8.30,o/8.47,x/8.88,j/12.30,
   u/12.42,m/12.72,p/13.18,s/13.77}{
\node[tok] at (\px, -3.3) {\contour{black}{\ch}}; }
\foreach \c in {1,7,11}{
\fill[white] (\c,-2.8) rectangle (\c+1,-3.8);
\draw[cb] (\c,-2.8) rectangle (\c+1,-3.8); }
\foreach \c in {17,...,24}{ \draw[cb, dashed] (\c,-2.8) rectangle (\c+1,-3.8); }
\foreach \c/\l/\r in
  {0/6/0,1/0/0,2/0/0,4/85/27,5/27/7,6/7/0,8/91/29,9/29/8,10/8/1,11/1/0,12/0/0}{
\shade[left color=blue!\l, right color=blue!\r] (\c,-3.9) rectangle (\c+1,-4.9);
\draw[cb] (\c,-3.9) rectangle (\c+1,-4.9); }
\foreach \ch/\px in
  {o/0.30,w/0.39,n/0.62,f/4.30,o/4.39,x/4.62,j/8.30,u/8.37,m/8.54,p/8.79,
   s/9.12}{
\node[tok] at (\px, -4.4) {\contour{black}{\ch}}; }
\foreach \c in {3,7}{
\fill[white] (\c,-3.9) rectangle (\c+1,-4.9);
\draw[cb] (\c,-3.9) rectangle (\c+1,-4.9); }
\foreach \c in {13,...,24}{ \draw[cb, dashed] (\c,-3.9) rectangle (\c+1,-4.9); }
\foreach \c/\l/\r in {0/95/31,1/31/9,2/9/2,4/97/33,5/33/10,6/10/2,7/2/0,8/0/0}{
\shade[left color=blue!\l, right color=blue!\r] (\c,-5.0) rectangle (\c+1,-6.0);
\draw[cb] (\c,-5.0) rectangle (\c+1,-6.0); }
\foreach \ch/\px in {f/0.30,o/0.33,x/0.39,j/4.30,u/4.32,m/4.37,p/4.44,s/4.54}{
\node[tok] at (\px, -5.5) {\contour{black}{\ch}}; }
\foreach \c in {3}{
\fill[white] (\c,-5.0) rectangle (\c+1,-6.0);
\draw[cb] (\c,-5.0) rectangle (\c+1,-6.0); }
\foreach \c in {9,...,24}{ \draw[cb, dashed] (\c,-5.0) rectangle (\c+1,-6.0); }
\node[font=\scriptsize, text=black!55, anchor=east] at (-1.05,-2.2) {$t{+}K$};
\node[font=\scriptsize, text=black!55, anchor=east] at (-1.05,-3.3) {$t{+}2K$};
\node[font=\scriptsize, text=black!55, anchor=east] at (-1.05,-4.4) {$t{+}3K$};
\node[font=\scriptsize, text=black!55, anchor=east] at (-1.05,-5.5) {$t{+}4K$};
\draw[black!75, line width=0.8pt, rounded corners=1.5pt] (8.03,0.05) rectangle
  (11.97,-6.15);
\draw[black!60, line width=0.8pt, densely dotted, rounded corners=1.9pt]
(6.575,-0.5) rectangle (11.5,-8.25);
\draw[black, line width=1.3pt] plot[domain=0:1, samples=340, smooth]
({11.5 + \x*(-10.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(1.3077)}, {-0.5 + \x*(-4.750) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.0051)});
\draw[white, line width=0.6pt] plot[domain=0:1, samples=340, smooth]
({11.5 + \x*(-10.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(1.3077)}, {-0.5 + \x*(-4.750) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.0051)});
\draw[black, line width=1.3pt] plot[domain=0:1, samples=340, smooth]
({10.5 + \x*(-9.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(0.9806)}, {-2.2 + \x*(-3.050) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.1264)});
\draw[white, line width=0.6pt] plot[domain=0:1, samples=340, smooth]
({10.5 + \x*(-9.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(0.9806)}, {-2.2 + \x*(-3.050) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.1264)});
\draw[black, line width=1.3pt] plot[domain=0:1, samples=340, smooth]
({10.5 + \x*(-9.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(0.6514)}, {-3.3 + \x*(-1.950) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.2094)});
\draw[white, line width=0.6pt] plot[domain=0:1, samples=340, smooth]
({10.5 + \x*(-9.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(0.6514)}, {-3.3 + \x*(-1.950) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.2094)});
\draw[black, line width=1.3pt] plot[domain=0:1, samples=340, smooth]
({11.5 + \x*(-10.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(0.2640)}, {-4.4 + \x*(-0.850) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.2624)});
\draw[white, line width=0.6pt] plot[domain=0:1, samples=340, smooth]
({11.5 + \x*(-10.880) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(0.2640)}, {-4.4 + \x*(-0.850) + (0.012 + 0.30*exp(-((\x/0.30)^2)) +
  0.085*exp(-(((1-\x)/0.15)^2)))*sin(mod(360*(1.0*\x + 8.5*\x*\x),
  360))*(-2.2624)});
\node[font=\scriptsize, text=black!55, anchor=east] at (26.2,1.45) {enters with
  velocity};
\draw[->, black!55, line width=0.5pt] (25.5,0.62) -- (26.75,1.2);
\draw[->, black!55, line width=0.5pt] (-0.58,-6.45) -- (-1.55,-7.05);
\node[font=\scriptsize, text=black!55, anchor=north west] at (1.25,-6.1)
  {phase-locks at the head};
\node[font=\scriptsize, text=black!55, anchor=north west] at (11.6,-6.1) {pulls
  $K$ through each step};
\node[font=\footnotesize] at (12.5,-9.7) {byte-latent MTP (ours)};
\node[font=\scriptsize, text=black!55] at (12.5,-10.6) {each step re-derives the
  full sequence, with a band of $K$ bytes transforming through it};
\end{tikzpicture} \caption{The fox at every step: the strip of
Figure~\ref{fig:density}, reorganized as this head reads it. \textbf{Top:}
the sequence as a field of frequencies; spaces stay in the lattice as
byte-wide white teeth - no content, pure entropy, the boundaries
byte-latent patching cuts on. \textbf{Below:} successive MTP steps. Each
step advances the stream $K$ bytes and re-derives the full sequence from
its new head, so every row is the whole sequence again, slid $K$ left -
never a $K$-byte fragment (dashed cells: not yet written). Density is per
patch - heaviest at a patch's first byte, decaying through its
predictable tail - and each step runs denser than the last as context
accumulates. The outlined band is a fixed $K$-wide window the stream
slides through, one $K$-column per step; standard byte-latent decoding
would advance one cell at a time. The strands tie the window's last
content byte at every earlier step to the first token of the final
sequence: phase-locking, every feature contributing to every
representation. The dotted window is the same window one scale out,
nested on the same diagonal - the claim that $K$ is a rung, not a span.
Schematic (drawn at $K{=}4$; the mechanism is $K$-generic), not measured;
the measured object is the per-depth acceptance profile.}
\label{fig:mtp-window} \end{figure}
