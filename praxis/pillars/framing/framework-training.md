---
# Section 6 category bullet: training. Always present; lists the registered
# trainers (praxis/trainers, registry "trainers") and the remote-expert pool,
# then the run's own clause from the run-training bank.
section: framework
order: 20
requires:
  thread: blind_watchmaking
---

\item \textbf{Trainers}: end-to-end backpropagation, or
Mono-Forward~\cite{monoforward2025}, which detaches gradients between layers
and trains each against its own local objective, turning one global trajectory
into many independent ones. The same local rule lets a pool of remote experts
train without a gradient ever crossing the network, so a slow peer never blocks
the rest. \paperFramingRunTraining
