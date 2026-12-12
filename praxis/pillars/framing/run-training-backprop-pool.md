---
# Run clause for the trainers bullet: backpropagation beside a remote-expert
# pool (orchestration_type swarm*), whose experts train themselves layer-wise.
section: run-training
order: 10
requires:
  trainer_family: [backpropagation]
  expert_pool: [true]
---

This run trains its trunk by backpropagation, beside a pool of experts that
train themselves by Mono-Forward.
