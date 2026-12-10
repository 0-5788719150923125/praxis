---
# The kl_log schedule (praxis/halting/kl.py, LOOP_PRIORS "log"): the training
# loop count is centered at ln(budget) rather than half the budget. Follows
# halting-trinary, which describes the gate both profiles share.
section: scaling
order: 41
requires:
  halting_type: [kl_log, kl_log_reinject]
  recurrent_steps: [">1"]
---

The schedule the model trains under is centered on the logarithm of the turn
budget rather than its midpoint. Doubling the budget then adds a constant to
the expected number of turns instead of doubling it: a deeper loop lengthens
the tail of the schedule rather than sliding all of it toward the maximum, and
most training passes stay short while the deep end is still visited often
enough for the gate to be calibrated there.
