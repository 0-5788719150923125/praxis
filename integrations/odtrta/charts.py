"""Research-tab cards for what the integration logs (``COMPOSITE_METRIC_REGISTRY``
entries, served through ``provide_metric_charts``). Each draws only on a run
that logged keys matching it."""

ORDER = 500  # after the core cards

CHARTS = [
    {
        "key": "odtrta_train_correct",
        "type": "multi_expert_line",
        "title": "odtrta: Exact Match by Task",
        "y_label": "exact match",
        "description": (
            "Share of training documents answered exactly, per task, scored in the forward "
            "pass before the model trains on them: every answer token, the token after it, "
            "and any tool call on the way. Mixes framings; read it with Exact Match by "
            "Framing, since a calculator makes a different task of the same question."
        ),
        "key_pattern": r"^odtrta/train/correct/[^/]+$",
        "order": ORDER,
    },
    {
        "key": "odtrta_train_correct_framing",
        "type": "multi_expert_line",
        "title": "odtrta: Exact Match by Framing",
        "y_label": "exact match",
        "description": (
            "Exact match on training documents by framing: chat, tool (the model writes the "
            "calculator call, then the answer from its result), exercise and statement. Tool "
            "far above the rest means the model can call a calculator but can't yet compute."
        ),
        "key_pattern": r"^odtrta/train/correct_by_framing/[^/]+$",
        "order": ORDER,
    },
    {
        "key": "odtrta_probe",
        "type": "multi_expert_line",
        "title": "odtrta: Held-out Probes",
        "y_label": "exact match",
        "description": (
            "Exact match at each validation on pairs of documents: one in a framing or at a "
            "difficulty level the stream never trains on (held-out), and the same scene in a "
            "trained one (seen). Seen rising means it is learning; held-out rising with it "
            "means it learned the computation, not the phrasing or the trained range."
        ),
        "key_pattern": r"^val_odtrta/probe/(framing|difficulty)/(seen|heldout)$",
        "order": ORDER + 1,
    },
    {
        "key": "odtrta_gap",
        "type": "multi_expert_line",
        "title": "odtrta: Generalization Gaps",
        "y_label": "seen - held-out",
        "description": (
            "Seen minus held-out exact match, per validation. Near zero while seen climbs: "
            "the skill transfers. A widening framing gap: memorized phrasing. A widening "
            "difficulty gap: learned the trained range, not the procedure."
        ),
        "key_pattern": r"^val_odtrta/gap/(framing|difficulty)$",
        "order": ORDER + 2,
    },
    {
        "key": "odtrta_share",
        "type": "multi_expert_line",
        "title": "odtrta: Curriculum by Task",
        "y_label": "share of documents",
        "description": (
            "What the teacher is generating: each task's share of recent documents. Flat "
            "under the fixed teacher; under a steering teacher it moves toward where the model "
            "is learning fastest."
        ),
        "key_pattern": r"^odtrta/sampled/share/task/[^/]+$",
        "order": ORDER + 3,
    },
    {
        "key": "odtrta_share_framing",
        "type": "multi_expert_line",
        "title": "odtrta: Curriculum by Framing",
        "y_label": "share of documents",
        "description": (
            "Each framing's share of recent documents. A steering teacher drifts toward the "
            "framings where the model is improving; a large tool share means most of the "
            "progress it finds is in calling the calculator."
        ),
        "key_pattern": r"^odtrta/sampled/share/framing/[^/]+$",
        "order": ORDER + 3,
    },
    {
        "key": "odtrta_difficulty",
        "type": "multi_expert_line",
        "title": "odtrta: Sampled Difficulty by Task",
        "y_label": "mean level",
        "description": (
            "Mean difficulty level generated per task, recent documents weighted most. The "
            "curriculum's climb: a steering teacher should raise it as the model masters the "
            "levels below."
        ),
        "key_pattern": r"^odtrta/sampled/difficulty/[^/]+$",
        "order": ORDER + 4,
    },
    {
        "key": "odtrta_frontier",
        "type": "multi_expert_line",
        "title": "odtrta: Learner Frontier",
        "y_label": "level",
        "description": (
            "Per task, the hardest level the factored teacher's model of the learner predicts "
            "it answers at least half the time: its estimate of how far the model has got. "
            "Only the factored teacher logs it."
        ),
        "key_pattern": r"^odtrta/teacher/frontier/[^/]+$",
        "stepped": True,
        "order": ORDER + 5,
    },
    {
        "key": "odtrta_calibration",
        "type": "multi_expert_line",
        "title": "odtrta: Calibration",
        "y_label": "log loss (nats)",
        "description": (
            "How well the factored teacher predicts each training result before learning "
            "from it (factored), against running averages per task and per cell; prior is its "
            "low-rank model alone, what a cell with no results relies on. Advantage is cell "
            "average minus factored: near zero when every cell has plenty of results, above "
            "zero when the model adds to counting. Logged in every mode."
        ),
        "key_pattern": r"^odtrta/calibration/(factored|prior|task_average|cell_average|advantage)$",
        "order": ORDER + 6,
    },
    {
        "key": "odtrta/praxis/token_share",
        "type": "line",
        "title": "odtrta: Token Share",
        "y_label": "share of training tokens",
        "description": (
            "Fraction of training tokens that came from odtrta since the last log. Read the "
            "validation loss against an alpha run with this in mind: it is the budget odtrta "
            "took from the rest of the mix."
        ),
        "order": ORDER + 7,
    },
    {
        "key": "odtrta_plumbing",
        "type": "multi_expert_line",
        "title": "odtrta: Plumbing",
        "y_label": "share of documents drawn",
        "description": (
            "Ways a training document can fail to come back as a report: its tokens couldn't "
            "be mapped (unaligned), too long for a row, split across rows, tokens that didn't "
            "match, results for unknown documents, dropped while waiting (expired), or no "
            "answer to score. All should stay near zero."
        ),
        "key_pattern": r"^odtrta/praxis/rate/[^/]+$",
        "order": ORDER + 8,
    },
]
