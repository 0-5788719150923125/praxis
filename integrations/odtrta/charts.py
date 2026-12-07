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
    {
        "key": "odtrta_search_gain",
        "type": "multi_expert_line",
        "title": "odtrta: Frequency Search Gain by Arm",
        "y_label": "answer loss saved (nats)",
        "description": (
            "Mean drop in held-out answer loss from one small nudge to the activation "
            "frequencies, per arm, every candidate counted (kept or not). rough climbs chord "
            "roughness, smooth descends it, random is the control: selection on a noisy batch "
            "favors some random steps too, so rough or smooth only mean something above random."
        ),
        "key_pattern": r"^val_odtrta/search/gain/(rough|smooth|random)$",
        "order": ORDER + 9,
    },
    {
        "key": "odtrta_search_wins",
        "type": "multi_expert_line",
        "title": "odtrta: Frequency Search Win Rate by Arm",
        "y_label": "share of candidates that helped",
        "description": (
            "Share of each arm's nudges that lowered held-out answer loss on the search batch. "
            "Near 0.5 for every arm: the step is inside the batch noise. Read beside Gain."
        ),
        "key_pattern": r"^val_odtrta/search/wins/(rough|smooth|random)$",
        "order": ORDER + 10,
    },
    {
        "key": "odtrta_search_kept",
        "type": "multi_expert_line",
        "title": "odtrta: Kept Nudges by Arm",
        "y_label": "kept per validation",
        "description": (
            "Nudges kept so far per validation, by arm. A step is kept only if it is the best "
            "candidate, does not raise the held-out text loss, and improves a second, fresh "
            "batch of held-out documents. Restarts on resume."
        ),
        "key_pattern": r"^val_odtrta/search/kept/(rough|smooth|random)$",
        "order": ORDER + 11,
    },
    {
        "key": "odtrta_search_text",
        "type": "multi_expert_line",
        "title": "odtrta: Frequency Search Text Effect by Arm",
        "y_label": "text loss saved (nats)",
        "description": (
            "The same nudges read on one held-out batch of the ordinary text mix. Positive: the "
            "frequency step helped text too. This is the transfer question in miniature."
        ),
        "key_pattern": r"^val_odtrta/search/text_gain/(rough|smooth|random)$",
        "order": ORDER + 12,
    },
    {
        "key": "odtrta_search_roughness",
        "type": "multi_expert_line",
        "title": "odtrta: Frequency Roughness and Spread",
        "y_label": "roughness / std of log alpha",
        "description": (
            "Mean pairwise Plomp-Levelt roughness of each activation's frequencies, and the "
            "spread of their logs. Roughness climbing while spread collapses is the failure "
            "abstractinator-v's dissonance objective found: every frequency in one rough band."
        ),
        "key_pattern": r"^val_odtrta/search/(roughness|spread)$",
        "order": ORDER + 13,
    },
    {
        "key": "odtrta_best_of",
        "type": "multi_expert_line",
        "title": "odtrta: Best of N",
        "y_label": "exact match",
        "description": (
            "Held-out answers by greedy decoding, the mean of N samples at temperature 1, and "
            "whether any of the N was right. any far above greedy: sampling finds answers the "
            "model ranks second, so selection has something to keep. any near greedy: it does not."
        ),
        "key_pattern": r"^val_odtrta/best_of/(greedy|sample|any)$",
        "order": ORDER + 14,
    },
]
