"""Configuration and constants for Praxis data loading."""

import random

from praxis.data.formats import DataFormat
from praxis.tasks import DEFAULT_TASK, TaskType, coerce_task

# Default task type for each data format. Datasets can override by setting
# `task_type` explicitly in their DATASETS entry.
FORMAT_TO_TASK = {
    DataFormat.SIMPLE: TaskType.PRETRAIN,
    DataFormat.WIKI: TaskType.PRETRAIN,
    DataFormat.INSTRUCTION: TaskType.INSTRUCTION,
    DataFormat.CONVERSATION: TaskType.CONVERSATION,
    DataFormat.MESSAGES: TaskType.CONVERSATION,
    DataFormat.HUMAN_ASSISTANT: TaskType.CONVERSATION,
    DataFormat.PERSONACHAT: TaskType.CONVERSATION,
    DataFormat.SODA: TaskType.CONVERSATION,
    DataFormat.TOOL_CALLING: TaskType.TOOL_CALL,
    DataFormat.COT: TaskType.REASONING,
    DataFormat.RL: TaskType.RL,
    DataFormat.JOKE: TaskType.JOKE,
    DataFormat.IMAGE_CONVERSATION: TaskType.CONVERSATION,
    # Sampler-level default only; the formatter overrides per document with
    # PREF_CHOSEN / PREF_REJECTED depending on which side of the pair it drew.
    DataFormat.PREFERENCE_PAIR: TaskType.PREF_CHOSEN,
    DataFormat.CUSTOM: DEFAULT_TASK,
}


def resolve_task_type(dataset_config: dict) -> int:
    """Pick a task ID for a dataset, honoring an explicit override.

    Synthetic / directory-typed datasets that don't declare `format` fall
    back to ``DEFAULT_TASK`` unless they set `task_type`.
    """
    if "task_type" in dataset_config:
        return coerce_task(dataset_config["task_type"])
    fmt = dataset_config.get("format")
    return int(FORMAT_TO_TASK.get(fmt, DEFAULT_TASK))


# System and developer prompts
SYSTEM_PROMPT = "Write thy wrong."

# Keyword-style developer prompts with tag reuse for generalization
# Each entry is a list of 1-5 keywords to randomly sample from
# SYSTEM_PROMPT is included in every list as a valid option
DEVELOPER_PROMPTS = {
    "continue_text": ["continue", SYSTEM_PROMPT, "proceed", "go"],
    "follow_instruction": ["assist", SYSTEM_PROMPT, "help", "follow"],
    "engage_conversation": ["engage", SYSTEM_PROMPT, "chat", "converse"],
    "answer_question": ["answer", SYSTEM_PROMPT, "respond", "think"],
    "think_step_by_step": ["think", SYSTEM_PROMPT, "reason", "analyze"],
    "use_tools": ["use", SYSTEM_PROMPT, "assist", "execute"],
    "write_article": ["write", SYSTEM_PROMPT, "compose", "create"],
    "persona_chat": ["chat", SYSTEM_PROMPT, "engage", "converse"],
    "soda_dialogue": ["chat", SYSTEM_PROMPT, "engage", "dialogue"],
}


def sample_developer_prompt(prompt_type: str, fallback: str = "") -> str:
    """
    Sample a random keyword from the developer prompt list for the given type.

    Args:
        prompt_type: Key in DEVELOPER_PROMPTS dict
        fallback: Fallback value if prompt_type not found

    Returns:
        Randomly sampled keyword from the list
    """
    prompt_list = DEVELOPER_PROMPTS.get(prompt_type)
    if prompt_list is None:
        return fallback
    return random.choice(prompt_list)


# Dataset weight constants
DEFAULT_WEIGHT = 1.0
DIR_WEIGHT = 1.0
TOOLS_WEIGHT = 1.0
# High early so the ~25 print formats are learned fast (deliberate overfit);
# blend down later for generalization.
PRINT_WEIGHT = 5.0

# Dataset collections with weights.
#
# A dataset whose DATASETS entry declares `requires_rl_type` must NOT appear
# here: it belongs to that RL policy, which injects it via `dataset_weights`
# (praxis.policies.rl_dataset_weights). `add_collection` enforces this.
DATASET_COLLECTIONS = dict(
    base={
        "fineweb-edu-350bt": DEFAULT_WEIGHT,
        "praxis": DIR_WEIGHT,
    },
    chat={
        "smoltalk": DEFAULT_WEIGHT,
        "wildchat": DEFAULT_WEIGHT,
    },
    focused={
        "praxis": DIR_WEIGHT,
        "synthetic-tool-calling": TOOLS_WEIGHT,
        "fineweb-edu-350bt": DEFAULT_WEIGHT,
        "fineweb": DEFAULT_WEIGHT,
        "finepdfs": DEFAULT_WEIGHT,
        "persona-chat": DEFAULT_WEIGHT,
        "wildchat": DEFAULT_WEIGHT,
        "natural-instructions": DEFAULT_WEIGHT,
        "cosmopedia-v2": DEFAULT_WEIGHT,
        "smoltalk": DEFAULT_WEIGHT,
    },
    phi={
        "fineweb": 0.75,
        "finepdfs": 0.01,
        "textbooks": 0.002,
        "tinystories": 0.01,
        "wikipedia": 0.02,
        "persona-chat": 0.1,
        "soda": 0.1,
        "wildchat": 0.1,
        "natural-instructions": 0.5,
        "cosmopedia-v2": 0.2,
        "smoltalk": 0.1,
        "nextcoder": 0.05,
        "nextcoder-conversational": 0.1,
        "hermes-3-dataset": 0.1,
        "synthetic-tool-calling": TOOLS_WEIGHT,
    },
    tools={
        "synthetic-tool-calling": TOOLS_WEIGHT,
    },
    pile={
        "minipile-train": DEFAULT_WEIGHT,
    },
    validation={
        "refinedweb": DEFAULT_WEIGHT,
    },
    dev={
        "textbooks": DEFAULT_WEIGHT,
    },
    slimpajama={
        "slimpajama": DEFAULT_WEIGHT,
    },
    rl={
        "intellect-rl": DEFAULT_WEIGHT,
    },
    print={
        "synthetic-print": PRINT_WEIGHT,
    },
    joke={
        "rated-jokes": PRINT_WEIGHT,
    },
    cot={
        "chain-of-thought": DEFAULT_WEIGHT * 0.1,
    },
    # The repo's own git history as a self-lineage signal (next/self_lineage.md).
    git_history={
        "git-history": DEFAULT_WEIGHT,
    },
    # Image conversations, for a run with --vision-type. Small subsets of the
    # Cauldron whose answers a 128-pixel image can support: synthetic scenes
    # (CLEVR), spatial yes/no (VSR) and one-word photo answers (COCO-QA).
    vision={
        "cauldron-clevr": DEFAULT_WEIGHT,
        "cauldron-vsr": DEFAULT_WEIGHT,
        "cauldron-cocoqa": DEFAULT_WEIGHT,
    },
    # This repo's own source, alone. `base` and `focused` already carry it
    # alongside their web corpora; this is the collection for a run that wants
    # the source and not those - a finetune blending it into a chat mix, say.
    praxis={
        "praxis": DIR_WEIGHT,
    },
)

# Dataset configurations. Each entry has a `type` (default "huggingface");
# other fields are type-specific.
DATASETS = {
    "minipile-train": dict(
        path="JeanKaddour/minipile",
        split="train",
        keys=["text"],
        format=DataFormat.SIMPLE,
        streaming=False,
    ),
    "minipile-validation": dict(
        path="JeanKaddour/minipile",
        split="validation",
        keys=["text"],
        format=DataFormat.SIMPLE,
        streaming=False,
    ),
    "textbooks": dict(
        path="open-phi/textbooks",
        keys=["markdown"],
        format=DataFormat.SIMPLE,
        buffer_size=10,
    ),
    "cosmopedia-v2": dict(
        path="HuggingFaceTB/smollm-corpus",
        name="cosmopedia-v2",
        keys=["prompt", "text"],
        format=DataFormat.INSTRUCTION,
    ),
    "natural-instructions": dict(
        path="Muennighoff/natural-instructions",
        name="default",
        keys=["definition", "inputs", "targets"],
        format=DataFormat.CONVERSATION,
    ),
    "persona-chat": dict(
        path="AlekseyKorshuk/persona-chat",
        keys=["personality", "utterances"],
        format=DataFormat.PERSONACHAT,
    ),
    # Preference dataset, per the card's contract: never plain SFT. Each draw
    # emits BOTH sides of a chosen/rejected pair, truncated at the turn where
    # they diverge and sharing one prompt, tagged PREF_CHOSEN / PREF_REJECTED
    # per token and carrying a shared pair id over the divergent response.
    # Chosen trains as conversation data AND anchors the preference margin;
    # rejected is contrast-only (excluded from main CE, pushed down by
    # rl_type: preference - praxis/policies/preference.py).
    # The dataset card forbids use outside preference modeling, so the entry
    # is bound to the policy that honors it: only `rl_type: preference`
    # (PreferencePolicy.dataset_weights) can pull it into a mixture, and
    # naming it in a plain collection raises. It sat orphaned inside `focused`
    # for a while - SFT on the `chosen` transcripts, no preference objective -
    # which is the failure `requires_rl_type` now makes impossible.
    "hh-rlhf": dict(
        path="Anthropic/hh-rlhf",
        keys=["chosen", "rejected"],
        format=DataFormat.PREFERENCE_PAIR,
        requires_rl_type=("preference",),
    ),
    "smoltalk": dict(
        path="HuggingFaceTB/smoltalk",
        name="all",
        keys=["messages"],
        format=DataFormat.MESSAGES,
    ),
    "nextcoder": dict(
        path="microsoft/NextCoderDataset",
        split="train",
        keys=["prompt", "completion"],
        format=DataFormat.INSTRUCTION,
    ),
    "nextcoder-conversational": dict(
        path="microsoft/NextCoderDataset-Conversational",
        keys=["messages"],
        format=DataFormat.MESSAGES,
    ),
    "soda": dict(
        path="allenai/soda",
        keys=[
            "speakers",
            "narrative",
            "literal",
            "dialogue",
            "head",
            "relation",
            "tail",
        ],
        format=DataFormat.SODA,
    ),
    "hermes-3-dataset": dict(
        path="NousResearch/Hermes-3-Dataset",
        keys=["conversations"],
        format=DataFormat.MESSAGES,
    ),
    "wildchat": dict(
        path="allenai/WildChat",
        keys=["conversation"],
        format=DataFormat.MESSAGES,
    ),
    "github-code": dict(
        path="codeparrot/github-code",
        name="all-all",
        keys=["code"],
        format=DataFormat.SIMPLE,
        trust_remote_code=True,
    ),
    "tinystories": dict(
        path="roneneldan/TinyStories",
        name="default",
        keys=["text"],
        format=DataFormat.SIMPLE,
    ),
    "legal": dict(
        path="pile-of-law/pile-of-law",
        name="all",
        keys=["text"],
        format=DataFormat.SIMPLE,
    ),
    "wikipedia": dict(
        path="wikimedia/wikipedia",
        name="20231101.en",
        keys=["title", "text"],
        format=DataFormat.WIKI,
    ),
    "c4": dict(
        path="allenai/c4",
        name="en",
        split="validation",
        keys=["text"],
        format=DataFormat.SIMPLE,
    ),
    "refinedweb": dict(
        path="tiiuae/falcon-refinedweb", keys=["content"], format=DataFormat.SIMPLE
    ),
    "fineweb-edu-10bt": dict(
        path="HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        keys=["text"],
        format=DataFormat.SIMPLE,
    ),
    "fineweb-edu-100bt": dict(
        path="HuggingFaceFW/fineweb-edu",
        name="sample-100BT",
        keys=["text"],
        format=DataFormat.SIMPLE,
    ),
    "fineweb-edu-350bt": dict(
        path="HuggingFaceFW/fineweb-edu",
        name="sample-350BT",
        keys=["text"],
        format=DataFormat.SIMPLE,
    ),
    "fineweb": dict(
        path="HuggingFaceFW/fineweb",
        name="default",
        keys=["text"],
        format=DataFormat.SIMPLE,
    ),
    "finepdfs": dict(
        path="HuggingFaceFW/finepdfs",
        name="eng_Latn",
        split="train",
        keys=["text"],
        format=DataFormat.SIMPLE,
        buffer_size=10,
    ),
    "intellect-rl": dict(
        path="PrimeIntellect/INTELLECT-2-RL-Dataset",
        split="train",
        keys=["prompt", "verification_info", "solve_rate_qwen_r1_distill_7b"],
        format=DataFormat.RL,
        streaming=True,
        trust_remote_code=False,
    ),
    "chain-of-thought": dict(
        path="isaiahbjork/chain-of-thought",
        split="train",
        keys=["prompt", "response", "category", "topic"],
        format=DataFormat.COT,
        streaming=True,
        trust_remote_code=False,
    ),
    # Rated jokes for the upcoming "joke" RL task (the Loop UI is its live
    # human-approval channel). jokeText = the joke, joke_reasoning_steps_llama70b
    # = thinking steps, rating = the quality score (the dense RL signal). Loaded
    # as plain joke text for now; the rating-driven RL formatter is still to come.
    "rated-jokes": dict(
        path="SeppeV/rated_jokes_dataset_from_jester",
        split="train",
        keys=["jokeText", "rating"],
        format=DataFormat.JOKE,
        streaming=True,
        trust_remote_code=False,
    ),
    # The Cauldron (HuggingFaceM4/the_cauldron, arXiv:2405.02246): 50 vision-
    # language sets in one schema, images then user/assistant turns. Each
    # subset is its own entry; `image_column` streams that column undecoded,
    # so images reach the loader worker as their original encoded bytes.
    **{
        f"cauldron-{name}": dict(
            path="HuggingFaceM4/the_cauldron",
            name=name,
            split="train",
            keys=["images", "texts"],
            image_column="images",
            format=DataFormat.IMAGE_CONVERSATION,
        )
        for name in ("clevr", "vsr", "cocoqa", "scienceqa", "vqav2", "textcaps")
    },
    "synthetic-tool-calling": dict(
        type="synthetic-tool-calling",
        task_type=TaskType.TOOL_CALL,
    ),
    "synthetic-print": dict(
        type="synthetic-print",
        task_type=TaskType.CONVERSATION,
    ),
    # The knowledge base as raw text: docs, notes, crawled pages.
    "kb": dict(
        type="kb",
        # LOCAL for the same reason as ``git-history`` and ``praxis``: a
        # bounded store reshuffled per epoch and reloaded on exhaustion, so
        # every item is seen again and again. Crawled pages grow as the spider
        # works, but they join the same finite pool - that is not the
        # never-repeats economics `pretrain` weights for.
        task_type="local",
    ),
    # Recency-weighted before/after code transitions from the current repo's git
    # history. type-only; the dataset reads ``.`` by default (override with
    # ``repo``). See praxis/data/datasets/git_history.py.
    "git-history": dict(
        type="git_history",
        # LOCAL, for the same reason the ``praxis`` entry below is: one repo's
        # commit history is a few MB read off disk and revisited constantly,
        # not unrepeatable web text. Tagged PRETRAIN it shared fineweb's
        # loss-weight line and difficulty EMA, so the curriculum could not tell
        # a thrice-seen diff from a token it will never see again.
        #
        # Must be declared, not inferred: resolve_task_type only reaches
        # FORMAT_TO_TASK through `format`, and a type-only entry sets none, so
        # the fallback is DEFAULT_TASK (PRETRAIN).
        task_type="local",
    ),
    "praxis": dict(
        type="directory",
        path="./",
        name="praxis",
        # Same economics as a --data-path directory: one small repo read off
        # disk and revisited constantly, not unrepeatable web text. Declared
        # here rather than inferred, because resolve_task_type only reaches
        # FORMAT_TO_TASK via `format`, which directory entries don't set.
        task_type="local",
        allowed_extensions=[
            ".bib",
            ".cfg",
            ".css",
            ".gd",
            ".godot",
            ".html",
            ".ini",
            ".js",
            ".md",
            ".mjs",
            ".py",
            ".sh",
            ".tex",
            ".toml",
            ".ts",
            ".tscn",
            ".txt",
            ".yaml",
            ".yml",
            "LICENSE",
            "launch",
        ],
    ),
}
