"""Image conversations: one or more images, then turns about them."""

from typing import Dict, List

from transformers import PreTrainedTokenizer

from praxis.data.config import SYSTEM_PROMPT, sample_developer_prompt
from praxis.data.formatters.base import text_formatter
from praxis.vision.images import image_bytes


def format_image_conversation(
    document: Dict, keys: List[str], tokenizer: PreTrainedTokenizer
) -> Dict:
    """Images plus a list of ``{"user", "assistant"}`` turns (the Cauldron's
    layout, arXiv:2405.02246).

    ``keys`` names the image column, then the turns column. The images travel
    beside the messages as encoded bytes and belong to the whole document; a
    document whose images are all unreadable is dropped, since its answers
    would be guesses."""
    images = [image_bytes(value) for value in document.get(keys[0]) or []]
    images = [data for data in images if data]
    turns = document.get(keys[1]) or []
    if not images or not turns:
        return {"messages": [], "metadata": {}}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "developer", "content": sample_developer_prompt("answer_question")},
    ]
    for turn in turns:
        user = text_formatter(turn.get("user", "") or "")
        assistant = text_formatter(turn.get("assistant", "") or "")
        if user and assistant:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
    if len(messages) == 2:
        return {"messages": [], "metadata": {}}

    source = next((t.get("source") for t in turns if t.get("source")), None)
    return {
        "messages": messages,
        "images": images,
        "metadata": {
            "format": "image_conversation",
            "source_keys": keys,
            "source": source,
            "images": len(images),
        },
    }
