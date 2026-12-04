"""odtrta documents as Praxis documents: the messages Praxis trains on, the
task type each one carries, and the role of every token as the packer emits
it.

Roles come from odtrta's own spans (``odtrta.adapters``), located in the
string the chat template renders and mapped onto token offsets. A document
whose tokens can't be mapped is still trained on; it just can't be scored.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from praxis.data.config import SYSTEM_PROMPT, sample_developer_prompt
from praxis.tasks import TaskType
from praxis.tokenizers.chat_templates import chat_format_of

# What each framing base is, in Praxis's task taxonomy, and the standing
# instruction it opens with.
TASK_BY_BASE = {
    "chat": TaskType.CONVERSATION,
    "tool": TaskType.TOOL_CALL,
    "exercise": TaskType.INSTRUCTION,
    "statement": TaskType.PRETRAIN,
}
DEVELOPER_BY_BASE = {
    "chat": "answer_question",
    "tool": "use_tools",
    "exercise": "continue_text",
    "statement": "continue_text",
}


@dataclass
class Encoded:
    """A document's tokens as packing emits them (with its leading BOS and
    the format's separator), the role of each, and its assistant mask."""

    ids: List[int]
    roles: List[str]
    assistant_mask: List[int]


def framing_base(doc) -> str:
    return doc.cell.framing.split(".", 1)[0]


def task_type(doc) -> int:
    return int(TASK_BY_BASE.get(framing_base(doc), TaskType.CONVERSATION))


def praxis_messages(doc, tokenizer) -> List[Dict]:
    """The document as Praxis chat messages: the system prompt and a
    developer prompt, then odtrta's turns. Plain-text documents become one
    assistant turn, as every raw-text source in Praxis does. Tool calls go
    through the chat format's own layout, so they train the way Praxis runs
    tools at inference."""
    from odtrta.adapters import message_text, to_text

    base = framing_base(doc)
    out = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "developer", "content": sample_developer_prompt(DEVELOPER_BY_BASE.get(base, "answer_question"))},
    ]
    if doc.messages is None:
        out.append({"role": "assistant", "content": to_text(doc)})
        return out
    fmt = chat_format_of(tokenizer)
    msgs = doc.messages
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m.tool_call is not None:
            result = message_text(doc, i + 1) if i + 1 < len(msgs) else ""
            has_reply = i + 2 < len(msgs) and msgs[i + 2].role == "assistant"
            reply = message_text(doc, i + 2) if has_reply else None
            out.extend(
                fmt.tool_call_messages(
                    m.tool_call["name"], dict(m.tool_call["arguments"]), result, reply=reply
                )
            )
            i += 3 if has_reply else 2
            continue
        out.append({"role": m.role, "content": message_text(doc, i)})
        i += 1
    return out


def encode(doc, messages: List[Dict], tokenizer, encoder) -> Optional[Encoded]:
    """Tokens, roles and assistant mask for ``messages``, or None if the
    tokens can't be mapped back onto the rendered text.

    ``encoder`` is a ``MessageQueueManager``: its ``encode`` is the packer's
    own tokenization, so these ids are the ones that land in a batch.
    """
    from odtrta.adapters import rendered_spans, token_roles

    packed = encoder.encode({"messages": messages, "metadata": {}})
    if packed is None:
        return None
    ids = packed[0].tolist()
    mask = packed[1].tolist()
    fmt = chat_format_of(tokenizer)
    coerced, _ = fmt.coerce_roles(messages)
    rendered = tokenizer.apply_chat_template(coerced, tokenize=False, add_generation_prompt=False)
    # Packing appends the format's separator after the template's own output.
    templated = len(ids) - (1 if fmt.document_separator_id(tokenizer) is not None else 0)
    offsets = _offsets(tokenizer, rendered, ids[:templated])
    if offsets is None:
        return None
    try:
        spans = rendered_spans(doc, rendered)
    except ValueError:
        return None
    roles = token_roles(spans, offsets) + ["framing"] * (len(ids) - templated)
    return Encoded(ids=ids, roles=roles, assistant_mask=mask)


def _offsets(tokenizer, rendered: str, ids: List[int]) -> Optional[List[List[int]]]:
    """Character span of each token in ``rendered``, or None.

    Fast tokenizers report offsets, used when re-encoding the rendered string
    gives exactly the packed ids. Context-free tokenizers (byte, char) decode
    token by token, used when the pieces join back into the rendered string.
    """
    if getattr(tokenizer, "is_fast", False):
        try:
            enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        except Exception:
            enc = None
        if enc is not None and list(enc["input_ids"]) == ids:
            return [list(o) for o in enc["offset_mapping"]]
    # Token by token, grouping the bytes of a character split across tokens:
    # every token of the group gets the character's span.
    out: List[List[int]] = []
    group: List[int] = []
    at = 0
    for t in ids:
        group.append(t)
        piece = tokenizer.decode(group)
        if piece.endswith("\ufffd") and len(group) < 4:
            continue
        if not rendered.startswith(piece, at):
            return None
        out.extend([at, at + len(piece)] for _ in group)
        at += len(piece)
        group = []
    if group or at != len(rendered):
        return None
    return out
