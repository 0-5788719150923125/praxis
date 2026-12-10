"""Images as they travel: encoded bytes from a dataset or a chat message, and
the fixed-size RGB tensors a vision encoder reads.

Training and inference share :func:`load_image`, so a pasted screenshot is
resized exactly the way a dataset image was.
"""

import base64
import binascii
import io
from typing import Any, Dict, List, Optional, Tuple

import torch

# Letterbox fill: mid gray, which the encoders' normalization maps to zero.
PAD_COLOR = (128, 128, 128)


def image_bytes(value: Any) -> Optional[bytes]:
    """Encoded bytes of one dataset image, or None if it holds none.

    Accepts what ``datasets`` yields for an ``Image`` feature in either decode
    mode (``{"bytes": ..., "path": ...}`` undecoded, a PIL image decoded) and
    raw bytes. A decoded image is re-encoded as PNG."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value) or None
    if isinstance(value, dict):
        data = value.get("bytes")
        if data:
            return bytes(data)
        path = value.get("path")
        if path:
            with open(path, "rb") as handle:
                return handle.read()
        return None
    save = getattr(value, "save", None)
    if callable(save):
        buffer = io.BytesIO()
        value.convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()
    return None


def load_image(data: bytes, size: int) -> torch.Tensor:
    """``uint8 [3, size, size]``: the image letterboxed onto a square.

    The whole image is kept (no crop), scaled to fit and padded with mid gray.
    Raises on bytes PIL cannot decode."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.pad(
            image, (size, size), method=Image.Resampling.BICUBIC, color=PAD_COLOR
        )
        array = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return array.view(size, size, 3).permute(2, 0, 1).contiguous()


def readable_image(data: bytes) -> bool:
    """True when PIL can identify ``data`` as an image, without decoding it all."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        return True
    except Exception:
        return False


def encode_data_url(data: bytes) -> str:
    """``data:`` URL for encoded image bytes, the form :func:`decode_data_url` reads."""
    return "data:image/*;base64," + base64.b64encode(data).decode("ascii")


def stack_row_images(
    rows: List[List[Tuple[int, bytes]]], size: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The batch's image channels from per-row ``(offset, bytes)`` lists.

    Returns ``(images uint8 [B, K, 3, size, size], image_offsets long [B, K])``
    with ``K`` the most images any row holds and ``-1`` marking an empty slot,
    or None when the batch holds no image that decodes. Laid out per row so
    anything that slices a batch by row slices its images with it."""
    decoded: List[List[Tuple[int, torch.Tensor]]] = []
    for row in rows:
        kept = []
        for offset, data in row:
            try:
                kept.append((int(offset), load_image(data, size)))
            except Exception as error:
                _warn_once(f"[VISION] skipped an image that does not decode: {error}")
        decoded.append(kept)
    width = max((len(row) for row in decoded), default=0)
    if width == 0:
        return None
    images = torch.zeros(len(rows), width, 3, size, size, dtype=torch.uint8)
    offsets = torch.full((len(rows), width), -1, dtype=torch.long)
    for b, row in enumerate(decoded):
        for k, (offset, pixels) in enumerate(row):
            images[b, k] = pixels
            offsets[b, k] = offset
    return images, offsets


_WARNED: set = set()


def _warn_once(message: str) -> None:
    if message not in _WARNED:
        _WARNED.add(message)
        print(message)


def split_message_images(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[bytes]]:
    """Text-only messages plus the encoded images they carried.

    A message's ``content`` may be a string or a list of OpenAI-style parts:
    ``{"type": "text", "text": ...}`` and ``{"type": "image_url", "image_url":
    {"url": "data:image/png;base64,..."}}`` (``image_url`` may also be the bare
    string). Only ``data:`` URLs are read; the server fetches nothing. Images
    belong to the conversation as a whole, the way training documents carry
    theirs, so where a part sat in its message does not matter."""
    text_messages: List[Dict[str, Any]] = []
    images: List[bytes] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            text_messages.append(message)
            continue
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "text":
                texts.append(str(part.get("text", "")))
            elif kind == "image_url":
                url = part.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url")
                images.append(decode_data_url(url))
            else:
                raise ValueError(f"Unsupported message content part: {kind!r}")
        text_messages.append({**message, "content": "\n".join(t for t in texts if t)})
    return text_messages, images


def decode_data_url(url: Any) -> bytes:
    """The bytes of a ``data:image/...;base64,`` URL."""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("Images must be sent inline as data: URLs.")
    header, _, payload = url.partition(",")
    if not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("Images must be base64 data: URLs of an image type.")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"Image data is not valid base64: {error}") from error
