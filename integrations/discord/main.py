"""Discord bot integration for Praxis."""

import asyncio
import os
import threading
from typing import Any, Optional

from praxis.integrations.base import BaseIntegration, IntegrationSpec

# What one Discord turn is allowed to cost the TRAINING LOOP, which is where
# queued generations are actually served (GenerationQueueCallback). Every
# decode step is a full forward for a model whose stack cannot cache - an
# encoder counts patches while input_ids counts bytes, so
# PraxisForCausalLM.prepare_inputs_for_generation declines to cache at all - so
# both numbers are wall-clock, not just memory. These used to be 512 and 2048,
# which is 128x what the terminal's own inference tick asks for and was
# measured stalling a run for 208 seconds on a single turn.
MAX_NEW_TOKENS = 256
PROMPT_BUDGET = 1024

# Image attachments, read only when the run has a vision module
# (--vision-type). The newest MAX_IMAGES from other people's messages are kept;
# each costs the encoder one pass, not prompt tokens, but every image is
# visible to the whole prompt, so a long tail of old pictures only dilutes the
# one being asked about. The byte cap bounds the download, not the model: every
# image is resized to --image-size anyway.
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 16 * 1024 * 1024

# Discord's content_type is sometimes missing or wrong, so this is only a
# cheap pre-scan; PIL decides after download (readable_image).
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})


def _looks_like_image(attachment) -> bool:
    """Plausibly an image, by content_type or filename."""
    content_type = (attachment.content_type or "").split(";")[0].strip().lower()
    if content_type.startswith("image/"):
        return True
    filename = (attachment.filename or "").lower()
    return any(filename.endswith(ext) for ext in IMAGE_EXTENSIONS)


class DiscordBot:
    """Manages Discord bot connection and message handling."""

    def __init__(self, token: str, nickname: str, generator, tokenizer):
        self.token = token
        self.nickname = nickname
        self.generator = generator
        self.tokenizer = tokenizer
        self.client = None
        self._loop = None
        self._thread = None
        self.error = None
        self.ready = False  # Flag to track when bot is connected

    def start(self):
        """Start the Discord bot in a separate thread."""
        try:
            import discord
        except ImportError:
            print("discord.py not installed. Run: pip install discord.py")
            return False

        self._thread = threading.Thread(target=self._run_bot_async, daemon=True)
        self._thread.start()

        # Wait for connection (wait for on_ready event)
        import time

        max_wait = 30
        wait_time = 0
        while not self.ready and wait_time < max_wait:
            if self.error:
                print(f"Discord bot error: {self.error}")
                return False
            time.sleep(0.5)
            wait_time += 0.5

        if self.ready:
            return True
        else:
            print(f"Discord bot failed to connect within {max_wait}s timeout")
            if self.error:
                print(f"Last error: {self.error}")
            return False

    def _run_bot_async(self):
        """Run the Discord bot in an async event loop."""
        import discord

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._setup_bot())
        except Exception as e:
            self.error = str(e)
            print(f"Discord bot error: {e}")
        finally:
            if self._loop and not self._loop.is_closed():
                self._loop.close()

    async def _setup_bot(self):
        """Set up and run the Discord bot."""
        import discord

        intents = discord.Intents.default()
        intents.message_content = True
        intents.messages = True
        intents.dm_messages = True

        self.client = discord.Client(intents=intents)

        # Store reference to self for the event handler
        bot_self = self

        @self.client.event
        async def on_ready():
            bot_self.ready = True
            if not bot_self.nickname:
                # No nickname configured: adopt whatever Discord already shows.
                # display_name returns global_name if set, otherwise username.
                bot_self.nickname = bot_self.client.user.display_name
            else:
                # Push the configured nickname to every guild so the bot is
                # actually renamed. Per-guild and needs the "Change Nickname"
                # permission; a failure in one guild must not down the bot.
                for guild in bot_self.client.guilds:
                    try:
                        await guild.me.edit(nick=bot_self.nickname)
                    except discord.Forbidden:
                        print(
                            f"Discord: missing 'Change Nickname' permission in "
                            f"'{guild.name}'; nickname not applied there"
                        )
                    except Exception as e:
                        print(f"Discord: failed to set nickname in '{guild.name}': {e}")
            print(
                f"Discord bot '{bot_self.nickname}' connected as {bot_self.client.user}"
            )

        @self.client.event
        async def on_message(message):
            await bot_self._handle_message(message)

        await self.client.start(self.token)

    async def _handle_message(self, message):
        """Handle incoming Discord messages."""
        import discord

        # Ignore messages from the bot itself
        if message.author == self.client.user:
            return

        # Check if we should respond
        should_respond = False

        # 1. Bot is @mentioned
        if self.client.user in message.mentions:
            should_respond = True

        # 2. Message is a reply to a bot message
        if message.reference and message.reference.resolved:
            if message.reference.resolved.author == self.client.user:
                should_respond = True

        # 3. Message is a DM
        if isinstance(message.channel, discord.DMChannel):
            should_respond = True

        if not should_respond:
            return

        # Show typing indicator while generating
        async with message.channel.typing():
            try:
                response = await self._generate_response(message)
                if response is None:
                    # `_generate_response` returns None only when the generator
                    # failed or ran past its deadline (nothing to reply to
                    # returns ""). Say so: the `if response` guard alone made a
                    # timeout indistinguishable from the bot ignoring you, which
                    # is how a 60s timeout looked like silence.
                    await message.channel.send(
                        "I'm still thinking too slowly to answer that one - "
                        "the model didn't finish in time."
                    )
                elif response:
                    # Split long messages (Discord limit is 2000 chars)
                    # 33% chance to reply, 66% chance to send regular message
                    import random

                    use_reply = random.random() < 0.33

                    for i in range(0, len(response), 2000):
                        chunk = response[i : i + 2000]
                        if use_reply:
                            await message.reply(chunk)
                        else:
                            await message.channel.send(chunk)
            except Exception as e:
                print(f"Error generating response: {e}")
                await message.channel.send(
                    "Sorry, I encountered an error generating a response."
                )

    async def _generate_response(self, message) -> Optional[str]:
        """Generate a response using the Praxis generator."""
        from praxis.data.config import SYSTEM_PROMPT

        # Fetch recent channel history
        history = []
        try:
            async for msg in message.channel.history(limit=20):
                history.append(msg)
        except Exception as e:
            print(f"Error fetching history: {e}")
            history = [message]

        # Reverse to get chronological order
        history.reverse()

        # Start with system and developer prompts (matching training data format)
        formatted_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "developer", "content": "chat"},
        ]

        wanted = self._image_attachments(history)

        # Add conversation history
        for msg in history:
            if msg.author == self.client.user:
                # Bot's own messages are "assistant"
                formatted_messages.append({"role": "assistant", "content": msg.content})
            else:
                # Other users' messages include username for context
                content = f"{msg.author.display_name}: {msg.content}"
                # Remove bot mentions from the content to clean up the prompt
                if self.client.user:
                    content = content.replace(f"<@{self.client.user.id}>", "").strip()
                turn = {"role": "user", "content": content}
                images = await self._read_images(msg, wanted)
                if images:
                    turn["images"] = images
                formatted_messages.append(turn)

        # Need at least one user message beyond the prompts. Empty string, not
        # None: the caller reads None as "the generator failed" and says so out
        # loud, and there is nothing to apologize for here.
        if len(formatted_messages) <= 2:
            return ""

        formatted_messages = self._fit_to_budget(formatted_messages, PROMPT_BUDGET)
        formatted_messages = [_with_image_parts(m) for m in formatted_messages]

        # Run generation in a thread pool to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, self._call_generator, formatted_messages
        )

        return response

    def _image_attachments(self, history: list) -> set:
        """Ids of the newest image attachments to read, at most MAX_IMAGES.

        Empty when the run cannot read images, so a text-only model never
        downloads them. The bot's own attachments are skipped: an image belongs
        to the user turn that asked about it."""
        backend = getattr(self.generator, "backend", None)
        if not getattr(backend, "reads_images", False):
            return set()
        wanted = set()
        for msg in reversed(history):
            if msg.author == self.client.user:
                continue
            for attachment in msg.attachments:
                if len(wanted) >= MAX_IMAGES:
                    return wanted
                if _looks_like_image(attachment) and attachment.size <= MAX_IMAGE_BYTES:
                    wanted.add(attachment.id)
        return wanted

    async def _read_images(self, msg, wanted: set) -> list:
        """Encoded bytes of ``msg``'s wanted attachments that PIL can read."""
        from praxis.vision.images import readable_image

        images = []
        for attachment in msg.attachments:
            if attachment.id not in wanted:
                continue
            try:
                data = await attachment.read()
            except Exception as e:
                print(f"Discord: could not fetch {attachment.filename}: {e}")
                continue
            if readable_image(data):
                images.append(data)
            else:
                print(f"Discord: {attachment.filename} is not a readable image")
        return images

    def _fit_to_budget(self, messages: list, budget: int) -> list:
        """Drop the OLDEST history turns until the prompt fits ``budget``.

        The generator truncates too, but it cuts from the FRONT of the token
        stream (``Generator._prepare_inputs``), and the front is the system and
        developer turns. Twenty Discord messages routinely exceed the budget on
        a byte tokenizer, so the header - the only thing telling the model this
        is a chat at all - was the first casualty, and under ``prose`` there is
        no ``[BOS]`` left behind to re-anchor on. Trimming here keeps the header
        and spends the budget on recent turns instead.

        Never drops below the header plus one turn: an over-budget single
        message is the generator's truncation to handle, not ours.
        """
        if not self.tokenizer:
            return messages
        header, turns = messages[:2], messages[2:]
        while len(turns) > 1:
            try:
                # Images cost no prompt tokens (praxis/vision reads them
                # beside the sequence), so only the text is measured.
                text = [{"role": m["role"], "content": m["content"]} for m in turns]
                rendered = self.tokenizer.apply_chat_template(
                    header + text, tokenize=False, add_generation_prompt=True
                )
                if len(self.tokenizer.encode(rendered)) <= budget:
                    break
            except Exception as e:
                print(f"Error measuring prompt: {e}")
                break
            turns = turns[1:]
        return header + turns

    def _call_generator(self, messages: list) -> Optional[str]:
        """Call the generator synchronously (runs in thread pool)."""
        from praxis.web.utils import generate_from_messages, serving_defaults

        try:
            # The run's standing prompts and decode knobs, the same ones the web
            # chat gets. Without them Discord decoded with no length pressure
            # and no system prompt, so a reply ran the full MAX_NEW_TOKENS as
            # one uninterrupted burst inside a training step - long enough on a
            # display-attached GPU for the driver's channel watchdog to fire.
            result = generate_from_messages(
                messages=messages,
                generator=self.generator,
                tokenizer=self.tokenizer,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.7,
                do_sample=True,
                truncate_to=PROMPT_BUDGET,
                **serving_defaults(),
            )
            return result
        except Exception as e:
            print(f"Generator error: {e}")
            return None

    def stop(self):
        """Stop the Discord bot."""
        if self.client and self._loop:
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self.client.close(), self._loop
                )
                future.result(timeout=5.0)
            except Exception:
                pass

        if self._loop and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except Exception:
                pass

        print("Discord bot disconnected")


def _with_image_parts(message: dict) -> dict:
    """A turn holding ``images`` as OpenAI content parts, the form
    ``generate_from_messages`` reads from the web chat too."""
    images = message.get("images")
    if not images:
        return message
    from praxis.vision.images import encode_data_url

    parts = [{"type": "text", "text": message["content"]}]
    parts += [
        {"type": "image_url", "image_url": {"url": encode_data_url(data)}}
        for data in images
    ]
    return {"role": message["role"], "content": parts}


# Global bot instance
_bot = None


class Integration(BaseIntegration):
    """Discord bot integration for Praxis."""

    def __init__(self, spec: IntegrationSpec):
        super().__init__(spec)
        self.bot = None

    def add_cli_args(self, parser) -> None:
        """Add Discord CLI arguments."""
        networking_group = None

        for group in parser._action_groups:
            if group.title == "networking":
                networking_group = group
                break

        if networking_group is None:
            networking_group = parser.add_argument_group("networking")

        networking_group.add_argument(
            "--discord",
            action="store_true",
            default=False,
            help="Enable Discord bot integration",
        )
        networking_group.add_argument(
            "--discord-token",
            type=str,
            default=None,
            help="Discord bot token (can also be set via DISCORD_TOKEN env var)",
        )
        networking_group.add_argument(
            "--discord-nickname",
            type=str,
            default=None,
            help="Bot's display name for prompt formatting (defaults to bot's Discord username)",
        )

    def on_api_server_start(self, host: str, port: int) -> None:
        """Start the Discord bot when API server starts.

        Args:
            host: API server host
            port: API server port
        """
        global _bot

        # Check if Discord is enabled
        try:
            from praxis.cli import get_cli_args

            args = get_cli_args()
            if not getattr(args, "discord", False):
                return
        except Exception:
            return

        if _bot is not None:
            print("Discord bot already running")
            return

        # Load from .env
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        # Get token from args or environment
        token = getattr(args, "discord_token", None) or os.getenv("DISCORD_TOKEN")
        if not token:
            print(
                "Discord error: No token provided. Set DISCORD_TOKEN env var or use --discord-token"
            )
            return

        # Get nickname (use bot's username as default)
        nickname = getattr(args, "discord_nickname", None)

        # Get generator and tokenizer from Flask app
        try:
            from praxis.web import app

            generator = app.config.get("api_server")
            if generator:
                generator = generator.generator
            else:
                generator = app.config.get("generator")

            tokenizer = app.config.get("tokenizer")

            if not generator:
                print("Discord error: Generator not available")
                return
        except Exception as e:
            print(f"Discord error: Could not access generator: {e}")
            return

        print(f"Starting Discord bot...")
        _bot = DiscordBot(token, nickname, generator, tokenizer)
        success = _bot.start()

        if success:
            print("Discord bot is online")
        else:
            print("Discord bot failed to start")
            _bot = None

    def cleanup(self) -> None:
        """Clean up Discord bot resources."""
        global _bot

        if _bot is not None:
            _bot.stop()
            _bot = None
