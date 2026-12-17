"""Networking-related CLI arguments."""


class NetworkingGroup:
    """Networking configuration arguments."""

    name = "networking"

    @classmethod
    def add_arguments(cls, parser):
        """Add networking arguments to the parser."""
        group = parser.add_argument_group(cls.name)

        # Where a run is *served* is infrastructure, not architecture. These
        # stay out of the hash or a run that rolled to a free port (see the
        # launcher's allocate_ports) would get a different identity - and a
        # different checkpoint directory - than the same run on the default port.
        group.add_argument(
            "--host-name",
            type=str,
            default="localhost",
            help="Serve the local API at this CNAME",
            exclude_hash=True,
        )

        group.add_argument(
            "--port",
            type=int,
            default=2100,
            help="Serve the local API at this port",
            exclude_hash=True,
        )

        # One switch for every integration that puts a run's outputs somewhere
        # public; each checks ``args.publish`` (Cloudflare Pages: a static
        # dashboard snapshot). Where results go is not what the run is, so it
        # stays out of the hash.
        group.add_argument(
            "--publish",
            action="store_true",
            default=False,
            help="Publish this run's outputs through every integration that "
            "publishes (Cloudflare Pages: a static dashboard snapshot)",
            exclude_hash=True,
        )

        group.add_argument(
            "--donations",
            type=str,
            default="https://buymeacoffee.com/vectorrent",
            help="URL the web app's donations icon links to (empty string hides it)",
        )

        group.add_argument(
            "--spider",
            type=str,
            nargs="*",
            default=None,
            metavar="KEY=VALUE",
            choices=None,
            registry="spider",
            help=(
                "Enable the background web spider. Bare '--spider' uses the "
                "gentle profile; KEY=VALUE entries override it, e.g. "
                "'--spider profile=gentle tick_seconds=600 max_sites=8'. "
                "See the spider registry for profiles."
            ),
        )

        group.add_argument(
            "--title",
            type=str,
            default=None,
            registry="threads",
            help=(
                "Paper thread (layout) the living paper builds: the title block, "
                "master document, and which content generators run. "
                "See the threads registry in praxis/pillars/thread.py."
            ),
        )

        group.add_argument(
            "--author",
            type=str,
            nargs="*",
            default=["Ryan J. Brooks"],
            help=(
                "Authors written to the living paper's \\author block. The original author is always preserved and listed first. Pass additional names to append them."
            ),
        )
