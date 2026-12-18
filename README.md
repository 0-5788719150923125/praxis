# praxis

_The process by which a theory, lesson, or skill is enacted, embodied, realized, applied, or put into practice._

---

![Terminal](./static/terminal.webp)

---

## description

The Praxis platform is an ever-evolving, local-first, peer-to-peer, burstable, flexible, modular, extensible and decentralized framework for the practice of [computational alchemy](https://www.reddit.com/r/MachineLearning/comments/1b6ggpz/comment/ktc2ujd). We are building a multi-modal fleet of AI agents that are small and simple, easy to parallelize, fault-tolerant, portable, and performant at any scale. We will achieve this via identity-weighted multipath routing, symbolic decision-making and prayer (asynchronous).

<details>

<summary>features</summary>

<!-- AUTODOC:FEATURES:BEGIN -->

Praxis is organized as 60 registry namespaces. The feature categories below link to a docs page listing the concrete implementations and their source. See [docs/index.md](docs/index.md) for the full map.

- [Activation combination types](docs/activation-types.md) (6)
- [Activation functions](docs/activations.md) (35)
- [Attention mechanisms](docs/attention.md) (42)
- [Block-stacking decoders](docs/decoders.md) (4)
- [Chat formats](docs/chat-formats.md) (3)
- [Classifiers](docs/classifiers.md) (18)
- [Data sampler strategies](docs/samplers.md) (6)
- [Decoder block layouts](docs/blocks.md) (9)
- [Diffusion objectives](docs/diffusion.md) (2)
- [Expert mixing](docs/mixing.md) (6)
- [Fast weights](docs/fast-weights.md) (10)
- [Feedforward experts](docs/dense.md) (12)
- [Foreign model adapters](docs/model-adapters.md) (1)
- [Foreign model tasks](docs/model-tasks.md) (1)
- [Generators](docs/generators.md) (3)
- [Halting / early exit](docs/halting.md) (5)
- [Input encoders](docs/encoders.md) (28)
- [K/V source mixing](docs/kv-mixing.md) (2)
- [Layer-routing controllers](docs/controllers.md) (8)
- [Long-term memory](docs/memory.md) (16)
- [Loss functions](docs/losses.md) (13)
- [Mixture-of-widths](docs/width.md) (7)
- [Model transforms](docs/transforms.md) (10)
- [Mono-forward graph cutting](docs/mono.md) (3)
- [Multi-token prediction](docs/mtp.md) (2)
- [Normalization layers](docs/normalization.md) (8)
- [Numeric precision](docs/precision.md) (4)
- [Operators](docs/operators.md) (2)
- [Optimizer profiles](docs/optimizers.md) (7)
- [Optimizer wrappers](docs/wrappers.md) (8)
- [Paper threads](docs/threads.md) (4)
- [Parameter-efficient finetuning](docs/peft-profiles.md) (5)
- [Per-task loss weighting](docs/task-weights.md) (4)
- [Positional encoding](docs/encoding.md) (6)
- [Recurrent cells](docs/recurrent.md) (2)
- [Regularizers](docs/regularizers.md) (7)
- [Remote-expert orchestration](docs/orchestration.md) (6)
- [Residual connections](docs/residuals.md) (5)
- [RL controller profiles](docs/rl-profiles.md) (3)
- [RL policies](docs/rl-policies.md) (7)
- [Sequence compression](docs/compression.md) (3)
- [Sequence sorting](docs/sorting.md) (5)
- [Sequence-length curriculum](docs/seq-curriculum.md) (2)
- [Token embeddings](docs/embeddings.md) (15)
- [Token routers](docs/routers.md) (15)
- [Tokenizers](docs/tokenizers.md) (8)
- [Trainers](docs/trainers.md) (2)
- [Training strategies](docs/strategies.md) (5)
- [Training-loop governors](docs/governors.md) (1)
- [Vision](docs/vision.md) (4)
- [Web-spider profiles](docs/spider.md) (2)
- [Winding](docs/winding.md) (2)

<!-- AUTODOC:FEATURES:END -->

</details>

<details>

<summary>layout</summary>

<!-- AUTODOC:LAYOUT:BEGIN -->

Top-level directories, with detail sourced from each one's README
where present.

- **[`docs/`](docs/)** - Auto-generated per-registry docs. Regenerated at every launch.
- **[`environments/`](environments/README.md)** - Environment configurations override all other settings (defaults, experiments, and CLI args) to provide controlled presets for different use cases.
- **[`evaluation/`](evaluation/)** - Evaluation harnesses and helpers.
- **[`experiments/`](experiments/README.md)** - This directory contains experiment configurations for Praxis. Each `.yml` file defines a preset combination of CLI arguments.
- **[`integrations/`](integrations/README.md)** - This directory contains optional integrations that extend Praxis with additional functionality. Each integration is self-contained and can be automatically loaded based on CLI flags or conditions.
- **[`next/`](next/)** - Long-form research notes, exploratory writing, and the project [roadmap](next/roadmap.md).
- **[`praxis/`](praxis/)** - The model framework itself. See [docs/index.md](docs/index.md) for the per-registry feature map.
- **[`research/`](research/)** - The research paper, in LaTeX.
- **[`staging/`](staging/README.md)** - Welcome to the junkyard! This is where we dump experimental code that doesn't belong in core Praxis.
- **[`static/`](static/)** - Images used in the README and the web dashboard.
- **[`tests/`](tests/)** - Unit tests. Run with ``pytest tests -x``.
- **[`tools/`](tools/README.md)** - A shared toolbox of small CLI utilities, callable directly by both the human and the assistant (and, eventually, by Praxis models at inference time) so neither side has to relay numbers off charts or read/copy/paste data between contexts. Each tool is single-purpose and runs as `python ...

<!-- AUTODOC:LAYOUT:END -->

</details>

<details>

<summary>subsystems</summary>

<!-- AUTODOC:SUBSYSTEMS:BEGIN -->

Standalone subsystems, documented outside the registry map.

- [CLI arguments](docs/cli.md) - every `./launch` flag, grouped as in `--help`.
- [Web stack](docs/web.md) - dashboard, JSON API routes, and inference endpoints.
- [Pillars](praxis/pillars/) - builds the [research paper](research/main.pdf) from the code and its runs: config-gated prose, checked proofs, figures. Rebuild with `python -m praxis.pillars.build`.

<!-- AUTODOC:SUBSYSTEMS:END -->

</details>

<details>

<summary>installation, configuration, and usage</summary>

## commands

The launch script will automatically manage the virtual environment. To start, simply run:

```sh
./launch
```

To view all supported command-line arguments:

```sh
./launch --help
```

Every flag is also catalogued in [docs/cli.md](docs/cli.md), auto-generated from the parser on each launch.

For development with quick iteration:

```sh
./launch --dev --no-dashboard
```

To run inside Docker (uses the GPU when there is one and Docker has the NVIDIA runtime, else the CPU; forwards all subsequent flags):

```sh
./launch compose --alpha
```

To serve it publicly over HTTPS, point a DNS name at the server and set `PRAXIS_HOST` to it in `.env`: `./launch compose` then puts Traefik in front of the run, on ports 80 and 443, with a certificate from Let's Encrypt.

To tear a running compose stack back down:

```sh
./launch stop
```

To run unit testing (accepts pytest arguments):

```sh
./launch test -x
```

## recommendations

We recommend you use a `batch-size` of at least 16, if possible. Batches periodically trade size for sequence length: a sequence multiplier of 2x, 4x or 8x divides the batch size by the multiplier squared, keeping token count constant. Each tier unlocks when `batch-size` reaches the multiplier squared (4, 16, 64).

We also recommend using an Nvidia GPU.

```sh
./launch --batch-size 16 --device cuda
```

To apply [alpha](experiments/alpha.yml) settings to your [experiment](experiments/README.md):

```sh
./launch --alpha
```

To apply [dev](environments/dev.yml) settings within your [environment](environments/README.md), with device overrides:

```sh
./launch --alpha --dev --device cuda:8 --quiet
```

## use with transformers

`PraxisForCausalLM` is a real `PreTrainedModel` + `GenerationMixin`, so once registered, any Praxis checkpoint works with the `transformers` Auto\* classes:

```py
from transformers import AutoModelForCausalLM, AutoTokenizer
from praxis import PraxisConfig
from praxis.trainers import register_praxis_models

register_praxis_models()

config = PraxisConfig(
    embed_size=512,
    hidden_size=384,
    depth=6,
    num_heads=8,
    device_map="cuda:0",
)

tokenizer = AutoTokenizer.from_pretrained("UNSAFE/praxis-4096")
model = AutoModelForCausalLM.from_config(config)

input_ids = tokenizer.encode("The quick brown fox ")
outputs = model.generate(input_ids, do_sample=True)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
# --> The quick brown fox jumped over a lazy dog.
```

## train somebody else's model

It goes the other way too. `--model-name` loads any published `transformers`
checkpoint and trains it under the Praxis objectives - the criterion and its
regularizers, the assistant mask, the task weighter, the forward-path RL
policies - with the whole data pipeline, dashboard and web stack around it:

```sh
./launch --model-name HuggingFaceTB/SmolLM2-135M-Instruct \
         --peft-type lora --rl-type preference --optimizer-wrappers schedule_free
```

[`experiments/smol.yml`](experiments/smol.yml) is that run as a config, with the
reasoning written down: `./launch --smol`.

The checkpoint is authoritative about itself. Its architecture, config,
vocabulary and chat template are used verbatim, and there is no translation
layer between Praxis's argument names and its own - `--model-kwarg key=value`
forwards anything else straight to `from_pretrained`. Because of that, the
Praxis _architecture_ flags cannot apply, and passing one is an error rather
than a silent no-op. Everything that describes the RUN still does.

`--peft-type` freezes the loaded weights and trains an adapter in their place
(`lora`, `lora_attention`, `rslora`, `dora`); checkpoints then hold only the
adapter, since the base comes back from the hub. `--no-train` skips the
training loop entirely and just serves the model, which is often all a
published checkpoint needs.

</details>

<details>

<summary>showcase</summary>

## web stack

The dashboard and chat interface live at <http://localhost:2100>, backed by a JSON API for inference, metrics, and run management. See [docs/web.md](docs/web.md) for the architecture, the full route table (auto-generated from the live Flask app), and Python examples for the `/input` and `/messages` endpoints.

![Praxis Chat](./static/chat.webp)

The Terminal tab streams the live training dashboard - error and validation, the rolling sampled-context blocks, the system panel, and the loss curve:

![Terminal tab](./static/dashboard.webp)

The Customs tab inspects the instantiated model. Its Architecture card renders the full module tree, so the registry choices for a run are legible at a glance (shown here for a `--beta` model: byte-latent encoder, Arc attention, KL-divergence halting):

![Architecture card](./static/architecture.webp)

</details>

<details open>

<summary>won't do</summary>

- cryptocurrency

</details>

<details open>

<summary>community</summary>

- [Live Demo](http://alpha.src.eco/)
- [Static Demo](https://arc.src.eco)
- [Discord](https://discord.gg/bp3SuFae5M)
- [Youtube](https://youtube.com/@The-Arc)
- [The Source](https://src.eco)

</details>

## limitations

- You will quickly run into rate limits with the Huggingface Datasets API. This is because anonymous users tend to be bots, and are subjected to severe restrictions. To alleviate this problem, you can install [huggingface-cli](https://huggingface.co/docs/huggingface_hub/en/guides/cli), and authenticate with a real user account. Praxis will use this user automatically.
