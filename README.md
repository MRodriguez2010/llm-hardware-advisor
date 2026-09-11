# LLM Hardware Advisor

Inspect your machine's CPU, RAM, and GPU, then rank local language-model options
by estimated memory fit, speed, task preference, and available runtime metadata.
Get the same recommendations in a local browser, terminal, or JSON.

[![CI](https://github.com/MRodriguez2010/llm-hardware-advisor/actions/workflows/ci.yml/badge.svg)](https://github.com/MRodriguez2010/llm-hardware-advisor/actions/workflows/ci.yml)

## Run

Requires Go 1.26+; current verification uses Go 1.27.1. The program has no
third-party Go modules.

```bash
git clone https://github.com/MRodriguez2010/llm-hardware-advisor.git
cd llm-hardware-advisor
go build -o llm-hardware-advisor ./cmd/llm-hardware-advisor
./llm-hardware-advisor --skip-update
```

The browser opens on **http://127.0.0.1:8080**. Use `--no-browser` to print the URL
without opening it, and `--port 0` to select an available local port. Exit uses
a same-origin form with a per-process token; Ctrl+C also stops the program.

```bash
./llm-hardware-advisor --cli --skip-update --goal coding
./llm-hardware-advisor --json --skip-update > recommendations.json
./llm-hardware-advisor --cli --cache-dir ./data/model-cache
```

Goals: `balanced`, `quality`, `speed`, `coding`, `low-memory`, `long-context`.
The cache defaults to `~/.llm-recommender/models.json` for compatibility. The
bundled catalog works offline with `--skip-update`. A normal run refreshes public
Hugging Face catalog metadata and checks a bounded selection of repository trees;
this can take several minutes. Network failures preserve cached data and display
an incomplete-refresh warning. Bundled metadata never claims a live timestamp.

## How recommendations work

1. Detect local hardware using OS information and available GPU tools.
2. Load bundled or cached model metadata; optionally refresh public metadata.
3. Estimate weight memory, quantization, GPU coverage, and runtime compatibility.
4. Rank candidates for the selected goal and show the reasons and tradeoffs.

The source separates [hardware detection](pkg/hardware), [metadata](pkg/models),
[ranking](pkg/recommender), [terminal/JSON output](pkg/output), and the
[local browser interface](pkg/web). Tests use synthetic hardware profiles and
mock HTTP responses, so they work offline and never use your model cache.

## Limits and privacy

**Scores, confidence labels, and tokens-per-second values are heuristics, not
measured benchmarks or calibrated probabilities.** Model size and context may
be inferred from names. Several GPUs' combined VRAM does not guarantee a runtime
can use it together. Model artifacts, runtime support, model licenses, and fit
need verification before a large download or deployment.

The bundled catalog is a starting point, not a claim to cover the newest models.
Artifact checks inspect file names, not model contents or execution. Suggested
commands are displayed for review; this program does not execute them, install
runtimes, download model weights, or run inference.

Hardware detection is local. Online mode requests public model metadata from
Hugging Face; it does not send a hardware report. There is no telemetry, API key,
paid-model fallback, or account system. Anyone using your local account can inspect
the same hardware. Keep generated reports private if you do not want to share it.

Linux is validated. macOS and Windows builds are cross-compiled in CI, which does
not establish physical GPU detection or browser acceptance on those systems.

## Verify

```bash
go test -race ./...
go vet ./...
make build-all
```

Regression checks cover representative hardware rankings, decimal and MoE model
sizes, failed/partial refreshes, metadata escaping, loopback request boundaries,
shutdown protection, occupied ports, and unsafe command identifiers.

MIT covers this program, not the models it lists. See [authorship](AUTHORS.md),
[contributing](CONTRIBUTING.md), and [security and support](SECURITY.md).
