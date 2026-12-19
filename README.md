<div align="center">

# Circuit Trace

![pic](pic.png)

**Open up a language model. Interrupt its computation. See what survives.**

A hands-on, local mechanistic interpretability laboratory for Qwen3.

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](#requirements)
[![Transformers](https://img.shields.io/badge/Transformers-4.57.3-FFD21E)](#requirements)
[![License](https://img.shields.io/badge/License-MIT-78ebc1)](LICENSE)

[Installation](#installation) · [First experiment](#your-first-experiment) · [Matrix bridges](#experimental-matrix-bridges) · [Measurements](#reading-the-instrument)

</div>

---

What happens if you stop a language model halfway through its computation? Which transformer blocks are essential to an answer? Could some of them be replaced by small learned matrices instead?

**Circuit Trace** turns those questions into an interactive experiment. Type a prompt, modify Qwen's internals in the browser, and compare the resulting answer against the intact model. Watch the residual stream evolve, one block at a time.

The interface controls a real PyTorch model running on your own machine — not a simulation of an LLM. All interventions are temporary; the original checkpoint stays untouched.

## What you can do

| Instrument | Experiment |
| :--- | :--- |
| **Residual stream replay** | Step through measured layer states and inspect intermediate next-token predictions. |
| **Block surgery** | Skip attention, skip the MLP, or bypass a whole transformer block. |
| **Attention head controls** | Mute, halve, double or invert individual query-head outputs. |
| **Progressive cut** | Disable blocks one by one and watch where the generated answer changes. |
| **Matrix bridges** | Replace whole blocks with fitted, low-rank residual updates. |
| **Side-by-side comparison** | Compare intact and modified answers, first-token KL divergence and matching token prefixes. |
| **Compute measurements** | Estimate saved dense linear operations and optionally benchmark both configurations. |
| **Save and continue** | Export a selected comparison as JSON or continue the conversation from the modified reply. |

## How it works

```mermaid
flowchart TD
    P[Prompt] --> E[Token embeddings]
    E --> A[Intact Qwen3]
    E --> B[Modified Qwen3]
    A --> R[Reference reply]
    B --> C[Block and head interventions]
    C --> M[Modified reply]
    R --> D[Compare replies and layer traces]
    M --> D
    D --> V[Browser laboratory]
```

A single locally loaded model executes both paths. The intact path remains the reference; the modified path uses runtime interventions. No changes are written to the model weights.

## Requirements

| Component | Recommended setup |
| :--- | :--- |
| Python | Python 3.13 (the original Windows setup); other versions may work if dependencies support them. |
| PyTorch | A compatible recent release; the dependency file recommends 2.6 or newer. Install the CUDA build for NVIDIA acceleration. |
| Transformers | **Exactly 4.57.3** — the code accesses version-specific Qwen3 internals. |
| Model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), or a compatible local dense Qwen3 checkpoint. |
| GPU | NVIDIA CUDA-capable GPU recommended. A 12 GB RTX 3060 is the target development setup. |
| CPU | Supported in FP32, but the full model will be considerably slower and use more system RAM. |
| Browser | A modern browser; no Node.js, npm or frontend build needed. |
| Storage & network | Several GB of free storage for dependencies and model weights; internet for the first download unless already cached. |

The full model uses BF16 on supported CUDA hardware, otherwise FP16 on CUDA or FP32 on CPU. Exact memory use depends on the checkpoint, prompt length, cache and bridge fitting.

## Installation

### 1. Get the code

```bash
git clone https://github.com/anttiluode/CircuitTrace.git
cd CircuitTrace
```

Alternatively, download the repository as a ZIP and extract the entire folder.

### 2. Create an environment

**Windows (PowerShell):**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

For an NVIDIA GPU, first install the CUDA-enabled PyTorch build suitable for your driver and operating system using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Run its suggested pip command inside the active environment.

For CPU use, select the appropriate CPU build instead.

Then install the project's requirements:

```bash
python -m pip install -r requirements.txt
```

Check your setup:

```bash
python -c "import torch, transformers; print(torch.__version__, transformers.__version__); print('CUDA available:', torch.cuda.is_available())"
```

If CUDA is unavailable, the full model falls back to CPU. The model weights are downloaded on the first run unless already cached.

### 4. Launch the lab

```bash
python lab.py
```

Open **[http://127.0.0.1:8047/](http://127.0.0.1:8047/)** if your browser does not open automatically. Press Ctrl+C in the terminal to stop the server. Do not open `index.html` directly; it needs the Python backend.

> **Existing Windows CUDA setup?** If the `python3.13` command already has CUDA PyTorch installed, you can use `start.bat` instead. It creates a separate `.ct` environment that inherits system packages and installs Transformers 4.57.3 if necessary. It does not install PyTorch itself. For a fresh machine, use the manual instructions above.

### Launch options

| Command | Purpose |
| :--- | :--- |
| `python lab.py --tiny` | Lightweight CPU demo with a randomly initialized Qwen3 network; not meaningful language output. |
| `python lab.py --model path/to/checkpoint` | Load a compatible dense Qwen3 model from a local directory. |
| `python lab.py --port 8050` | Use a different local port. |
| `python lab.py --no-browser` | Start without opening a browser. |
| `python check.py` | Run the random tiny-network plumbing checks without downloading a model. |
| `python check.py --real` | Run the checks on the default Qwen3-1.7B model. Stop the lab first to free GPU memory. |

## Your first experiment

1. **Establish a baseline.** Ask "What is the capital of Finland? Answer with one word." Run the intact model twice. Check that the answer is correct and that the token prefix matches and KL is zero or very close.
2. **Intervene.** Select block B23 and try **No MLP**, **No attn** and **Bypass** separately. Restore all between experiments and run again to refresh the recorded trace.
3. **Explore heads.** Select a block and mute an individual head. Try halving, doubling or inverting its output. Head gains are algebraically equivalent to scaling the matching columns of the output weight matrix at runtime. They do not save compute and have no effect when attention is skipped.
4. **Cut progressively.** Sweep from B23 through B18. Each step adds another intervention, including both endpoints. Click any result to inspect it. Stop takes effect between comparisons.
5. **Replace instead of removing.** If bypassing a block breaks the answer, try a matrix bridge. Compare both against the intact model. Test additional unseen questions before drawing conclusions.

### Block modes

| Mode | Computation |
| :--- | :--- |
| Intact | Full transformer block |
| No attn | Skip attention; keep MLP |
| No MLP | Keep attention; skip MLP |
| Bypass | Pass the residual stream through unchanged |
| Bridge | Add a fitted low-rank residual update instead of the original block |

## Experimental matrix bridges

The bridge experiment asks whether a small linear proxy can carry enough of the original block's computation to preserve some behavior. It is inspired by the idea of ephaptic coupling, rather than a biological model of it.

For each selected block, the lab fits a reduced-rank ridge approximation to the intact block's output minus its input:

```text
Original:   x → attention + MLP → x + Δx
Bridge:     x → normalize → U → V → x + Δx̂
Bypass:     x                      → x
```

- Available ranks: **4, 16, 32, 64**.
- Each bridged block gets its own fitted factors.
- The first eight nonempty calibration lines are independently chat-formatted and truncated to 256 tokens each.
- The fit projects normalized inputs onto leading singular directions of the intact residual updates.
- The bridge has no cross-token attention; it operates on individual token states.
- Fits are cached in RAM. The evaluation prompt is not used for fitting unless included in calibration.

Keep the calibration prompts separate from your evaluation questions. The lab also runs an equivalent bypass comparison to help distinguish real bridge recovery from blocks that were unnecessary for the particular prompt.

## Reading the instrument

| Measurement | What it tells you |
| :--- | :--- |
| **Same prefix** | Number of matching generated token IDs before the two replies diverge, excluding EOS. Exact agreement is bounded by the generation limit. |
| **First-token KL** | KL divergence from the intact to the modified first-token distribution, in nats. |
| **Linear MACs saved** | Estimated reduction in dense linear multiply-accumulates per decode step. |
| **Timing** | Median of three synchronized runs after warmup, consisting of a prefill and eight fixed one-token decode steps. |
| **Attention / MLP bars** | Update norm divided by incoming block input norm. Bridge updates occupy the second bar. |
| **Layer token guesses** | Top token obtained by applying the final normalization and output projection to intermediate post-block states. Hover to see probabilities. |

Replay shows the measured states at the final prompt position, which predicts the first reply token; these are not words generated independently by individual layers.

**Important limitations**

- This is an experimental intervention tool, not a validated automatic model compressor or a complete causal circuit map.
- Dense MAC estimates count Q/K/V/O, gate/up/down, bridge factors and one vocabulary projection per decode step. They exclude attention score products, normalization, cache, fitting, memory transfer and tracing.
- Benchmarks use the same prompt and eight steps repeating its final token with a fresh KV cache. They exclude tracing, bridge fitting and token sampling. Head hooks add overhead; sweeps omit timing.
- Skipped modules remain in VRAM. No compressed checkpoint is written.
- Logit-lens predictions are descriptive probes. Identical replies on one prompt neither demonstrate correctness nor justify permanent pruning.
- The implementation targets standard dense Qwen3 full attention, one unpadded conversation, greedy generation and disabled thinking. Input is limited to 2,048 tokens and output to 192 tokens.
- The server binds to localhost and is intended for single-user experiments. Save run exports only the selected comparison, including its prompts, settings and traces. Keep saved chat data private. Continue uses the modified reply as shared history for the next pair.

## Project structure

```text
CircuitTrace/
├── lab.py             # Qwen3 inference, interventions, bridge fitting, HTTP API
├── index.html         # Interactive browser laboratory
├── check.py          # Native forward, cache and intervention checks
├── start.bat         # Launcher for existing Windows Python/CUDA setups
├── requirements.txt  # Python dependencies
└── LICENSE           # MIT
```

## Troubleshooting

| Problem | Try this |
| :--- | :--- |
| `ModuleNotFoundError: torch` | Install the appropriate PyTorch build in the environment running the lab. |
| Transformers version error | Run `python -m pip install transformers==4.57.3`. |
| CUDA is unavailable | Check that your active environment has the CUDA-enabled PyTorch build and a compatible NVIDIA driver. |
| Out of memory | Close other GPU workloads, use shorter prompts and reduce the bridge calibration data. |
| Model download fails | Check network access to Hugging Face or use `--model` with an existing local checkpoint. |
| Browser cannot connect | Wait for model loading to complete and check the terminal for the local server URL. |
| Want to check the interface without weights? | Run `python lab.py --tiny` or `python check.py`. |

## Part of a larger experiment

Circuit Trace continues the exploration of live interventions in neural computation. See [Genealogy](https://github.com/anttiluode/Genealogy) for the wider collection of related projects.

**License:** [MIT](LICENSE). Model weights have their own licensing terms.
