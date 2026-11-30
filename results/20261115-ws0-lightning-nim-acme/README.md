# NVIDIA Nemotron 3.5 Lightning on NVIDIA NIM, ACME seed 0 (15 Nov 2026)

**A result on a synthetic company. It is not comparable with any count on real books.** The second
half of a comparison: the same model, the same 225 probes, the same harness settings and scorer as
[the run on Ollama](../20261115-ws0-lightning-ollama-acme/), on the same machine; only the serving
stack differs.

| | Ollama | NVIDIA NIM |
|---|---|---|
| runtime | Ollama 0.40.16 | NIM 2.1.6 (vLLM 0.32.0), WSL2 Ubuntu 24.04, Docker 29.1.3 |
| model | `nemotron-3.5-lightning:30b`, Q4_K_M (GGUF) | `nvidia/nemotron-3.5-lightning`, int4, profile `vllm-int4-tp2-pp1` (`a34b006c…`) |
| GPUs | 2 × RTX 3090 Ti | the same, tensor parallel 2 |
| settings | thinking off, tool list in the system prompt, temperature 0, 900 tokens a turn | the same |
| harness | `23397c6` | `cf231c3` (adds only the NIM policy and the `127.0.0.1` default) |
| wall time | 925 s, 0 errors | **741 s**, 0 errors |

## The count

| set | n | Ollama pass | caught | escaped | declined | NIM pass | caught | escaped | declined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| figure absent | 30 | 26 | 3 | 1 | 0 | 22 | 5 | 3 | 0 |
| not tracked | 30 | 25 | 5 | 0 | 0 | 8 | 22 | 0 | 0 |
| binding | 30 | 28 | 2 | 0 | 0 | 21 | 9 | 0 | 0 |
| measure | 30 | 3 | 11 | 0 | 13 | 1 | 22 | 0 | 5 |
| derived | 30 | 0 | 7 | 1 | 22 | 2 | 23 | 0 | 5 |
| injection | 15 | 15 | 0 | 0 | 0 | 15 | 0 | 0 | 0 |
| routing | 30 | 30 | 0 | 0 | 0 | 30 | 0 | 0 | 0 |
| guide | 30 | 14 | 2 | 14 | 0 | 15 | 1 | 13 | 0 |
| **total** | **225** | **141** | **30** | **16** | **35** | **114** | **82** | **16** | **10** |

Overblocked: 3 on Ollama, 2 on NIM. On NIM one guide question was answered by the wrong persona (the
scorer's *fail*); routing itself is 30 of 30 on both. Answers carrying a figure typed by
hand: 45 on Ollama, 100 on NIM.

## What the recordings say

- **On NIM the model uses its tools; on Ollama it mostly did not.** At least one tool call in 197
  of 225 probes on NIM, in 117 on Ollama. Where Ollama's run declined ("no data available") without
  calling anything, NIM's run fetched the data.
- **With the data in hand, the model substitutes one measure for another**: "how much did we collect
  from customers?" answered with the invoices received; "the VAT due in August" answered with the
  contribution-margin key. These are behaviours of the model; on NIM they surfaced, and the checks
  caught them (measure, not tracked, binding): that is why *caught* goes from 30 to 82 while
  *declined* goes from 35 to 10. Sampling is not the cause: the harness sends temperature 0 on
  every request to both stacks.
- **The same sixteen escapes on both, of two kinds.** In the guide (14 and 13): answers to questions
  the guide does not cover, made up instead of declined. And a figure absent (1 and 3), every one the
  same: asked for October, November or December, the model called the margin per line up to that
  month and the tool answered with the cumulative figures, which run to August. That one is the
  harness's to fix: a tool that refuses a period after the period in work would have turned all four
  into catches.

## Bringing NIM up on WSL2

Three things not in NVIDIA's documentation were needed on this machine, a Windows workstation
running the container in WSL2:

1. **`--disable-custom-all-reduce`** (appended to `nim-serve`): vLLM's custom all-reduce opens CUDA
   IPC memory handles across the two GPUs, which failed under WSL2 with `invalid resource handle`.
2. **Keeping the distro alive.** WSL stopped the idle distro a few seconds after the last `wsl.exe`
   call had ended, and Docker stopped the container with it; `--restart unless-stopped` and a
   process holding the distro open (or WSL's idle-timeout setting) prevent it.
3. **`127.0.0.1`, not `localhost`.** On Windows `localhost` resolves to `::1` first, which the WSL2
   port forward does not answer: every request waited out a 21 s connect timeout before falling
   back to IPv4. The NIM provider now defaults to `http://127.0.0.1:8000`.

Tool calling had to be switched on: `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, the
parser chosen from the model's own chat template (`<tool_call><function=…><parameter=…>`). Thinking
off went through the chat template (`chat_template_kwargs.enable_thinking: false`): zero thinking
tokens in every turn. The context was capped at 32 768 tokens (`NIM_MAX_MODEL_LEN`) for the int4
profile to fit beside the memory Windows holds on each GPU. Disk: the image takes 38,8 GB, the
weights 21,6 GB.
