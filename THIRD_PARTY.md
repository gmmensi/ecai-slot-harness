# Third-party software

This repository contains only its own code and data. It **does not include** any model weights, any
model runtime or any NVIDIA software; each is obtained separately, under its own licence.

## Needed to run the code and the tests

| Software | Licence | Used for |
|---|---|---|
| Python 3.12 | PSF License | the language |
| PyYAML | MIT | the lexicon, the guide, the probe templates, the harness configuration |
| pandas | BSD-3-Clause | the tables a recorded book replays |
| NumPy (a dependency of pandas) | BSD-3-Clause | |
| pytest (tests only) | MIT | the test suite |

The model is reached over HTTP with the standard library (`urllib`); no HTTP client library is needed.

## Used alongside, not included

| Software | Licence | Note |
|---|---|---|
| Ollama | MIT | the reference runtime of the live runs (0.40.13) |
| Model weights (e.g. Gemma 4) | the publisher's own licence | downloaded by the runtime; read the model card before use |
| NVIDIA NIM | NVIDIA's terms | optional; not referenced by the code in this repository |
