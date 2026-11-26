# RussianDocsOCR-ports — Go, .NET 8 and Kotlin/JVM ports

Reimplementations of [`RussianDocsOCR`](https://github.com/protei300/RussianDocsOCR) (`document_processing/` and `service/`) in Go, .NET 8, and Kotlin/JVM, each graded against the pinned Python reference in [`reference/`](https://github.com/protei300/RussianDocsOCR) by its conformance harness rather than by inspection.

## Cloning (submodule required)

The Python reference, conformance suite, shared frontend (`web/`), anonymised samples, and model manifest are pinned as the `reference/` git submodule:

```bash
git clone --recursive https://github.com/protei300/RussianDocsOCR-ports.git
cd RussianDocsOCR-ports
```

If you already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

To fetch the pinned ONNX model weights into `reference/document_processing/models`:

```bash
python reference/scripts/fetch_models.py --jobs 8
```

## Compatibility

| Ports release | Pinned `RussianDocsOCR` (`reference/`) | Model weights |
|---|---|---|
| `v4.12.1` | `v4.12.1` (compatible with `v4.12.0` pipeline) | `models-v14` |

## The four implementations

| Port | Language / stack | Service port | Conformance | Docker |
|---|---|---|---|---|
| [`reference/`](https://github.com/protei300/RussianDocsOCR) | **Python 3.12** — the reference | 8002 | defines the goldens | built, 7.72 GB (GPU); runs as `rdocs`, not root |
| [`go/`](go/) | Go 1.24+, cgo, gocv, `onnxruntime_go` | 8003 | **every stage, cpu + gpu** | built, 902 MB (CPU) / 6.73 GB (GPU) |
| [`dotnet/`](dotnet/) | .NET 8, OpenCvSharp4, `Microsoft.ML.OnnxRuntime` | 8004 | **every stage, cpu + gpu** | built, 2.31 GB / 7.56 GB |
| [`java/`](java/) | Kotlin 2.4 on JDK 21, `org.opencv`, ORT 1.21.1 | 8005 | **every stage, cpu + gpu** | built, 2.01 GB / 7.21 GB |
| `cpp` | — | — | not started | — |

The stage list is [`reference/conformance/spec/stages.md`](reference/conformance/spec/stages.md); the tolerance rules are [`reference/conformance/spec/tolerances.md`](reference/conformance/spec/tolerances.md) (floats `abs <= 1e-3`, discrete outputs exact).

Honest comparisons, all measured rather than assumed:

- **Recognition speed is a three-way tie on CPU.** One file through all three services interleaved in the same minute: Python 595 ms, Kotlin 592 ms, .NET 824 ms. Almost all of the work is ONNX Runtime and OpenCV, which is the same C++ in every port.
- **Only the CPU image is dramatically smaller.** Go's 902 MB against Python's ~1.5–2 GB is real; the GPU images are 6.73 / 7.21 / 7.56 / 7.72 GB (Go, Kotlin, .NET, Python) — within 15 % of each other, because CUDA and cuDNN dominate and are the same bytes in all four. **No language makes a GPU image small.**
- **Startup and memory are where the ports win.** Twelve ONNX sessions build in 531 ms (Go), 665 ms (.NET), 513–803 ms (Kotlin — 513 ms measured inside the container) against ~15 s for the Python service on GPU — mostly the absence of Python imports.
- **A CPU image can carry GPU weight by accident.** The Kotlin CPU image is 2.01 GB because its fat jar bundles `onnxruntime_gpu`, ~450 MB of which is CUDA kernels a CPU host never runs. Known, measured, and deliberately not yet fixed — see the note at the top of `java/docker/Dockerfile`.
- **Kotlin is the only port that pins the reference's exact ONNX Runtime**, 1.21.1. Neither Go nor .NET publishes an artefact at that patch.

## Documentation layout

Normative documents shared by every port:

| Document | Covers |
|---|---|
| [`CONVENTIONS.md`](CONVENTIONS.md) | how to write a port: language traps, numeric rules, parallel groups, and pipeline lease |
| [`MAPPING.md`](MAPPING.md) | file-by-file map from Python to each port and loader switch ordering |
| [`AUTH.md`](AUTH.md) | shared authentication & RBAC contract (`conformance.auth_contract`) |
| [`MEMORY.md`](MEMORY.md) | shared in-memory recognition contract (`conformance.memory_contract`) |
| [`PORTING-LESSONS.md`](PORTING-LESSONS.md) | lessons from finished ports for any future port |
| [`base/Dockerfile.models`](base/Dockerfile.models) | shared ONNX weights image layer built once and copied into every runtime image |

Inside each port (`go/`, `dotnet/`, `java/`): `README.md`, `ARCHITECTURE.md`, `DEVIATIONS.md`, and `PLAN.md`.

## Building and verifying a port

Run from the root of `RussianDocsOCR-ports` with `reference/` initialized and weights fetched:

```bash
# Build the shared models image once, then any port's runtime image:
docker build -f base/Dockerfile.models -t russiandocs-models:latest .
docker build -f go/build/Dockerfile --target runtime-cpu -t russiandocs-go:cpu .
docker build -f dotnet/build/Dockerfile --target runtime-cpu -t russiandocs-dotnet:cpu .
docker build -f java/docker/Dockerfile --target runtime-cpu -t russiandocs-java:cpu .
```

To grade a locally built port against the pinned reference:

```bash
export RDOCS_MODELS_ROOT="$PWD/reference"
export RDOCS_REPO_ROOT="$PWD/reference"
export PYTHONPATH="$PWD/reference"

# Conformance suite (every stage + viewmodel)
python -m conformance.runner run --port go --ports-file ports.json        # or dotnet, java
python -m conformance.runner run --port go --ports-file ports.json --profile gpu --device gpu

# Auth & in-memory HTTP contracts
python -m conformance.auth_contract --port go --ports-root .
python -m conformance.memory_contract --port go --ports-root .

# Leak / concurrency soak (cannot be detected by single-shot conformance)
./go/bin/rdocs-conform soak --rounds 4 --threads 8
```

## Rules with no exceptions

- **No models, samples, or built binaries in git.** Every port resolves models from `reference/` (or `RDOCS_MODELS_ROOT`); OpenCV builds and JDKs live outside the tree. CI enforces a hygiene check (only `java/gradle/wrapper/gradle-wrapper.jar` is exempted, and no tracked file may exceed 1 MB).
- **`conformance/runner` never imports a port.** The interface is `exec` + stdout + dump directory.
- **Shared frontend (`reference/web/`).** One Vue SPA is served unchanged by all four services, so neither the UI nor an API client can tell the implementations apart.

## License

MIT — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
