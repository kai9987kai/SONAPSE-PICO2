# SONAPSE-PICO2

Open **web/index.html** in a WebAssembly-capable browser. It embeds the compiled C engine and four trained policies, works from disk, and supports local model files. Select Step or Run to collect five resources within sixty moves. The browser uses a separate deterministic layout generator. Scientific scores use the original PICO simulator.

## Reproduction
Run from the project root with Python 3.12, NumPy and CPU PyTorch. The local baseline snapshot is excluded from distribution. To restore it in a fresh checkout:

    git clone https://github.com/kai9987kai/SONAPSE-PICO baselines/frozen
    git -C baselines/frozen checkout --detach 7ccd50b0928092ebb5676b99b68306b6535a6d24
    python reproduce.py --tier smoke
    python reproduce.py --tier pilot --width 64 --seed 7
    python tools/hybrid.py

Training uses a single Torch CPU thread. Each completed run produces two packed models, recurrent parity fixtures and a validation receipt. Keep OPENBLAS_NUM_THREADS=1 for original PICO timing. The standard and confirmatory suites are described below.

## Native and WebAssembly builds
With GCC or Clang and a host C library, run the following command from the root. The executable takes one model path and reads 55 whitespace-delimited input floats per step from standard input. It outputs action indices for up, down, left and right.

    gcc -std=c99 -O2 -Wall -Wextra runtime/c/*.c -o pico2
    ./pico2 models/pilot-7-64-aux1.pico2

On Windows the compiled executable is runtime/c/pico2.exe. Run runtime/wasm/build_wasm.ps1 with LLVM installed, or use the shell script on Unix, then run python tools/build_web.py. The Windows parity test uses a C DLL built from the same three runtime sources with gcc -shared. Run python tests/parity.py with Node available. Browser tests additionally require Playwright and Chrome.

See STATUS.md for verified results and scientific limitations.
## Current entry points
The default offline demo uses the clean-trained distilled GRU-64 and gated spatial memory. Its Policy diagnostics panel shows the two observed sensor channels and the actual recurrent state. The native CLI accepts optional --gated or --memory after the model path. Start a new process for a new episode. The candidate archive contains the executable, model and license. The original PICO reference is a separate, locally restored dependency for research.

    python reproduce.py --tier standard --dry-run
    python reproduce.py --tier standard --resume
    python reproduce.py --tier confirmatory --resume
    python reproduce.py --tier pilot --experiment architecture
    python tools/export_evidence.py
    python tools/plot_results.py
    python tools/report.py
    python tests/contracts.py

The standard suite runs exploratory studies; resume verifies stage-level artifact digests against evidence/SHA256.json. Partial training epochs do not resume. The confirmatory scorer requires the locked source and binary hashes. On Windows, build the test DLL with gcc -shared -O2 runtime/c/pico2_rt.c runtime/c/pico2_model.c runtime/c/pico2_kernels.c runtime/c/pico2_memory.c -o runtime/c/pico2.dll. For exact reproduction of the locked run, use the included binary. Python training requires the frozen reference, torch, numpy and scipy. Chart generation additionally uses matplotlib. Original project code is MIT licensed; the separately obtained frozen PICO tree is subject to its upstream terms.

See reports/validation-dashboard.png for the measured validation curves and reports/SCIENTIFIC_REPORT.md for the locked held-out comparisons.
