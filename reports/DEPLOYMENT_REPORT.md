# Deployment footprint

| Asset | Bytes |
|---|---|
| models/gru64-kd-qat-noise0.pico2 | 14670 |
| runtime/c/pico2.exe | 22528 |
| runtime/wasm/pico2.wasm | 3928 |
| runtime/wasm/pico2_loader.js | 776 |
| web/index.html | 64223 |
| dist/pico2-windows.zip | 23466 |

Windows model and executable total 37,198 bytes before license or ZIP compression. The offline HTML embeds four models, the loader, WASM, and a playable environment. Host browser and Windows are excluded. Native scalar inference uses packed INT4 and float32 accumulation. The optional spatial evidence grid occupies 36,450 signed bytes, independent of model weights.
