$ErrorActionPreference="Stop"
$cc=(Get-Command clang -ErrorAction SilentlyContinue).Source
if(!$cc){$cc=Join-Path $env:ProgramFiles LLVM/bin/clang.exe}
Push-Location "$PSScriptRoot/../c"
try {
 & $cc --target=wasm32 -std=c99 -Wall -Wextra -Werror -Oz -ffreestanding -nostdlib pico2_rt.c pico2_model.c pico2_kernels.c pico2_memory.c '-Wl,--no-entry' '-Wl,--export-all' -o ../wasm/pico2.wasm
 if($LASTEXITCODE){throw "WASM compilation failed"}
} finally {Pop-Location}
