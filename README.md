# DOOM (`doomgeneric`) on AMD Instinct MI210 (`gfx90a`)

This repository is forked from [`jhuber6/doomgeneric`](https://github.com/jhuber6/doomgeneric) (`amdgpu` branch)—which builds on [`ozkl/doomgeneric`](https://github.com/ozkl/doomgeneric) and id Software's original [DOOM](https://github.com/id-Software/DOOM)—and is adapted to compile, run, and capture rendered frames natively on an **AMD Instinct MI210** (`gfx90a`) GPU in a headless Slurm cluster environment.

---

## 1. Overview & Architecture

Unlike conventional GPU-accelerated games where game logic executes on a CPU and submits draw calls to a GPU, this port compiles the entire 1993 DOOM engine directly into AMD GPU machine code:

* **GPU Game Binary (`doomgeneric`):** Compiled with Clang, LLD, and LLVM's GPU C library (`libc` for `amdgcn-amd-amdhsa`) into an `EM_AMDGPU` executable so game logic and software rendering execute natively on the MI210 GPU.
* **CPU Host Loader (`amdgpu-loader`):** Runs on the compute node's host CPU (AMD EPYC), loads `doomgeneric` onto the MI210 via ROCm/HSA (`libhsa-runtime64`), manages the SDL2 framebuffer, and services C-library/OS requests (such as reading `doom1.wad`) sent from the GPU over LLVM's Remote Procedure Call (RPC) bridge.

### Recommended Workspace Layout

On Slurm clusters where login-node home directories have strict storage quotas, place all toolchains, libraries, binaries, and job outputs on a shared filesystem mounted across both login and compute nodes:

```text
$WORKSPACE/
├── llvm-project/        # LLVM monorepo source (main branch)
├── llvm-build/          # LLVM CMake build directory
├── llvm-install/        # Custom Clang, LLD, RPC headers, and AMDGPU libc
├── SDL2/                # SDL2 source repository
├── sdl2-build/          # SDL2 CMake build directory
├── sdl2-install/        # Headless SDL2 installation (-DSDL_X11=OFF)
├── doomgeneric/         # This repository
│   ├── amdgpu-loader/   # Host CPU loader binary
│   └── doomgeneric/     # MI210 GPU game binary (EM_AMDGPU)
├── doom1.wad            # DOOM shareware WAD data file (~4.2 MB)
└── doom_gpu.job         # Slurm batch script for the amdgpu partition
```

---

## 2. Adaptations Included in This Fork

All compatibility fixes for modern LLVM and headless MI210 execution are already integrated into this repository—no manual source patching is required before building:

* **`amdgpu-loader/amdgpu-loader.cpp`:**
  * Updated RPC calls to use the modern `rpc` namespace and automatic `rpc::Port` lifetime management (replacing obsolete `__llvm_libc` references and manual `port->close()` calls).
  * Renamed the custom CLI flag `"h"` to `"doom-help"` to resolve a startup collision with LLVM `CommandLine`'s built-in `-h` option (`CommandLine Error: Option 'h' registered more than once!`).
  * Added the `dump_ppm` helper to extract raw `ARGB8888` framebuffer pixel data into `.ppm` image files while running on headless GPU nodes without a physical display.
* **`doomgeneric/Makefile.amdgpu`:**
  * Configured with `-mcpu=gfx90a` (replacing `-mcpu=native`) so Clang cross-compiles directly for the **AMD Instinct MI210** even when built on a login node without an attached GPU.
* **`doomgeneric/doomgeneric_gpu.cc`:**
  * Removed obsolete `port.close()` calls that are declared `private` in modern LLVM `rpc::Port`.

---

## 3. Requirements

* **Operating System:** Linux (`x86_64` login/build node with Slurm workload manager).
* **GPU Hardware:** AMD Instinct MI210 (`gfx90a`) accelerator with ROCm support.
* **ROCm / ROCR-Runtime:** Installed on compute nodes (typically under `/opt/rocm`, providing `libhsa-runtime64`, HSA headers, and `rocm-smi`).
* **LLVM Toolchain:** Custom build off the `llvm-project` `main` branch (Clang 22+, LLD, RPC headers, and the `amdgcn-amd-amdhsa` `libc` runtime).
* **SDL2 Libraries:** Built from source with X11 disabled (`-DSDL_X11=OFF`) for headless (`SDL_VIDEODRIVER=dummy`) execution.
* **Game Data:** The 1993 DOOM shareware WAD archive (`doom1.wad`).

---

## 4. Environment Configuration

Export these environment variables before building (re-run them if you open a new SSH session):

```bash
export WORKSPACE="/path/to/shared/doom-workspace"
export LLVM_INSTALL="$WORKSPACE/llvm-install"
export LLVM_SOURCE="$WORKSPACE/llvm-project"
export SDL2_INSTALL="$WORKSPACE/sdl2-install"
export ROCM_DIR="/opt/rocm"

export PATH="$LLVM_INSTALL/bin:$PATH"
export LLVM_CFG="$LLVM_INSTALL/bin/llvm-config"
export CPATH="$SDL2_INSTALL/include:$SDL2_INSTALL/include/SDL2:$ROCM_DIR/include:$CPATH"
export LIBRARY_PATH="$SDL2_INSTALL/lib:$SDL2_INSTALL/lib64:$ROCM_DIR/lib:$LIBRARY_PATH"
```

---

## 5. Building the Toolchain & Headless SDL2

### A. Build Custom LLVM, Clang, LLD, and AMDGPU `libc`

Standard system compilers do not include the GPU C runtime (`crt1.o`, `libc.a`, `libm.a`) or RPC headers required to link standalone C/C++ programs for `amdgcn-amd-amdhsa`.

```bash
mkdir -p "$WORKSPACE" && cd "$WORKSPACE"
git clone --depth 1 [https://github.com/llvm/llvm-project.git](https://github.com/llvm/llvm-project.git) "$LLVM_SOURCE"

cmake -S "$LLVM_SOURCE/llvm" \
      -B "$WORKSPACE/llvm-build" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$LLVM_INSTALL" \
      -DLLVM_ENABLE_PROJECTS="clang;lld" \
      -DLLVM_TARGETS_TO_BUILD="X86;AMDGPU" \
      -DLLVM_RUNTIME_TARGETS="amdgcn-amd-amdhsa" \
      -DRUNTIMES_amdgcn-amd-amdhsa_LLVM_ENABLE_RUNTIMES="libc"

cmake --build "$WORKSPACE/llvm-build" -j $(nproc)
cmake --install "$WORKSPACE/llvm-build"
```

Verify that the custom compiler and GPU runtime libraries are installed:

```bash
"$LLVM_INSTALL/bin/clang" --version
ls "$LLVM_INSTALL/lib/amdgcn-amd-amdhsa/"
```

### B. Build Headless SDL2

`amdgpu-loader` links against `libSDL2` to allocate the display surface. On headless clusters without X11 desktop headers or display servers, disable X11 so SDL2 renders into an in-memory buffer via `SDL_VIDEODRIVER=dummy`:

```bash
cd "$WORKSPACE"
git clone --depth 1 -b SDL2 [https://github.com/libsdl-org/SDL.git](https://github.com/libsdl-org/SDL.git) "$WORKSPACE/SDL2"

cmake -S "$WORKSPACE/SDL2" \
      -B "$WORKSPACE/sdl2-build" \
      -DCMAKE_INSTALL_PREFIX="$SDL2_INSTALL" \
      -DSDL_X11=OFF

cmake --build "$WORKSPACE/sdl2-build" -j $(nproc)
cmake --install "$WORKSPACE/sdl2-build"
```

---

## 6. Cloning & Compiling This Repository

1. **Clone this repository into `$WORKSPACE/doomgeneric`:**

2. **Build the CPU host loader (`amdgpu-loader`):**
   ```bash
   make -C "$WORKSPACE/doomgeneric/amdgpu-loader" -j \
     LLVM_SOURCE="$LLVM_SOURCE" \
     LIBS="-lhsa-runtime64 -Wl,--start-group $($LLVM_CFG --libs binaryformat object amdgpu frontendoffloading) -Wl,--end-group $($LLVM_CFG --system-libs) -lSDL2"
   ```

3. **Build the MI210 GPU game binary (`doomgeneric`):**
   ```bash
   make -C "$WORKSPACE/doomgeneric/doomgeneric" -f Makefile.amdgpu -j \
     LLVM_SOURCE="$LLVM_SOURCE"
   ```

---

## 7. Running on the MI210 Node via Slurm (`sbatch`)

Place `doom1.wad` in `$WORKSPACE/doom1.wad`, then create and submit a Slurm batch script:

1. **Create `$WORKSPACE/doom_gpu.job`:**
   * `SDL_VIDEODRIVER=dummy` renders frames into an in-memory buffer on the headless node.
   * `stdbuf -oL -eL` forces line-buffered `stdout`/`stderr` so engine logs flush immediately to `slurm-<jobid>.out`.
   * `-timedemo demo1` plays through the built-in opening demo on the MI210 GPU and exits cleanly.

   ```bash
   cat << EOF > "$WORKSPACE/doom_gpu.job"
   #!/bin/bash
   #SBATCH --job-name=doom_amdgpu
   #SBATCH --partition=amdgpu
   #SBATCH --nodes=1
   #SBATCH --ntasks=1
   #SBATCH --mem=8G
   #SBATCH --time=00:05:00
   #SBATCH --qos=gpu_dev

   echo "DOOM AMD GPU Job Started: \$(date)"
   hostname
   rocm-smi

   cd "$WORKSPACE"
   export LD_LIBRARY_PATH="$SDL2_INSTALL/lib:$SDL2_INSTALL/lib64:$ROCM_DIR/lib:$LLVM_INSTALL/lib:\$LD_LIBRARY_PATH"
   export SDL_VIDEODRIVER=dummy

   stdbuf -oL -eL timeout 45s ./doomgeneric/amdgpu-loader/amdgpu-loader ./doomgeneric/doomgeneric/doomgeneric -iwad doom1.wad -timedemo demo1

   echo "DOOM AMD GPU Job Completed: \$(date)"
   EOF
   ```

2. **Submit the job from `$WORKSPACE` and inspect the output log:**
   ```bash
   cd "$WORKSPACE"
   sbatch doom_gpu.job
   squeue

   # Once the job finishes and leaves squeue, inspect the latest log:
   cat $(ls -t slurm-*.out | head -n 1)
   ```

3. **Expected Verification Output:**
   * `hostname` prints the GPU compute node name and `rocm-smi` lists the active **AMD MI210** device.
   * DOOM initializes GPU heap memory (`Z_Init`), loads `doom1.wad` over the RPC file bridge (`W_Init`), starts the 3D software renderer (`R_Init`), and configures a `1280 x 800` 32-bit RGBA framebuffer scaled 4x from `320 x 200` (`I_InitGraphics`).

---

## 8. Headless Frame Extraction (`.ppm` Screenshots)

Because headless Slurm runs execute without a physical monitor (`SDL_VIDEODRIVER=dummy`), `amdgpu-loader` includes `dump_ppm` to serialize raw `ARGB8888` framebuffer pixels generated by the MI210 GPU into portable Netpbm `.ppm` (`P6`) image files in `$WORKSPACE`.

After a Slurm job finishes, inspect or convert any captured `.ppm` frames on the login node or download them via `scp`:

```bash
ls -lh "$WORKSPACE"/*.ppm

# Optional: convert to PNG if ImageMagick is available
convert frame_0035.ppm frame_0035.png
```

---

## 9. Fork Lineage & Credits

* **Original Game Engine:** [id Software — DOOM (1993)](https://github.com/id-Software/DOOM) (John Carmack, John Romero, et al.).
* **Portable Engine Wrapper:** [ozkl/doomgeneric](https://github.com/ozkl/doomgeneric) — cross-platform DOOM port isolating rendering and input behind a minimal platform interface.
* **AMDGPU & LLVM RPC Port:** [Joseph Huber (`jhuber6/doomgeneric`, `amdgpu` branch)](https://github.com/jhuber6/doomgeneric/tree/amdgpu) — original port compiling DOOM for `amdgcn-amd-amdhsa` using LLVM's GPU `libc` and host-device RPC support.
* **MI210 (`gfx90a`) Adaptation & Headless Frame Extraction:** [Tushar Bishnoi](https://github.com/TusharBishnoi/doomgeneric) — updated LLVM `rpc::Port` and `llvm::cl` compatibility for modern LLVM `main`, configured cross-compilation for AMD Instinct MI210 (`gfx90a`) in a headless Slurm environment, integrated `dump_ppm` framebuffer pixel extraction, and authored this build and deployment guide.
