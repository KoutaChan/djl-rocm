# DJL - PyTorch native Library

## Introduction
This project builds the JNI layer for Java to call PyTorch C++ APIs.
You can find more information in the `src`.

## Prerequisite
You need to install `cmake` and C++ compiler on your machine in order to build

### Linux

```sh
apt-get install -y locales cmake curl unzip software-properties-common
```

## CPU Build

Use the following task to build PyTorch JNI library:

### Mac/Linux

```sh
./gradlew compileJNI
```

### Windows

```cmd
gradlew compileJNI
```

This task will send a Jni library copy to `pytorch-engine` model to test locally.

## GPU build

GPU builds require a PyTorch/libtorch distribution and compiler toolchain for the same accelerator
flavor. Fusion Plan is enabled automatically when the JNI library is built for CUDA or ROCm. Its
shared command implementation is in `djl_pytorch_fusion_kernels_impl.inc`, included by the thin
`.hip` and `.cu` entry points. Only the selected entry point is compiled;
`djl_pytorch_fusion_backend.h` isolates runtime and launch differences, while backend-specific BLAS
paths remain conditional. Keep common command behavior in the shared source so CUDA and ROCm do
not drift. Fusion storage planner settings are documented in the
[engine guide](../../../docs/engine.md#fusion-storage-planning).

The same source tree builds separate CPU, CUDA, and ROCm native libraries against the matching
libtorch distribution. ROCm libtorch also sets `USE_CUDA`, so CMake selects ROCm first and defines
only that backend's kernel macros. Java selects one native runtime per JVM; this does not load CUDA
and ROCm libtorch together. Runtime artifacts and caches remain separated by flavor and platform.

Functional operations keep their portable ATen fallback and shared host validation/dispatch in the
operation's `.cc` file. CUDA and ROCm kernels retain their own launch limits, warp handling, supported
gradient paths, and autocast behavior. A layout accepted by the public API may still use the portable
path when a backend specialization does not support it.

### Shape-based normalization

Normalization dispatch uses the flattened row width and the device's warp size, with bounded
register storage. Contiguous trailing normalization dimensions are treated as one row; the public
tensor and affine shapes remain unchanged. FP16/BF16 autocast normalization retains FP32 Welford
statistics and affine output before the requested conversion.

Small rows use the existing warp-local path. Wider inference rows use a block reduction with a
bounded cache; rows beyond the cache budget are reread after reduction. The wide-row device kernel
is shared by HIP and CUDA in `djl_pytorch_layer_norm_kernels.h`. ROCm retains its existing custom
backward for supported warp-local rows, including multidimensional affine shapes. Wider training
and CUDA training use the portable autograd path.

Fusion normalization uses register-cache buckets rather than a list of model widths. Existing
specializations remain available, odd widths guard their tails, and widths beyond the per-lane
register budget retain the streaming implementation. Shape support alone does not establish a
speedup: compare the relevant row counts, widths, dtypes, and gradient modes on the target device.

### Packed relation attention

The forward and backward kernels of packed relation attention are one source for HIP and CUDA.
`djl_pytorch_packed_relation_attention_kernels.h` holds the device kernels and
`djl_pytorch_packed_relation_attention_impl.inc` their launch code, included by the thin `.hip` and
`_cuda.cu` entry points; `djl_pytorch_fusion_backend.h` supplies the runtime, the launch and the
device trap. Inference and training use these kernels on both backends. The backward pass reads the
attention probabilities and the FP32 output kept by the forward pass, so training memory does not
grow with relation or value tensors per (row, query, key) triple. There is no portable GPU path:
more than 4096 keys or 256 features per head are rejected.

### Adding a functional kernel

1. Define the operation's contract and portable ATen reference in its existing operation `.h` and
   `.cc` files. Validate public shapes, devices, indices, and output semantics before specialization
   dispatch. Keep a shared layout predicate in the operation's `detail` namespace only when the
   backends have the same conditions; keep genuinely shared result types there as well.
2. Put device kernels and launch code in the matching backend source. Its `supports_*` function
   combines the shared layout predicate with its own dtype, indexing, warp, grid, and shared-memory
   limits. Unsupported cases must reach the portable reference, not silently change the contract.
   Do not merge kernels whose accumulation, rounding, padding, or nonfinite behavior differs.
3. Include backend declarations once in `djl_pytorch_kernel_backend.h`. Operation `.cc` files include
   that header and use its `kernel_backend` namespace alias under `DJL_USE_ACCELERATOR_KERNELS` for
   matching APIs. The header selects the compiled backend; no runtime registry is involved. Keep
   backend-specific branches only where capabilities or signatures actually differ. CPU builds have
   no selected kernel backend and retain the portable path.
4. Keep autograd dispatch and saved-tensor ownership in the operation `.cc`. Check whether the active
   backend supports every requested gradient and deterministic execution before selecting it. Preserve
   autocast output types and rounding, higher-order gradient fallbacks, empty inputs, and stream/lifetime
   semantics. An inference-only kernel must fall back when gradients are requested; for example, CUDA
   padded gather and LayerNorm+cast currently use the portable training path.
5. Add the kernel source to the appropriate `CUDA_KERNEL_SOURCES` or `ROCM_KERNEL_SOURCES` list in
   CMake. CMake builds one backend per native library, with ROCm taking precedence when libtorch sets
   both `USE_ROCM` and `USE_CUDA`. Common included implementations such as the Fusion `.inc` are not
   separate translation units. Do not set the derived kernel-selection macros from Java.
6. Reuse the operation's tests for CPU and both GPU backends, checking supported paths and portable
   fallbacks across dtypes, gradients, autocast, deterministic mode, strides, and empty/padded inputs.
   Compare against the existing reference under the same numerical contract. Validate a shared change
   with each native build; keep timing thresholds out of correctness tests and use a separate benchmark
   when measuring performance.

### Fusion execution-lane lifetime

Fusion planner arenas are shared by sessions that submit on the same accelerator device and
stream. Each data-type arena grows to the largest capacity requested on that lane and does not
shrink while any session retains the lane. A smaller storage-capacity profile avoids a larger arena
allocation only when the lane has not already observed a larger plan. The lane and its high-water
allocations are released after the last retaining session is closed; the global registry keeps only
weak references. This grow-only lifetime avoids allocator traffic and synchronization in the steady
state. On ROCm, the lane also owns one lazy, grow-only hipBLASLt workspace sized to the largest
selected fused linear algorithm. This avoids PyTorch's process-lifetime handle/stream workspace
registry while preserving the selected algorithm and adding no submission synchronization.

### Fusion transformer dimensions

Transformer stacks, indexed local transformers, and single-query readouts accept independently
chosen positive hidden width `H`, attention width `A`, and feed-forward width `F`. The attention
head count must be positive and divide `A`; `H` and `F` need not be multiples of the head count or
the GPU wave size. Parameter tensor shapes must match the selected dimensions. Widths belong to
the prepared recipe, so changing them requires matching parameters and a new plan.

The CUDA and ROCm backends expose the same Fusion recipe API and share these implementations.
The backend selects existing optimized shape specializations internally and uses dimension-aware
kernels for other supported shapes. Callers do not select a model-specific kernel or API.

The remaining limits describe kernel storage and indexing requirements. Here `T` is the token
count, `N` is the attention head count, and `R` is the number of readouts in a group.

| Operation | Additional dimension limits |
| --- | --- |
| Transformer stack with ordinary attention | `1 <= T <= 12288`; attention probabilities use `4 * T` bytes of shared memory per block. |
| Transformer stack with indexed-relation attention | `1 <= T <= 512` and a positive relation count no greater than `32767`, matching the signed 16-bit relation representation. |
| Indexed local transformer | Positive group and token counts; dense input or up to eight input segments sharing batch size, group count, hidden width, and data type. The general attention kernel does not allocate shared memory proportional to `T`. |
| Single-query readout group | `1 <= R <= 8`, `R * N <= 65535`, and `4 * (2 * H + A / N + 2 * T) + 32 <= 49152`. The last expression accounts for dynamic shared memory and a reserve for static softmax scalars within a 48 KiB per-block budget. |

Native tensor-size, allocation, matrix-operation, and launch limits also apply. The planner
validates the dimension requirements above before execution. Feed-forward width is sized
independently in the workspace, including indexed local transformers where `F` exceeds `3 * A`.

### CUDA input operations

CUDA provides fused offset embeddings and embedding-feature packing, plus segmented lookup index
preparation and gather. These paths support arbitrary positive feature widths and nonnegative
integer-index strides, including broadcasts, up to index rank eight. Unsupported layouts retain
the portable reference. Segmented lookup keeps the
same contiguous gathered layout and ATen reduction so its accumulation order remains unchanged.
Embedding gradient requests and gradient-enabled segmented lookup retain ATen autograd.

Owned masked-embedding residuals and broadcast residual SiLU use CUDA kernels for FP32, FP16, and
BF16 with arbitrary positive widths. They retain the existing exclusive-input inference contract.
The CUDA kernels preserve the intermediate dtype rounding of the portable operations, including a
materialized sigmoid before SiLU multiplication, and retain padding and zero-mask NaN/Inf behavior.
The ROCm backend keeps its existing numerical contract; backend parity does not imply identical
rounding between a fused SiLU and a separately rounded sigmoid product.

### NVIDIA CUDA

Install a CUDA toolkit compatible with the selected libtorch flavor and make `nvcc` available to
CMake, then pass the libtorch flavor through the `cuda` Gradle property. For example, from this
directory:

```sh
./gradlew compileJNI -Pcuda=cu128 -Ppt_version=2.11.0
```

On Windows, run the equivalent command from a Visual Studio developer environment with the CUDA
toolkit on `PATH`:

```cmd
gradlew compileJNI -Pcuda=cu128 -Ppt_version=2.11.0
```

By default the kernels are built for every discrete-GPU architecture that `nvcc --list-gpu-code`
reports, with PTX for the newest one. Set `TORCH_CUDA_ARCH_LIST` to build only some compute
capabilities, for example `TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0"`.

The build scripts configure CMake with `USE_CUDA=1` and `USE_ROCM=0`. The resulting native library
must be loaded with a CUDA PyTorch runtime of the same version and flavor.

### AMD ROCm

Use a ROCm development environment compatible with the selected PyTorch ROCm distribution. CMake
must be able to find HIP, hipBLASLt, and the ROCm libraries through the standard installation prefix
or `ROCM_PATH`. Set `PYTORCH_ROCM_ARCH` to a semicolon-separated set of target architectures when the
default build matrix is broader than needed:

```sh
export PYTORCH_ROCM_ARCH="gfx942;gfx1100"
./gradlew compileJNI -Pcuda=rocm7.1 -Ppt_version=2.11.0
```

The ROCm flavor configures both `USE_CUDA=1` and `USE_ROCM=1` because hipified libtorch retains the
`torch::cuda` API namespace. The resulting native library must be loaded with a matching ROCm
PyTorch runtime. The provided ROCm Gradle flavor uses `build.sh` on Linux. A direct Windows build
also requires a CMake generator and host compiler combination supported by the installed HIP
toolchain.

ROCm 10 uses AMD's split ROCm and PyTorch wheels instead of the monolithic libtorch archive used by
earlier releases. Install the matching development SDK and PyTorch package, then build against the
installed `torch` directory:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "torch[device-gfx1100]==2.11.0+rocm10.0.0" \
    "rocm[libraries,devel,device-gfx1100]==10.0.0"
rocm-sdk init
export ROCM_PATH="$(rocm-sdk path --root)"
export PATH="$(rocm-sdk path --bin):$PATH"
export PYTORCH_ROCM_ARCH=gfx1100
./gradlew compileJNI -Pcuda=rocm10.0 -Ppt_version=2.11.0
```

For a native ROCm 10 SDK installation, set `ROCM_PATH` to its development root (for example
`/opt/rocm/core-10.0`) and `LIBTORCH_ROOT` to an extracted AMD `torch` wheel. At runtime, keep the
official wheel packages installed and set `PYTORCH_LIBRARY_PATH` to the wheel's `torch/lib`
directory. This preserves AMD's version-locked ROCm libraries and per-device `.kpack` packages.

### ROCm native JAR packaging

After building JNI, run the packaging task from the repository root:

```sh
ROCM_PATH=/path/to/matching/sdk ./gradlew :engines:pytorch:pytorch-jni-rocm:jar \
    -Ppt_version=2.11.0 -Pflavor=rocm10.0 -Pclassifier=linux-x86_64
```

The JAR task prepares the patched hipBLASLt host library and native loader. It checks the exact
SDK version, source revision, and kernel metadata against
[`profiles.json`](rocm/hipblaslt/profiles.json). The matching SDK and its GPU kernels remain runtime
requirements; the build does not modify the SDK or copy its GPU kernels into the JAR.

`HIPBLASLT_CACHE_DIR` selects the private build cache (default: `pytorch-native/build/hipblaslt-cache`).
`GPU_TARGET` optionally selects a semicolon-separated subset of the SDK's GPU architectures, and
`BUILD_JOBS` controls host-library build parallelism. Library contents, SDK inputs, and build settings
are checked before reusing cached output.

For packaging prebuilt inputs, use `-Pjni_library=/path/to/libdjl_torch.so`,
`-Phipblaslt_bundle_dir=/path/to/rocm-runtime`, and
`-Procm_loader_library=/path/to/libdjl_rocm_loader.so`. Supplied bundles are validated before packaging.
CPU, CUDA, macOS, and Windows artifacts retain JNI-only packaging.

### Format C++ code
It uses clang-format to format the code.

```sh
./gradlew formatCpp
```

## PyTorch native package release

### Step 1: Build new JNI on top of new libtorch on osx, linux-cpu, linux-gpu, windows

1. Spin up a EC2 instance for linux, linux-gpu, windows, windows-gpu and cd pytorch/pytorch-native.
2. Run ./gradlew compileJNI and resolve all the issues you are facing.
3. Raise a PR for the JNI code change and don’t merge it until we have the rest things ready.

### Step 2: Check dependencies of each JNI

1. check the dependencies of each JNI library by `otool -L libdjl_torch.dylib` for osx, `ldd libdjl_torch.so` for linux and `dumpbin /dependents libdjl_torch.dll` for windows.
2. Compare all dependency libraries to those in downloadPyTorchNativeLib, if we miss copying new dependencies, correct the script.
3. modify the version to desired release version in pytorch/pytorch-native/build.gradle and make sure the URL in the task downloadPyTorchNativeLib point to the right, available URL. Usually the URL that is not for the latest version will have %2Bcpu/cuXXX in the end.
4. Make corresponding change on build.sh  and build.cmd
5. Raise PR for script change and get them merge

### Step 3: Upload the new version of libtorch dependencies to S3

1. Spin up a EC2 instance and `cd pytorch/pytorch-native && ./gradlew dPTNL`
2. `cd build/native/lib` and gzip all dependencies (`gzip -r download`)
3. Create a new pytorch-X.X.X in ai.djl/publish bucket with djl-prod account.
4. `aws s3 sync build/native/lib s3://djl-ai/publish/pytorch-X.X.X`

### Step 4: Build new JNI and upload to S3: 

1. Merge the JNI code change.
2. Now every script should point to new PyTorch version except integration and example are still using old pytorch-native version
3. Trigger Native JNI S3 PyTorch and resolve issues if any

### Step 5: Build pytorch-native snapshot

1. Trigger Native Snapshot PyTorch
2. Raise a PR to bump up all PyTorch version to new version and add -SNAPSHOT
3. Test integration test , example and pytorch-engine unit test with snapshot pytorch-native

### Step 6: Publish pytorch-native to staging

1. Trigger Native Release PyTorch
2. Test integration test, example and pytorch-engine unit test with staging pytorch-native
3. Publish to sonatype 
4. Raise a PR to remove all the -SNAPSHOT

## A quick start on implementing pytorch feature with JNI
This is adjusted from the comments in [PR#2349](https://github.com/deepjavalibrary/djl/issues/2349#issuecomment-1409003379).

To implement a simple pytorch feature, generally you can do the following steps.

1. Find the c-api in torch library for the feature to add. This can be done by searching in the document like [this](https://pytorch.org/cppdocs/api/function_namespaceat_1a854b1b19549a17f87a69b5f6b1134e22.html?highlight=bmm) or searching in the torch cpp source code.
2. Implement the JNI and api's in Java. The JNI can then be compiled with gradle commands. Here is the commands you can use on cpu machine, to compile JNI and run it with java api.

    ```sh
    cd engines/pytorch/pytorch-native
    ./gradlew cleanJNI compileJNI
   
    ./gradlew :engines:pytorch:pytorch-jni:clean
    ./gradlew :engines:pytorch:pytorch-engine:test
    ```
    
    **Note**:
    To test with a GPU build, select the matching libtorch flavor. For example:
    
    ```sh
    ./gradlew cleanJNI
    ./gradlew compileJNI -Pcuda=cu128 -Ppt_version=2.11.0
    ```

3. Document the api and add the unit tests.
4. Format the code and pass the PR tests

    Run the following tasks
    
    ```sh
    ./gradlew fJ fC checkstyleMain checkstyleTest pmdMain pmdTest
    ./gradlew test
    ```

