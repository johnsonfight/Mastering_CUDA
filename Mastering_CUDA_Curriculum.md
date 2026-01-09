# Mastering CUDA: A Project-Based Learning Curriculum

**From C/Python Developer to GPU Programming Expert**

---

## Course Overview

Welcome! This curriculum is designed for developers with C and Python experience who want to master NVIDIA CUDA programming. Each chapter combines theoretical foundations with hands-on projects that build real-world skills.

**Prerequisites:**
- 3+ years C programming experience
- Python proficiency
- Basic understanding of computer architecture
- NVIDIA GPU with CUDA support
- CUDA Toolkit installed

**Learning Philosophy:**
Each chapter follows a pattern: *Understand → Visualize → Implement → Optimize → Challenge*

---

## Table of Contents

1. [Chapter 1: The GPU Revolution - Understanding Parallel Architecture](#chapter-1)
2. [Chapter 2: Hello CUDA World - Your First Kernels](#chapter-2)
3. [Chapter 3: Thread Hierarchy - The Art of Parallelization](#chapter-3)
4. [Chapter 4: Memory Architecture Deep Dive](#chapter-4)
5. [Chapter 5: Shared Memory and Synchronization](#chapter-5)
6. [Chapter 6: Memory Access Patterns and Coalescing](#chapter-6)
7. [Chapter 7: Atomic Operations and Reductions](#chapter-7)
8. [Chapter 8: Streams and Asynchronous Execution](#chapter-8)
9. [Chapter 9: Advanced Optimization Techniques](#chapter-9)
10. [Chapter 10: Multi-GPU Programming](#chapter-10)
11. [Chapter 11: CUDA Libraries Ecosystem](#chapter-11)
12. [Chapter 12: Profiling and Debugging](#chapter-12)
13. [Chapter 13: Real-World Applications](#chapter-13)
14. [Chapter 14: Capstone Projects](#chapter-14)

---

<a name="chapter-1"></a>
## Chapter 1: The GPU Revolution - Understanding Parallel Architecture

### 1.1 Learning Objectives
- Understand the fundamental differences between CPU and GPU architectures
- Learn why GPUs excel at parallel workloads
- Grasp the concept of SIMT (Single Instruction, Multiple Threads)
- Understand the GPU hardware hierarchy

### 1.2 Conceptual Foundation

#### Why GPUs? The Architectural Philosophy

**CPU Design Philosophy: Latency Optimization**
```
CPU Core:
┌─────────────────────────────────────────────────┐
│  ┌─────────┐  ┌─────────────────────────────┐  │
│  │ Control │  │      Large L1/L2 Cache      │  │
│  │  Logic  │  │         (Low Latency)       │  │
│  └─────────┘  └─────────────────────────────┘  │
│  ┌─────────┐  ┌─────────────────────────────┐  │
│  │ Branch  │  │    Out-of-Order Execution   │  │
│  │Predictor│  │    Speculative Execution    │  │
│  └─────────┘  └─────────────────────────────┘  │
│           ┌───────────────┐                    │
│           │   ALU (Few)   │                    │
│           └───────────────┘                    │
└─────────────────────────────────────────────────┘
```

CPUs are designed to minimize the time for a single thread to complete. They achieve this through:
- **Branch Prediction**: Guessing which code path will execute next
- **Out-of-Order Execution**: Reordering instructions for efficiency
- **Deep Pipelines**: Breaking instructions into many stages
- **Large Caches**: Hiding memory latency

**GPU Design Philosophy: Throughput Optimization**
```
GPU Streaming Multiprocessor (SM):
┌─────────────────────────────────────────────────┐
│  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐    ... x32   │
│  │CUDA │ │CUDA │ │CUDA │ │CUDA │    CUDA     │
│  │Core │ │Core │ │Core │ │Core │    Cores    │
│  └─────┘ └─────┘ └─────┘ └─────┘              │
│  ┌─────────────────────────────────────────┐  │
│  │           Shared Memory (Fast)          │  │
│  └─────────────────────────────────────────┘  │
│  ┌─────────────────────────────────────────┐  │
│  │         Warp Scheduler(s)               │  │
│  └─────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
× Many SMs per GPU
```

GPUs sacrifice single-thread performance for massive parallelism:
- **Thousands of simple cores** instead of few complex cores
- **Hardware thread scheduling** instead of software context switching
- **Hide latency through parallelism** instead of caches
- **SIMT execution model**: One instruction, many threads

#### The SIMT Model Explained

SIMT (Single Instruction, Multiple Threads) is the execution model that makes GPUs powerful:

```
Traditional SIMD (CPU):
    Single instruction operates on a vector register
    ┌────────────────────────────────┐
    │ ADD  [A0,A1,A2,A3] + [B0,B1,B2,B3] = [C0,C1,C2,C3] │
    └────────────────────────────────┘

SIMT (GPU):
    Single instruction, but each thread has its own:
    - Program counter (can diverge!)
    - Registers
    - Memory address space
    
    Thread 0: ADD A[idx0] + B[idx0] → C[idx0]  ─┐
    Thread 1: ADD A[idx1] + B[idx1] → C[idx1]   │ Executed
    Thread 2: ADD A[idx2] + B[idx2] → C[idx2]   │ together
    ...                                         │ in a
    Thread 31: ADD A[idx31] + B[idx31] → C[idx31]─┘ "warp"
```

**Key Insight**: In SIMT, threads CAN take different paths (branch divergence), but at a performance cost. When threads in a warp diverge, the hardware serializes the different paths.

#### GPU Hardware Hierarchy

```
NVIDIA GPU Architecture (e.g., Ampere):
┌──────────────────────────────────────────────────────────────┐
│                         GPU Device                           │
│  ┌────────────────────────────────────────────────────────┐ │
│  │                    L2 Cache (Shared)                   │ │
│  └────────────────────────────────────────────────────────┘ │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐           │
│  │    SM 0     │ │    SM 1     │ │    SM N     │  ...      │
│  │ ┌─────────┐ │ │ ┌─────────┐ │ │ ┌─────────┐ │           │
│  │ │ 64 CUDA │ │ │ │ 64 CUDA │ │ │ │ 64 CUDA │ │           │
│  │ │  Cores  │ │ │ │  Cores  │ │ │ │  Cores  │ │           │
│  │ ├─────────┤ │ │ ├─────────┤ │ │ ├─────────┤ │           │
│  │ │ Shared  │ │ │ │ Shared  │ │ │ │ Shared  │ │           │
│  │ │ Memory  │ │ │ │ Memory  │ │ │ │ Memory  │ │           │
│  │ │ (64KB+) │ │ │ │ (64KB+) │ │ │ │ (64KB+) │ │           │
│  │ ├─────────┤ │ │ ├─────────┤ │ │ ├─────────┤ │           │
│  │ │L1 Cache │ │ │ │L1 Cache │ │ │ │L1 Cache │ │           │
│  │ └─────────┘ │ │ └─────────┘ │ │ └─────────┘ │           │
│  └─────────────┘ └─────────────┘ └─────────────┘           │
│  ┌────────────────────────────────────────────────────────┐ │
│  │                    Global Memory (VRAM)                │ │
│  │                      (8GB - 80GB+)                     │ │
│  └────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

**Key Components**:
- **Streaming Multiprocessor (SM)**: The fundamental compute unit
- **CUDA Cores**: Execute arithmetic operations
- **Shared Memory**: Fast, programmer-managed cache per SM
- **Global Memory**: Large but slow VRAM accessible by all threads
- **L2 Cache**: Shared cache for all SMs

### 1.3 Hands-On Tasks

#### Task 1.1: System Exploration
**Scenario**: You're a new GPU engineer at a game studio. Your first task is to inventory the GPU hardware available.

```bash
# Create a file: ch01_system_info.cu
# Write a program that queries and displays:
# - Device name
# - Compute capability
# - Number of SMs
# - Max threads per block
# - Max threads per SM
# - Global memory size
# - Shared memory per block
# - Warp size
```

**Expected Learning**:
- Use `cudaGetDeviceProperties()`
- Understand what each property means
- Compare your GPU to reference architectures

#### Task 1.2: Compute Capability Research
**Scenario**: Your studio is deciding between two GPU models. Research and document:

Create `compute_capability_analysis.md`:
- What is compute capability?
- What features are available at different compute capabilities?
- How does compute capability affect your code?

#### Task 1.3: Parallelism Calculator
**Scenario**: Design a simple tool to estimate if a problem is "GPU-worthy."

```c
// ch01_parallelism_estimator.c (Pure C, no CUDA yet)
// Create a calculator that takes:
// - Number of independent operations
// - Arithmetic intensity (FLOPs per byte)
// - Memory access pattern (sequential/random)
// And outputs a recommendation: CPU, GPU, or "depends"
```

### 1.4 Knowledge Check
1. Why can't GPUs simply replace CPUs for all tasks?
2. What happens when threads in a warp take different branches?
3. How many CUDA cores are typically in one SM? (varies by architecture)
4. What is the warp size on NVIDIA GPUs?
5. Why is shared memory faster than global memory?

---

<a name="chapter-2"></a>
## Chapter 2: Hello CUDA World - Your First Kernels

### 2.1 Learning Objectives
- Write and compile your first CUDA kernel
- Understand the kernel launch syntax
- Master basic memory allocation and transfer
- Learn error handling patterns

### 2.2 Conceptual Foundation

#### The CUDA Programming Model

```
Host (CPU) Code                    Device (GPU) Code
─────────────────                  ─────────────────
int main() {                       __global__ void kernel(...) {
    // Allocate GPU memory             // Runs on GPU
    // Copy data to GPU                // Thousands of threads
    // Launch kernel ──────────────►   // execute this
    // Copy results back               
    // Free memory                 }
}
```

#### Kernel Syntax Deep Dive

```c
__global__ void myKernel(float *data, int n) {
    // __global__ means:
    // - Called from host
    // - Executed on device
    // - Must return void
    
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    // threadIdx: Thread's position within its block
    // blockIdx: Block's position within the grid
    // blockDim: Number of threads per block
    
    if (idx < n) {  // Bounds checking is YOUR responsibility!
        data[idx] *= 2.0f;
    }
}

// Launch syntax: kernel<<<numBlocks, threadsPerBlock>>>(args...)
myKernel<<<256, 256>>>(d_data, n);  // 256 blocks × 256 threads = 65,536 threads
```

#### Memory Management Fundamentals

```
┌─────────────────────────────────────────────────────────────┐
│                        CPU Memory                           │
│   float *h_data = (float*)malloc(size);                    │
│                          │                                  │
│                          │ cudaMemcpy(..., HostToDevice)   │
│                          ▼                                  │
├─────────────────────────────────────────────────────────────┤
│                        GPU Memory                           │
│   float *d_data;                                           │
│   cudaMalloc(&d_data, size);                               │
│                          │                                  │
│                          │ Kernel execution                 │
│                          ▼                                  │
│   Results in d_data                                        │
│                          │                                  │
│                          │ cudaMemcpy(..., DeviceToHost)   │
│                          ▼                                  │
├─────────────────────────────────────────────────────────────┤
│                        CPU Memory                           │
│   Results now in h_data                                    │
└─────────────────────────────────────────────────────────────┘
```

#### Error Handling Pattern

```c
// ALWAYS check for errors! GPUs fail silently otherwise.

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Usage:
CUDA_CHECK(cudaMalloc(&d_data, size));
CUDA_CHECK(cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice));

// For kernel launch errors (asynchronous!):
myKernel<<<grid, block>>>(args);
CUDA_CHECK(cudaGetLastError());      // Check launch errors
CUDA_CHECK(cudaDeviceSynchronize()); // Check execution errors
```

### 2.3 Hands-On Tasks

#### Task 2.1: Vector Addition - The "Hello World" of CUDA
**Scenario**: You're building a physics simulation. Start with the simplest parallel operation.

```cuda
// ch02_vector_add.cu
// Implement: C[i] = A[i] + B[i] for vectors of size N

// Requirements:
// 1. Allocate host and device memory
// 2. Initialize host arrays with random values
// 3. Copy to device
// 4. Launch kernel with appropriate grid/block dimensions
// 5. Copy results back
// 6. Verify correctness against CPU implementation
// 7. Time both CPU and GPU versions
// 8. Free all memory

// Starter structure:
__global__ void vectorAdd(const float *A, const float *B, float *C, int n) {
    // TODO: Implement
}

int main() {
    const int N = 1 << 20;  // 1 million elements
    // TODO: Implement full pipeline
}
```

**Bonus Challenge**: What happens when N is not a multiple of your block size?

#### Task 2.2: Element-wise Operations Library
**Scenario**: Extend your physics engine with a library of element-wise operations.

```cuda
// ch02_elementwise_ops.cu
// Implement these kernels:
// 1. vectorScale: C[i] = A[i] * scalar
// 2. vectorSub: C[i] = A[i] - B[i]
// 3. vectorMul: C[i] = A[i] * B[i] (element-wise)
// 4. vectorAbs: C[i] = |A[i]|
// 5. vectorSqrt: C[i] = sqrt(A[i])
// 6. vectorFMA: D[i] = A[i] * B[i] + C[i] (fused multiply-add)

// Create a unified interface:
typedef enum {
    OP_ADD, OP_SUB, OP_MUL, OP_SCALE, OP_ABS, OP_SQRT, OP_FMA
} VectorOp;

void vectorOperation(VectorOp op, float *A, float *B, float *C, float *D, 
                     float scalar, int n);
```

#### Task 2.3: Image Brightness Adjustment
**Scenario**: A photo editing app needs GPU acceleration. Start with brightness.

```cuda
// ch02_image_brightness.cu
// Load a grayscale image (use stb_image or raw data)
// Adjust brightness by adding a constant to each pixel
// Handle overflow (clamp to 0-255)

// Requirements:
// 1. Support different image sizes
// 2. Handle non-power-of-2 dimensions
// 3. Compare GPU vs CPU performance
// 4. Process images from files (PPM format is simple)

// Hint: For simplicity, treat the 2D image as a 1D array
```

#### Task 2.4: Error Handling Exercise
**Scenario**: Debug these intentionally broken CUDA programs.

```cuda
// ch02_debug_exercise.cu
// Find and fix all the bugs!

// Bug 1: Memory leak
void bug1() {
    float *d_data;
    cudaMalloc(&d_data, 1024 * sizeof(float));
    // ... use d_data ...
    // Oops! Forgot something?
}

// Bug 2: Wrong copy direction
void bug2() {
    float h_data[100] = {1.0f};
    float *d_data;
    cudaMalloc(&d_data, 100 * sizeof(float));
    cudaMemcpy(h_data, d_data, 100 * sizeof(float), cudaMemcpyHostToDevice);
}

// Bug 3: Out of bounds access
__global__ void bug3_kernel(float *data, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    data[idx] = idx * 2.0f;  // What if idx >= n?
}

// Bug 4: Race condition (preview of later concepts)
__global__ void bug4_kernel(int *counter) {
    *counter = *counter + 1;  // 1000 threads all doing this...
}
```

### 2.4 Knowledge Check
1. What does `__global__` mean? How is it different from `__device__`?
2. Why must kernels return `void`?
3. Calculate: For `<<<128, 512>>>`, how many total threads launch?
4. Why do we need bounds checking in kernels?
5. What happens if you forget `cudaMemcpy` after kernel execution?

---

<a name="chapter-3"></a>
## Chapter 3: Thread Hierarchy - The Art of Parallelization

### 3.1 Learning Objectives
- Master the grid/block/thread hierarchy
- Calculate global indices in 1D, 2D, and 3D
- Choose optimal block dimensions
- Understand occupancy concepts

### 3.2 Conceptual Foundation

#### The Thread Hierarchy Visualized

```
Grid (All launched threads)
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  Block(0,0)      Block(1,0)      Block(2,0)      Block(3,0)   │
│  ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐ │
│  │ T T T T T │   │ T T T T T │   │ T T T T T │   │ T T T T T │ │
│  │ T T T T T │   │ T T T T T │   │ T T T T T │   │ T T T T T │ │
│  │ T T T T T │   │ T T T T T │   │ T T T T T │   │ T T T T T │ │
│  └───────────┘   └───────────┘   └───────────┘   └───────────┘ │
│                                                                 │
│  Block(0,1)      Block(1,1)      Block(2,1)      Block(3,1)   │
│  ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐ │
│  │ T T T T T │   │ T T T T T │   │ T T T T T │   │ T T T T T │ │
│  │ T T T T T │   │ T T T T T │   │ T T T T T │   │ T T T T T │ │
│  │ T T T T T │   │ T T T T T │   │ T T T T T │   │ T T T T T │ │
│  └───────────┘   └───────────┘   └───────────┘   └───────────┘ │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

gridDim = (4, 2, 1)     // 4 blocks in x, 2 in y, 1 in z
blockDim = (5, 3, 1)    // 5 threads in x, 3 in y per block
Total threads = 4 * 2 * 5 * 3 = 120 threads
```

#### Index Calculation Patterns

```c
// 1D Array Access:
int idx = threadIdx.x + blockIdx.x * blockDim.x;

// 2D Array Access (row-major):
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
int idx = row * width + col;

// 3D Array Access:
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
int z = blockIdx.z * blockDim.z + threadIdx.z;
int idx = z * (width * height) + y * width + x;

// Grid-stride loop (handle more elements than threads):
for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
    // Process element i
}
```

#### Block Size Considerations

```
Choosing Block Dimensions:
┌────────────────────────────────────────────────────────────┐
│ Factor                    │ Recommendation                 │
├────────────────────────────────────────────────────────────┤
│ Warp size                 │ Multiple of 32 (e.g., 128, 256)│
│ Shared memory per block   │ Limits max threads per block   │
│ Registers per thread      │ Too many → fewer threads       │
│ SM occupancy              │ Balance threads vs resources   │
│ Problem dimensions        │ Match data layout when possible│
└────────────────────────────────────────────────────────────┘

Common configurations:
- 1D: 256 or 512 threads
- 2D: 16×16 = 256 or 32×32 = 1024
- 3D: 8×8×8 = 512
```

#### Understanding Warps

```
A warp is 32 consecutive threads that execute in lockstep:

Block with 128 threads:
┌─────────────────────────────────────────────────────────┐
│ Warp 0: threads 0-31   │ Execute together, same instruction │
│ Warp 1: threads 32-63  │ Execute together, same instruction │
│ Warp 2: threads 64-95  │ Execute together, same instruction │
│ Warp 3: threads 96-127 │ Execute together, same instruction │
└─────────────────────────────────────────────────────────┘

Branch Divergence:
if (threadIdx.x < 16) {
    // Path A: threads 0-15 execute
    // Path B: threads 16-31 wait (masked)
} else {
    // Path B: threads 16-31 execute
    // Path A: threads 0-15 wait (masked)
}
// Both paths execute serially within a warp!
```

### 3.3 Hands-On Tasks

#### Task 3.1: Matrix Addition
**Scenario**: Your physics engine needs matrix operations. Start with addition.

```cuda
// ch03_matrix_add.cu
// Implement C = A + B for matrices

// Requirements:
// 1. Use 2D grid and block dimensions
// 2. Handle non-square matrices
// 3. Handle matrices not divisible by block dimensions
// 4. Measure performance vs 1D approach

__global__ void matrixAdd2D(float *A, float *B, float *C, 
                            int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows && col < cols) {
        int idx = row * cols + col;
        C[idx] = A[idx] + B[idx];
    }
}

// Experiment: Compare these launch configurations for 1000×1000 matrix:
// A) <<<(32,32), (32,32)>>>
// B) <<<(63,63), (16,16)>>>
// C) <<<(4000,1), (256,1)>>> (1D approach)
```

#### Task 3.2: Grid-Stride Loop Pattern
**Scenario**: Process datasets larger than your GPU can launch threads.

```cuda
// ch03_grid_stride.cu
// Implement a flexible kernel that can handle any array size

// The grid-stride pattern:
__global__ void processLargeArray(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n; i += stride) {
        data[i] = /* some operation */;
    }
}

// Task: Process an array of 100 million elements
// Compare: 
// A) Launch exactly 100M threads (impossible!)
// B) Launch 1024 blocks × 256 threads, use grid-stride
// Measure performance with different grid sizes
```

#### Task 3.3: Image Processing - Grayscale Conversion
**Scenario**: Convert an RGB image to grayscale using parallel threads.

```cuda
// ch03_rgb_to_grayscale.cu
// Convert RGB image to grayscale
// Gray = 0.299*R + 0.587*G + 0.114*B

// Image layout (interleaved RGB):
// [R0,G0,B0, R1,G1,B1, R2,G2,B2, ...]

// Option A: 1D - one thread per pixel
// Option B: 2D - matches image dimensions

// Requirements:
// 1. Support any image size
// 2. Compare 1D vs 2D approaches
// 3. Handle both interleaved (RGBRGB) and planar (RRR...GGG...BBB...) formats
```

#### Task 3.4: Warp Divergence Investigation
**Scenario**: Understand the performance impact of branch divergence.

```cuda
// ch03_warp_divergence.cu
// Measure the cost of divergence

// Kernel A: No divergence
__global__ void noDivergence(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] * 2.0f;  // All threads do same thing
    }
}

// Kernel B: Divergence within warps
__global__ void withDivergence(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) {  // Half the warp takes each path
            data[idx] = data[idx] * 2.0f;
        } else {
            data[idx] = data[idx] + 1.0f;
        }
    }
}

// Kernel C: Divergence at warp boundaries (no penalty!)
__global__ void warpBoundaryDivergence(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int warpId = threadIdx.x / 32;
    if (idx < n) {
        if (warpId % 2 == 0) {  // Entire warps take each path
            data[idx] = data[idx] * 2.0f;
        } else {
            data[idx] = data[idx] + 1.0f;
        }
    }
}

// Measure and compare all three versions!
```

#### Task 3.5: Occupancy Calculator
**Scenario**: Build a tool to analyze theoretical occupancy.

```cuda
// ch03_occupancy.cu
// Query and calculate occupancy for your kernels

// Use cudaOccupancyMaxActiveBlocksPerMultiprocessor()
// to find optimal launch configuration

// Create a program that:
// 1. Takes a kernel function as input
// 2. Reports max blocks per SM
// 3. Reports theoretical occupancy
// 4. Suggests optimal block size

// Also use cudaOccupancyMaxPotentialBlockSize() for automatic optimization
```

### 3.4 Knowledge Check
1. For a 2D grid `<<<dim3(10,20), dim3(16,16)>>>`, how many total threads launch?
2. What's the maximum block size on most modern GPUs?
3. Why should block sizes be multiples of 32?
4. When does branch divergence NOT cause performance loss?
5. What is a grid-stride loop and when should you use it?

---

<a name="chapter-4"></a>
## Chapter 4: Memory Architecture Deep Dive

### 4.1 Learning Objectives
- Understand all GPU memory types and their characteristics
- Choose the right memory type for different scenarios
- Master memory allocation strategies
- Learn about memory alignment and its importance

### 4.2 Conceptual Foundation

#### GPU Memory Hierarchy

```
┌─────────────────────────────────────────────────────────────────┐
│                          GPU Memory Hierarchy                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Speed     Type              Size        Scope                 │
│  ─────     ────              ────        ─────                 │
│  Fastest   Registers         ~256KB/SM   Per thread            │
│     │      Local Memory*     Varies      Per thread (spillover)│
│     │      Shared Memory     ~64-164KB   Per block             │
│     │      L1 Cache          ~128KB/SM   Per SM (automatic)    │
│     │      L2 Cache          ~40MB       All SMs               │
│     │      Constant Memory   64KB        All threads (cached)  │
│     │      Texture Memory    Varies      All threads (cached)  │
│  Slowest   Global Memory     8-80GB      All threads           │
│                                                                 │
│  * Local memory actually resides in global memory but is       │
│    per-thread and cached in L1/L2                              │
└─────────────────────────────────────────────────────────────────┘
```

#### Memory Bandwidth and Latency

```
Typical Bandwidths (approximate):

Registers:     ~8,000 GB/s   (effectively instant)
Shared Memory: ~1,500 GB/s   (100+ TB/s aggregate across SMs)
L1 Cache:      ~1,500 GB/s   
L2 Cache:      ~1,000 GB/s   
Global Memory: ~500-900 GB/s (depends on GPU model)
PCIe Transfer: ~12-32 GB/s   (host ↔ device)

Latency (approximate clock cycles):
Registers:     1 cycle
Shared Memory: ~20-30 cycles
L2 Cache:      ~200 cycles
Global Memory: ~400-600 cycles (if not cached)
```

#### Memory Declaration Keywords

```c
__global__ void kernel() {
    // Registers - automatic for local variables
    int localVar = 5;           // In registers (usually)
    float temp;                 // In registers
    
    // Shared memory - shared within block
    __shared__ float sharedArray[256];
    
    // Local memory - per-thread, but in global memory
    float largeArray[1000];     // Too big for registers → local memory
}

// Global memory - declared outside kernel
__device__ float d_globalVar;           // Single variable
__device__ float d_globalArray[1024];   // Fixed-size array

// Constant memory - read-only, cached
__constant__ float c_coefficients[256];

// Dynamic allocation in host code:
float *d_data;
cudaMalloc(&d_data, size);
```

#### Register Pressure and Spilling

```
Register Allocation:
┌─────────────────────────────────────────────────────────────┐
│ Each SM has a limited register file (e.g., 65,536 registers)│
│                                                             │
│ If kernel uses 64 registers per thread:                     │
│   Max threads = 65,536 / 64 = 1,024 threads per SM         │
│                                                             │
│ If kernel uses 128 registers per thread:                    │
│   Max threads = 65,536 / 128 = 512 threads per SM          │
│                                                             │
│ When registers exceed limit → "spill" to local memory       │
│ Local memory is SLOW (actually in global memory!)           │
└─────────────────────────────────────────────────────────────┘

Control register usage:
__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)
__global__ void myKernel() { ... }

Compile with: nvcc --maxrregcount=32 kernel.cu
```

#### Unified Memory (Managed Memory)

```c
// Traditional approach:
float *h_data = (float*)malloc(size);
float *d_data;
cudaMalloc(&d_data, size);
cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);
// ... kernel ...
cudaMemcpy(h_data, d_data, size, cudaMemcpyDeviceToHost);

// Unified Memory approach:
float *data;
cudaMallocManaged(&data, size);
// Use 'data' on both host AND device!
// System handles transfers automatically

// Advantages: Simpler code, oversubscription possible
// Disadvantages: Can be slower if not careful, less control
```

### 4.3 Hands-On Tasks

#### Task 4.1: Memory Bandwidth Benchmark
**Scenario**: Profile your GPU's actual memory performance.

```cuda
// ch04_bandwidth_benchmark.cu
// Measure actual memory bandwidth for different operations

// Test 1: Global memory read bandwidth
// Test 2: Global memory write bandwidth
// Test 3: Global memory copy (read + write)
// Test 4: Shared memory bandwidth
// Test 5: Host-to-Device transfer bandwidth
// Test 6: Device-to-Host transfer bandwidth

// Requirements:
// 1. Use large buffers (at least 100MB)
// 2. Run multiple iterations for accurate timing
// 3. Report in GB/s
// 4. Compare to theoretical maximum
```

#### Task 4.2: Memory Types Comparison
**Scenario**: Implement the same algorithm using different memory types.

```cuda
// ch04_memory_comparison.cu
// Polynomial evaluation: y = a0 + a1*x + a2*x^2 + ... + an*x^n

// Version 1: Coefficients in global memory
// Version 2: Coefficients in constant memory
// Version 3: Coefficients in shared memory (loaded cooperatively)
// Version 4: Coefficients in registers (unrolled)

// For each version:
// 1. Implement the kernel
// 2. Measure execution time
// 3. Explain why each performs differently

// Polynomial degree: 8 (9 coefficients)
// Number of x values to evaluate: 10 million
```

#### Task 4.3: Unified Memory Exploration
**Scenario**: Migrate an existing application to use Unified Memory.

```cuda
// ch04_unified_memory.cu
// Take the vector addition from Chapter 2
// Reimplement using cudaMallocManaged()

// Compare:
// 1. Code complexity (lines of code)
// 2. Performance (especially first run vs subsequent runs)
// 3. Memory usage (nvidia-smi)

// Advanced: Use cudaMemPrefetchAsync() to improve performance
// Advanced: Use cudaMemAdvise() for access hints
```

#### Task 4.4: Register Pressure Analysis
**Scenario**: Understand how register usage affects occupancy.

```cuda
// ch04_register_pressure.cu
// Create kernels with different register usage

// Kernel A: Minimal registers (~16)
__global__ void lowRegisters(float *out, float *in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx] * 2.0f;
}

// Kernel B: Medium registers (~32)
// Use multiple local variables

// Kernel C: High registers (~64)
// Use many local variables and complex expressions

// For each kernel:
// 1. Compile with -Xptxas -v to see register usage
// 2. Calculate theoretical occupancy
// 3. Measure actual performance

// Experiment: Use --maxrregcount to limit registers
```

#### Task 4.5: Pinned Memory Transfers
**Scenario**: Optimize host-device data transfers.

```cuda
// ch04_pinned_memory.cu
// Compare pageable vs pinned memory transfers

// Pageable (default):
float *h_data = (float*)malloc(size);

// Pinned:
float *h_pinned;
cudaMallocHost(&h_pinned, size);

// Test transfer speeds for both
// Vary buffer sizes from 1KB to 1GB
// Plot bandwidth vs size

// Advanced: Use cudaHostAlloc() with flags:
// - cudaHostAllocDefault
// - cudaHostAllocPortable
// - cudaHostAllocMapped (zero-copy)
// - cudaHostAllocWriteCombined
```

### 4.4 Knowledge Check
1. What happens when a kernel uses too many registers?
2. Why is constant memory fast even though it's in device memory?
3. What's the difference between `cudaMalloc` and `cudaMallocManaged`?
4. Why does pinned memory provide faster transfers?
5. How many bytes is a global memory transaction?

---

<a name="chapter-5"></a>
## Chapter 5: Shared Memory and Synchronization

### 5.1 Learning Objectives
- Master shared memory allocation and usage patterns
- Understand bank conflicts and how to avoid them
- Learn thread synchronization primitives
- Implement efficient data sharing within thread blocks

### 5.2 Conceptual Foundation

#### Shared Memory Architecture

```
Shared Memory Banks (32 banks, 4 bytes each):
┌────┬────┬────┬────┬────┬────┬────┬────┐
│ B0 │ B1 │ B2 │ B3 │ B4 │ B5 │ B6 │... │ ← Bank 0-7
├────┼────┼────┼────┼────┼────┼────┼────┤
│ 0  │ 4  │ 8  │ 12 │ 16 │ 20 │ 24 │ 28 │ ← Byte addresses
├────┼────┼────┼────┼────┼────┼────┼────┤
│ 32 │ 36 │ 40 │ 44 │ 48 │ 52 │ 56 │ 60 │ ← Next row
└────┴────┴────┴────┴────┴────┴────┴────┘

Array element address mapping:
float sharedArr[64];  // 4 bytes per float

sharedArr[0]  → Bank 0     sharedArr[16] → Bank 16
sharedArr[1]  → Bank 1     sharedArr[17] → Bank 17
...
sharedArr[31] → Bank 31    sharedArr[32] → Bank 0 (wraps!)
```

#### Bank Conflicts Explained

```
NO Bank Conflict (parallel access):
┌───────────────────────────────────────────────────┐
│ Thread 0 → Bank 0    Thread 16 → Bank 16          │
│ Thread 1 → Bank 1    Thread 17 → Bank 17          │
│ Thread 2 → Bank 2    Thread 18 → Bank 18          │
│ ...                  ...                           │
│ All 32 threads access different banks             │
│ → Single transaction! Maximum bandwidth           │
└───────────────────────────────────────────────────┘

2-Way Bank Conflict:
┌───────────────────────────────────────────────────┐
│ Thread 0 → Bank 0    Thread 16 → Bank 0  ← CONFLICT! │
│ Thread 1 → Bank 1    Thread 17 → Bank 1  ← CONFLICT! │
│ ...                                               │
│ Two threads per bank                              │
│ → 2 transactions needed! Half bandwidth           │
└───────────────────────────────────────────────────┘

Common conflict pattern (stride of 32):
__shared__ float s[1024];
float val = s[threadIdx.x * 32];  // ALL threads hit Bank 0!
→ 32-way bank conflict (serialized)
```

#### Synchronization Primitives

```c
// Block-level synchronization
__syncthreads();  // All threads in block wait here

// Warp-level synchronization (faster, within warp only)
__syncwarp();     // All threads in warp wait (default mask)
__syncwarp(mask); // Only threads in mask wait

// Memory fences (ensure memory visibility)
__threadfence_block();  // Visible to block
__threadfence();        // Visible to device
__threadfence_system(); // Visible to system (host + device)

// Warp-level primitives (no sync needed within warp)
int result = __shfl_sync(mask, val, srcLane);  // Broadcast
int result = __shfl_up_sync(mask, val, delta); // Shift up
int result = __shfl_down_sync(mask, val, delta); // Shift down
int result = __shfl_xor_sync(mask, val, laneMask); // XOR shuffle
```

### 5.3 Hands-On Tasks

#### Task 5.1: Stencil Computation
**Scenario**: Implement a 1D convolution/stencil using shared memory.

```cuda
// ch05_stencil.cu
// Implement 1D stencil: out[i] = sum(in[i-R:i+R] * weights) / (2R+1)
// R = stencil radius (e.g., R=3 means 7 elements)

// Version 1: Naive global memory (reference)
// Version 2: Shared memory with halo regions

// Requirements:
// 1. Handle boundary conditions (clamp or wrap)
// 2. Efficient halo loading
// 3. Compare performance vs naive version
// 4. Support variable stencil radius
```

#### Task 5.2: Matrix Transpose
**Scenario**: Implement efficient matrix transpose using shared memory.

```cuda
// ch05_matrix_transpose.cu
// Transpose a matrix: B[j][i] = A[i][j]

// Version 1: Naive (coalesced read, non-coalesced write)
// Version 2: Shared memory (both coalesced!)

// Bank conflict avoidance:
// Use padding: __shared__ float tile[TILE_SIZE][TILE_SIZE + 1];
// The +1 padding changes the stride to avoid conflicts

// Requirements:
// 1. Measure memory throughput for both versions
// 2. Implement with and without padding
// 3. Handle non-square matrices
```

#### Task 5.3: Parallel Reduction (Simple Version)
**Scenario**: Sum all elements of an array - a fundamental parallel pattern.

```cuda
// ch05_reduction_simple.cu
// Compute sum of array elements using parallel reduction

// Implement multiple versions:
// 1. Interleaved addressing (has bank conflicts)
// 2. Sequential addressing (bank conflict free)
// 3. First add during load
// 4. Warp-level reduction for final steps

// Compare performance of each approach
```

#### Task 5.4: Tiled Matrix Multiplication
**Scenario**: Implement the classic GEMM using shared memory tiling.

```cuda
// ch05_tiled_matmul.cu
// C = A × B using shared memory tiles

// Requirements:
// 1. Implement with TILE_SIZE = 16 and 32
// 2. Handle non-multiple dimensions
// 3. Compare GFLOPS vs naive implementation
// 4. Optimize for your specific GPU
```

### 5.4 Knowledge Check
1. How many banks does shared memory have? What's the bank width?
2. What causes a bank conflict? How do you detect them?
3. Why do we need `__syncthreads()` after loading to shared memory?
4. What's the difference between `__syncthreads()` and `__syncwarp()`?
5. How does padding (`TILE_SIZE + 1`) eliminate bank conflicts in transpose?

---

<a name="chapter-6"></a>
## Chapter 6: Memory Access Patterns and Coalescing

### 6.1 Learning Objectives
- Understand memory coalescing requirements
- Identify and fix uncoalesced memory accesses
- Master Structure of Arrays (SoA) vs Array of Structures (AoS)
- Optimize memory access patterns for maximum bandwidth

### 6.2 Conceptual Foundation

#### Memory Coalescing Explained

```
Global memory is accessed in 32-byte or 128-byte transactions.
When threads in a warp access memory, the hardware tries to 
"coalesce" accesses into minimal transactions.

COALESCED (Best case):
Warp threads:  T0  T1  T2  T3  T4  T5  T6  T7  ... T31
Addresses:     0   4   8   12  16  20  24  28  ... 124
               └──────────────────────────────────────┘
                    Single 128-byte transaction!

STRIDED (Bad):
Warp threads:  T0   T1   T2   T3   ... 
Addresses:     0    256  512  768  ...  (stride = 256 bytes)
               32 transactions for 32 threads!

RANDOM (Worst case):
Each thread accesses completely random location
→ Up to 32 separate transactions per warp memory access
```

#### Array of Structures vs Structure of Arrays

```c
// Array of Structures (AoS) - BAD for GPU
struct Particle_AoS {
    float x, y, z;      // Position
    float vx, vy, vz;   // Velocity
};
Particle_AoS particles[N];

// Memory layout: [x0,y0,z0,vx0,vy0,vz0, x1,y1,z1,vx1,vy1,vz1, ...]
// When warp reads just x values: NON-COALESCED!

// Structure of Arrays (SoA) - GOOD for GPU
struct Particles_SoA {
    float *x, *y, *z;
    float *vx, *vy, *vz;
};

// Memory layout: [x0,x1,x2,...] [y0,y1,y2,...] ...
// When warp reads x values: COALESCED!
```

### 6.3 Hands-On Tasks

#### Task 6.1: Memory Coalescing Investigation
**Scenario**: Measure the real-world impact of coalescing.

```cuda
// ch06_coalescing_benchmark.cu
// Compare bandwidth for different access patterns

// Kernel A: Coalesced (stride = 1)
// Kernel B: Strided (stride = 2, 4, 8, 16, 32)
// Kernel C: Random

// Tasks:
// 1. Measure bandwidth for each pattern
// 2. Plot bandwidth vs stride
// 3. Calculate efficiency compared to theoretical max
```

#### Task 6.2: AoS to SoA Conversion
**Scenario**: Convert a particle system from AoS to SoA for GPU optimization.

```cuda
// ch06_aos_to_soa.cu
// Particle simulation: update positions based on velocities

// Implement both AoS and SoA versions
// Measure performance with 1M, 10M, 100M particles
// Profile with Nsight Compute
```

### 6.4 Knowledge Check
1. What is a memory transaction? What are common transaction sizes?
2. Why is SoA generally better than AoS for GPU programming?
3. Calculate: If stride=16 and warp size=32, how many transactions are needed?

---

<a name="chapter-7"></a>
## Chapter 7: Atomic Operations and Reductions

### 7.1 Learning Objectives
- Master atomic operations and their performance implications
- Implement efficient parallel reductions
- Understand the memory consistency model
- Learn advanced reduction techniques using warp primitives

### 7.2 Conceptual Foundation

#### Atomic Operations

```c
// Problem: Race condition without atomics
__global__ void naiveIncrement(int *counter) {
    *counter = *counter + 1;  // Read-Modify-Write is NOT atomic!
}
// With 1000 threads, result could be anything from 1 to 1000!

// Solution: Atomic operations
__global__ void atomicIncrement(int *counter) {
    atomicAdd(counter, 1);  // Guaranteed atomic Read-Modify-Write
}
// With 1000 threads, result is always 1000

// Available atomics:
// atomicAdd, atomicSub, atomicExch, atomicMin, atomicMax
// atomicInc, atomicDec, atomicCAS, atomicAnd, atomicOr, atomicXor
```

#### Warp-Level Primitives

```c
// Warp shuffle functions
T __shfl_sync(mask, val, srcLane);          // Get value from srcLane
T __shfl_up_sync(mask, val, delta);         // Get value from lane - delta
T __shfl_down_sync(mask, val, delta);       // Get value from lane + delta
T __shfl_xor_sync(mask, val, laneMask);     // Get value from lane ^ laneMask

// Warp-wide reduction (fastest method):
val += __shfl_down_sync(0xffffffff, val, 16);
val += __shfl_down_sync(0xffffffff, val, 8);
val += __shfl_down_sync(0xffffffff, val, 4);
val += __shfl_down_sync(0xffffffff, val, 2);
val += __shfl_down_sync(0xffffffff, val, 1);
// Now thread 0 has sum of all 32 threads
```

### 7.3 Hands-On Tasks

#### Task 7.1: Parallel Reduction - Complete Implementation
**Scenario**: Implement all classic reduction optimizations.

```cuda
// ch07_reduction_complete.cu
// Implement 7 versions of parallel sum reduction
// Compare performance of each version
```

#### Task 7.2: Histogram Optimization
**Scenario**: High-performance histogram with atomic optimization.

```cuda
// ch07_histogram_optimized.cu
// Version 1: Global memory atomics only
// Version 2: Shared memory privatization
// Version 3: Per-thread privatization with warp shuffle
```

### 7.4 Knowledge Check
1. Why are atomic operations on global memory slow under high contention?
2. How many steps are needed to reduce 1024 elements using a binary tree?
3. What's the advantage of `__shfl_down_sync` over shared memory reduction?

---

<a name="chapter-8"></a>
## Chapter 8: Streams and Asynchronous Execution

### 8.1 Learning Objectives
- Understand CUDA streams and their execution model
- Overlap computation with data transfer
- Use events for timing and synchronization
- Implement multi-stream processing pipelines

### 8.2 Conceptual Foundation

#### CUDA Execution Model

```
With Streams (Asynchronous):
┌─────────────────────────────────────────────────────────────┐
│ Stream 0: Copy H→D ──► Kernel ──► Copy D→H                 │
│ Stream 1:     Copy H→D ──► Kernel ──► Copy D→H             │
│ Stream 2:         Copy H→D ──► Kernel ──► Copy D→H         │
│                                                             │
│ Operations in different streams can execute concurrently!  │
└─────────────────────────────────────────────────────────────┘
```

### 8.3 Hands-On Tasks

#### Task 8.1: Basic Streaming
**Scenario**: Parallelize data processing using streams.

```cuda
// ch08_basic_streams.cu
// Process a large dataset in chunks using multiple streams
// Compare total time vs sequential
```

#### Task 8.2: Pipeline Processing
**Scenario**: Implement a multi-stage processing pipeline.

```cuda
// ch08_pipeline.cu
// Image processing pipeline: Load → Filter A → Filter B → Save
// Implement with double buffering
```

### 8.4 Knowledge Check
1. What's the difference between `cudaDeviceSynchronize()` and `cudaStreamSynchronize()`?
2. Why does async memory copy require pinned host memory?
3. Can two kernels from different streams run concurrently?

---

<a name="chapter-9"></a>
## Chapter 9: Advanced Optimization Techniques

### 9.1 Learning Objectives
- Master instruction-level optimizations
- Understand and optimize occupancy
- Use compiler directives effectively
- Implement advanced algorithms: scan, sort, compact

### 9.2 Conceptual Foundation

#### Instruction-Level Parallelism (ILP)

```c
// Low ILP (dependencies):
float a = input[i];
float b = a * 2.0f;     // Depends on 'a'
float c = b + 1.0f;     // Depends on 'b'

// High ILP (independent operations):
float a = input1[i];
float b = input2[i];    // Independent
float c = input3[i];    // Independent  
```

#### Math Intrinsics

```c
// Fast intrinsics (less accurate, faster):
float x = __sinf(angle);    // ~2 ULP error
float y = __expf(value);    // ~2 ULP error

// Compile with --use_fast_math for automatic conversion
```

### 9.3 Hands-On Tasks

#### Task 9.1: Parallel Prefix Sum (Scan)
**Scenario**: Implement the fundamental scan primitive.

```cuda
// ch09_scan.cu
// Implement exclusive and inclusive scan
// Work-efficient Blelloch algorithm
// Warp-level scan using shuffle
```

#### Task 9.2: Stream Compaction
**Scenario**: Remove unwanted elements from an array.

```cuda
// ch09_compact.cu
// Use scan for output positions
// Scatter kept elements in parallel
```

#### Task 9.3: Parallel Radix Sort
**Scenario**: Implement high-performance sorting.

```cuda
// ch09_radix_sort.cu
// Sort integers using radix sort
// Use histogram + scan + scatter pattern
```

### 9.4 Knowledge Check
1. What is ILP and how do you increase it?
2. When should you use `--use_fast_math`?
3. What's the work complexity of the Blelloch scan algorithm?

---

<a name="chapter-10"></a>
## Chapter 10: Multi-GPU Programming

### 10.1 Learning Objectives
- Enable and manage multiple GPUs
- Transfer data between GPUs
- Implement multi-GPU algorithms
- Understand peer-to-peer communication

### 10.2 Conceptual Foundation

#### Multi-GPU Basics

```c
int deviceCount;
cudaGetDeviceCount(&deviceCount);

for (int i = 0; i < deviceCount; i++) {
    cudaSetDevice(i);
    // Allocate memory, launch kernels on device i
}

// Peer-to-peer access (if supported)
cudaDeviceEnablePeerAccess(peerDevice, 0);
```

### 10.3 Hands-On Tasks

#### Task 10.1: Multi-GPU Vector Operations
**Scenario**: Split work across multiple GPUs.

```cuda
// ch10_multi_gpu_vector.cu
// Divide array processing across available GPUs
// Overlap transfers with computation
```

#### Task 10.2: Multi-GPU Matrix Multiply
**Scenario**: Implement GEMM on multiple GPUs.

```cuda
// ch10_multi_gpu_gemm.cu
// Split matrices and distribute work
// Handle data dependencies between GPUs
```

### 10.4 Knowledge Check
1. How do you select which GPU to use?
2. What is peer-to-peer access and when can you use it?
3. How do you synchronize multiple GPUs?

---

<a name="chapter-11"></a>
## Chapter 11: CUDA Libraries Ecosystem

### 11.1 Learning Objectives
- Use cuBLAS for linear algebra
- Use cuFFT for Fourier transforms
- Use cuRAND for random number generation
- Use Thrust for high-level algorithms
- Understand CUB for performance-critical primitives

### 11.2 Library Overview

```c
// cuBLAS - Linear algebra
cublasCreate(&handle);
cublasSgemm(handle, ...);  // Matrix multiply

// cuFFT - FFT
cufftPlan1d(&plan, n, CUFFT_C2C, 1);
cufftExecC2C(plan, data, data, CUFFT_FORWARD);

// Thrust - STL-like
thrust::device_vector<int> d_vec(h_vec);
thrust::sort(d_vec.begin(), d_vec.end());

// CUB - Block/device primitives
cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_out, n);
```

### 11.3 Hands-On Tasks

#### Task 11.1: cuBLAS Matrix Operations
**Scenario**: Implement neural network layers using cuBLAS.

```cuda
// ch11_cublas_nn.cu
// Forward pass: Y = X * W + b using cuBLAS
// Compare with custom GEMM from Chapter 5
```

#### Task 11.2: cuFFT Signal Processing
**Scenario**: Implement FFT-based convolution.

```cuda
// ch11_cufft_convolution.cu
// Convolution via FFT: conv = ifft(fft(signal) * fft(filter))
// Compare with direct convolution
```

#### Task 11.3: Thrust Algorithms
**Scenario**: Use Thrust for high-level operations.

```cuda
// ch11_thrust_algorithms.cu
// Implement: sort, reduce, scan, remove_if, transform
// Compare with custom implementations
```

### 11.4 Knowledge Check
1. When should you use cuBLAS vs writing your own GEMM?
2. What are the advantages of CUB over custom reductions?
3. How does Thrust hide memory management complexity?

---

<a name="chapter-12"></a>
## Chapter 12: Profiling and Debugging

### 12.1 Learning Objectives
- Use Nsight Compute for kernel analysis
- Use Nsight Systems for timeline analysis
- Identify and fix common performance issues
- Debug CUDA applications effectively

### 12.2 Profiling Tools

```bash
# Nsight Compute - Kernel profiling
ncu --set full ./myapp

# Nsight Systems - Timeline
nsys profile ./myapp

# cuda-memcheck - Memory errors
cuda-memcheck ./myapp

# compute-sanitizer (newer)
compute-sanitizer --tool memcheck ./myapp
```

### 12.3 Hands-On Tasks

#### Task 12.1: Profile and Optimize
**Scenario**: Take a poorly performing kernel and optimize it.

```cuda
// ch12_profile_optimize.cu
// Given: Unoptimized matrix multiply
// Use Nsight Compute to identify bottlenecks
// Apply optimizations from previous chapters
// Document speedup at each step
```

#### Task 12.2: Debug Common Issues
**Scenario**: Find and fix bugs using debugging tools.

```cuda
// ch12_debug_exercise.cu
// Bugs to find: race conditions, out-of-bounds, uninitialized memory
// Use compute-sanitizer to identify
```

### 12.4 Knowledge Check
1. What metrics indicate memory-bound vs compute-bound kernels?
2. How do you identify warp divergence in the profiler?
3. What's the difference between Nsight Compute and Nsight Systems?

---

<a name="chapter-13"></a>
## Chapter 13: Real-World Applications

### 13.1 Learning Objectives
- Apply CUDA skills to realistic problems
- Understand domain-specific optimizations
- Handle complex data structures on GPU
- Integrate CUDA with existing applications

### 13.2 Application Domains

#### Image Processing Pipeline

```cuda
// Complete image processing:
// 1. Load image (CPU) → Transfer to GPU
// 2. Color space conversion
// 3. Filter (blur, sharpen, edge detect)
// 4. Histogram equalization
// 5. Transfer to CPU → Save
```

#### N-Body Simulation

```cuda
// Gravitational simulation:
// 1. All-pairs force calculation (O(n²))
// 2. Tiled optimization with shared memory
// 3. Integration (Euler, Verlet, RK4)
// 4. Visualization integration
```

#### Machine Learning Inference

```cuda
// Neural network forward pass:
// 1. Matrix multiply (cuBLAS)
// 2. Activation functions (custom kernels)
// 3. Batch normalization
// 4. Softmax
```

### 13.3 Hands-On Tasks

#### Task 13.1: Complete Image Filter Application
**Scenario**: Build a GPU-accelerated image processing tool.

```cuda
// ch13_image_processor/
// - Load various image formats
// - Apply configurable filter chains
// - Support batch processing
// - GUI or command-line interface
```

#### Task 13.2: Real-Time N-Body Simulation
**Scenario**: Simulate thousands of particles interacting.

```cuda
// ch13_nbody/
// - Implement O(n²) baseline
// - Optimize with shared memory tiling
// - Add Barnes-Hut approximation (advanced)
// - Real-time visualization with OpenGL
```

#### Task 13.3: Mini Deep Learning Framework
**Scenario**: Build a simple neural network training system.

```cuda
// ch13_mini_dl/
// - Layer types: Dense, Conv2D, BatchNorm, Activation
// - Forward and backward passes
// - SGD optimizer
// - Train on MNIST
```

### 13.4 Knowledge Check
1. What's the time complexity of naive N-body? How can you improve it?
2. Why is batch processing important for GPU applications?
3. How do you integrate CUDA with graphics APIs?

---

<a name="chapter-14"></a>
## Chapter 14: Capstone Projects

### 14.1 Overview
Choose one or more projects to demonstrate mastery of CUDA programming.

### 14.2 Project Options

#### Project A: GPU-Accelerated Ray Tracer
**Description**: Build a ray tracing renderer from scratch.

**Requirements**:
- Ray-sphere and ray-triangle intersection
- BVH acceleration structure
- Multiple bounce reflections
- Soft shadows
- Output high-quality images

**Skills Demonstrated**: Memory management, random numbers, complex algorithms

#### Project B: Video Processing Pipeline
**Description**: Real-time video filter application.

**Requirements**:
- Decode video frames (use FFmpeg)
- Apply GPU filters (blur, edge, color correction)
- Encode output video
- Achieve real-time (30+ fps) on 1080p

**Skills Demonstrated**: Streams, asynchronous execution, pipelining

#### Project C: GPU Database Operations
**Description**: Implement SQL-like operations on GPU.

**Requirements**:
- Parallel sort (radix sort)
- Hash join
- Group by with aggregation
- Filter (WHERE clause)
- Benchmark against CPU implementations

**Skills Demonstrated**: Algorithms, memory optimization, data structures

#### Project D: Fluid Simulation
**Description**: 2D or 3D fluid simulation using GPU.

**Requirements**:
- Navier-Stokes solver
- Particle-based or grid-based approach
- Interactive visualization
- Handle obstacles

**Skills Demonstrated**: Numerical methods, stencils, multi-pass algorithms

#### Project E: Custom Deep Learning Layer Library
**Description**: High-performance neural network primitives.

**Requirements**:
- Optimized GEMM (approach cuBLAS performance)
- Common activations (ReLU, GELU, Softmax)
- Batch normalization
- Custom attention mechanism
- Backward passes for training

**Skills Demonstrated**: Numerical precision, optimization, library design

### 14.3 Project Deliverables

For each project, provide:

1. **Source Code**
   - Well-documented CUDA code
   - Build system (CMake or Makefile)
   - README with usage instructions

2. **Performance Analysis**
   - Benchmarks vs CPU implementation
   - Profiling results from Nsight
   - Analysis of bottlenecks and optimizations

3. **Technical Report**
   - Algorithm description
   - GPU optimization strategies used
   - Lessons learned

4. **Demo**
   - Working demonstration
   - Performance metrics visualization

---

## Appendix A: Quick Reference

### CUDA Keywords

| Keyword | Meaning |
|---------|---------|
| `__global__` | Kernel function (called from host, runs on device) |
| `__device__` | Device function (called from device, runs on device) |
| `__host__` | Host function (called from host, runs on host) |
| `__shared__` | Shared memory variable |
| `__constant__` | Constant memory variable |
| `__restrict__` | Pointer aliasing hint |

### Common API Functions

```c
// Memory
cudaMalloc(&ptr, size);
cudaFree(ptr);
cudaMemcpy(dst, src, size, kind);
cudaMemcpyAsync(dst, src, size, kind, stream);
cudaMallocManaged(&ptr, size);

// Streams
cudaStreamCreate(&stream);
cudaStreamDestroy(stream);
cudaStreamSynchronize(stream);

// Events
cudaEventCreate(&event);
cudaEventRecord(event, stream);
cudaEventSynchronize(event);
cudaEventElapsedTime(&ms, start, stop);

// Device
cudaGetDeviceCount(&count);
cudaSetDevice(device);
cudaGetDeviceProperties(&prop, device);
cudaDeviceSynchronize();
```

### Performance Tips Checklist

- [ ] Coalesced memory access
- [ ] Shared memory for data reuse
- [ ] Avoid bank conflicts
- [ ] Minimize warp divergence
- [ ] Use appropriate block size (multiple of 32)
- [ ] Balance occupancy vs ILP
- [ ] Use streams for overlap
- [ ] Use fast math when precision allows
- [ ] Profile before optimizing

---

## Appendix B: Recommended Resources

### Books
- "CUDA by Example" by Jason Sanders and Edward Kandrot
- "Programming Massively Parallel Processors" by Kirk and Hwu
- "CUDA Handbook" by Nicholas Wilt

### Online Resources
- NVIDIA CUDA Documentation: https://docs.nvidia.com/cuda/
- NVIDIA Developer Blog: https://developer.nvidia.com/blog
- GPU Gems Series (free online)

### Tools
- CUDA Toolkit: https://developer.nvidia.com/cuda-toolkit
- Nsight Compute: https://developer.nvidia.com/nsight-compute
- Nsight Systems: https://developer.nvidia.com/nsight-systems

---

**Congratulations on completing the CUDA curriculum!**

Remember: GPU programming is a skill that improves with practice. Keep building projects, profile your code, and always look for optimization opportunities.

Happy parallel programming! 🚀
