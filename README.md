# IGRIS-N1 C++

Experimental C++20 language-model and CUDA training project. Contributions to
build testing, profiling, dataset preparation, and model training are welcome.

The fresh 60M configuration has 59,641,600 parameters: context 512, width 640,
10 attention heads, FFN width 2560, and 12 layers. This parameter count does not
mean the model is fluent; results still need careful evaluation.

## Requirements

- Windows 10 or 11
- Visual Studio 2022 C++ build tools
- CMake
- NVIDIA CUDA toolkit and a CUDA-capable NVIDIA GPU for CUDA targets

## Build

Run in PowerShell from the repository root:

```powershell
cmake -S . -B build-cuda-local -DIGRIS_ENABLE_CUDA=ON
cmake --build build-cuda-local --config Release --target igris_create_60m_checkpoint
cmake --build build-cuda-local --config Release --target igris_lm_cuda_sft

create a fresh 60M checkpoint 
random intialization not a trained 
.\build-cuda-local\bin\Release\igris_create_60m_checkpoint.exe `
    .\checkpoints\igris_60m_base\step_0.txt

for a eight hour scored Q&A training 

.\build-cuda-local\bin\Release\igris_lm_cuda_sft.exe train `
    .\data\agent\system_tool_train.tsv `
    .\data\agent\system_tool_valid.tsv `
    .\checkpoints\scored_qa_8h `
    .\checkpoints\igris_60m_base\step_0.txt `
    100000000 `
    480

The trainer periodically prints a generated answer, reference answer


The model settings are defined in src/language/transformer.hpp; the fresh
60M checkpoint settings are in src/language/create_60m_checkpoint.cpp.
model_dimension must be divisible by heads. Changing dimensions creates a
new model shape, so use a new checkpoint directory.

Parameter count for the current architecture:

(2 * vocabulary_size + context_length) * model_width
+ layers * (4 * model_width^2 + 2 * model_width * ffn_width)