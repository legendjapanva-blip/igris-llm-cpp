cmake_minimum_required(VERSION 3.25)

project(IGRIS_N1
    VERSION 0.1.0
    DESCRIPTION "Independent Neural Language Model"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY
    ${CMAKE_BINARY_DIR}/bin
)

set(IGRIS_ENGINE_SOURCES
    src/engine/tensor/tensor.cpp

    src/engine/autograd/value.cpp
    src/engine/autograd/variable.cpp
    src/engine/autograd/gradient_check.cpp
    src/engine/autograd/transformer_ops.cpp

    src/model/layers/linear.cpp
    src/model/layers/embedding.cpp
    src/model/sequential.cpp
    src/model/model_io.cpp
    src/model/inference.cpp

    src/language/transformer.cpp

    src/data/iris.cpp

    src/tokenizer/byte_tokenizer.cpp
    src/tokenizer/bpe_tokenizer.cpp

    src/training/loss.cpp
    src/training/sgd.cpp
    src/training/trainer.cpp
    src/training/dataset.cpp
    src/training/dataloader.cpp
    src/training/training_intelligence.cpp
    src/training/training_config.cpp
    src/training/training_schedule.cpp
)

add_executable(igris_n1
    src/main.cpp
    src/core/logger.cpp
    ${IGRIS_ENGINE_SOURCES}
)

add_executable(igris_lm
    src/language/lm_main.cpp
    ${IGRIS_ENGINE_SOURCES}
)

add_executable(igris_tests
    tests/test_main.cpp

    tests/tensor_tests.cpp
    tests/value_tests.cpp
    tests/variable_tests.cpp
    tests/gradient_tests.cpp

    tests/linear_tests.cpp
    tests/embedding_tests.cpp
    tests/relu_tests.cpp
    tests/sigmoid_tests.cpp
    tests/softmax_tests.cpp
    tests/sequential_tests.cpp

    tests/sgd_tests.cpp
    tests/trainer_tests.cpp
    tests/dataloader_tests.cpp
    tests/batch_training_tests.cpp

    tests/training_intelligence_tests.cpp
    tests/training_config_tests.cpp
    tests/numerical_tests.cpp
    tests/training_schedule_tests.cpp

    tests/model_persistence_tests.cpp
    tests/iris_tests.cpp

    tests/byte_tokenizer_tests.cpp
    tests/bpe_tokenizer_tests.cpp

    tests/transformer_tests.cpp

    ${IGRIS_ENGINE_SOURCES}
)

foreach(target IN ITEMS
    igris_n1
    igris_lm
    igris_tests
)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4
            /permissive-
            /EHsc
        )
    else()
        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()
endforeach()

enable_testing()

add_test(
    NAME igris_all_tests
    COMMAND igris_tests
)

option(
    IGRIS_ENABLE_CUDA
    "Build the IGRIS CUDA backend"
    OFF
)

if(IGRIS_ENABLE_CUDA)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()

    enable_language(CUDA)

    find_package(CUDAToolkit REQUIRED)

    add_library(igris_cuda STATIC
        src/engine/cuda/cuda_backend.cu
    )

    target_include_directories(igris_cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(igris_cuda PUBLIC
        CUDA::cudart
    )

    set_target_properties(igris_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
    )

    add_executable(igris_cuda_tests
        tests/cuda_backend_tests.cpp
    )

    target_link_libraries(igris_cuda_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_backend_tests
        COMMAND igris_cuda_tests
    )

endif()

if(IGRIS_ENABLE_CUDA)

    target_sources(igris_cuda PRIVATE
        src/engine/cuda/cuda_matrix.cu
    )

    add_executable(igris_cuda_matrix_tests
        tests/cuda_matrix_tests.cpp
    )

    target_link_libraries(igris_cuda_matrix_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_matrix_tests
        COMMAND igris_cuda_matrix_tests
    )

endif()
if(IGRIS_ENABLE_CUDA)

    target_sources(igris_cuda PRIVATE
        src/engine/cuda/device_tensor.cu
    )

    add_executable(igris_device_tensor_tests
        tests/device_tensor_tests.cpp
    )

    target_link_libraries(igris_device_tensor_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_device_tensor_tests
        COMMAND igris_device_tensor_tests
    )

endif()
if(IGRIS_ENABLE_CUDA)

    target_sources(igris_cuda PRIVATE
        src/engine/cuda/device_tensor_extra.cu
        src/engine/cuda/cuda_autograd.cpp
    )

    add_executable(igris_cuda_autograd_tests
        tests/cuda_autograd_tests.cpp
    )

    target_link_libraries(igris_cuda_autograd_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_autograd_tests
        COMMAND igris_cuda_autograd_tests
    )

endif()
if(IGRIS_ENABLE_CUDA)

    target_sources(igris_cuda PRIVATE
        src/model/layers/cuda_linear.cpp
    )

    add_executable(igris_cuda_linear_tests
        tests/cuda_linear_tests.cpp
    )

    target_link_libraries(igris_cuda_linear_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_linear_tests
        COMMAND igris_cuda_linear_tests
    )

endif()
if(IGRIS_ENABLE_CUDA)

    target_sources(igris_cuda PRIVATE
        src/engine/cuda/cuda_activations.cu
    )

    add_executable(igris_cuda_activations_tests
        tests/cuda_activations_tests.cpp
    )

    target_link_libraries(igris_cuda_activations_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_activations_tests
        COMMAND igris_cuda_activations_tests
    )

endif()
if(IGRIS_ENABLE_CUDA)

    target_sources(igris_cuda PRIVATE
        src/engine/cuda/cuda_attention.cu
    )

    add_executable(igris_cuda_attention_tests
        tests/cuda_attention_tests.cpp
    )

    target_link_libraries(igris_cuda_attention_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_attention_tests
        COMMAND igris_cuda_attention_tests
    )

endif()
if(IGRIS_ENABLE_CUDA)

    target_sources(igris_cuda PRIVATE
        src/engine/cuda/cuda_autograd.cpp
    )

    add_executable(igris_cuda_attention_autograd_tests
        tests/cuda_attention_autograd_tests.cpp
    )

    target_link_libraries(igris_cuda_attention_autograd_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_attention_autograd_tests
        COMMAND igris_cuda_attention_autograd_tests
    )

endif()
if(IGRIS_ENABLE_CUDA)

    add_executable(igris_lm_cuda
        src/language/cuda_lm_main.cpp
        src/language/cuda_transformer.cpp
        ${IGRIS_ENGINE_SOURCES}
    )

    target_include_directories(igris_lm_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(igris_lm_cuda PRIVATE
        igris_cuda
    )

    add_executable(igris_cuda_language_model_tests
        tests/cuda_language_model_tests.cpp
        src/language/cuda_transformer.cpp
        ${IGRIS_ENGINE_SOURCES}
    )

    target_include_directories(igris_cuda_language_model_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(igris_cuda_language_model_tests PRIVATE
        igris_cuda
    )

    add_test(
        NAME igris_cuda_language_model_tests
        COMMAND igris_cuda_language_model_tests
    )

endif()


# Phase 1: Windows system awareness.
add_executable(igris_system_monitor
    src/system/system_awareness_main.cpp
    src/system/system_awareness.cpp
)

target_include_directories(igris_system_monitor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(igris_system_monitor PRIVATE
    Shell32
    User32
)

add_executable(igris_system_awareness_tests
    tests/system_awareness_tests.cpp
    src/system/system_awareness.cpp
)

target_include_directories(igris_system_awareness_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(igris_system_awareness_tests PRIVATE
    Shell32
    User32
)

if(MSVC)
    target_compile_options(igris_system_monitor PRIVATE
        /W4
        /permissive-
        /EHsc
    )

    target_compile_options(igris_system_awareness_tests PRIVATE
        /W4
        /permissive-
        /EHsc
    )
else()
    target_compile_options(igris_system_monitor PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    target_compile_options(igris_system_awareness_tests PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME igris_system_awareness_tests
    COMMAND igris_system_awareness_tests
)
# Structured, allow-listed interface for future IGRIS tool calls.
add_library(igris_agent_tools STATIC
    src/agent/tool_dispatcher.cpp
    src/system/system_awareness.cpp
)

target_include_directories(igris_agent_tools PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(igris_agent_tools PUBLIC
    Shell32
    User32
)

add_executable(igris_tool_dispatcher_tests
    tests/tool_dispatcher_tests.cpp
)

target_link_libraries(igris_tool_dispatcher_tests PRIVATE
    igris_agent_tools
)

if(MSVC)
    target_compile_options(igris_agent_tools PRIVATE
        /W4
        /permissive-
        /EHsc
    )

    target_compile_options(igris_tool_dispatcher_tests PRIVATE
        /W4
        /permissive-
        /EHsc
    )
else()
    target_compile_options(igris_agent_tools PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    target_compile_options(igris_tool_dispatcher_tests PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME igris_tool_dispatcher_tests
    COMMAND igris_tool_dispatcher_tests
)
# Response-only SFT dataset and loss tests.
add_executable(igris_sft_dataset_tests
    tests/sft_dataset_tests.cpp
    src/language/sft_dataset.cpp
    src/tokenizer/byte_tokenizer.cpp
)

target_include_directories(igris_sft_dataset_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(igris_sft_dataset_tests PRIVATE
        /W4
        /permissive-
        /EHsc
    )
else()
    target_compile_options(igris_sft_dataset_tests PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME igris_sft_dataset_tests
    COMMAND igris_sft_dataset_tests
)

if(IGRIS_ENABLE_CUDA)
    add_executable(igris_lm_cuda_sft
        src/language/cuda_sft_main.cpp
        src/language/sft_dataset.cpp
        src/language/cuda_transformer.cpp
        ${IGRIS_ENGINE_SOURCES}
    )

    target_include_directories(igris_lm_cuda_sft PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(igris_lm_cuda_sft PRIVATE
        igris_cuda
    )
endif()
add_executable(igris_tool_call_parser_tests
    tests/tool_call_parser_tests.cpp
    src/agent/tool_call_parser.cpp
)

target_include_directories(igris_tool_call_parser_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(igris_tool_call_parser_tests PRIVATE
        /W4
        /permissive-
        /EHsc
    )
else()
    target_compile_options(igris_tool_call_parser_tests PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

add_test(
    NAME igris_tool_call_parser_tests
    COMMAND igris_tool_call_parser_tests
)
add_executable(igris_create_60m_checkpoint
    src/language/create_60m_checkpoint.cpp
    ${IGRIS_ENGINE_SOURCES}
)

target_include_directories(igris_create_60m_checkpoint PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)