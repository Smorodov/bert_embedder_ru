cmake_minimum_required(VERSION 3.20)
project(bert_minimal CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Force 64-bit on Windows/MinGW
if(MINGW)
    add_compile_options(-m64)
    add_link_options(-m64)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -m64")
endif()

# FetchContent for ggml (latest version)
include(FetchContent)

FetchContent_Declare(
    ggml
    GIT_REPOSITORY https://github.com/ggerganov/ggml.git
    GIT_TAG master
)

FetchContent_MakeAvailable(ggml)

# Windows specific
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    if(MINGW)
        target_link_options(ggml PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
endif()

# ============================================
# Основная библиотека bert_minimal
# ============================================
add_library(bert_minimal STATIC
    src/bert_minimal.cpp
)

target_include_directories(bert_minimal PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ggml_SOURCE_DIR}/include 
    ${ggml_SOURCE_DIR}/src
)

target_link_libraries(bert_minimal PRIVATE ggml)

if(WIN32 AND MINGW)
    target_link_libraries(bert_minimal PRIVATE -lws2_32 -lwinmm)
endif()

# ============================================
# Тестовые программы
# ============================================

# 1. Базовый тест загрузки модели
add_executable(test_load
    tests/test_load.cpp
)
target_include_directories(test_load PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_load PRIVATE bert_minimal)

# 2. Тест эмбеддинга предложения
add_executable(test_sentence_embeddings
    tests/test_sentence_embeddings.cpp
)
target_include_directories(test_sentence_embeddings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_sentence_embeddings PRIVATE bert_minimal)

# 3. Тест эмбеддингов токенов
add_executable(test_token_embeddings
    tests/test_token_embeddings.cpp
)
target_include_directories(test_token_embeddings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_token_embeddings PRIVATE bert_minimal)

# 4. Тест различения омонимов
add_executable(test_word_disambiguation
    tests/test_word_disambiguation.cpp
)
target_include_directories(test_word_disambiguation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_word_disambiguation PRIVATE bert_minimal)

# 5. Тест для русского языка
add_executable(test_russian
    tests/test_russian.cpp
)
target_include_directories(test_russian PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_russian PRIVATE bert_minimal)

# 6. Простая демо-программа
add_executable(bert_demo
    src/main.cpp
)
target_include_directories(bert_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(bert_demo PRIVATE bert_minimal)

message(STATUS "Build configured. Available targets:")
message(STATUS "  test_load                 - test model loading")
message(STATUS "  test_sentence_embeddings  - sentence embeddings & cosine similarity")
message(STATUS "  test_token_embeddings     - token-level embeddings for homonyms")
message(STATUS "  test_word_disambiguation  - disambiguate words in different contexts")
message(STATUS "  test_russian              - comprehensive Russian language tests")
message(STATUS "  bert_demo                 - simple demonstration program")