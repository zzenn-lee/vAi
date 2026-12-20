cmake_minimum_required(VERSION 3.20)

project(test-vlaadapter-compare)

# test-vlaadapter-compare — self-test of compare.h, the check against the PyTorch dump
add_executable(${PROJECT_NAME}
    test-compare.cpp
)

# test-vlaadapter-llm — the language model against the reference dump's hidden states (A4)
add_executable(test-vlaadapter-llm
    test-llm.cpp
)
