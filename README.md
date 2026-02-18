# CUDA Batch Image Processing

This project demonstrates GPU-accelerated Sobel edge detection using CUDA.

## Features
- Custom CUDA kernel implementation
- Processes large 2048x2048 image data
- Demonstrates GPU parallel computation

## Build Instructions
nvcc src/main.cu -o edge_detect


## Run
./edge_detect


## Description
This program generates a large synthetic image and performs Sobel edge detection using a CUDA kernel. The computation runs entirely on the GPU.