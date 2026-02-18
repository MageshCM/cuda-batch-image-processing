#include <iostream>
#include <cuda_runtime.h>

__global__ void sobelKernel(unsigned char* input, unsigned char* output, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1)
    {
        int idx = y * width + x;

        int gx = -input[(y-1)*width + (x-1)] - 2*input[y*width + (x-1)] - input[(y+1)*width + (x-1)]
                 + input[(y-1)*width + (x+1)] + 2*input[y*width + (x+1)] + input[(y+1)*width + (x+1)];

        int gy = -input[(y-1)*width + (x-1)] - 2*input[(y-1)*width + x] - input[(y-1)*width + (x+1)]
                 + input[(y+1)*width + (x-1)] + 2*input[(y+1)*width + x] + input[(y+1)*width + (x+1)];

        int magnitude = min(255, abs(gx) + abs(gy));
        output[idx] = magnitude;
    }
}

int main()
{
    int width = 2048;
    int height = 2048;
    int size = width * height;

    unsigned char *h_input = new unsigned char[size];
    unsigned char *h_output = new unsigned char[size];

    for (int i = 0; i < size; i++)
        h_input[i] = rand() % 256;

    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, size);

    cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);

    dim3 block(16,16);
    dim3 grid((width+15)/16, (height+15)/16);

    sobelKernel<<<grid, block>>>(d_input, d_output, width, height);

    cudaMemcpy(h_output, d_output, size, cudaMemcpyDeviceToHost);

    std::cout << "Processed 2048x2048 image on GPU." << std::endl;

    cudaFree(d_input);
    cudaFree(d_output);

    delete[] h_input;
    delete[] h_output;

    return 0;
}
