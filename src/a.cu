#include <cstdlib>
#include <iostream>
#include <cassert>
#include <cuda_runtime.h>

constexpr int N = 1LL << 30;

__global__ void add(float *A, float *B, float *C, int n) {
  int i = blockIdx.x * (int)blockDim.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}

int main() {
  float *h_A = (float *) calloc(N, sizeof(float));
  float *h_B = (float *) calloc(N, sizeof(float));
  float *h_C = (float *) calloc(N, sizeof(float));

  for (int i = 0; i < N; ++i) {
    h_A[i] = 2.0f;
    h_B[i] = 1.0f;
  }

  float *d_A, *d_B, *d_C;
  cudaMalloc((void **) &d_A, N * sizeof(float));
  cudaMalloc((void **) &d_B, N * sizeof(float));
  cudaMalloc((void **) &d_C, N * sizeof(float));

  cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, N * sizeof(float), cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  clock_t start = clock();
  std::cout << "Launching kernel with " << blocksPerGrid << " blocks and " << threadsPerBlock << " threads per block." << std::endl;
  add<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
  cudaDeviceSynchronize();
  clock_t end = clock();

  std::cout << "Time taken: " << static_cast<double>(end - start) / CLOCKS_PER_SEC << " seconds" << std::endl;

  start = clock();
  for (int i = 0; i < N; ++i) {
    h_C[i] = h_A[i] + h_B[i];
  }
  end = clock();
  std::cout << "CPU Time taken: " << static_cast<double>(end - start) / CLOCKS_PER_SEC << " seconds" << std::endl;

  cudaMemcpy(h_C, d_C, N * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < N; ++i) {
    assert((h_C[i] == 3.0f) && "Error: h_C[i] should be 3.0f");
  }

  std::cout << "Success!" << std::endl;

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
  free(h_A);
  free(h_B);
  free(h_C);

  return 0;
}