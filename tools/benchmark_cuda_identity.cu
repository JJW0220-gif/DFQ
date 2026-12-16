#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

int main() {
    int count = 0;
    cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess || count != 1) {
        std::fprintf(stderr, "Expected one CUDA device: count=%d, error=%s\n",
                     count, cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceProp properties{};
    error = cudaGetDeviceProperties(&properties, 0);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "Cannot query CUDA device: %s\n", cudaGetErrorString(error));
        return 1;
    }
    std::printf("name, uuid, driver_version\n%s, GPU-", properties.name);
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) std::printf("-");
        std::printf("%02x", static_cast<unsigned char>(properties.uuid.bytes[i]));
    }
    std::FILE* version = std::fopen("/proc/driver/nvidia/version", "r");
    if (!version) {
        std::perror("Cannot read NVIDIA kernel driver version");
        return 1;
    }
    char line[512], driver[64];
    if (!std::fgets(line, sizeof(line), version)) {
        std::fprintf(stderr, "Cannot parse NVIDIA kernel driver version\n");
        std::fclose(version);
        return 1;
    }
    const char* architecture = std::strstr(line, "x86_64");
    if (!architecture || std::sscanf(architecture, "x86_64 %63s", driver) != 1) {
        std::fprintf(stderr, "Cannot parse NVIDIA kernel driver version\n");
        std::fclose(version);
        return 1;
    }
    std::fclose(version);
    std::printf(", %s\n", driver);
}
