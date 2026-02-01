/*main.cu
  Финальный проект: параллельная L2-нормализация набора векторов
  Реализации: CPU (последовательно), CPU (OpenMP), GPU (CUDA)*/

/*используются для управления памятью на GPU, запуска CUDA-ядер, синхронизации и измерения времени*/
#include <cuda_runtime.h>

/*используется для параллельной реализации на CPU*/
#include <omp.h>

/*min/max применяются при выборе лучшего времени и расчёте ошибок*/
#include <algorithm>

/*Математические функции: sqrt, fabs используются при вычислении L2-нормы и ошибок*/
#include <cmath>

/*Стандартный ввод-вывод C (подключён для совместимости)*/
#include <cstdio>

/*Стандартные функции C:
atoi/atof-разбор аргументов командной строки,
exit-аварийное завершение программы*/
#include <cstdlib>

/*strcmp используется при разборе аргументов командной строки*/
#include <cstring>

/*используется для вывода информации и результатов в консоль*/
#include <iostream>

/*используется для инициализации входных данных*/
#include <random>

/*используется для хранения входных данных и результатов на CPU*/
#include <vector>

/*используется для замера времени CPU-версий*/
#include <chrono>


/*Макрос для проверки ошибок CUDA API (cudaMalloc/cudaMemcpy/другие)
  Если произошла ошибка то печатаем сообщение и завершаем программу*/
#define CUDA_CHECK(call) do {                                  \
  cudaError_t err = (call);                                    \
  if (err != cudaSuccess) {                                    \
    std::cerr << "CUDA error: " << cudaGetErrorString(err)     \
              << " at " << __FILE__ << ":" << __LINE__ << "\n";\
    std::exit(1);                                              \
  }                                                            \
} while(0)

/*Макрос для проверки ошибок запуска CUDA-ядра (kernel launch)*/
#define CUDA_KERNEL_CHECK() do {                               \
  cudaError_t err = cudaGetLastError();                        \
  if (err != cudaSuccess) {                                    \
    std::cerr << "Kernel launch error: "                       \
              << cudaGetErrorString(err)                       \
              << " at " << __FILE__ << ":" << __LINE__ << "\n";\
    std::exit(1);                                              \
  }                                                            \
} while(0)

/*Функция для измерения времени на CPU (миллисекунды). Используем high_resolution_clock*/
static inline double now_ms() {
  using clock = std::chrono::high_resolution_clock;
  return std::chrono::duration<double, std::milli>(
           clock::now().time_since_epoch()).count();
}

/*CPU: последовательная версия
Для каждого вектора i:
1) считаем sumsq = sum(x[i,j]^2) по j
2) inv = 1/sqrt(sumsq + eps)
3) нормализуем: y[i,j] = x[i,j] * inv*/
void l2norm_cpu_seq(const float* x, float* y, int N, int D, float eps) {
  for (int i = 0; i < N; ++i) {
    /*Сумму квадратов считаем в double для меньшей накопленной ошибки*/
    double sumsq = 0.0;

    /*Указатель на начало i-го вектора (строки матрицы)*/
    const float* xi = x + (size_t)i * D;

    /*Этап reduction: находим сумму квадратов элементов вектора*/
    for (int j = 0; j < D; ++j) {
      double v = (double)xi[j];
      sumsq += v * v;
    }

    /*inv = 1/||x||_2, eps предотвращает деление на ноль*/
    float inv = 1.0f / std::sqrt((float)sumsq + eps);

    /*Этап map: умножаем каждый элемент на inv*/
    float* yi = y + (size_t)i * D;
    for (int j = 0; j < D; ++j) {
      yi[j] = xi[j] * inv;
    }
  }
}

/*CPU: параллельная версия OpenMP
Распараллеливаем внешний цикл по векторам i.
Векторы независимы -> гонок данных нет:
каждый поток пишет только свою строку y[i,*].*/
void l2norm_cpu_omp(const float* x, float* y, int N, int D, float eps, int threads) {
  /*Устанавливаем количество потоков OpenMP*/
  omp_set_num_threads(threads);

  /*parallel for: разные i выполняются на разных потоках*/
  #pragma omp parallel for
  for (int i = 0; i < N; ++i) {
    double sumsq = 0.0;
    const float* xi = x + (size_t)i * D;

    /*reduction по j внутри одного потока*/
    for (int j = 0; j < D; ++j) {
      double v = (double)xi[j];
      sumsq += v * v;
    }

    float inv = 1.0f / std::sqrt((float)sumsq + eps);
    float* yi = y + (size_t)i * D;

    /*map: нормализация элементов*/
    for (int j = 0; j < D; ++j) {
      yi[j] = xi[j] * inv;
    }
  }
}

/*CUDA: 2 ядра (reduction+map)*/

/*CUDA-ядро 1 (Reduction): 
Для каждого вектора i вычисляем обратную норму:
inv_norm[i] = rsqrt(sum(x[i,j]^2) + eps)
Идея распараллеливания:
один CUDA-блок (blockIdx.x) отвечает за один вектор i
потоки внутри блока (threadIdx.x) обрабатывают элементы j с шагом blockDim.x
затем делаем редукцию суммы в shared memory (дерево редукции)*/
__global__ void k_inv_norm(const float* __restrict__ x,
                           float* __restrict__ inv_norm,
                           int N, int D, float eps) {
  /*Номер вектора (строки матрицы), который обрабатывает данный блок*/
  int i = blockIdx.x;

  /*Локальный индекс потока внутри блока*/
  int tid = threadIdx.x;

  /*Разделяемая память для частичных сумм: по одному элементу на поток*/
  extern __shared__ float sdata[];

  /*Локальная частичная сумма квадратов (для данного потока)*/
  float sum = 0.0f;

  if (i < N) {
    /*Указатель на начало i-го вектора*/
    const float* xi = x + (size_t)i * D;

    /*Каждый поток суммирует элементы j = tid, tid+blockDim, ...*/
    for (int j = tid; j < D; j += blockDim.x) {
      float v = xi[j];
      sum += v * v;
    }
  }

  /*Записываем частичную сумму в разделяемую память*/
  sdata[tid] = sum;
  __syncthreads();

  /*Дерево редукции: суммируем sdata[0..blockDim-1] в sdata[0]
  После цикла sdata[0] = сумма квадратов всех элементов вектора*/
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  /*Поток tid=0 записывает итоговую обратную норму для данного вектора*/
  if (tid == 0 && i < N) {
    /* rsqrtf быстрее sqrtf + деление: 1/sqrt(x) */
    inv_norm[i] = rsqrtf(sdata[0] + eps);
  }
}

/*CUDA-ядро 2 (Map): Нормализуем все элементы массива (матрицы) в одномерной сетке:
   idx = blockIdx.x*blockDim.x+threadIdx.x
   i = idx/D  (номер вектора)
   y[idx] = x[idx]*inv_norm[i]
один поток обрабатывает один элемент
используем flatten (N*D элементов), чтобы не упираться в gridDim.y*/
__global__ void k_normalize_1d(const float* __restrict__ x,
                               const float* __restrict__ inv_norm,
                               float* __restrict__ y,
                               int N, int D) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * D;

  /*Проверка границы: лишние потоки ничего не делают*/
  if (idx < total) {
    int i = idx / D;
    y[idx] = x[idx] * inv_norm[i];
  }
}

/*Проверка корректности*/

/*Возвращает максимальное отклонение нормы от 1: max_i | ||y_i||_2 - 1 |*/
float max_norm_error(const float* y, int N, int D) {
  float max_err = 0.0f;
  for (int i = 0; i < N; ++i) {
    double sumsq = 0.0;
    const float* yi = y + (size_t)i * D;

    /*Считаем норму результата для каждого вектора*/
    for (int j = 0; j < D; ++j) {
      double v = (double)yi[j];
      sumsq += v * v;
    }

    float nrm = (float)std::sqrt(sumsq);
    max_err = std::max(max_err, std::fabs(nrm - 1.0f));
  }
  return max_err;
}

/*Максимальная поэлементная разность двух массивов: max_k |a[k] - b[k]|*/
float max_abs_diff(const float* a, const float* b, int n) {
  float m = 0.0f;
  for (int i = 0; i < n; ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

/*main
1) Парсим параметры командной строки
2) Генерируем входные данные
3) Запускаем CPU seq, CPU OpenMP, GPU CUDA и измеряем время
4) Проверяем корректность (нормы ~ 1, сравнение с CPU)*/
int main(int argc, char** argv) {
  int N = 65536;
  int D = 256;
  int runs = 10;
  int threads = 4;
  float eps = 1e-8f;

  /*Простейший парсинг аргументов:--N, --D, --runs, --threads, --eps*/
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--N") && i + 1 < argc) N = std::atoi(argv[++i]);
    else if (!strcmp(argv[i], "--D") && i + 1 < argc) D = std::atoi(argv[++i]);
    else if (!strcmp(argv[i], "--runs") && i + 1 < argc) runs = std::atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
    else if (!strcmp(argv[i], "--eps") && i + 1 < argc) eps = std::atof(argv[++i]);
  }

  std::cout << "N=" << N << " D=" << D << " runs=" << runs
            << " omp_threads=" << threads << " eps=" << eps << "\n";

  /*Выделяем память на CPU под вход и результаты*/
  size_t bytes = (size_t)N * D * sizeof(float);
  std::vector<float> x((size_t)N * D);
  std::vector<float> y_seq((size_t)N * D);
  std::vector<float> y_omp((size_t)N * D);
  std::vector<float> y_gpu((size_t)N * D);

  /*Генерируем случайные данные (равномерно в [-1, 1])*/
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& v : x) v = dist(rng);

  /*Измеряем CPU seq (берём лучшее время из runs запусков)*/
  double best_seq = 1e100;
  for (int r = 0; r < runs; ++r) {
    double t0 = now_ms();
    l2norm_cpu_seq(x.data(), y_seq.data(), N, D, eps);
    double t1t = now_ms();
    best_seq = std::min(best_seq, t1t - t0);
  }
  float err_norm_seq = max_norm_error(y_seq.data(), N, D);

  /*Измеряем CPU OpenMP (берём лучшее время из runs запусков)*/
  double best_omp = 1e100;
  for (int r = 0; r < runs; ++r) {
    double t0 = now_ms();
    l2norm_cpu_omp(x.data(), y_omp.data(), N, D, eps, threads);
    double t1t = now_ms();
    best_omp = std::min(best_omp, t1t - t0);
  }
  float err_norm_omp = max_norm_error(y_omp.data(), N, D);
  float diff_omp = max_abs_diff(y_seq.data(), y_omp.data(), (int)x.size());

  /*Выделяем память на GPU*/
  float *d_x = nullptr, *d_y = nullptr, *d_inv = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));
  CUDA_CHECK(cudaMalloc(&d_inv, (size_t)N * sizeof(float)));

  /*Копируем вход на GPU*/
  CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));

  /*Настройка запуска ядра 1:
b1 = N блоков (1 блок на 1 вектор)
t1 = 256 потоков в блоке
shared memory = t1 * sizeof(float)*/
  int t1 = 256;
  int b1 = N;
  size_t shmem = (size_t)t1 * sizeof(float);

  /*Настройка запуска ядра 2:
total = N*D элементов
каждый поток обрабатывает один элемент*/
  int total = N * D;
  int block = 256;
  int grid = (total + block - 1) / block;

  /*Прогрев GPU: помогает исключить накладные расходы первого запуска
и заранее поймать возможные ошибки запуска ядра*/
  k_inv_norm<<<b1, t1, shmem>>>(d_x, d_inv, N, D, eps);
  CUDA_KERNEL_CHECK();
  k_normalize_1d<<<grid, block>>>(d_x, d_inv, d_y, N, D);
  CUDA_KERNEL_CHECK();
  CUDA_CHECK(cudaDeviceSynchronize());

  /*Создаём CUDA events для измерения времени (kernel-only)*/
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  /*Измеряем GPU время выполнения двух ядер (kernel-only)*/
  float best_gpu_ms = 1e30f;
  for (int r = 0; r < runs; ++r) {
    CUDA_CHECK(cudaEventRecord(start));

    k_inv_norm<<<b1, t1, shmem>>>(d_x, d_inv, N, D, eps);
    CUDA_KERNEL_CHECK();
    k_normalize_1d<<<grid, block>>>(d_x, d_inv, d_y, N, D);
    CUDA_KERNEL_CHECK();

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    best_gpu_ms = std::min(best_gpu_ms, ms);
  }

  /*Копируем результат с GPU на CPU*/
  CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y, bytes, cudaMemcpyDeviceToHost));

  /*Проверяем корректность GPU результата:
нормы должны быть близки к 1
значения должны быть близки к CPU seq*/
  float err_norm_gpu = max_norm_error(y_gpu.data(), N, D);
  float diff_gpu = max_abs_diff(y_seq.data(), y_gpu.data(), (int)x.size());

  /*Выводим результаты времени*/
  std::cout << "\n=== Timings (best of " << runs << ") ===\n";
  std::cout << "CPU seq:   " << best_seq << " ms\n";
  std::cout << "CPU OMP:   " << best_omp << " ms  (speedup vs seq: "
            << (best_seq / best_omp) << "x)\n";
  std::cout << "GPU CUDA:  " << best_gpu_ms << " ms (kernel-only, speedup vs seq: "
            << (best_seq / best_gpu_ms) << "x)\n";

  /*Выводим результаты проверки корректности*/
  std::cout << "\n=== Correctness ===\n";
  std::cout << "max |norm(seq)-1| = " << err_norm_seq << "\n";
  std::cout << "max |norm(omp)-1| = " << err_norm_omp
            << " ; max |seq-omp| = " << diff_omp << "\n";
  std::cout << "max |norm(gpu)-1| = " << err_norm_gpu
            << " ; max |seq-gpu| = " << diff_gpu << "\n";

  /*Освобождаем ресурсы GPU*/
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_inv));

  return 0;
}
