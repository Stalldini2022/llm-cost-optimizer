# llama-batched-bench: Llama 3.1 8B Q4_K_M on Radeon 8060S (Vulkan)

Command:

    llama-batched-bench -m Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf -ngl 99 --load-mode none -c 16384 -npp 128 -ntg 128 -npl 1,2,3,4,5,6,8,12,16,24,32

llama_batched_bench: n_kv_max = 16384, n_batch = 2048, n_ubatch = 512, flash_attn = -1, is_pp_shared = 0, is_tg_separate = 0, n_gpu_layers = 99, n_threads = 8, n_threads_batch = 8

|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   128 |    128 |    1 |    256 |    0.871 |   146.91 |    2.726 |    46.95 |    3.597 |    71.16 |
|   128 |    128 |    2 |    512 |    0.342 |   749.40 |    2.801 |    91.40 |    3.142 |   162.93 |
|   128 |    128 |    3 |    768 |    0.621 |   618.53 |    3.030 |   126.75 |    3.650 |   210.39 |
|   128 |    128 |    4 |   1024 |    0.749 |   683.35 |    3.142 |   162.93 |    3.892 |   263.12 |
|   128 |    128 |    5 |   1280 |    1.181 |   541.71 |    4.643 |   137.86 |    5.824 |   219.78 |
|   128 |    128 |    6 |   1536 |    1.340 |   573.10 |    5.044 |   152.25 |    6.384 |   240.59 |
|   128 |    128 |    8 |   2048 |    1.668 |   613.81 |    6.162 |   166.17 |    7.831 |   261.54 |
|   128 |    128 |   12 |   3072 |    1.894 |   810.88 |    9.982 |   153.87 |   11.877 |   258.66 |
|   128 |    128 |   16 |   4096 |    2.201 |   930.64 |   10.313 |   198.58 |   12.514 |   327.32 |
|   128 |    128 |   24 |   6144 |    3.315 |   926.69 |   10.901 |   281.80 |   14.217 |   432.17 |
|   128 |    128 |   32 |   8192 |    4.379 |   935.40 |   11.472 |   357.05 |   15.851 |   516.83 |

S_TG = total generation tokens/s across the batch. The batch-1 prefill (147 tok/s) includes warm-up.

## Same test with the integer matrix-vector shader turned off

Command (same model and settings, `GGML_VK_DISABLE_MMVQ=1` set first):

    llama-batched-bench -m Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf -ngl 99 --load-mode none -c 16384 -npp 128 -ntg 128 -npl 4,5,6,8

|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   128 |    128 |    4 |   1024 |    0.592 |   864.48 |    8.839 |    57.92 |    9.431 |   108.57 |
|   128 |    128 |    5 |   1280 |    1.446 |   442.73 |   10.881 |    58.82 |   12.326 |   103.84 |
|   128 |    128 |    6 |   1536 |    1.416 |   542.20 |   12.495 |    61.46 |   13.912 |   110.41 |
|   128 |    128 |    8 |   2048 |    1.820 |   562.56 |   15.435 |    66.34 |   17.255 |   118.69 |

Step time (T_TG / 128) with MMVQ on vs. off:

| Users | MMVQ on | MMVQ off |
| --- | --- | --- |
| 4 | 24.5 ms | 69.1 ms |
| 5 | 36.3 ms | 85.0 ms |
| 6 | 39.4 ms | 97.6 ms |
| 8 | 48.1 ms | 120.6 ms |

With MMVQ off there is no jump at 5, only a steady climb, but every batch size is much slower. The cliff therefore sits
in the MMVQ path's 5-8-sequence shaders. Single run; the cause inside those shaders is not yet profiled.
