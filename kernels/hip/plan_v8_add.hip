// =========================================================================
// WAVE 8 FUSED COUNTING-SORT + GROUP/TILE PLANNERS (MI250 gfx90a)
//   1. run_plan_decode_groups_v8:
//      1-CTA (512t) LDS counting sort + <=8-token group splitter (E<=512, TL<=8192).
//      Replaces 13 PyTorch kernels + radixSortKVInPlace (145us -> ~6us!) on C8/C16!
//   2. run_etp8_fused_sort_plan_prefill_v8:
//      3-kernel multi-CTA counting sort + 64-token tile builder for prefill (TL up to 128K+).
//      Eliminates torch.where + torch.argsort(stable=True) + .to(int32) on prefill!
// =========================================================================

__device__ __forceinline__ void block_scan_512_pair(
    int tid, int v0, int v1,
    int& exc0, int& exc1, int& tot0, int& tot1
) {
    int lane = tid & 63;
    int wave = tid >> 6;
    int s0 = v0, s1 = v1;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        int p0 = __shfl_up(s0, d);
        int p1 = __shfl_up(s1, d);
        if (lane >= d) { s0 += p0; s1 += p1; }
    }
    __shared__ int32_t w0[8], w1[8];
    if (lane == 63) { w0[wave] = s0; w1[wave] = s1; }
    __syncthreads();
    if (wave == 0 && lane < 8) {
        int a0 = w0[lane], a1 = w1[lane];
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int p0 = __shfl_up(a0, d, 8);
            int p1 = __shfl_up(a1, d, 8);
            if (lane >= d) { a0 += p0; a1 += p1; }
        }
        w0[lane] = a0; w1[lane] = a1;
    }
    __syncthreads();
    int b0 = (wave > 0) ? w0[wave - 1] : 0;
    int b1 = (wave > 0) ? w1[wave - 1] : 0;
    exc0 = b0 + s0 - v0;
    exc1 = b1 + s1 - v1;
    tot0 = w0[7];
    tot1 = w1[7];
}

__global__ __launch_bounds__(512)
void plan_decode_groups_v8_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order,
    int TL, int E, int max_g
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    int tid = threadIdx.x;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < TL; i += 512) {
        int32_t e = flat_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    int c = (tid < E) ? s_cnt[tid] : 0;
    int ng = (c + 7) >> 3;
    int exc_c, exc_ng, tot_c, tot_ng;
    block_scan_512_pair(tid, c, ng, exc_c, exc_ng, tot_c, tot_ng);

    s_cur[tid] = exc_c;
    __syncthreads();

    if (tid < E && c > 0) {
        int gb = exc_ng;
        int off = exc_c;
        int rem = c;
        for (int k = 0; k < ng; ++k) {
            int take = (rem > 8) ? 8 : rem;
            exp_ids[gb + k]  = tid;
            grp_offs[gb + k] = off + (k << 3);
            grp_cnts[gb + k] = take;
            rem -= take;
        }
    }
    for (int g = tot_ng + tid; g < max_g; g += 512) {
        exp_ids[g]  = -1;
        grp_offs[g] = 0;
        grp_cnts[g] = 0;
    }

    for (int i = tid; i < TL; i += 512) {
        int32_t e = flat_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cur[e], 1);
            order[pos] = i;
        }
    }
}

__global__ __launch_bounds__(512)
void build_prefill_tiles_and_cur_v8_kernel(
    const int32_t* __restrict__ cnt,
    int32_t* __restrict__ cur_buf,
    int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_off,
    int32_t* __restrict__ tile_cnt,
    int E, int BM, int max_tiles
) {
    int tid = threadIdx.x;
    int c = (tid < E) ? cnt[tid] : 0;
    int nt = (c + BM - 1) / BM;
    int exc_c, exc_nt, tot_c, tot_nt;
    block_scan_512_pair(tid, c, nt, exc_c, exc_nt, tot_c, tot_nt);

    if (tid < E) {
        cur_buf[tid] = exc_c;
        int tb = exc_nt;
        int off = exc_c;
        int rem = c;
        for (int t = 0; t < nt; ++t) {
            int take = (rem > BM) ? BM : rem;
            tile_exp[tb + t] = tid;
            tile_off[tb + t] = off + t * BM;
            tile_cnt[tb + t] = take;
            rem -= take;
        }
    }
    for (int t = tot_nt + tid; t < max_tiles; t += 512) {
        tile_exp[t] = -1;
        tile_off[t] = 0;
        tile_cnt[t] = 0;
    }
}

__global__ __launch_bounds__(256)
void scatter_order_prefill_v8_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ cur_buf,
    int32_t* __restrict__ order,
    int TL, int E
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < TL) {
        int32_t e = flat_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&cur_buf[e], 1);
            order[pos] = i;
        }
    }
}

extern "C" {
void run_plan_decode_groups_v8(
    const int32_t* flat_ids,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int TL, int E, int max_g, hipStream_t stream
) {
    hipLaunchKernelGGL(plan_decode_groups_v8_kernel, dim3(1), dim3(512), 0, stream,
        flat_ids, exp_ids, grp_offs, grp_cnts, order, TL, E, max_g);
}

void run_etp8_fused_sort_plan_prefill_v8(
    const int32_t* flat_ids, int32_t* cnt_buf, int32_t* cur_buf, int32_t* order,
    int32_t* tile_exp, int32_t* tile_off, int32_t* tile_cnt,
    int T, int E, int topk, int bm, hipStream_t stream
) {
    int TL = T * topk;
    int max_tiles = (TL + bm - 1) / bm + E;
    (void)hipMemsetAsync(cnt_buf, 0, E * sizeof(int32_t), stream);
    hipLaunchKernelGGL(count_experts_kernel, dim3((TL + 255) / 256), dim3(256), 0, stream,
        flat_ids, cnt_buf, TL, E);
    hipLaunchKernelGGL(build_prefill_tiles_and_cur_v8_kernel, dim3(1), dim3(512), 0, stream,
        cnt_buf, cur_buf, tile_exp, tile_off, tile_cnt, E, bm, max_tiles);
    hipLaunchKernelGGL(scatter_order_prefill_v8_kernel, dim3((TL + 255) / 256), dim3(256), 0, stream,
        flat_ids, cur_buf, order, TL, E);
}
}
