"""Wave 12 Adaptive Sliding-K Speculative Decoding Controller & Multi-K Ladder.

Upgrades over Wave 6:
  1. Recalibrated hardware cost curves T_round(B, K) from live Wave 10/11B silicon:
     - Fixes stale Wave 6 B8 table (was K=7: 56.69 ms -> actual W10: 27.89 ms, 2.03x!),
       which previously trapped B8 coding at K=3! (+8% to +18% on B8 coding!)
     - Fixes non-monotonic B4 table (was K=2: 22.56 > K=3: 19.72!) and updates B16
       to live Wave 10 silicon (K=7: 61.51 ms vs 68.43 ms).
  2. Context-length-aware cost term using `requests[req_id].num_computed_tokens`:
     - At short context (<32K), delta_ctx = 0.0 (zero change to short-context tuning).
     - At long context (128K..1M), incorporates fixed per-round 1M decode indexer cost
       (`ctx_fixed_ms_per_1m`) + marginal per-K Shared-K cost (`ctx_slope_ms_per_1m_k`),
       automatically amortizing long-context indexer latency across optimal K!
     - All parameters remain hot-reloadable via `VLLM_DSV41_SLIDING_K_CFG` JSON.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

# Default K rungs captured per batch size bucket.
# Max tokens across ALL graphs: max(16*8, 2*12, 1*16) = 128!
DEFAULT_K_LADDER_B1 = (2, 3, 5, 7, 10)
DEFAULT_K_LADDER_B2 = (2, 3, 5, 7)
DEFAULT_K_LADDER_B4P = (2, 3, 5, 7)

# Wave 12 recalibrated silicon-measured decode round-time cost tables T_round(B_bucket, K) in ms.
# Measured on 4x AMD Instinct MI250 (8x gfx90a) under strict 400 W/card PPT cap (Wave 10/11B).
DEFAULT_COST_MS_B1: dict[int, float] = {
    2: 12.85,
    3: 13.61,
    5: 15.05,
    6: 15.60,
    7: 16.15,
    8: 16.70,
    9: 17.27,
    10: 17.85,
    11: 18.21,
    13: 19.30,
    15: 19.90,
}
DEFAULT_COST_MS_B2: dict[int, float] = {
    2: 14.10,
    3: 15.20,
    5: 17.60,
    7: 19.85,
    9: 24.50,
    11: 29.20,
}
DEFAULT_COST_MS_B4: dict[int, float] = {
    2: 17.40,
    3: 18.80,
    5: 21.70,
    7: 24.60,
}
# Wave 10 actual B8 K=7 = 27.89 ms (was stale Wave 6 56.69 ms -> 2.03x overstated!)
# Base ~20.5 ms (unique MoE experts + 86 AR seams) + ~1.48 ms/K marginal verify/draft cost.
DEFAULT_COST_MS_B8: dict[int, float] = {
    2: 20.50,
    3: 22.00,
    5: 24.95,
    7: 27.89,
}
# Wave 10/12 calibrated B16 curve: real K=7 = 61.51 ms with steep ~4.7 ms/K slope
# so mixed C=16 selects optimal K=3/5 (~1,400+ tok/s) instead of stalling at K=7!
DEFAULT_COST_MS_B16: dict[int, float] = {
    2: 38.00,
    3: 43.20,
    5: 52.40,
    7: 61.51,
}


def sliding_k_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_SLIDING_K", "0") == "1"


def _parse_rungs_env(env_key: str, default: tuple[int, ...], max_spec: int) -> tuple[int, ...]:
    raw = os.environ.get(env_key)
    if raw:
        vals = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
        rungs = tuple(k for k in vals if 1 <= k <= max_spec)
        if rungs:
            return rungs
    rungs = tuple(k for k in default if 1 <= k <= max_spec)
    return rungs if rungs else (max_spec,)


def get_k_ladders(max_spec: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    b1 = _parse_rungs_env("VLLM_DSV41_SLIDING_K_B1", DEFAULT_K_LADDER_B1, max_spec)
    b2 = _parse_rungs_env("VLLM_DSV41_SLIDING_K_B2", DEFAULT_K_LADDER_B2, max_spec)
    b4p = _parse_rungs_env("VLLM_DSV41_SLIDING_K_B4P", DEFAULT_K_LADDER_B4P, max_spec)
    return b1, b2, b4p


def get_draft_decode_query_lens(max_spec: int, max_num_seqs: int) -> dict[int, int]:
    """Map each draft K rung to the maximum request count captured for that K."""
    b1, b2, b4p = get_k_ladders(max_spec)
    qlens: dict[int, int] = {}
    for k in b1:
        qlens[k] = max(qlens.get(k, 0), 1)
    for k in b2:
        qlens[k] = max(qlens.get(k, 0), min(2, max_num_seqs))
    for k in b4p:
        qlens[k] = max(qlens.get(k, 0), max_num_seqs)
    return dict(sorted(qlens.items()))


def get_target_decode_query_lens(max_spec: int, max_num_seqs: int) -> dict[int, int]:
    """Map each target verify query length q = 1 + K to max request count captured."""
    draft_qlens = get_draft_decode_query_lens(max_spec, max_num_seqs)
    return {k + 1: max_reqs for k, max_reqs in draft_qlens.items()}


@dataclass
class _ReqState:
    s_succ: float = 0.0
    s_fail: float = 0.0
    last_k: int = 0
    last_acc: int = 0
    streak_full: int = 0
    steps: int = 0


class SlidingKController:
    """Zero-sync context-aware adaptive sliding-K controller for DSpark speculative decoding."""

    def __init__(self, max_spec: int, max_num_seqs: int) -> None:
        self.max_spec = int(max_spec)
        self.max_num_seqs = int(max_num_seqs)
        self.rungs_b1, self.rungs_b2, self.rungs_b4p = get_k_ladders(self.max_spec)
        self.all_rungs = tuple(sorted(set(self.rungs_b1) | set(self.rungs_b2) | set(self.rungs_b4p)))

        # Adaptive policy parameters (tunable live via cfg file)
        self.mode: str = os.environ.get("VLLM_DSV41_SLIDING_K_MODE", "adaptive")
        self.fixed_k: int = min(int(os.environ.get("VLLM_DSV41_SLIDING_K_FIXED", "7")), self.max_spec)
        self.gamma: float = float(os.environ.get("VLLM_DSV41_SLIDING_K_GAMMA", "0.78"))
        self.pos_decay: float = float(os.environ.get("VLLM_DSV41_SLIDING_K_DECAY", "0.985"))
        self.p_init: float = float(os.environ.get("VLLM_DSV41_SLIDING_K_PINIT", "0.85"))
        self.eps_fail_1: float = float(os.environ.get("VLLM_DSV41_SLIDING_K_EPS1", "0.55"))
        self.eps_fail_2: float = float(os.environ.get("VLLM_DSV41_SLIDING_K_EPS2", "0.10"))
        self.streak_boost: float = float(os.environ.get("VLLM_DSV41_SLIDING_K_BOOST", "0.02"))

        # Wave 12 long-context decode indexer cost model (ms per 1M computed tokens).
        # With W12 TP8 K-sharding active, fixed 1M indexer cost is ~0.9 ms + ~0.12 ms/K;
        # without TP8 K-sharding (W11B), set ~2.6 ms + ~0.22 ms/K.
        _tp8_dec = os.environ.get("VLLM_DSV41_TP8_DEC_IDX", "auto") != "0"
        _def_ctx_fixed = "1.0" if _tp8_dec else "2.6"
        _def_ctx_slope = "0.12" if _tp8_dec else "0.22"
        self.ctx_threshold: int = int(os.environ.get("VLLM_DSV41_SLIDING_K_CTX_THRESH", "32768"))
        self.ctx_fixed_ms_per_1m: float = float(
            os.environ.get("VLLM_DSV41_SLIDING_K_CTX_FIXED_MS", _def_ctx_fixed)
        )
        self.ctx_slope_ms_per_1m_k: float = float(
            os.environ.get("VLLM_DSV41_SLIDING_K_CTX_SLOPE_MS", _def_ctx_slope)
        )

        self.active_rungs_b1: tuple[int, ...] | None = None
        self.active_rungs_b2: tuple[int, ...] | None = None
        self.active_rungs_b4p: tuple[int, ...] | None = None
        self.p_min: float = 0.05
        self.p_max: float = 0.992

        self.cost_b1 = dict(DEFAULT_COST_MS_B1)
        self.cost_b2 = dict(DEFAULT_COST_MS_B2)
        self.cost_b4 = dict(DEFAULT_COST_MS_B4)
        self.cost_b8 = dict(DEFAULT_COST_MS_B8)
        self.cost_b16 = dict(DEFAULT_COST_MS_B16)

        self._req_states: dict[str, _ReqState] = {}
        self._k_hist: dict[int, int] = {}
        self._step_count: int = 0

        self._cfg_path = os.environ.get("VLLM_DSV41_SLIDING_K_CFG", "")
        self._stats_path = os.environ.get("VLLM_DSV41_SLIDING_K_STATS", "")
        self._cfg_mtime: float = -1.0
        self._last_cfg_check: float = 0.0
        self._maybe_reload_cfg(force=True)

        logger.info(
            "Wave 12 Sliding-K active: mode=%s max_spec=%d rungs(B1=%s, B2=%s, B4+=%s) "
            "gamma=%.2f pos_decay=%.3f ctx_1m=(%.2f+%.2f*K ms) cfg=%s",
            self.mode, self.max_spec, self.rungs_b1, self.rungs_b2, self.rungs_b4p,
            self.gamma, self.pos_decay, self.ctx_fixed_ms_per_1m, self.ctx_slope_ms_per_1m_k,
            self._cfg_path or "<default>",
        )

    def _maybe_reload_cfg(self, force: bool = False) -> None:
        if not self._cfg_path:
            return
        now = time.monotonic()
        if not force and (now - self._last_cfg_check) < 0.25:
            return
        self._last_cfg_check = now
        try:
            st = os.stat(self._cfg_path)
        except OSError:
            return
        if st.st_mtime == self._cfg_mtime:
            return
        try:
            with open(self._cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:
            logger.warning("Sliding-K failed to parse %s: %s", self._cfg_path, e)
            return
        self._cfg_mtime = st.st_mtime
        if "mode" in cfg:
            self.mode = str(cfg["mode"])
        if "fixed_k" in cfg:
            self.fixed_k = int(cfg["fixed_k"])
        if "gamma" in cfg:
            self.gamma = float(cfg["gamma"])
        if "pos_decay" in cfg:
            self.pos_decay = float(cfg["pos_decay"])
        if "p_init" in cfg:
            self.p_init = float(cfg["p_init"])
        if "eps_fail_1" in cfg:
            self.eps_fail_1 = float(cfg["eps_fail_1"])
        if "eps_fail_2" in cfg:
            self.eps_fail_2 = float(cfg["eps_fail_2"])
        if "streak_boost" in cfg:
            self.streak_boost = float(cfg["streak_boost"])
        if "ctx_threshold" in cfg:
            self.ctx_threshold = int(cfg["ctx_threshold"])
        if "ctx_fixed_ms_per_1m" in cfg:
            self.ctx_fixed_ms_per_1m = float(cfg["ctx_fixed_ms_per_1m"])
        if "ctx_slope_ms_per_1m_k" in cfg:
            self.ctx_slope_ms_per_1m_k = float(cfg["ctx_slope_ms_per_1m_k"])
        for key, attr, cap_rungs in (
            ("rungs_b1", "active_rungs_b1", self.rungs_b1),
            ("rungs_b2", "active_rungs_b2", self.rungs_b2),
            ("rungs_b4p", "active_rungs_b4p", self.rungs_b4p),
        ):
            if key in cfg:
                if cfg[key] is None:
                    setattr(self, attr, None)
                else:
                    allowed = set(cap_rungs)
                    vals = tuple(sorted({int(x) for x in cfg[key] if int(x) in allowed}))
                    setattr(self, attr, vals if vals else None)
        for key, attr in (
            ("cost_b1", "cost_b1"),
            ("cost_b2", "cost_b2"),
            ("cost_b4", "cost_b4"),
            ("cost_b8", "cost_b8"),
            ("cost_b16", "cost_b16"),
        ):
            if key in cfg and isinstance(cfg[key], dict):
                setattr(self, attr, {int(k): float(v) for k, v in cfg[key].items()})
        if cfg.get("reset_stats", True):
            self._k_hist.clear()
            self._req_states.clear()
        logger.info(
            "Sliding-K reloaded cfg (%s): mode=%s fixed_k=%d gamma=%.2f pos_decay=%.3f",
            self._cfg_path, self.mode, self.fixed_k, self.gamma, self.pos_decay,
        )

    def _dump_stats(self) -> None:
        if not self._stats_path:
            return
        try:
            tmp = self._stats_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "mode": self.mode,
                        "fixed_k": self.fixed_k,
                        "steps": self._step_count,
                        "k_hist": {str(k): v for k, v in sorted(self._k_hist.items())},
                    },
                    f,
                )
            os.replace(tmp, self._stats_path)
        except OSError:
            pass

    def _rungs_and_cost(self, batch_size: int) -> tuple[tuple[int, ...], dict[int, float]]:
        if batch_size <= 1:
            return (self.active_rungs_b1 or self.rungs_b1), self.cost_b1
        if batch_size == 2:
            return (self.active_rungs_b2 or self.rungs_b2), self.cost_b2
        if batch_size <= 4:
            return (self.active_rungs_b4p or self.rungs_b4p), self.cost_b4
        if batch_size <= 8:
            return (self.active_rungs_b4p or self.rungs_b4p), self.cost_b8
        return (self.active_rungs_b4p or self.rungs_b4p), self.cost_b16

    def _cost_for_k(self, cost_table: dict[int, float], k: int) -> float:
        if k in cost_table:
            return cost_table[k]
        keys = sorted(cost_table)
        if not keys:
            return 9.0 + float(k)
        if k <= keys[0]:
            return cost_table[keys[0]]
        if k >= keys[-1]:
            if len(keys) >= 2:
                k0, k1 = keys[-2], keys[-1]
                slope = (cost_table[k1] - cost_table[k0]) / max(1, k1 - k0)
                return cost_table[k1] + slope * (k - k1)
            return cost_table[keys[-1]]
        for i in range(len(keys) - 1):
            if keys[i] <= k <= keys[i + 1]:
                k0, k1 = keys[i], keys[i + 1]
                t = (k - k0) / (k1 - k0)
                return cost_table[k0] * (1.0 - t) + cost_table[k1] * t
        return 9.0 + float(k)

    def _batch_ctx_scale_1m(
        self, num_scheduled_tokens: dict[str, int], requests: dict[str, Any]
    ) -> float:
        """Compute total batch context scale in millions of tokens when exceeding ctx_threshold."""
        if not requests or (self.ctx_fixed_ms_per_1m <= 0.0 and self.ctx_slope_ms_per_1m_k <= 0.0):
            return 0.0
        max_ctx = 0
        sum_ctx = 0
        for req_id in num_scheduled_tokens:
            req = requests.get(req_id)
            if req is not None:
                c = int(getattr(req, "num_computed_tokens", 0))
                if c > max_ctx:
                    max_ctx = c
                sum_ctx += c
        if max_ctx <= self.ctx_threshold:
            return 0.0
        # For B=1: sum_ctx == max_ctx; for B>1, decode indexer scales roughly with sum_ctx.
        return float(sum_ctx) / 1_048_576.0

    def observe(self, req_id: str, num_draft_tokens: int, num_accepted: int) -> None:
        if num_draft_tokens <= 0:
            return
        st = self._req_states.get(req_id)
        if st is None:
            st = _ReqState()
            self._req_states[req_id] = st
        acc = max(0, min(int(num_accepted), int(num_draft_tokens)))
        full_hit = acc >= num_draft_tokens
        fail = 0.0 if full_hit else 1.0
        if st.steps == 0:
            st.s_succ = float(acc)
            st.s_fail = fail
        else:
            g = self.gamma
            st.s_succ = g * st.s_succ + float(acc)
            st.s_fail = g * st.s_fail + fail
        st.last_k = int(num_draft_tokens)
        st.last_acc = acc
        st.streak_full = (st.streak_full + 1) if full_hit else 0
        st.steps += 1

    def remove_request(self, req_id: str) -> None:
        self._req_states.pop(req_id, None)
        if self._stats_path:
            self._dump_stats()

    def _estimate_p(self, req_id: str) -> float:
        st = self._req_states.get(req_id)
        if st is None or st.steps == 0:
            return self.p_init
        if st.streak_full >= 2:
            eps = self.eps_fail_2
        elif st.streak_full == 1:
            eps = self.eps_fail_1
        else:
            eps = 0.0
        denom = st.s_succ + st.s_fail + eps
        p = (st.s_succ / denom) if denom > 1e-6 else self.p_init
        if st.streak_full >= 2:
            p += self.streak_boost * min(st.streak_full - 1, 3)
        if p < self.p_min:
            return self.p_min
        if p > self.p_max:
            return self.p_max
        return p

    def select_k(self, num_scheduled_tokens: dict[str, int], requests: dict[str, Any]) -> int:
        self._maybe_reload_cfg()
        batch_size = len(num_scheduled_tokens)
        if batch_size <= 0:
            return self.max_spec

        rungs, cost_table = self._rungs_and_cost(batch_size)
        if self.mode == "fixed":
            valid = [k for k in rungs if k <= self.fixed_k]
            chosen = valid[-1] if valid else rungs[0]
            self._record_choice(chosen)
            return chosen

        p_list: list[float] = []
        for req_id in num_scheduled_tokens:
            p_list.append(self._estimate_p(req_id))

        ctx_scale_1m = self._batch_ctx_scale_1m(num_scheduled_tokens, requests)

        decay = self.pos_decay
        best_k = rungs[0]
        best_score = -1.0

        max_rung = rungs[-1]
        cum_by_k = [float(batch_size)] * (max_rung + 1)
        for p in p_list:
            surv = 1.0
            p_step = p
            acc_sum = 0.0
            for j in range(1, max_rung + 1):
                surv *= p_step
                acc_sum += surv
                cum_by_k[j] += acc_sum
                p_step *= decay

        for k in rungs:
            t_ms = self._cost_for_k(cost_table, k)
            if ctx_scale_1m > 0.0:
                t_ms += ctx_scale_1m * (
                    self.ctx_fixed_ms_per_1m + self.ctx_slope_ms_per_1m_k * float(k)
                )
            score = cum_by_k[k] / t_ms
            if score > best_score:
                best_score = score
                best_k = k

        self._record_choice(best_k)
        return best_k

    def _record_choice(self, k: int) -> None:
        self._k_hist[k] = self._k_hist.get(k, 0) + 1
        self._step_count += 1
        if self._stats_path and (self._step_count % 64 == 0):
            self._dump_stats()


def maybe_create_sliding_k_controller(
    max_spec: int, max_num_seqs: int
) -> SlidingKController | None:
    if not sliding_k_enabled() or max_spec <= 1:
        return None
    return SlidingKController(max_spec=max_spec, max_num_seqs=max_num_seqs)
