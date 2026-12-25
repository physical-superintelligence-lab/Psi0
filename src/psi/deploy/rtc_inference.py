"""Real-time chunking (RTC) for the psix server.

A background thread keeps an action chunk fresh while next_action() hands out one row per
control tick. Horizons and delays are counted in control ticks (1 tick = 1/ctrl_hz s).

rtc_mode:  train      frozen-prefix inpainting (checkpoint trained with --model.rtc)
           test_time  soft-mask guidance towards the previous chunk (any checkpoint)
           off        open loop, every chunk is a fresh predict_action
"""
from __future__ import annotations
import os
import threading
import time
from collections import deque
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image

from psi.deploy.chunk_recorder import maybe_chunk_recorder
from psi.deploy.dashboard import log_every, shift_actions_with_zero_pad, update_dashboard
from psi.utils.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)


def to_pil(frames: torch.Tensor) -> list[Image.Image]:
    """uint8 (T, C, H, W) -> list of PIL images."""
    return [Image.fromarray(f.permute(1, 2, 0).numpy()) for f in frames]


class RealTimeChunkInference:

    def __init__(
        self,
        policy,
        initial_obs: Dict[str, Any],
        min_exec_horizon: int,   # ticks consumed from a chunk before the next inference starts
        delay_buf_size: int,     # recent-delay window; its max is the next inference_delay
        initial_delay: int,      # delay estimate (ticks) before any was measured
        max_delay: int,          # model_cfg.max_delay the checkpoint was trained with
        rtc_mode: str = "train",
        num_inference_steps: int = 8,
    ):
        self.policy = policy
        self.rtc_mode = rtc_mode
        self.num_inference_steps = num_inference_steps
        self.min_exec_horizon = min_exec_horizon
        self.trained_max_delay = max_delay
        self.initial_delay = initial_delay
        self._delay_buf_size = delay_buf_size
        self.ticks_since_replan = 0
        self._max_infer_ms = 0.0
        self._reset_requested = False
        update_dashboard(reset_requested=False)
        # every installed chunk carries the condition_meta of the obs it was computed from,
        # so each action can ack the (instruction, goal) pair that produced it
        self.chunk_condition: Dict[str, Any] | None = None
        self._chunk_recorder = maybe_chunk_recorder()  # on when PSIX_CHUNK_DUMP_DIR is set

        overwatch.info("Warming up: first action chunk (1/3)")
        update_dashboard(status="warming up: first chunk (1/3)")
        init_prev = initial_obs.get("init_prev_action")
        if init_prev is not None:
            # the client's current pose as a one-row prefix: first chunk starts from it
            H = self.policy.action_horizon
            prev = np.tile(np.asarray(init_prev, dtype=np.float32).reshape(1, -1), (H, 1))
            initial_action = self._predict_action_rtc(initial_obs, prev, 1, valid_prefix_len=H)
        else:
            initial_action = self._predict_action(initial_obs)

        shifted = shift_actions_with_zero_pad(initial_action, self.min_exec_horizon)
        for i in range(2):  # 1st compiles/autotunes, 2nd stabilizes
            overwatch.info(f"Warming up: RTC forward pass ({i + 2}/3)")
            update_dashboard(status=f"warming up: RTC pass {i + 1}/2 ({i + 2}/3)")
            self._predict_action_rtc(initial_obs, shifted, initial_delay)
        overwatch.info("Model warmed up")
        update_dashboard(status="live")

        self.action_chunk = initial_action  # (H, D)
        self.chunk_condition = initial_obs.get("condition_meta")
        self.chunk_id = 0
        self.replan_seq = 0
        self.chunk_replan_id = 0
        self.chunk_infer_ms = 0.0
        self.current_obs: Dict[str, Any] | None = None
        self.inference_delays = deque([initial_delay], maxlen=delay_buf_size)

        self._cond = threading.Condition(threading.Lock())
        self._stop_event = threading.Event()
        self._infer_th = threading.Thread(target=self._inference_loop, daemon=True)
        self._infer_th.start()

    def stop(self, join_timeout: float = 5.0) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify()
        self._infer_th.join(timeout=join_timeout)
        if self._infer_th.is_alive():
            overwatch.warning(f"Inference thread did not stop within {join_timeout}s")

    def reset(self) -> None:
        with self._cond:
            self._reset_requested = True
            self.inference_delays = deque([self.initial_delay], maxlen=self._delay_buf_size)
            self._max_infer_ms = 0.0
            update_dashboard(reset_requested=True)
            self._cond.notify()

    def next_action(self, obs_next: Dict[str, Any]):
        """Publish o_t, return (action (1, D), chunk_condition | None, rtc_meta)."""
        with self._cond:
            self.ticks_since_replan += 1
            self.current_obs = obs_next
            self._cond.notify()
            tick = self.ticks_since_replan - 1
            repeat_last = tick >= len(self.action_chunk)
            if repeat_last:
                log_every("rtc_chunk_runout", "Run out of action chunk! Repeating last action.", freq=1.0, level="critical")
            action = self.action_chunk[min(tick, len(self.action_chunk) - 1)]
            meta = {
                "rtc_chunk_id": int(self.chunk_id),
                "rtc_chunk_tick": int(tick),
                "rtc_chunk_ticks": int(len(self.action_chunk)),
                "rtc_repeat_last": bool(repeat_last),
                "rtc_replan_id": int(self.chunk_replan_id),
                "rtc_infer_ms": float(self.chunk_infer_ms),
            }
            return action[np.newaxis, :], dict(self.chunk_condition) if self.chunk_condition else None, meta

    def _inference_loop(self):
        while not self._stop_event.is_set():
            with self._cond:
                try:
                    while self.ticks_since_replan < self.min_exec_horizon and not self._stop_event.is_set():
                        self._cond.wait()
                    if self._stop_event.is_set():
                        overwatch.info("Inference loop stopping (client disconnected)")
                        return
                    executed = self.ticks_since_replan
                    current_obs = self.current_obs  # published by replacement, never mutated in place
                    condition = (current_obs or {}).get("condition_meta")
                    delay = max(self.inference_delays)
                    H = self.action_chunk.shape[0]
                    # a reset or an exhausted chunk means no valid future prefix is left
                    rewarm = self._reset_requested or executed >= H
                    self._reset_requested = False
                    update_dashboard(reset_requested=False)
                    if self.rtc_mode == "train" and delay >= self.trained_max_delay:
                        update_dashboard(warn=f"inference too slow: delay {delay} >= max {self.trained_max_delay} (clamped)")
                        log_every("delay_saturated", f"[inference] delay {delay} >= trained max_delay {self.trained_max_delay}; RTC conditioning unreliable",
                                  freq=1.0, level="warning")

                    self._cond.release()
                    t0 = time.perf_counter()
                    if rewarm and self.rtc_mode == "test_time":
                        prefix_shift, valid_prefix_len = H, 0
                        chunk = self._predict_action(current_obs)
                    else:
                        prefix_shift = H - self.trained_max_delay if rewarm else executed
                        valid_prefix_len = max(0, H - prefix_shift)
                        chunk = self._predict_action_rtc(
                            current_obs, shift_actions_with_zero_pad(self.action_chunk, prefix_shift), delay,
                            execution_horizon=prefix_shift, valid_prefix_len=valid_prefix_len,
                        )
                    update_dashboard(warn="")
                    infer_ms = (time.perf_counter() - t0) * 1000
                    self._cond.acquire()

                    self.replan_seq += 1
                    self._max_infer_ms = max(self._max_infer_ms, infer_ms)
                    # a newer goal that arrived during this forward is picked up at the next replan;
                    # the chunk is installed with the condition it was actually computed from
                    measured_delay = self.ticks_since_replan - executed
                    self.action_chunk = chunk
                    self.chunk_condition = condition
                    self.chunk_id += 1
                    self.chunk_replan_id = self.replan_seq
                    self.chunk_infer_ms = infer_ms
                    if self._chunk_recorder is not None:
                        self._chunk_recorder.record(
                            chunk, chunk_id=self.chunk_id, replan_id=self.replan_seq, infer_ms=infer_ms,
                            meta={"measured_delay": int(measured_delay), "executed_ticks": int(executed),
                                  "prefix_shift": int(prefix_shift), "valid_prefix_len": int(valid_prefix_len),
                                  "rewarm": bool(rewarm), "rtc_mode": self.rtc_mode},
                        )
                    self.ticks_since_replan = self.trained_max_delay if rewarm and self.rtc_mode != "test_time" else measured_delay
                    self.inference_delays.append(measured_delay)
                    update_dashboard(infer_ms=infer_ms, max_infer_ms=self._max_infer_ms, infer_executed=executed,
                                     infer_delay=delay, infer_ticks=self.ticks_since_replan)
                    log_every("inference", f"[inference] latency={infer_ms:.1f}ms executed={executed} d={delay} ticks_since_replan={self.ticks_since_replan}", freq=2.0)
                except Exception:
                    overwatch.critical("Inference loop crashed, stopping program", exc_info=True)
                    update_dashboard(status="server crashed")
                    time.sleep(0.5)
                    os._exit(1)

    def _inputs(self, obs: Dict[str, Any]):
        frames = torch.cat(list(obs["video"].values()), dim=0)  # (T*V, C, H, W)
        goal = obs.get("goal_image")
        return dict(
            observations=[to_pil(frames)],
            states=obs["states"].unsqueeze(0).to(self.policy.device),
            instructions=[obs["instruction"]],
            num_inference_steps=self.num_inference_steps,
            traj2ds=None,
            goal_images=[to_pil(goal[None])] if goal is not None else None,
        )

    def _predict_action(self, obs) -> np.ndarray:
        return self.policy.predict_action(**self._inputs(obs))[0].float().cpu().numpy()  # (H, D)

    def _predict_action_rtc(self, obs, prev_actions, inference_delay, *, execution_horizon=None, valid_prefix_len=None) -> np.ndarray:
        if self.rtc_mode == "off":
            return self._predict_action(obs)
        if execution_horizon is None:
            execution_horizon = self.min_exec_horizon
        if valid_prefix_len is None:
            valid_prefix_len = max(0, prev_actions.shape[0] - execution_horizon)
        prev = torch.from_numpy(prev_actions[np.newaxis]).to(self.policy.device)  # (1, H, D)
        if self.rtc_mode == "test_time":
            out = self.policy.predict_action_with_rtc_flow(
                **self._inputs(obs), prev_actions=prev, inference_delay=inference_delay,
                execution_horizon=execution_horizon, valid_prefix_len=valid_prefix_len,
            )
        else:
            out = self.policy.predict_action_with_training_rtc_flow(
                **self._inputs(obs), prev_actions=prev, inference_delay=inference_delay, max_delay=self.trained_max_delay,
            )
        return out[0].float().cpu().numpy()  # (H, D)
