"""psix policy server: WebSocket RTC streaming (/ws) and stateless chunk inference (/act).

Request payload (psi.deploy.helpers.RequestMessage): image {<ego_key>: HxWx3 uint8, [<goal_key>: HxWx3]},
state {states: (Ds,) raw | <state key>: ...  [, init_prev_action: (Da,) raw, first frame only]},
instruction (full prompt string), history {reset: 1} to clear the rolling history, condition (optional
provenance, see wire_contracts). Responses carry one action row per control tick on /ws and a Ta-row
chunk on /act, denormalized to the embodiment's wire layout.
"""
import asyncio
import hashlib
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import tyro
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from torchvision.transforms import v2

from psi.config.config import LaunchConfig, ServerConfig
from psi.deploy.dashboard import dashboard_loop, log_every, redirect_logs_to_file, reset_dashboard, update_dashboard
from psi.deploy.helpers import RequestMessage, ResponseMessage
from psi.deploy.rtc_inference import RealTimeChunkInference, to_pil
from psi.deploy.wire_contracts import build_action_ack, condition_hash, parse_condition
from psi.models.psix import PsixModel
from psi.utils import pad_to_len, parse_args_to_tyro_config, seed_everything, split_by_modality
from psi.utils.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)


class Server:

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.ctrl_period = 1.0 / cfg.ctrl_hz
        self._dash_active = cfg.dashboard and sys.stdout.isatty()
        self._log_path = redirect_logs_to_file() if self._dash_active else None
        assert torch.cuda.is_available(), "CUDA is not available"
        self.device = torch.device(cfg.device)

        run_dir = Path(cfg.run_dir)
        ckpt_step = cfg.ckpt_step
        if ckpt_step == "latest":
            ckpts = sorted(run_dir.glob("checkpoints/ckpt_*"), key=lambda p: int(p.name.split("_")[1]))
            assert ckpts, f"no checkpoints in {run_dir}/checkpoints"
            ckpt_step = int(ckpts[-1].name.split("_")[1])
        assert (run_dir / "checkpoints" / f"ckpt_{ckpt_step}").exists(), f"ckpt {ckpt_step} does not exist"
        self.run_dir, self.ckpt_step = run_dir, ckpt_step

        config_: LaunchConfig = parse_args_to_tyro_config(run_dir / "argv.txt")  # type: ignore
        launch_config = config_.model_validate_json((run_dir / "run_config.json").read_text())
        seed_everything(launch_config.seed or 42)
        self.launch_cfg = launch_config

        tags = sorted({p.partition(":")[0] for p in launch_config.data.dataset_paths})
        self.embodiment_tag = tags[0] if len(tags) == 1 else cfg.embodiment_tag
        assert self.embodiment_tag in tags, f"embodiment_tag must be one of the trained tags {tags}"

        overwatch.info(f"Loading PsixModel from {run_dir} ckpt_{ckpt_step}")
        self.model = PsixModel.from_pretrained(run_dir, ckpt_step, launch_config, device=cfg.device).to(self.device).eval()

        # field transforms come back from json without dataset stats: rebuild the normalizers from
        # the per-tag stats train.py wrote next to the checkpoints
        self.field = getattr(launch_config.data.transform.field, self.embodiment_tag)
        stats = json.loads((run_dir / f"{self.embodiment_tag}_norm_stats.json").read_text())
        self.field.state_transform.init_from_norm_stats(stats)
        self.field.action_transform.init_from_norm_stats(stats)
        self.state_transform, self.action_transform = self.field.state_transform, self.field.action_transform
        self.wire_state_dim = self._wire_dim(self.state_transform)
        self.wire_action_dim = self._wire_dim(self.action_transform)

        model_cfg = launch_config.model
        self.Da, self.Ds, self.Tp = model_cfg.action_dim, model_cfg.odim, model_cfg.action_chunk_size
        self.Ta = cfg.action_exec_horizon or model_cfg.action_exec_horizon
        assert self.Ta <= self.Tp, "action_exec_horizon must not exceed action_chunk_size"
        self.min_exec_horizon = cfg.min_exec_horizon or self.Ta // 2

        repack = getattr(launch_config.data.transform.repack, self.embodiment_tag)
        model_transform = launch_config.data.transform.model
        self.To = self.Ts = repack.num_past_frames + 1
        self.obs_period = repack.history_stride / launch_config.data.fps[self.embodiment_tag]
        self.image_obs_history: deque = deque(maxlen=self.To)  # dict[cam -> (H,W,3) uint8] per slot
        self.state_obs_history: deque = deque(maxlen=self.Ts)  # dict[key -> raw state] per slot
        self._last_history_commit_t = 0.0
        self.model_transform = model_transform
        self._img_transform = v2.Compose([model_transform.resize(), model_transform.center_crop()])
        self.ego_key = repack.image_keys[0]
        self.goal_key = repack.subgoal_key[0] if repack.subgoal_key else None
        self.state_key = repack.state_key[0]
        self.state_flat_key = "states"
        overwatch.info(f"embodiment={self.embodiment_tag} To={self.To} wire dims state={self.wire_state_dim} action={self.wire_action_dim} "
                       f"goal_key={self.goal_key!r}" + ("" if self.goal_key else " (checkpoint trained without goal images)"))

        trained_rtc = bool(model_cfg.rtc)
        if not cfg.rtc or cfg.rtc_mode == "off":
            self.rtc_mode = "off"
        elif cfg.rtc_mode == "auto":
            self.rtc_mode = "train" if trained_rtc else "test_time"
        else:
            self.rtc_mode = cfg.rtc_mode
        self.rtc_max_delay = model_cfg.max_delay
        if self.rtc_mode == "train":
            assert trained_rtc, "rtc_mode=train needs a checkpoint trained with --model.rtc; use test_time or off"
            # /act freezes a Tp-Ta prefix; the expert never saw a longer one in training
            assert self.Tp - self.Ta <= self.rtc_max_delay, (
                f"Tp-Ta={self.Tp - self.Ta} exceeds trained max_delay={self.rtc_max_delay}; raise action_exec_horizon")
        overwatch.info(f"rtc_mode={self.rtc_mode} Tp={self.Tp} Ta={self.Ta} min_exec_horizon={self.min_exec_horizon}")

        # /act state
        self.previous_action = None
        # /ws state
        self.latest_obs = None
        self.latest_action = None
        self.latest_action_condition = None
        self.latest_action_rtc_meta = None
        self.action_version = 0
        self.obs_lock = threading.Lock()
        self.action_lock = threading.Lock()
        self.inference: RealTimeChunkInference | None = None
        self._control_thread: threading.Thread | None = None
        self._control_stop = threading.Event()
        self._action_ready_event: asyncio.Event | None = None
        self._active_websocket: WebSocket | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._conn_session_id: str | None = None
        self._conn_cid_digests: dict = {}
        self._obs_hz_ema: float | None = None
        self._last_obs_t = time.time()

        self.app = FastAPI()
        self._setup_routes()

    # ------------------------------------------------------------------ preprocessing

    @staticmethod
    def _wire_dim(transform) -> int:
        return sum(int(transform.modality_metadata[k].shape[0]) for k in transform.apply_to)

    def _to_chw(self, img: np.ndarray) -> torch.Tensor:
        """HxWx3 uint8 -> (C, H, W) uint8 on the training canvas, already at Qwen's smart_resize size so the
        PIL path inside the samplers resizes nothing more (bit-identical to the training transform)."""
        return self.model_transform.fetch_image(self._img_transform(torch.tensor(np.ascontiguousarray(img)).permute(2, 0, 1)))

    def preprocess_video(self) -> Dict[str, torch.Tensor]:
        """Rolling history -> {cam: uint8 (T, C, H, W)}."""
        per_cam: Dict[str, list] = {}
        for frame in self.image_obs_history:
            for k, arr in frame.items():
                per_cam.setdefault(k, []).append(self._to_chw(arr))
        return {k: torch.stack(v) for k, v in per_cam.items()}

    def preprocess_state(self) -> torch.Tensor:
        """Rolling history -> normalized float32 (Ts, Ds), zero padded to model.odim."""
        meta = self.state_transform.modality_metadata
        out = []
        for s in self.state_obs_history:
            if self.state_flat_key in s:
                data = split_by_modality(torch.tensor(np.asarray(s[self.state_flat_key], dtype=np.float32)).reshape(-1), meta)
            else:
                data = {k: torch.tensor(np.asarray(v, dtype=np.float32)) for k, v in s.items() if k in self.state_transform.apply_to}
            normed = self.state_transform.apply(data)
            vec = torch.cat([normed[k] for k in meta if k in normed], dim=-1)
            out.append(torch.from_numpy(pad_to_len(vec.numpy(), self.Ds, dim=0)[0]) if vec.shape[-1] < self.Ds else vec)
        return torch.stack(out).float()

    def postprocess_action(self, action) -> np.ndarray:
        """Normalized (T, Da) -> denormalized wire action (T, wire_action_dim)."""
        return self.field.denormalize_action(torch.as_tensor(np.asarray(action)))

    def _parse_condition(self, request, instruction: str, goal_arr, goal_image) -> Dict[str, Any] | None:
        """Validate condition provenance; returns the ack dict or None for legacy clients."""
        kind, cond = parse_condition(getattr(request, "condition", None))
        assert kind != "invalid", "malformed condition provenance"
        if kind != "ok":
            return None
        if self._conn_session_id is None:
            self._conn_session_id, self._conn_cid_digests = cond["vla_session_id"], {}
        assert cond["vla_session_id"] == self._conn_session_id, "vla_session_id changed mid-connection"
        recomputed = condition_hash(instruction, goal_arr if goal_arr is not None else np.zeros((0, 0, 3), np.uint8))
        assert recomputed == cond["supplied_condition_hash"], f"condition hash mismatch for condition_id={cond['condition_id']}"
        prior = self._conn_cid_digests.get(cond["condition_id"])
        assert prior in (None, recomputed), f"condition_id={cond['condition_id']} remapped to different content"
        self._conn_cid_digests[cond["condition_id"]] = recomputed
        if len(self._conn_cid_digests) > 32:
            self._conn_cid_digests.pop(next(iter(self._conn_cid_digests)))
        h = hashlib.sha256(b"model-pre/1\x00" + instruction.encode() + b"\x00")
        if goal_image is not None:
            g = np.ascontiguousarray(goal_image.numpy())
            h.update(str(g.dtype).encode() + str(g.shape).encode() + g.tobytes())
        return {"vla_session_id": cond["vla_session_id"], "condition_id": cond["condition_id"],
                "action_condition_hash": recomputed, "model_condition_hash": h.hexdigest()}

    def parse_obs(self, payload: Dict[str, Any], now: float | None = None) -> Dict[str, Any]:
        """Decode a request, update the rolling history (committed at the training obs rate) and
        return the model-ready obs dict used by both /ws and /act."""
        now = time.time() if now is None else now
        request = RequestMessage.deserialize(payload)
        image_dict, instruction, state_dict = dict(request.image), request.instruction, dict(request.state)
        reset = bool(request.history and "reset" in request.history)
        assert isinstance(instruction, str), "instruction must be a pre-assembled string"

        goal_arr = goal_image = None
        if self.goal_key is not None and self.goal_key in image_dict:
            goal_arr = np.clip(image_dict.pop(self.goal_key), 0, 255).astype(np.uint8)
            goal_image = self._to_chw(goal_arr)  # (C, H, W)
        elif set(image_dict) - {self.ego_key}:
            log_every("goal_miss", f"request carries {sorted(set(image_dict) - {self.ego_key})} but this checkpoint reads "
                      f"goal_key={self.goal_key!r}; extra images are ignored", freq=5.0, level="warning")
        condition_meta = self._parse_condition(request, instruction, goal_arr, goal_image)
        log_every("intro", instruction)
        update_dashboard(instruction=instruction)

        init_prev_action = None
        raw_init = state_dict.pop("init_prev_action", None)
        if raw_init is not None:  # first frame: the client's current pose as a one-row RTC prefix
            init_prev_action = self.field.normalize_action(torch.tensor(np.asarray(raw_init, dtype=np.float32)))
            if init_prev_action.shape[-1] < self.Da:
                init_prev_action = pad_to_len(init_prev_action, self.Da, dim=0)[0]
        if self.state_flat_key in state_dict and self.state_key not in state_dict:
            state_dict = {self.state_flat_key: np.asarray(state_dict[self.state_flat_key], dtype=np.float32)}

        if not self.image_obs_history or reset:
            self.image_obs_history.extend([image_dict] * self.To)
            self.state_obs_history.extend([state_dict] * self.Ts)
            self._last_history_commit_t = now
        elif now - self._last_history_commit_t >= self.obs_period * 0.9:
            self.image_obs_history.append(image_dict)
            self.state_obs_history.append(state_dict)
            self._last_history_commit_t = now
        else:
            self.image_obs_history[-1] = image_dict
            self.state_obs_history[-1] = state_dict
        if self._dash_active:
            update_dashboard(frame_cam=self.ego_key, frame_t=now)

        return {
            "video": self.preprocess_video(),       # {cam: uint8 (T, C, H, W)}
            "goal_image": goal_image,               # uint8 (C, H, W) or None
            "instruction": instruction,
            "states": self.preprocess_state(),      # (Ts, Ds) normalized
            "init_prev_action": init_prev_action,   # normalized (Da,) on the first frame, else None
            "condition_meta": condition_meta,
            "reset": reset,
        }

    def _track_obs_rate(self, now: float) -> None:
        interval, self._last_obs_t = now - self._last_obs_t, now
        if interval > 0:
            hz = 1.0 / interval
            self._obs_hz_ema = hz if self._obs_hz_ema is None else 0.9 * self._obs_hz_ema + 0.1 * hz
        update_dashboard(obs_hz=self._obs_hz_ema, obs_hz_target=1.0 / self.obs_period,
                         hist_img=len(self.image_obs_history), hist_state=len(self.state_obs_history))

    def reset_history(self) -> dict:
        self.image_obs_history.clear()
        self.state_obs_history.clear()
        self._obs_hz_ema = None
        self._last_history_commit_t = 0.0
        if self.inference is not None:
            self.inference.reset()
        reset_dashboard()
        update_dashboard(hist_img=0, hist_state=0)
        return {"hist_img": 0, "hist_state": 0}

    # ------------------------------------------------------------------ websocket RTC

    async def websocket_handler(self, websocket: WebSocket):
        await websocket.accept()
        if self._active_websocket is not None:  # one live session; a second connection is refused
            await websocket.close(code=1013, reason="another session is active")
            return
        self._active_websocket = websocket
        self._conn_session_id, self._conn_cid_digests = None, {}
        self._action_ready_event = asyncio.Event()
        overwatch.info("[WebSocket] client connected")
        update_dashboard(connected=True, error=None)
        self.reset_history()

        async def receive_obs():
            try:
                while True:
                    data = await websocket.receive_text()
                    now = time.time()
                    self._track_obs_rate(now)
                    log_every("obs_rate", f"[WebSocket] obs rate {self._obs_hz_ema:.1f} Hz", freq=1.0)
                    obs = self.parse_obs(json.loads(data), now=now)
                    with self.obs_lock:
                        self.latest_obs = obs
                    self._start_control_loop()
            except WebSocketDisconnect:
                overwatch.info("[WebSocket] client disconnected")
                raise
            except Exception as e:
                overwatch.error(f"[WebSocket] receive error: {e!r}", exc_info=True)
                update_dashboard(status="error", error=f"{type(e).__name__}: {e}")
                raise

        async def send_action():
            while True:
                await self._action_ready_event.wait()
                self._action_ready_event.clear()
                with self.action_lock:
                    action, version = self.latest_action, self.action_version
                    condition, rtc_meta = self.latest_action_condition, self.latest_action_rtc_meta
                    self.latest_action = None
                if action is None:
                    continue
                resp = ResponseMessage(action, err=0.0).serialize()
                resp["version"] = version
                resp.update(rtc_meta or {})
                if condition:
                    resp.update(build_action_ack(**condition, action_version=version))
                await websocket.send_text(json.dumps(resp))
                log_every("send", f"[WebSocket] sent action version={version}", freq=0.1)

        recv_task, send_task = asyncio.create_task(receive_obs()), asyncio.create_task(send_action())
        try:
            await asyncio.gather(recv_task, send_task)
        except Exception as e:
            overwatch.error(f"[WebSocket] connection closed: {e!r}")
            update_dashboard(connected="disconnected")
        finally:
            recv_task.cancel()
            send_task.cancel()
            if self._active_websocket is websocket:
                self._active_websocket = None
                self._stop_control_loop()
                update_dashboard(connected=False)

    def _start_control_loop(self):
        if self._control_thread is not None:
            return
        overwatch.info("first obs received, warming up inference")
        update_dashboard(status="warming up")
        self.inference = RealTimeChunkInference(
            policy=self.model, initial_obs=self.latest_obs, min_exec_horizon=self.min_exec_horizon,
            delay_buf_size=self.cfg.delay_buf_size, initial_delay=self.cfg.initial_delay, max_delay=self.rtc_max_delay,
            rtc_mode=self.rtc_mode, num_inference_steps=self.cfg.num_inference_steps,
        )
        self._control_stop.clear()
        self._control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self._control_thread.start()

    def _control_loop(self):
        """Every ctrl_period: hand the newest obs to the RTC engine, publish one action row."""
        next_tick = time.perf_counter()
        missed = 0
        update_dashboard(ctrl_target_ms=self.ctrl_period * 1000)
        while not self._control_stop.is_set():
            with self.obs_lock:
                obs = self.latest_obs
            action, condition, rtc_meta = self.inference.next_action(obs)
            with self.action_lock:
                self.latest_action = self.postprocess_action(action)  # (1, wire_action_dim)
                self.latest_action_condition, self.latest_action_rtc_meta = condition, rtc_meta
                self.action_version += 1
                update_dashboard(action_version=self.action_version)
            if self._action_ready_event is not None and self._loop is not None:
                self._loop.call_soon_threadsafe(self._action_ready_event.set)
            next_tick += self.ctrl_period
            sleep = next_tick - time.perf_counter()
            update_dashboard(ctrl_ms=(self.ctrl_period - sleep) * 1000)
            if sleep > 0:
                time.sleep(sleep)
            else:
                missed += 1
                update_dashboard(ctrl_missed=missed)
                log_every("missed_tick", f"[control loop] missed tick by {-sleep * 1000:.1f}ms", freq=1.0, level="warning")
                next_tick = time.perf_counter()
        overwatch.info("[control loop] stopped")

    def _stop_control_loop(self):
        if self._control_thread is not None:
            self._control_stop.set()
            self._control_thread.join(timeout=2.0)
            self._control_thread = None
            self.inference.stop()
            self.inference = None
        with self.obs_lock:
            self.latest_obs = None
        with self.action_lock:
            self.latest_action = self.latest_action_condition = self.latest_action_rtc_meta = None
        self.reset_history()
        update_dashboard(status="idle")

    # ------------------------------------------------------------------ HTTP

    def act(self, payload: Dict[str, Any]) -> JSONResponse:
        """Stateless chunk inference: returns the first Ta rows of a fresh chunk; with RTC on, the
        previous chunk's tail (Tp-Ta rows) conditions the new one."""
        if self._active_websocket is not None:
            return JSONResponse(status_code=409, content={"error": "an RTC WebSocket session is active; /act is disabled"})
        try:
            now = time.time()
            self._track_obs_rate(now)
            update_dashboard(connected=True, status="live", error=None)
            obs = self.parse_obs(payload, now=now)
            goal = obs["goal_image"]
            inputs = dict(
                observations=[to_pil(obs["video"][self.ego_key])],
                states=obs["states"].unsqueeze(0).to(self.device),
                instructions=[obs["instruction"]],
                num_inference_steps=self.cfg.num_inference_steps,
                traj2ds=None,
                goal_images=[to_pil(goal[None])] if goal is not None else None,
            )
            if self.rtc_mode == "off" or self.previous_action is None or obs["reset"]:
                chunk = self.model.predict_action(**inputs)
            else:
                prev = np.concatenate([self.previous_action[self.Ta:], np.zeros((self.Ta, self.Da), np.float32)])
                prev = torch.from_numpy(prev[None]).to(self.device)  # (1, Tp, Da)
                if self.rtc_mode == "test_time":
                    chunk = self.model.predict_action_with_rtc_flow(
                        **inputs, prev_actions=prev, inference_delay=self.Tp - self.Ta,
                        execution_horizon=self.Ta, valid_prefix_len=self.Tp - self.Ta,
                    )
                else:
                    chunk = self.model.predict_action_with_training_rtc_flow(
                        **inputs, prev_actions=prev, inference_delay=self.Tp - self.Ta, max_delay=self.rtc_max_delay,
                    )
            self.previous_action = chunk[0].float().cpu().numpy()
            actions = self.postprocess_action(self.previous_action)[: self.Ta]
            log_every("act", f"[HTTP] returned action chunk {actions.shape}", freq=0.1)
            return JSONResponse(content=ResponseMessage(actions, 0.0).serialize())
        except Exception as e:
            overwatch.error(f"/act failed: {e!r}", exc_info=True)
            update_dashboard(status="error", error=f"{type(e).__name__}: {e}")
            return JSONResponse(status_code=500, content={"error": f"{type(e).__name__}: {e}"})

    def info(self) -> dict:
        return {
            "policy": "psix",
            "run_dir": str(self.run_dir),
            "timestamp": self.run_dir.name.split(".")[-1],
            "ckpt_step": self.ckpt_step,
            "embodiment_tag": self.embodiment_tag,
            "transforms": [{"name": "resize", "size": self.launch_cfg.data.transform.model.resize.size},
                           {"name": "center_crop", "size": self.launch_cfg.data.transform.model.center_crop.size}],
            "expected_keys": {
                "image": {self.ego_key: "HxWx3 uint8", **({self.goal_key: "HxWx3 uint8 goal image (optional)"} if self.goal_key else {})},
                "state": {self.state_flat_key: f"({self.wire_state_dim},) unnormalized"},
                "history": {"reset": "optional"},
            },
            "observation": {"state_dim": self.Ds, "obs_horizon": self.To, "obs_target_hz": 1.0 / self.obs_period},
            "action": {"action_dim": self.Da, "action_chunk_size": self.Tp, "action_exec_horizon": self.Ta},
            "wire": {"state_dim": self.wire_state_dim, "action_dim": self.wire_action_dim,
                     "state_keys": list(self.state_transform.apply_to), "action_keys": list(self.action_transform.apply_to)},
            "rtc_mode": self.rtc_mode,
            "goal_key": self.goal_key,
        }

    def _setup_routes(self):
        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            self._loop = asyncio.get_running_loop()
            await self.websocket_handler(websocket)

        @self.app.get("/health")
        async def health():
            return {"status": "ok"}

        @self.app.get("/info")
        async def info():
            return JSONResponse(content=self.info())

        @self.app.post("/act")
        async def act(payload: Dict[str, Any]):
            return self.act(payload)

        @self.app.post("/reset")
        async def reset():
            return {"status": "reset", **self.reset_history()}

    def run(self) -> None:
        overwatch.info(f"Serving on {self.cfg.host}:{self.cfg.port}  (ws://{self.cfg.host}:{self.cfg.port}/ws)")
        stop_event = threading.Event()
        dash_thread = None
        if self._dash_active:
            update_dashboard(obs_hz_target=1.0 / self.obs_period, status="waiting for first obs")
            dash_thread = threading.Thread(target=dashboard_loop, args=(stop_event, time.monotonic()),
                                           kwargs={"log_path": self._log_path}, daemon=True)
            dash_thread.start()
        try:
            uvicorn.run(self.app, host=self.cfg.host, port=self.cfg.port,
                        log_level="warning" if self._dash_active else "info", access_log=not self._dash_active)
        finally:
            stop_event.set()
            if dash_thread is not None:
                dash_thread.join(timeout=1.0)


def main():
    from dotenv import load_dotenv
    load_dotenv()
    cfg = tyro.cli(ServerConfig, config=(tyro.conf.ConsolidateSubcommandArgs,), args=sys.argv[1:])
    Server(cfg).run()


if __name__ == "__main__":
    main()
