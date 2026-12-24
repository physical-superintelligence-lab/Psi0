"""HTTP server of the subtask predictor.

The server owns the episode's steps and renders them as the prompt's Memory; the reply's ``instruction`` is
the text the robot sends to the image world model, and is null while the server holds.

  POST /hlp       {ego_image, task, executed_revision?}
                  ego_image is a uint8 HxWx3 RGB numpy blob or {"jpeg_b64": str}.
                  executed_revision echoes the revision the robot has started executing; without it the
                  server does not plan the next step off a frame from before that execution.
  POST /reset     {task}  start an episode
  POST /undo      reopen the most recent executed step
  POST /resume    past a done latch, keep planning
  POST /override  {subtask}  operator text becomes the current step
  GET  /state /health

Every reply is {revision, instruction, task, done, reason, memory, can_undo, model}; memory lists the steps
so far, oldest first.

  python src/psi/deploy/serve_psix_hlp.py --checkpoint <run dir or ckpt dir> --port 8015
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from base64 import b64decode
from io import BytesIO
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from PIL import Image

from psi.config.transform_psix_hlp import encode
from psi.deploy.helpers import convert_numpy_in_dict, numpy_deserialize
from psi.deploy.hlp_planner import HlpPlanner
from psi.psix_hlp.checkpoint import load_model, resolve_checkpoint
from psi.psix_hlp.evaluation import greedy_decode
from psi.psix_hlp.segments import canvas_for
from psi.psix_hlp.spec import parse_answer, render_prompt
from psi.utils.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)


def decode_ego_image(value: Any) -> np.ndarray:
    """The /hlp ``ego_image``: an HxWx3 uint8 RGB array (sent as a numpy blob) or ``{"jpeg_b64": str}``."""

    if isinstance(value, dict):
        if "jpeg_b64" not in value:
            raise ValueError("an ego_image dict must carry 'jpeg_b64'")
        return np.asarray(Image.open(BytesIO(b64decode(value["jpeg_b64"], validate=True))).convert("RGB"))
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"ego_image must be HxWx3 RGB, got shape {image.shape}")
    return np.clip(image, 0, 255).astype(np.uint8)


class Server:
    def __init__(self, args: argparse.Namespace) -> None:
        checkpoint = resolve_checkpoint(args.checkpoint)
        self.model, self.processor, self.config = load_model(checkpoint, device=args.device)
        self.device = torch.device(args.device)
        hlp = self.config["hlp"]
        # The robot is described as the training rows of this source describe theirs.
        self.agent, self.speed = hlp["agents"][args.source], hlp["speeds"][args.source]
        self.planner = HlpPlanner()
        self.info = {"checkpoint": str(checkpoint), "config_sha256": hashlib.sha256(
            json.dumps(self.config, sort_keys=True).encode()).hexdigest(), "agent": self.agent, "speed": self.speed}
        self._lock = threading.Lock()  # one generation at a time, planned from the state it read
        overwatch.info(f"serving {self.info}")

    def generate(self, image: np.ndarray, task: str, memory: list[str], initial: bool) -> dict:
        start = time.perf_counter()
        picture = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
        picture = picture.resize(canvas_for(picture.height, picture.width), Image.Resampling.BICUBIC)
        prompt = render_prompt(task=task, initial=initial, memory=memory, agent=self.agent, speed=self.speed)
        _, inputs = encode(self.processor, picture, prompt)
        text = greedy_decode(self.model, self.processor.tokenizer, [inputs["input_ids"][0].to(self.device)],
                             inputs["pixel_values"][None].to(self.device),
                             inputs["image_grid_thw"].to(self.device))[0]
        answer = parse_answer(text)
        return {"decision": answer["decision"], "text": answer["next_step"], "progress": answer["progress"],
                "raw_text": text,
                "timing_ms": {"total": round((time.perf_counter() - start) * 1000, 1)}}

    def predict(self, payload: dict[str, Any]) -> JSONResponse:
        try:
            payload = convert_numpy_in_dict(payload, numpy_deserialize)
            image = decode_ego_image(payload["ego_image"])
            task = str(payload.get("task", ""))
            executed = payload.get("executed_revision")
        except Exception as error:
            return JSONResponse(status_code=422, content={"error": f"bad payload: {error}"})
        try:
            with self._lock:  # lock first, then read the state, so a queued poll sees the committed one
                snap = self.planner.begin_poll(task, executed_revision=executed)
                if snap.reply is not None:
                    reply = snap.reply
                else:
                    out = self.generate(image, self.planner.task, snap.memory_items, snap.is_initial)
                    reply = self.planner.finish_poll(snap, decision=out["decision"], text=out["text"],
                                                     progress=out["progress"], raw_text=out["raw_text"],
                                                     timing_ms=out["timing_ms"])
            return JSONResponse(content=reply)
        except Exception as error:
            overwatch.warning(f"/hlp failed: {error!r}")
            return JSONResponse(status_code=500, content={"error": str(error)})

    def create_app(self) -> FastAPI:
        app = FastAPI()
        app.post("/hlp")(self.predict)

        def control(name: str, run):
            async def endpoint(request: Request):
                try:
                    body = await request.json()
                except ValueError:
                    body = {}
                def locked() -> dict:
                    with self._lock:
                        return run(body if isinstance(body, dict) else {})

                try:  # in a worker thread: waiting for a generation must not hold the event loop
                    return JSONResponse(content=await run_in_threadpool(locked))
                except ValueError as error:
                    return JSONResponse(status_code=422, content={"error": f"bad {name}: {error}"})
            return endpoint

        app.post("/reset")(control("reset", lambda body: self.planner.reset(str(body.get("task", "")))))
        app.post("/undo")(control("undo", lambda body: self.planner.undo()))
        app.post("/resume")(control("resume", lambda body: self.planner.resume()))
        app.post("/override")(control("override", lambda body: self.planner.override(body.get("subtask"))))
        app.get("/state")(lambda: JSONResponse(content=self.planner.view()))
        app.get("/health")(lambda: JSONResponse(content={"status": "ok", **self.info}))
        return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a run directory (its newest checkpoint) or a ckpt_<step>")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--source", default="g1_neck",
                        help="the training source whose robot and typical Speed the prompts carry")
    args = parser.parse_args()
    server = Server(args)
    uvicorn.run(server.create_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
