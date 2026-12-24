from __future__ import annotations
import copy
import random
from typing import Any, List, Optional

import numpy as np
import torch
from pydantic import Field, PrivateAttr, model_validator
from torchvision.transforms import v2
from typing_extensions import Self

from psi.config.augmentation import CenterCrop, ColorJitter, ResizeImage
from psi.config.transform import (
    IGNORE_INDEX, ActionStateTransform, FieldTransform, ModelTransform, RepackTransform,
)
from psi.data.gear.dataset.lerobot import ExtendedModalityConfig, ModalityConfig
from psi.data.gear.transform import (
    ComposedModalityTransform, ConcatTransform, ModalityTransform, StateActionToTensor, StateActionTransform,
)
from psi.utils import pad_to_len, split_by_modality

CANVAS_320x240 = (240, 320)  # (H, W), 4:3 cameras
CANVAS_480x270 = (270, 480)  # 16:9 cameras (ZED Mini, EgoDex)


# ----------------------------------------------------------------------------------
# Model transform
# ----------------------------------------------------------------------------------

class PsixModelTransform(ModelTransform):
    resize: ResizeImage = Field(default_factory=lambda: ResizeImage(size=(224)))
    center_crop: CenterCrop = Field(default_factory=lambda: CenterCrop(size=224))
    color_jitter: ColorJitter = Field(default_factory=lambda: ColorJitter())
    img_aug: bool = False

    adaptive_resize: bool = False  # per-sample canvas by aspect ratio: 480x270 if w/h >= 1.5 else 320x240

    min_pixels: int = 4096
    max_pixels: int = 16777216

    # prompt: "Task: <task>" | "Task: <task>. Subtask: <sub>"
    use_subtask_text: bool = False
    drop_subtask_text_prob: float = 0.0  # only when a goal image is present

    def instruction(self, data: dict[str, Any]) -> str:
        task = f"Task: {data['instruction']}"
        sub_task = data.get("sub_task", "").lower()
        if not (self.use_subtask_text and sub_task):
            return task
        if data.get("subgoal") is not None and random.random() < self.drop_subtask_text_prob:
            return task
        return f"{task}. Subtask: {sub_task}"

    def image_transform(self, no_aug: bool = False, frame_hw: tuple[int, int] | None = None):
        if self.adaptive_resize and frame_hw is not None:
            h, w = frame_hw
            size = CANVAS_480x270 if w / h >= 1.5 else CANVAS_320x240
            resize, crop = ResizeImage(size=size)(), CenterCrop(size=size)()
        else:
            resize, crop = self.resize(), self.center_crop()
        return v2.Compose([resize, crop, self.color_jitter() if self.img_aug and not no_aug else v2.Identity()])

    @staticmethod
    def to_chw_uint8(frames: np.ndarray) -> torch.Tensor:
        """(..., H, W, C) uint8 numpy -> (N, C, H, W) uint8 tensor."""
        H, W, C = frames.shape[-3:]
        return torch.from_numpy(frames.reshape(-1, H, W, C)).permute(0, 3, 1, 2).contiguous()

    def fetch_image(self, img: torch.Tensor, image_patch_size: int = 16) -> torch.Tensor:
        """Tensor-native qwen_vl_utils.fetch_image: smart_resize + bicubic on a uint8 (C,H,W) tensor."""
        import qwen_vl_utils.vision_process as vp
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.v2 import functional as TVF

        _, H, W = img.shape
        rh, rw = vp.smart_resize(
            H, W, factor=image_patch_size * vp.SPATIAL_MERGE_SIZE,
            min_pixels=self.min_pixels, max_pixels=self.max_pixels,
        )
        if (rh, rw) != (H, W):
            img = TVF.resize(img, [rh, rw], interpolation=InterpolationMode.BICUBIC, antialias=True)
        return img

    def build_qwenvl_inputs(self, vlm_processor, image, instruction, goal_images=None, add_generation_prompt=True):
        """[current image] instruction [goal image(s)] -> processor outputs (input_ids, pixel_values, image_grid_thw)."""
        goal_images = list(goal_images or [])
        content = [{"type": "image", "image": image}, {"type": "text", "text": instruction}]
        content += [{"type": "image", "image": img} for img in goal_images]
        text = vlm_processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=add_generation_prompt,
        )
        return vlm_processor(
            text=[text],
            images=[self.fetch_image(img) for img in [image] + goal_images],
            padding=True,
            return_tensors="pt",
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

    def __call__(self, data: dict[str, Any], vlm_processor=None, no_aug: bool = False, **kwargs) -> dict[str, Any]:
        """observations (To, Tv, H, W, C) uint8, subgoal (Tg, Tv, H, W, C) uint8 or absent."""
        t1 = self.image_transform(no_aug, data["observations"].shape[-3:-1])
        images = [t1(img) for img in self.to_chw_uint8(data["observations"])]
        assert len(images) == 1, "PsixModelTransform feeds the current frame only (num_past_frames=0)"
        goal = [t1(img) for img in self.to_chw_uint8(data["subgoal"])] if data.get("subgoal") is not None else None
        instruction = self.instruction(data)

        inputs = self.build_qwenvl_inputs(vlm_processor, images[-1], instruction, goal)
        inputs["observations"] = torch.stack(images)  # (To, C, H, W) uint8
        if goal is not None:
            sg = torch.stack(goal).permute(0, 2, 3, 1)  # (N, H, W, C)
            inputs["subgoal"] = sg.reshape(*data["subgoal"].shape[:-3], *sg.shape[1:])
        for key in ("actions", "states", "actions_mask", "episode_index", "frame_index", "goal_source"):
            if key in data:
                inputs[key] = data[key]
        inputs["instruction"] = instruction
        inputs["dataset_name"] = inputs["embodiment_tag"] = data["embodiment_tag"]
        return inputs


# ----------------------------------------------------------------------------------
# Repack transforms (sharded psix-lerobot packs)
# ----------------------------------------------------------------------------------

def _modality(keys: list[str] | None = None, delta: list[int] | None = None) -> ModalityConfig:
    return ModalityConfig.model_construct(
        modality_keys=keys or [""], delta_indices=delta or [0], eval_delta_indices=delta or [0],
    )


class PsixG1SonicRepackTransform(RepackTransform):
    """G1 sonic packs: action = hand_joints(14) + body_token_v1_1(64) [+ neck(2)], state = joint_positions.
    Goal image sampling (subgoal_* / future_horizon_* / wm_*) is consumed by lerobot_sharded.get_subgoal_image."""

    dataset_name: str = "psix_g1_sonic"
    neck: bool = False

    image_keys: List[str] = Field(default_factory=lambda: ["video.egocentric"])
    state_key: list[str] = Field(default_factory=lambda: ["state.joint_positions"])
    action_key: list[str] = Field(default_factory=lambda: ["action.hand_joints", "action.body_token_v1_1"])
    subgoal_key: Optional[list[str]] = Field(default_factory=lambda: ["subgoal.egocentric"])
    instruction_key: list[str] = Field(default_factory=lambda: ["annotation.human_instruction"])
    subtask_prompt_key: list[str] = Field(default_factory=lambda: ["annotation.sub_task"])

    num_past_frames: int = 0
    history_stride: int = 1
    action_chunk_size: int = 30
    pad_action_dim: int | None = None
    pad_state_dim: int | None = None

    # P(load a goal image); of those, P(GT subgoal jpg) vs a future frame in [min, max) frames
    subgoal_prob: float = 0.25
    sample_from_gt_goal_prob: float = 0.25
    future_horizon_min: int = 30
    future_horizon_max: int = 120
    val_future_horizon: int | None = 72  # fixed future offset on the val split
    # optional world-model goal track: wm[t] = WM(src[t - wm_goal_horizon])
    wm_goal_video_key: str | None = None
    wm_goal_prob: float = 0.0
    wm_goal_horizon: int = 48
    wm_source_prob: float = 0.0

    video: ModalityConfig = Field(default_factory=_modality)
    state: ModalityConfig = Field(default_factory=_modality)
    action: ModalityConfig = Field(default_factory=_modality)
    language: ModalityConfig = Field(default_factory=_modality)
    subgoal: ExtendedModalityConfig = Field(
        default_factory=lambda: ExtendedModalityConfig.model_construct(
            modality_keys=["subgoal.egocentric"], delta_indices=[0], eval_delta_indices=[0], kwargs={},
        )
    )

    @model_validator(mode="after")
    def apply_keys(self) -> Self:
        if self.neck and "action.neck" not in self.action_key:
            self.action_key = self.action_key + ["action.neck"]
        self.video.modality_keys = list(self.image_keys)
        if self.wm_goal_video_key and (self.wm_goal_prob > 0 or self.wm_source_prob > 0):
            self.video.modality_keys.append(self.wm_goal_video_key)  # decoded for goals, never an observation
        self.state.modality_keys = self.state_key
        self.action.modality_keys = self.action_key
        self.language.modality_keys = self.instruction_key + self.subtask_prompt_key
        past = [-t * self.history_stride for t in range(self.num_past_frames, -1, -1)]
        self.video.delta_indices = self.video.eval_delta_indices = past
        self.state.delta_indices = self.state.eval_delta_indices = past
        self.action.delta_indices = self.action.eval_delta_indices = self.action_delta_indices()
        self.subgoal.kwargs.update(
            subgoal_prob=self.subgoal_prob,
            sample_from_gt_goal_prob=self.sample_from_gt_goal_prob,
            future_horizon=(self.future_horizon_min, self.future_horizon_max),
            val_future_horizon=self.val_future_horizon,
            wm_goal_video_key=self.wm_goal_video_key,
            wm_goal_prob=self.wm_goal_prob,
            wm_goal_horizon=self.wm_goal_horizon,
            wm_source_prob=self.wm_source_prob,
        )
        if self.subgoal_prob <= 0:
            self.subgoal_key = None
        return self

    def action_delta_indices(self) -> list[int]:
        return list(range(self.action_chunk_size))

    def get_modality_config(self) -> dict[str, ModalityConfig]:
        configs = {name: getattr(self, name) for name in ("video", "state", "action", "language")}
        if self.subgoal_key is not None:
            configs["subgoal"] = self.subgoal
        return configs

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        states = data["state"] if self.pad_state_dim is None else pad_to_len(data["state"], self.pad_state_dim)[0]
        if self.pad_action_dim is not None:
            actions, mask = pad_to_len(data["action"], self.pad_action_dim)
        else:
            actions, mask = data["action"], np.ones_like(data["action"], dtype=bool)
        is_training = kwargs.get("is_training", False)
        out: dict[str, Any] = {
            "observations": data["video"],  # (To, Tv, H, W, C)
            "states": states,
            "actions": actions,
            "actions_mask": mask,
            "instruction": self._maybe_paraphrase(data[self.instruction_key[0]][0], "tasks", is_training).lower(),
            "embodiment_tag": data["embodiment_tag"],
            "episode_index": data["episode_index"],
            "frame_index": data["frame_index"],
        }
        if self.subgoal_key is not None and data.get("subgoal") is not None:
            out["subgoal"] = data["subgoal"]  # (Tg, Tv, H, W, C)
        for key in ("goal_source", "goal_offset"):
            if data.get(key) is not None:
                out[key] = data[key]
        sk = self.subtask_prompt_key[0]
        if sk in data:
            out["sub_task"] = self._maybe_paraphrase(data[sk][0], "subtasks", is_training)
        return out


class PsixH1SonicRepackTransform(PsixG1SonicRepackTransform):
    """H1 packs: 12-D hands -> G1 14-D layout ([L6 0 | R6 0 | rest]); the two inserted action dims are masked."""

    dataset_name: str = "psix_h1_sonic"

    @staticmethod
    def hand12_to_14(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        z = np.zeros(x.shape[:-1] + (1,), dtype=x.dtype)
        return np.concatenate([x[..., :6], z, x[..., 6:12], z, x[..., 12:]], axis=-1)

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        data = {**data, "state": self.hand12_to_14(data["state"]), "action": self.hand12_to_14(data["action"])}
        out = super().__call__(data, **kwargs)
        out["actions_mask"][..., [6, 13]] = False
        return out


class PsixRelativeRepackTransform(PsixG1SonicRepackTransform):
    """Chunk of action_chunk_size absolutes (every action_stride frames) -> action_chunk_size-1 relative steps.
    variable_horizon: the number of steps follows the goal offset, clamped to [future_horizon_min//stride, chunk-1]."""

    action_chunk_size: int = 41
    action_stride: int = 1
    variable_horizon: bool = False

    def action_delta_indices(self) -> list[int]:
        return list(range(0, self.action_chunk_size * self.action_stride, self.action_stride))

    def truncate(self, raw: np.ndarray, goal_offset: int | None) -> np.ndarray:
        if not self.variable_horizon or goal_offset is None:
            return raw
        n = raw.shape[0] - 1
        t_min = max(1, min(self.future_horizon_min // self.action_stride, n))
        return raw[: int(np.clip(goal_offset // self.action_stride, t_min, n)) + 1]


class EgodexPsixRepackTransform(PsixRelativeRepackTransform):
    """egodex_psix packs: `action.pose` is the 48D world-frame absolute pose; `state.camera_extrinsic`
    rebuilds the relative-to-frame-0 camera-frame actions (convert_to_relative_actions)."""

    dataset_name: str = "egodex_psix"
    state_key: list[str] = Field(default_factory=lambda: ["state.pose"])
    action_key: list[str] = Field(default_factory=lambda: ["action.pose"])

    @model_validator(mode="after")
    def add_camera_extrinsic(self) -> Self:
        if "state.camera_extrinsic" not in self.state.modality_keys:
            self.state.modality_keys = self.state.modality_keys + ["state.camera_extrinsic"]
        return self

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        from psi.data.egodex.egodex_dataset import convert_to_relative_actions
        out = super().__call__(data, **kwargs)
        actions = self.truncate(np.asarray(data["action"], dtype=np.float32), data.get("goal_offset"))
        cam_ext = np.asarray(data["state.camera_extrinsic"], dtype=np.float32).reshape(4, 4)
        out["actions"] = convert_to_relative_actions(actions, cam_ext)
        out["actions_mask"] = np.ones_like(out["actions"], dtype=bool)
        return out


EEPOSE_ACTION_KEYS_G1 = [
    "action.wrists.left.xyz", "action.wrists.left.rpy",
    "action.wrists.right.xyz", "action.wrists.right.rpy",
    "action.hands.left_thumb.xyz", "action.hands.left_index.xyz", "action.hands.left_middle.xyz",
    "action.hands.left_ring.xyz", "action.hands.left_little.xyz",
    "action.hands.right_thumb.xyz", "action.hands.right_index.xyz", "action.hands.right_middle.xyz",
    "action.hands.right_ring.xyz", "action.hands.right_little.xyz",
]
EEPOSE_ACTION_KEYS_H1 = [
    "action.wrists.left.xyz", "action.wrists.left.rpy",
    "action.wrists.right.xyz", "action.wrists.right.rpy",
    "action.hands.left_thumb.xyz", "action.hands.left_index.xyz", "action.hands.left_middle_finger.xyz",
    "action.hands.left_ring_finger.xyz", "action.hands.left_little_finger.xyz",
    "action.hands.right_thumb.xyz", "action.hands.right_index.xyz", "action.hands.right_middle_finger.xyz",
    "action.hands.right_ring_finger.xyz", "action.hands.right_little_finger.xyz",
]
FINGERS = ("thumb", "index", "middle", "ring", "little")


class PsixRelativeEEPoseRepackTransform(PsixRelativeRepackTransform):
    """Humanoid packs -> 48D egodex-layout relative eepose (per hand: wrist xyz(3) + wrist 6d(6) + 5 tips x3).
    Three-finger (Dex3) episodes carry zero ring/little columns."""

    action_key: list[str] = Field(default_factory=lambda: list(EEPOSE_ACTION_KEYS_G1))

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        from scipy.spatial.transform import Rotation as R
        out = super().__call__(data, **kwargs)
        raw = self.truncate(np.asarray(data["action"], dtype=np.float32), data.get("goal_offset"))
        named = {k: raw[:, 3 * i:3 * i + 3] for i, k in enumerate(self.action_key)}
        n = raw.shape[0] - 1

        def wrist(side):
            xyz = named[f"action.wrists.{side}.xyz"]
            rot = R.from_euler("xyz", named[f"action.wrists.{side}.rpy"]).as_matrix()
            rel = rot[1:] @ rot[0].T
            return np.concatenate([xyz[1:] - xyz[0:1], rel[:, :, 0], rel[:, :, 1]], axis=1)

        def tip(name):
            for k in (f"action.hands.{name}.xyz", f"action.hands.{name}_finger.xyz"):
                if k in named:
                    return named[k][1:] - named[k][0:1]
            return np.zeros((n, 3), dtype=np.float32)

        blocks = []
        for side in ("left", "right"):
            blocks += [wrist(side)] + [tip(f"{side}_{f}") for f in FINGERS]
        out["actions"] = np.concatenate(blocks, axis=1).astype(np.float32)
        out["actions_mask"] = np.ones_like(out["actions"], dtype=bool)
        return out


class MixedRepackTransform(RepackTransform):
    """Dispatches by embodiment tag; the attribute name is the tag (and the CLI / dataset_paths label)."""

    dataset_name: str | None = None
    pad_action_dim: int | None = None
    pad_state_dim: int | None = None
    action_chunk_size: int | None = None

    psix_g1_sonic: PsixG1SonicRepackTransform = Field(default_factory=PsixG1SonicRepackTransform)
    psix_h1_sonic: PsixH1SonicRepackTransform = Field(default_factory=PsixH1SonicRepackTransform)
    psix_g1_sonic_neck: PsixG1SonicRepackTransform = Field(
        default_factory=lambda: PsixG1SonicRepackTransform(dataset_name="psix_g1_sonic_neck", neck=True)
    )
    egodex_psix: EgodexPsixRepackTransform = Field(default_factory=EgodexPsixRepackTransform)

    def sub_repacks(self) -> dict[str, RepackTransform]:
        return {name: getattr(self, name) for name in self.model_fields if isinstance(getattr(self, name), RepackTransform)}

    @model_validator(mode="after")
    def propagate(self) -> Self:
        for sub in self.sub_repacks().values():
            if self.pad_action_dim is not None:
                sub.pad_action_dim = self.pad_action_dim
            if self.pad_state_dim is not None:
                sub.pad_state_dim = self.pad_state_dim
            if self.action_chunk_size is not None:
                sub.action_chunk_size = self.action_chunk_size
                sub.apply_keys()
        if self.dataset_name is None:
            self.dataset_name = "+".join(sub.dataset_name for sub in self.sub_repacks().values())
        return self

    def get_all_modality_configs(self, dataset_names: list[str]) -> dict[str, dict[str, ModalityConfig]]:
        return {name: getattr(self, name).get_modality_config() for name in dataset_names}

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return getattr(self, data["embodiment_tag"])(data, **kwargs)


# ----------------------------------------------------------------------------------
# Field transforms
# ----------------------------------------------------------------------------------

class StateNoiseTransform(ModalityTransform):
    """N(0, std) on the min_max-normalized state, constant dims skipped, clipped to [-1, 1]. Train only."""
    std: float = 0.0
    normalization_modes: dict[str, str] = Field(default_factory=dict)
    _live: dict[str, torch.Tensor] = PrivateAttr(default_factory=dict)

    def set_metadata(self, dataset_metadata):
        super().set_metadata(dataset_metadata)
        for key in self.apply_to:
            if self.normalization_modes.get(key) != "min_max":
                continue
            modality, k = key.split(".")
            d = getattr(dataset_metadata.statistics, modality)[k].model_dump()
            self._live[key] = torch.tensor(d["max"]) != torch.tensor(d["min"])

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.std <= 0:
            return data
        for key, live in self._live.items():
            if key in data:
                x = data[key]
                data[key] = torch.clamp(x + torch.randn_like(x) * self.std * live.to(x.dtype), -1.0, 1.0)
        return data


class PsixG1SonicFieldTransform(FieldTransform):
    video_apply_to: list[str] = Field(default_factory=lambda: ["video.egocentric"])
    state_norm_mode: str = "min_max"
    action_norm_mode: str = "min_max"
    state_noise_std: float = 0.0

    state_to_tensor: StateActionToTensor = Field(
        default_factory=lambda: StateActionToTensor(input_dtypes={}, output_dtype={}, apply_to=[])
    )
    state_transform: StateActionTransform = Field(
        default_factory=lambda: StateActionTransform(
            normalization_modes={}, target_rotations={}, normalization_statistics={}, modality_metadata={}, apply_to=[],
        )
    )
    state_noise: StateNoiseTransform = Field(default_factory=lambda: StateNoiseTransform(apply_to=[]))
    action_to_tensor: StateActionToTensor = Field(
        default_factory=lambda: StateActionToTensor(input_dtypes={}, output_dtype={}, apply_to=[])
    )
    action_transform: StateActionTransform = Field(
        default_factory=lambda: StateActionTransform(
            normalization_modes={}, target_rotations={}, normalization_statistics={}, modality_metadata={}, apply_to=[],
        )
    )
    concat: ConcatTransform = Field(
        default_factory=lambda: ConcatTransform(
            video_concat_order=[], state_concat_order=[], action_concat_order=[], subgoal_concat_order=[],
        )
    )

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return data

    def _map_action(self, action: torch.Tensor, fn) -> np.ndarray:
        meta = self.action_transform.modality_metadata
        out = fn({k: v.clone() for k, v in split_by_modality(action, meta).items()})
        return np.concatenate([np.asarray(out[k]) for k in meta if k in out], axis=-1)

    def denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        return self._map_action(action, self.action_transform.unapply)

    def normalize_action(self, action: torch.Tensor) -> np.ndarray:
        return self._map_action(action, self.action_transform.apply)

    def get_transform(
        self, image_keys: list[str], state_key: list[str], action_key: list[str], subgoal_keys: list[str] | None = None,
    ) -> ComposedModalityTransform:
        subgoal_keys = subgoal_keys or []
        for prefix, keys in (("video_", image_keys), ("state_", state_key), ("action_", action_key), ("subgoal_", subgoal_keys)):
            for name in self.model_fields:
                t = getattr(self, name)
                if name.startswith(prefix) and hasattr(t, "apply_to"):
                    t.apply_to = keys
        self.state_transform.normalization_modes = {k: self.state_norm_mode for k in state_key}
        self.action_transform.normalization_modes = {k: self.action_norm_mode for k in action_key}
        self.state_noise.std = self.state_noise_std
        self.state_noise.normalization_modes = self.state_transform.normalization_modes
        self.concat.video_concat_order = self.video_apply_to
        self.concat.state_concat_order = state_key
        self.concat.action_concat_order = action_key
        self.concat.subgoal_concat_order = subgoal_keys
        for name in self.model_fields:
            t = getattr(self, name)
            if hasattr(t, "output_dtypes") and hasattr(t, "apply_to"):
                t.output_dtypes = {k: torch.float32 for k in t.apply_to}
        return ComposedModalityTransform(
            transforms=[getattr(self, name) for name in self.model_fields if isinstance(getattr(self, name), ModalityTransform)]
        )


class MixedFieldTransform(FieldTransform):
    psix_g1_sonic: PsixG1SonicFieldTransform = Field(default_factory=PsixG1SonicFieldTransform)
    psix_h1_sonic: PsixG1SonicFieldTransform = Field(default_factory=PsixG1SonicFieldTransform)
    psix_g1_sonic_neck: PsixG1SonicFieldTransform = Field(default_factory=PsixG1SonicFieldTransform)
    egodex_psix: PsixG1SonicFieldTransform = Field(default_factory=PsixG1SonicFieldTransform)

    def get_all_transforms(self, repack: MixedRepackTransform, dataset_names: list[str]) -> dict[str, ComposedModalityTransform]:
        out = {}
        for name in dataset_names:
            sub = getattr(repack, name)
            out[name] = getattr(self, name).get_transform(sub.image_keys, sub.state_key, sub.action_key, sub.subgoal_key)
        return out

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return data


# ----------------------------------------------------------------------------------
# Pretrain (VLM + FAST tokens on relative eepose)
# ----------------------------------------------------------------------------------

class PsixPretrainMixedRepackTransform(MixedRepackTransform):
    dataset_name: str = "psix_pretrain"
    psix_g1_sonic: PsixRelativeEEPoseRepackTransform = Field(default_factory=PsixRelativeEEPoseRepackTransform)
    psix_h1_sonic: PsixRelativeEEPoseRepackTransform = Field(
        default_factory=lambda: PsixRelativeEEPoseRepackTransform(
            dataset_name="psix_h1_sonic", action_key=list(EEPOSE_ACTION_KEYS_H1),
        )
    )
    psix_g1_sonic_neck: PsixRelativeEEPoseRepackTransform = Field(
        default_factory=lambda: PsixRelativeEEPoseRepackTransform(dataset_name="psix_g1_sonic_neck")
    )


class PsixPretrainFieldTransform(PsixG1SonicFieldTransform):
    """Loader-side action normalization off (relative actions are built from raw poses in the repack);
    the 48D relative actions are normalized here with the egodex stats."""

    stat_path: str = "assets/stats/egodex_stat_all_10hz_40.json"
    stat_action_key: str = "egodex"
    action_norm_type: str = "bounds_q99"
    _norm: ActionStateTransform = PrivateAttr(default=None)

    @model_validator(mode="after")
    def init_norm(self) -> Self:
        self._norm = ActionStateTransform(
            stat_path=self.stat_path, stat_action_key=self.stat_action_key, action_norm_type=self.action_norm_type,
        )
        return self

    def get_transform(self, image_keys, state_key, action_key, subgoal_keys=None) -> ComposedModalityTransform:
        composed = super().get_transform(image_keys, state_key, action_key, subgoal_keys)
        self.action_transform.apply_to = []
        self.action_transform.normalization_modes = {}
        return composed

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return self._norm(data) if "actions" in data else data

    def denormalize(self, normalized):
        return self._norm.denormalize(normalized)

    @property
    def action_min(self):
        return self._norm.action_min

    @property
    def action_max(self):
        return self._norm.action_max


class PsixPretrainMixedFieldTransform(MixedFieldTransform):
    psix_g1_sonic: PsixPretrainFieldTransform = Field(default_factory=PsixPretrainFieldTransform)
    psix_h1_sonic: PsixPretrainFieldTransform = Field(default_factory=PsixPretrainFieldTransform)
    psix_g1_sonic_neck: PsixPretrainFieldTransform = Field(default_factory=PsixPretrainFieldTransform)
    egodex_psix: PsixPretrainFieldTransform = Field(default_factory=PsixPretrainFieldTransform)

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        return getattr(self, data["embodiment_tag"])(data, **kwargs)


class PsixPretrainFastModelTransform(PsixModelTransform):
    """[current image] "Task: ... [. Subtask: ...]" [goal image] -> FAST action tokens as the assistant reply."""

    def __call__(self, data, vlm_processor=None, action_tokenizer=None, no_aug=False, is_eval=False, **kwargs):
        if vlm_processor is None or action_tokenizer is None:
            return {"raw_actions": data["actions"], **data}

        t1 = self.image_transform(no_aug, data["observations"].shape[-3:-1])
        images = [t1(img) for img in self.to_chw_uint8(data["observations"])]
        goal = [t1(img) for img in self.to_chw_uint8(data["subgoal"])] if data.get("subgoal") is not None else []
        instruction = self.instruction(data)
        tokenized_action = action_tokenizer(data["actions"])

        content = [{"type": "image", "image": images[-1]}, {"type": "text", "text": instruction}]
        content += [{"type": "image", "image": img} for img in goal]
        message = [{"role": "user", "content": content}]
        if not is_eval:
            message.append({"role": "assistant", "content": [{"type": "text", "text": tokenized_action}]})
        inputs = vlm_processor(
            text=[vlm_processor.apply_chat_template(message, tokenize=False, add_generation_prompt=is_eval)],
            images=[self.fetch_image(img) for img in images[-1:] + goal],
            padding=True,
            return_tensors="pt",
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        if not is_eval:
            num_answer = len(vlm_processor.tokenizer(tokenized_action)["input_ids"])
            labels = copy.deepcopy(inputs["input_ids"])
            labels[:, : -(num_answer + 2)] = IGNORE_INDEX
            inputs["labels"] = labels

        inputs["raw_actions"] = data["actions"]
        inputs["observations"] = np.stack([img.permute(1, 2, 0).numpy() for img in images])
        inputs["instruction"] = instruction
        inputs["dataset_name"] = inputs["embodiment_tag"] = data["embodiment_tag"]
        if data.get("goal_source") is not None:
            inputs["goal_source"] = data["goal_source"]
        return inputs
