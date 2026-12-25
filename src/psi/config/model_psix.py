from psi.config.model_psi0 import Psi0ModelConfig


class PsixModelConfig(Psi0ModelConfig):
    # action = hand14 + body_token64 (+ neck2) padded to 80; state = joint_positions padded to 45
    action_dim: int = 80
    action_chunk_size: int = 30
    action_exec_horizon: int = 30
    odim: int = 45
    n_conditions: int = 0
    view_feature_dim: int = 2048  # Qwen3-VL-2B text hidden size
    state_feature_dropout: float = 0.0

    # qwen3vl image token budget, must match transform.model.{min,max}_pixels
    max_pixels: int = 16384 * 32 * 32
    min_pixels: int = 4 * 32 * 32
