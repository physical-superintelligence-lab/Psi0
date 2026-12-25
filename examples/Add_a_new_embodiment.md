## Add a new embodiment (psix data path)

A psix embodiment is a LeRobot pack whose `meta/modality.json` maps its parquet columns to the
`state.*` / `action.*` / `video.*` / `subgoal.*` / `annotation.*` keys the loader reads. Packs that share
a tag must have identical modality configs and shapes; a different hand, state layout or camera resolution
means a new tag (that is why `psix_g1_sonic`, `psix_h1_sonic` and `psix_g1_sonic_neck` are separate).

1. **Tag** — add it to `src/psi/data/gear/schema/embodiment_tags.py`:

    ```python
    class EmbodimentTag(Enum):
        ...
        PSIX_G1_SONIC_NECK = "psix_g1_sonic_neck"
    ```

2. **Pack metadata** — `meta/modality.json` of the pack (the `*_norm_stats.json` written at train time and
   the per-key min/max normalization come from `meta/stats.json`, computed over train+val and shared by both
   splits):

    ```json
    {
        "state":  {"joint_positions": {"original_key": "observation.state", "start": 0, "end": 45}},
        "action": {"hand_joints":     {"original_key": "action.hand_joints", "start": 0, "end": 14},
                   "body_token_v1_1": {"original_key": "action.body_token_v1_1", "start": 0, "end": 64},
                   "neck":            {"original_key": "action.neck", "start": 0, "end": 2}},
        "video":  {"egocentric": {"original_key": "observation.images.egocentric"}},
        "subgoal": {"egocentric": {"original_key": "sub_goal_image_path"}},
        "annotation": {"human_instruction": {"original_key": "task_description"},
                       "sub_task": {"original_key": "subtask_prompt"}}
    }
    ```

3. **Repack transform** (`src/psi/config/transform_psix.py`) — one per tag, keyed by the tag name. Reuse
   `PsixG1SonicRepackTransform(dataset_name=..., neck=...)` when the columns only differ in which keys are
   present; subclass it when the arrays need reshaping (see `PsixH1SonicRepackTransform`, which widens the
   12-D H1 hands to the 14-D G1 layout and masks the inserted dims). Then add an attribute **named exactly
   like the tag** to both mixed transforms:

    ```python
    class MixedRepackTransform(RepackTransform):
        ...
        psix_g1_sonic_neck: PsixG1SonicRepackTransform = Field(
            default_factory=lambda: PsixG1SonicRepackTransform(dataset_name="psix_g1_sonic_neck", neck=True)
        )

    class MixedFieldTransform(FieldTransform):
        ...
        psix_g1_sonic_neck: PsixG1SonicFieldTransform = Field(default_factory=PsixG1SonicFieldTransform)
    ```

   If the pack should also take part in the FAST pretrain (48-D relative eepose), add it to
   `PsixPretrainMixedRepackTransform` (as a `PsixRelativeEEPoseRepackTransform`, with the pack's eepose
   column names as `action_key`) and to `PsixPretrainMixedFieldTransform`.

4. **Data config** (`src/psi/config/data_psix.py`) — the mixture indexes `metadata_versions[tag]` and
   `fps[tag]`, so add the new tag to both dicts.

5. **Launch** — packs are given as `tag:path`, per-tag flags use the tag with dashes, and packs with
   different action/state widths mix through `pad-action-dim` / `pad-state-dim` (padded dims are masked
   in the loss; `model.action-dim` / `model.odim` must equal them):

    ```bash
    --data.dataset-paths psix_g1_sonic:$ROOT/g1_sonic/train psix_g1_sonic_neck:$ROOT/g1_sonic_neck/train \
    --data.dataset-weights 7513440 612555 \
    --data.transform.repack.psix-g1-sonic-neck.action-key action.hand_joints action.body_token_v1_1 action.neck \
    --data.transform.repack.pad-action-dim=80 --data.transform.repack.pad-state-dim=45 \
    --model.action-dim=80 --model.odim=45
    ```

   `scripts/train/psix/posttrain-humanoid-psix.sh` is the reference for a three-tag mixture;
   `scripts/test/test_load_lerobot.py <pack>` prints a pack's columns and shapes for a quick check.
