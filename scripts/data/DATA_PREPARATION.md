# Data preparation

The data of the Ψ₀.₁ image world model
([Psi01-ImgWM](https://github.com/physical-superintelligence-lab/Psi01-ImgWM)) and subtask predictor
([`src/psi/psix_hlp`](../../src/psi/psix_hlp/README.md)):

```shell
python scripts/data/prepare_psix_data.py
```

It prepares `.data/psix_lerobot` (`--root` names another folder), and a rerun continues.
`--only robot,finetune` leaves out the human video, which is converted from the official releases and needs
from you:

- Python 3.11 with the converter's packages, plus `ffmpeg` and `ffprobe`:

  ```shell
  python3.11 -m venv .venv-human-data && .venv-human-data/bin/pip install -r scripts/data/human_data_requirements.txt
  ```

- for EgoVerse, its [official environment](https://github.com/GaTech-RL2/EgoVerse#data-downloading) with read
  access: `--egoverse-python <its Python>`.

## Check

The command ends with one line per pack; every line should read `ready` or `already there`:

```
.data/psix_lerobot
  g1_sonic                             ready
  h1_sonic                             ready
  g1_sonic_neck                        ready
  pnp_steering                         ready
  long_horizon_steering                ready
  human/egodex/train                   ready
  human/egoverse_mecka/train           skipped: needs --egoverse-python, ...
```

To compare the packs with the ones that were trained on:

```shell
python scripts/data/prepare_psix_data.py --check
```

It needs `zstd`. Every pack should print `ok`; one that is not there prints `not prepared`:

```
g1_sonic/train: 11346 episodes, ok
g1_sonic/val: 596 episodes, ok
g1_sonic_neck/train: 641 episodes, ok
...
```

## Layout

```
.data/psix_lerobot/
├── g1_sonic/{train,val}    h1_sonic/{train,val}    g1_sonic_neck/{train,val}      robot
├── pnp_steering/{train,val}    long_horizon_steering/{train,val}                  fine-tuning
└── human/{egodex/train, egoverse_mecka/{train,val}, egoverse_scale/{train,val}, egoverse_scale_aria/train}
```

Every pack is a LeRobot v2.1 directory plus `meta/psix.json`. Both repositories read this folder; a pack can be a
symlink.

## Your own data

A pack has `meta/{info.json,episodes.jsonl,tasks.jsonl}` and, per episode, one
`data/chunk-*/episode_*.parquet` and one `videos/chunk-*/observation.images.egocentric/episode_*.mp4`. Besides
`episode_index`, `frame_index`, `timestamp`, `task_index` and `task_description`, every frame has six subtask
columns:

| Column | Value |
| --- | --- |
| `subtask_prompt` | the subtask the frame belongs to; blank in an unannotated episode |
| `sub_task_index` | that subtask's number in the episode, from 0 |
| `sub_goal_frame_index` | the subtask's last frame |
| `sub_task_delta` | seconds from this frame to that last frame |
| `next_subtask` | the following subtask; `__done__` after the last one, blank when the recording cuts it off |
| `prev_subtask` | the subtask before; blank in the first subtask |

An episode without subtask annotation keeps the columns, with `subtask_prompt` blank, `sub_task_index` 0 and
`sub_goal_frame_index` its last frame. It still fine-tunes the image world model, which then predicts the
future image from the task alone; the subtask predictor needs the annotation.

`meta/tasks.jsonl` has one row per task, `{"task_index", "task", "description"}`: `task` is a short name and
`description` the instruction, which every frame of the task repeats as its `task_description`.
`meta/episodes.jsonl` has `episode_index`, `length`, `tasks` (`[task_index]`) and `embodiment_tag` per episode.
The tag is the robot's name in the subtask predictor's prompt: a released one (`psix_g1_sonic_neck`) or your own.

The videos can have any frame rate and resolution: each parquet row is one video frame, and `meta/info.json`
gives the `fps` (a frame's `timestamp` is `frame_index / fps`) and the video's `shape`. The models sample
frames by time and resize them, so keep the videos as recorded.

Then write `meta/psix.json`, for `train` and for `val`:

```shell
python scripts/data/make_psix_meta.py <your pack>/train --agent g1 --camera zed_mini_neck --control teleop
python scripts/data/make_psix_meta.py <your pack>/val --agent g1 --camera zed_mini_neck --control teleop
```

For `--camera`, name the listed camera closest to yours: `zed_mini_neck` for a wide view (16:9, 7:4;
`zed_mini` when the head is fixed), `realsense` for 4:3.

Put the pack under the data root and name it `my_robot` in ImgWM's `robot.toml` and in the subtask predictor's
[`finetune_psix_hlp_robot_config.py`](../../src/psi/config/train/finetune_psix_hlp_robot_config.py).
