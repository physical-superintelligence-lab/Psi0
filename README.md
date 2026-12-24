<h1 align="center">Ψ: An Open Foundation Model <br/> Towards Universal Humanoid Loco-Manipulation
</h1>

<p align="center">
  <img src="assets/media/teaser.jpg" alt="Psi0 teaser image" />
</p>

Ψ currently contains two models:

- **[Ψ₀](README_PSI0.md)**: an open vision-language-action (VLA) model for dexterous humanoid
  loco-manipulation. It learns task semantics and visual representations from large-scale human
  egocentric video, then the dynamics of the robot from teleoperated humanoid data.
  [Paper](https://arxiv.org/abs/2603.12263) · [Project page](https://psi-lab.ai/Psi0)
- **[Ψ₀.₁](README_PSI01.md)**: a steerable humanoid VLA for long-horizon loco-manipulation. A predictor
  turns the instruction into an image of the near future, and the VLA turns that image into
  whole-body actions executed by [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl).
  [Paper](https://arxiv.org/abs/2612.06431) · [Project page](https://psi-lab.ai/Psi01)

For both models we release the base checkpoints (the pre-trained VLM and the post-trained action
expert), the training data, the recipes to pre-train, post-train and fine-tune them, and the code to
deploy them on a Unitree G1.

| Model | Guide | Checkpoints | Data |
|---|---|---|---|
| Ψ₀ | [README_PSI0.md](README_PSI0.md) | [psi-model](https://huggingface.co/USC-PSI-Lab/psi-model) | [psi-data](https://huggingface.co/datasets/USC-PSI-Lab/psi-data) |
| Ψ₀.₁ | [README_PSI01.md](README_PSI01.md) | [psix-model](https://huggingface.co/USC-PSI-Lab/psix-model) | [psix-data](https://huggingface.co/datasets/USC-PSI-Lab/psix-data) |

Both models share one environment; see the Ψ₀ [installation](README_PSI0.md#installation).

## 📢 News & Updates

- [x] [2026-11-28] 🚀 Released Ψ₀.₁: code, base and fine-tuned [checkpoints](README_PSI01.md#checkpoints), ~100 h of converted humanoid SONIC data, and the predictor model. See [README_PSI01.md](README_PSI01.md).
- [x] [2026-09-13] Released new Psi-0 [checkpoints](README_PSI0.md#checkpoints) specifically trained for [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) and its training recipes: [post-train](scripts/train/psi0/posttrain-psix-unifolm-g1-sonic1.0.sh) and [fine-tune](scripts/train/psi0/finetune-sonic-psi-dream-baseline.sh). Checkout out this [release node](examples/psi0_for_sonic.md).
- [x] [2026-08-30] Released [SIMPLE SONIC wholebody training recipe](scripts/train/psi0/finetune-sonic-simple-psi0.sh).
- [x] [2026-08-30] Released [docker support](README_PSI0.md#docker-support).
- [x] [2026-07-14] Released DreamZero baseline for SIMPLE.
- [x] [2026-06-13] Released SONIC integration for Psi-0.
- [x] [2026-06-03] 🎉🎉🎉 Psi-0 won the Best Paper Award at the 2nd 3D-LLM/VLA Workshop at CVPR 2026.

## Citation

If you find our work useful, please cite:

```
@article{wei2026psi0,
  title={{$\Psi_0$}: An Open Foundation Model Towards Universal Humanoid Loco-Manipulation},
  author={Wei, Songlin and Jing, Hongyi and Li, Boqian and Zhao, Zhenyu and Mao, Jiageng and Ni, Zhenhao and He, Sicheng and Liu, Jie and Liu, Xiawei and Kang, Kaidi and others},
  journal={arXiv preprint arXiv:2603.12263},
  year={2026}
}

@misc{jing2026psi01steerablehumanoidvla,
      title={${\Psi}_{0.1}$: A Steerable Humanoid VLA Model for Long-Horizon Loco-Manipulation},
      author={Hongyi Jing and Jionghao Wang and Songlin Wei and Weiduo Yuan and Liang Heng and Haoyi Lin and Yunwan Fu and Junsoo Kim and Andrew Park and Xiawei Liu and Muchen Xu and Xin Li and Wenping Wang and Di Huang and Yue Wang},
      year={2026},
      eprint={2612.06431},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.06431},
}
```

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
