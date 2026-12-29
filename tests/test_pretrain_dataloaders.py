from types import SimpleNamespace

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from psi.config.data_egodex import EgoDexDataConfig
from psi.trainers import pretrain


def test_pretrain_single_dataset_shuffles_only_training(monkeypatch):
    # Inspect samplers without starting workers or requiring fork support.
    def loader(*args, multiprocessing_context=None, **kwargs):
        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(pretrain, "DataLoader", loader)
    trainer = pretrain.PretrainTrainer.__new__(pretrain.PretrainTrainer)
    trainer.cfg = SimpleNamespace(
        seed=7,
        data=EgoDexDataConfig.model_construct(root_dir="unused"),
        train=SimpleNamespace(train_batch_size=4, val_batch_size=2),
    )
    trainer.tokenizer = SimpleNamespace(model_max_length=64, pad_token_id=0)

    train, val = trainer.create_dataloaders(range(13), range(5))

    assert isinstance(train.sampler, RandomSampler)
    assert train.generator.initial_seed() == 7
    assert len(train) == 3
    assert isinstance(val.sampler, SequentialSampler)
    assert len(val) == 3
