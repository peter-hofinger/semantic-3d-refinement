from pathlib import Path

import pytest

from src.loaders.scannetpp.config import load_config

HEADER = "data_root: d\noutput_root: o\ndownload: {root_url: u, assets: []}\nsplits:\n"


def test_repo_split_covers_nvs_sem_val_once() -> None:
    cfg = load_config(Path("configs/scannetpp.yaml"))
    sizes = {name: len(ids) for name, ids in cfg.splits.items()}
    assert sizes == {"dev": 5, "val": 20, "test": 25}
    assert len(set(cfg.scenes(["dev", "val", "test"]))) == 50
    assert cfg.scenes(["dev"])[:2] == ["7b6477cb95", "5ee7c22ba0"]


def test_config_rejects_scene_in_two_splits(tmp_path: Path) -> None:
    path = tmp_path / "scannetpp.yaml"
    path.write_text(HEADER + "  dev: [a, b]\n  val: [b]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one split"):
        load_config(path)


def test_unknown_split_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "scannetpp.yaml"
    path.write_text(HEADER + "  dev: [a]\n  val: []\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.scenes(["val", "dev"]) == ["a"]
    with pytest.raises(ValueError, match="unknown splits"):
        cfg.scenes(["stress"])
