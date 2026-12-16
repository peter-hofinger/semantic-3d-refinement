"""ScanNet++ settings, read from a YAML file (see configs/scannetpp.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DownloadConfig:
    """What to fetch from the ScanNet++ server."""

    root_url: str
    assets: list[str]
    metadata: bool = True


@dataclass
class PrepareConfig:
    """How to turn a raw scene into backbone input."""

    num_frames: int = 20
    sampling: str = "uniform"
    long_side: int = 504
    patch_size: int = 14


@dataclass
class ScannetppConfig:
    """Paths, split name -> scene ids, and settings for ScanNet++."""

    data_root: Path
    output_root: Path
    splits: dict[str, list[str]]
    download: DownloadConfig
    prepare: PrepareConfig = field(default_factory=PrepareConfig)

    def scenes(self, names: list[str]) -> list[str]:
        """Scene ids of the named splits, in config order."""
        unknown = set(names) - set(self.splits)
        if unknown:
            msg = f"unknown splits {sorted(unknown)}, have {list(self.splits)}"
            raise ValueError(msg)
        return [s for name in names for s in self.splits[name]]


def load_config(path: Path) -> ScannetppConfig:
    """Read a ScanNet++ config file; a scene may sit in at most one split."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    splits = {str(n): [str(s) for s in (ids or [])] for n, ids in raw["splits"].items()}
    seen = [s for ids in splits.values() for s in ids]
    shared = sorted({s for s in seen if seen.count(s) > 1})
    if shared:
        msg = f"scenes in more than one split: {shared}"
        raise ValueError(msg)
    return ScannetppConfig(
        data_root=Path(raw["data_root"]),
        output_root=Path(raw["output_root"]),
        splits=splits,
        download=DownloadConfig(**raw["download"]),
        prepare=PrepareConfig(**raw.get("prepare", {})),
    )
