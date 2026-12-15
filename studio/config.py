# -*- coding: utf-8 -*-
"""Portable path discovery and configuration persistence for VoiceForge Studio."""

import json
import os

from studio.core.file_safety import atomic_text
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union


def _looks_like_gsv_root(path: Path) -> bool:
    """Return True if path contains a standard GPT-SoVITS integration layout."""
    if not path or not path.exists() or not path.is_dir():
        return False
    has_core = (path / "GPT_SoVITS").is_dir() and (path / "tools").is_dir()
    has_runtime = (path / "runtime" / "python.exe").is_file() or (path / "webui.py").is_file()
    return has_core and has_runtime


def to_portable_path(path: Union[str, Path], base: Path) -> str:
    """Convert a path under base into a forward-slash relative path, or forward-slash absolute string."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(base.resolve())
        return rel.as_posix()
    except Exception:
        return p.as_posix()


def resolve_portable_path(path_value: Union[str, Path], base: Path) -> Path:
    """Resolve a portable relative path against base, or return absolute Path unchanged."""
    p = Path(str(path_value))
    if p.is_absolute():
        return p
    return (base / p).resolve()


def _detect_studio_root() -> Path:
    env_root = os.environ.get("VOICEFORGE_ROOT")
    if env_root:
        p = Path(env_root).resolve()
        if p.exists():
            return p
    return Path(__file__).resolve().parent.parent


def _read_config_json(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@dataclass
class StudioSettings:
    """Central runtime configuration with portable relative path discovery."""

    studio_root: Path = field(default_factory=_detect_studio_root)
    gsv_root: Optional[Path] = None
    data_dir: Optional[Path] = None
    voices_dir: Optional[Path] = None
    jobs_dir: Optional[Path] = None
    outputs_dir: Optional[Path] = None
    indextts2_dir: Optional[Path] = None
    config_file: Optional[Path] = None
    studio_port: int = 9876
    gsv_api_port: int = 9880
    indextts2_port: int = 9882
    allow_network_downloads: bool = False

    def __post_init__(self) -> None:
        self.studio_root = Path(self.studio_root).resolve()
        if self.config_file is None:
            self.config_file = self.studio_root / "studio_config.json"

        cfg = _read_config_json(self.config_file)
        for name in ("studio_port", "gsv_api_port", "indextts2_port"):
            try:
                value = int(cfg.get(name, getattr(self, name)))
                if 1 <= value <= 65535:
                    setattr(self, name, value)
            except (ValueError, TypeError, OverflowError):
                pass
        self.allow_network_downloads = False

        if self.gsv_root is None:
            self.gsv_root = self._discover_gsv_root(cfg)
        elif isinstance(self.gsv_root, str):
            self.gsv_root = Path(self.gsv_root).resolve()

        if self.data_dir is None:
            raw_data = cfg.get("data_dir")
            if not isinstance(raw_data, str) or not raw_data.strip() or "\x00" in raw_data:
                raw_data = "studio_data"
            self.data_dir = resolve_portable_path(raw_data, self.studio_root)
        self.voices_dir = self.voices_dir or (self.data_dir / "voices")
        self.jobs_dir = self.jobs_dir or (self.data_dir / "jobs")
        self.outputs_dir = self.outputs_dir or (self.data_dir / "outputs")
        if self.indextts2_dir is None:
            raw_idx = cfg.get("indextts2_dir")
            if not isinstance(raw_idx, str) or not raw_idx.strip() or "\x00" in raw_idx:
                raw_idx = "engines/indextts2"
            self.indextts2_dir = resolve_portable_path(raw_idx, self.studio_root)

        self.ensure_directories()

    def _discover_gsv_root(self, cfg: Dict[str, Any]) -> Optional[Path]:
        candidates = []
        env_gsv = os.environ.get("GSV_ROOT")
        cfg_gsv = cfg.get("gsv_root")
        if isinstance(cfg_gsv, str) and cfg_gsv and "\x00" not in cfg_gsv:
            candidates.append(resolve_portable_path(cfg_gsv, self.studio_root))
        if env_gsv:
            candidates.append(Path(env_gsv))
        # Portable layouts: studio sits inside GSV root or as sibling
        candidates.append(self.studio_root)
        candidates.append(self.studio_root.parent)
        # Sibling detection
        try:
            for child in sorted(self.studio_root.parent.iterdir()):
                if "gpt-sovits" in child.name.lower() and child.is_dir():
                    candidates.append(child)
        except OSError:
            pass
        if self.studio_root.anchor:
            try:
                candidates.extend(sorted(Path(self.studio_root.anchor).glob("GPT-SoVITS*")))
            except OSError:
                pass

        for cand in candidates:
            try:
                resolved = cand.resolve()
            except Exception:
                continue
            if _looks_like_gsv_root(resolved):
                return resolved
        return None

    def ensure_directories(self) -> None:
        for d in (self.data_dir, self.voices_dir, self.jobs_dir, self.outputs_dir, self.indextts2_dir):
            if d is not None:
                d.mkdir(parents=True, exist_ok=True)

    def save_config(self) -> None:
        assert self.config_file is not None
        payload: Dict[str, Any] = {
            "gsv_root": to_portable_path(self.gsv_root, self.studio_root) if self.gsv_root else "",
            "data_dir": to_portable_path(self.data_dir, self.studio_root) if self.data_dir else "studio_data",
            "indextts2_dir": (
                to_portable_path(self.indextts2_dir, self.studio_root)
                if self.indextts2_dir
                else "engines/indextts2"
            ),
            "studio_port": self.studio_port,
            "gsv_api_port": self.gsv_api_port,
            "indextts2_port": self.indextts2_port,
            "allow_network_downloads": self.allow_network_downloads,
        }
        atomic_text(self.config_file, json.dumps(payload, ensure_ascii=False, indent=2))

    def set_gsv_root(self, new_root: Union[str, Path]) -> bool:
        raw = str(new_root).strip()
        if not raw or raw.startswith(("\\\\", "//")) or "\x00" in raw:
            return False
        cand = Path(raw).resolve()
        if not _looks_like_gsv_root(cand):
            return False
        self.gsv_root = cand
        self.save_config()
        return True
