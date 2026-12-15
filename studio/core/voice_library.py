# -*- coding: utf-8 -*-
"""Portable Voice Profile registry, weight scanner, and tts_infer_<slug>.yaml generator."""

import json
import re
import shutil
import tempfile
import threading
import time
import uuid
from functools import wraps
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from studio.config import StudioSettings, resolve_portable_path, to_portable_path
from studio.core.audio_slicer import extract_audio_to_wav, load_wav_mono, save_wav_pcm16
from studio.core.file_safety import atomic_text, child_path, remove_private_tree
from studio.core.training_builder import (
    BERT_REL,
    GPT_WEIGHT_DIR_REL,
    HUBERT_REL,
    SOVITS_WEIGHT_DIR_REL,
)
from studio.models import EmotionRefItem, VoiceProfile


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", name).strip("_")
    return cleaned[:48] or f"voice_{uuid.uuid4().hex[:6]}"


def _dump_yaml_or_json(data: Dict[str, Any]) -> str:
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(data, allow_unicode=False, default_flow_style=False, sort_keys=False)
    except ImportError:
        return json.dumps(data, ensure_ascii=True, indent=2)


def generate_tts_infer_yaml(gsv_root: Path, voice: VoiceProfile, has_gpu: bool = True, is_half: Optional[bool] = None,
                            output_path: Optional[Path] = None) -> Path:
    """Write a self-contained `GPT_SoVITS/configs/tts_infer_<slug>.yaml` for the voice."""
    slug = _slugify(voice.voice_id or voice.name)
    cfg_dir = gsv_root / "GPT_SoVITS" / "configs"
    out_yaml = output_path or cfg_dir / f"tts_infer_{slug}.yaml"
    out_yaml.parent.mkdir(parents=True, exist_ok=True)

    gpt_rel = to_portable_path(resolve_portable_path(voice.gpt_weight, gsv_root), gsv_root) if voice.gpt_weight else ""
    sovits_rel = (
        to_portable_path(resolve_portable_path(voice.sovits_weight, gsv_root), gsv_root) if voice.sovits_weight else ""
    )

    payload: Dict[str, Any] = {
        "custom": {
            "bert_base_path": BERT_REL,
            "cnhuhbert_base_path": HUBERT_REL,
            "device": "cuda" if has_gpu else "cpu",
            "is_half": bool(has_gpu and is_half is not False),
            "t2s_weights_path": gpt_rel,
            "version": voice.version,
            "vits_weights_path": sovits_rel,
        },
        "v2": {
            "bert_base_path": BERT_REL,
            "cnhuhbert_base_path": HUBERT_REL,
            "device": "cpu",
            "is_half": False,
            "t2s_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
            "version": "v2",
            "vits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
        },
        "v2Pro": {
            "bert_base_path": BERT_REL,
            "cnhuhbert_base_path": HUBERT_REL,
            "device": "cpu",
            "is_half": False,
            "t2s_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
            "version": "v2Pro",
            "vits_weights_path": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
        },
        "v2ProPlus": {
            "bert_base_path": BERT_REL,
            "cnhuhbert_base_path": HUBERT_REL,
            "device": "cpu",
            "is_half": False,
            "t2s_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
            "version": "v2ProPlus",
            "vits_weights_path": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
        },
    }
    atomic_text(out_yaml, _dump_yaml_or_json(payload))
    return out_yaml


def _locked(method):
    @wraps(method)
    def serialized(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return serialized


class VoiceLibrary:
    """Manages persistent voice profiles under `studio_data/voices/`."""

    def __init__(self, settings: StudioSettings) -> None:
        self.settings = settings
        assert self.settings.voices_dir is not None
        self.voices_dir: Path = self.settings.voices_dir
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def transaction(self):
        """Keep publication and subsequent metadata writes together."""
        return self._lock

    def _safe_voice_dir(self, voice_id: str) -> Optional[Path]:
        """Validate `voice_id` is a single safe directory name under `self.voices_dir`."""
        return child_path(self.voices_dir, voice_id)

    def _profile_path(self, voice_id: str) -> Optional[Path]:
        vdir = self._safe_voice_dir(voice_id)
        return child_path(vdir, "profile.json") if vdir is not None else None

    @_locked
    def list_voices(self) -> List[VoiceProfile]:
        profiles: List[VoiceProfile] = []
        if not self.voices_dir.is_dir():
            return profiles
        for folder in sorted(self.voices_dir.iterdir()):
            profile = self.get_voice(folder.name)
            if profile:
                profiles.append(profile)
        profiles.sort(key=lambda v: v.created_at or "", reverse=True)
        return profiles

    @_locked
    def get_voice(self, voice_id: str) -> Optional[VoiceProfile]:
        pfile = self._profile_path(voice_id)
        if pfile is None or not pfile.is_file():
            return None
        try:
            voice = VoiceProfile(**json.loads(pfile.read_text(encoding="utf-8-sig")))
            return voice if voice.voice_id == voice_id else None
        except Exception:
            return None

    @_locked
    def save_voice(self, voice: VoiceProfile) -> VoiceProfile:
        vdir = self._safe_voice_dir(voice.voice_id)
        if vdir is None:
            raise ValueError(f"无效的角色音色 ID: {voice.voice_id}")
        vdir.mkdir(parents=True, exist_ok=True)
        pfile = vdir / "profile.json"
        text = json.dumps(voice.model_dump(), ensure_ascii=False, indent=2)
        for attempt in range(3):
            try:
                atomic_text(pfile, text)
                return voice
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(0.05)
        return voice

    @_locked
    def register_trained_voice(
        self,
        name: str,
        version: str,
        language: str,
        gpt_weight: str,
        sovits_weight: str,
        ref_audio_src: Path,
        aux_ref_srcs: Optional[List[Path]],
        ref_text: str,
        gag_synced: bool = False,
        tts_infer_yaml: str = "",
    ) -> VoiceProfile:
        voice_id = f"{_slugify(name)}_{uuid.uuid4().hex[:6]}"
        ref_dir = self.voices_dir / voice_id / "ref"
        ref_dir.mkdir(parents=True, exist_ok=False)

        dest_ref = ref_dir / ref_audio_src.name
        shutil.copy2(str(ref_audio_src), str(dest_ref))

        aux_saved: List[str] = []
        for idx, aux_src in enumerate(aux_ref_srcs or []):
            if aux_src.is_file():
                dest_aux = ref_dir / f"aux_{idx+1}_{aux_src.name}"
                shutil.copy2(str(aux_src), str(dest_aux))
                aux_saved.append(to_portable_path(dest_aux, self.settings.studio_root))

        profile = VoiceProfile(
            voice_id=voice_id,
            name=name,
            version=version,
            language=language,
            gpt_weight=gpt_weight,
            sovits_weight=sovits_weight,
            ref_audio_path=to_portable_path(dest_ref, self.settings.studio_root),
            aux_ref_audio_paths=aux_saved,
            ref_text=ref_text,
            ref_lang=language,
            tts_infer_yaml=tts_infer_yaml,
            source="trained",
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            gag_synced=gag_synced,
        )
        return self.save_voice(profile)

    def resolve_voice_ref_path(self, voice: VoiceProfile) -> Optional[Path]:
        """Resolve stored `ref_audio_path` against studio_root or gsv_root."""
        if not voice.ref_audio_path or Path(voice.ref_audio_path).suffix.lower() not in (
            ".wav", ".flac", ".ogg", ".m4a", ".aac", ".mp3", ".opus", ".wma", ".aiff", ".webm", ".mp4"):
            return None
        p = resolve_portable_path(voice.ref_audio_path, self.settings.studio_root)
        if voice.source != "gag_import" and not p.resolve().is_relative_to(self.voices_dir.resolve()):
            return None
        if p.is_file():
            return p
        if voice.source == "gag_import" and self.settings.gsv_root is not None:
            p2 = resolve_portable_path(voice.ref_audio_path, self.settings.gsv_root)
            if p2.is_file():
                return p2
        return None

    def update_voice_reference(
        self,
        voice_id: str,
        ref_audio_src: Optional[Path] = None,
        orig_filename: str = "",
        ref_text: Optional[str] = None,
        ref_lang: Optional[str] = None,
        ffmpeg_bin: Optional[str] = None,
    ) -> Optional[VoiceProfile]:
        """Bind or replace reference audio, prompt text, and language for an existing voice."""
        if not self.get_voice(voice_id):
            return None
        if ref_audio_src is None:
            return self._publish_reference(voice_id, None, "", ref_text, ref_lang)

        # Decode on the same volume, outside the library lock. Re-read the profile before publishing.
        src_name = orig_filename or ref_audio_src.name
        safe_stem = _slugify(Path(src_name).stem)[:40]
        with tempfile.TemporaryDirectory(prefix="vf_ref_", dir=str(self.voices_dir)) as tmp:
            staged = Path(tmp) / "clip.wav"
            try:
                if Path(src_name).suffix.lower() in ("", ".wav"):
                    self._convert_wav(ref_audio_src, staged)
                elif ffmpeg_bin:
                    extract_audio_to_wav(ref_audio_src, staged, ffmpeg_bin=ffmpeg_bin)
                else:
                    raise ValueError("需要 FFmpeg 解码该参考音频")
            except Exception as exc:
                raise ValueError(f"参考音频解码失败：{exc}") from exc
            return self._publish_reference(voice_id, staged, safe_stem, ref_text, ref_lang)

    @staticmethod
    def _convert_wav(src: Path, dest: Path) -> None:
        try:
            import numpy as np
            import soundfile as sf
        except ImportError:
            samples, sr = load_wav_mono(src)
            if not len(samples):
                raise ValueError("参考音频为空")
            save_wav_pcm16(dest, samples, sr)
            return
        with sf.SoundFile(str(src)) as source:
            with sf.SoundFile(str(dest), mode="w", samplerate=source.samplerate,
                              channels=1, subtype="PCM_16") as target:
                for data in source.blocks(blocksize=32768, dtype="float32", always_2d=True):
                    if not np.isfinite(data).all():
                        raise ValueError("音频包含无效样本")
                    target.write(data.mean(axis=1))
                if not target.tell():
                    raise ValueError("参考音频为空")

    @_locked
    def _publish_reference(self, voice_id: str, staged: Optional[Path], stem: str,
                           ref_text: Optional[str], ref_lang: Optional[str]) -> Optional[VoiceProfile]:
        vdir = self._safe_voice_dir(voice_id)
        voice = self.get_voice(voice_id)
        if not vdir or not voice:
            return None
        dest = None
        if staged is not None:
            ref_dir = child_path(vdir, "ref")
            if ref_dir is None:
                raise ValueError("参考音频目录无效")
            ref_dir.mkdir(parents=True, exist_ok=True)
            dest = ref_dir / f"ref_{uuid.uuid4().hex[:12]}_{stem}.wav"
            staged.rename(dest)
            voice.ref_text = ""
            voice.ref_audio_path = to_portable_path(dest, self.settings.studio_root)
        if ref_text is not None:
            voice.ref_text = ref_text.strip()
        if ref_lang:
            voice.ref_lang = ref_lang
            voice.language = ref_lang
        try:
            return self.save_voice(voice)
        except Exception:
            if dest is not None:
                dest.unlink(missing_ok=True)
            raise

    def resolve_emotion_ref_path(self, voice: VoiceProfile, rel_or_id: str) -> Optional[Path]:
        for item in voice.emotion_refs:
            if item.ref_id == rel_or_id or item.rel_path == rel_or_id:
                p = resolve_portable_path(item.rel_path, self.settings.studio_root).resolve()
                vdir = self._safe_voice_dir(voice.voice_id)
                if (vdir and p.is_relative_to(vdir.resolve()) and p.suffix.lower() == ".wav" and p.is_file()):
                    return p
        return None

    @_locked
    def attach_emotion_refs(
        self,
        voice_id: str,
        candidates: List[Dict[str, Any]],
        replace_existing: bool = False,
    ) -> Optional[VoiceProfile]:
        """Copy categorized emotion reference clips into `voices/<id>/emotion_refs/` and save profile."""
        vdir = self._safe_voice_dir(voice_id)
        voice = self.get_voice(voice_id)
        if vdir is None or voice is None:
            return None

        emo_root = child_path(vdir, "emotion_refs")
        if emo_root is None:
            raise ValueError("情绪目录无效")
        if replace_existing and emo_root.is_dir():
            shutil.rmtree(str(emo_root), ignore_errors=True)
            voice.emotion_refs = []

        existing_sigs = {(r.emotion_key, r.filename) for r in voice.emotion_refs}
        for cand in candidates:
            src_path = Path(cand["wav_path"])
            if not src_path.is_file():
                continue
            emo_key = str(cand.get("emotion_key", "other"))
            emo_zh = str(cand.get("emotion_zh", "其他"))
            if (emo_key, src_path.name) in existing_sigs:
                continue

            dest_dir = child_path(emo_root, emo_key)
            if not dest_dir or src_path.suffix.lower() != ".wav":
                raise ValueError("情绪参考音频路径无效")
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / src_path.name
            if dest_file.is_file():
                dest_file = dest_dir / f"{uuid.uuid4().hex[:4]}_{src_path.name}"
            shutil.copy2(str(src_path), str(dest_file))

            ref_item = EmotionRefItem(
                ref_id=f"emo_{uuid.uuid4().hex[:8]}",
                emotion_key=emo_key,
                emotion_zh=emo_zh,
                confidence=float(cand.get("confidence", 0.0)),
                filename=dest_file.name,
                rel_path=to_portable_path(dest_file, self.settings.studio_root),
                text=str(cand.get("text", "")),
                duration=float(cand.get("duration", 0.0)),
                quality_score=float(cand.get("quality_score", 0.0)),
                all_scores=dict(cand.get("all_scores", {})),
            )
            voice.emotion_refs.append(ref_item)
            existing_sigs.add((emo_key, src_path.name))

        return self.save_voice(voice)

    @_locked
    def apply_emotion_ref(self, voice_id: str, ref_id: str) -> Optional[VoiceProfile]:
        """Set a stored emotion reference clip as the active reference audio + text for dubbing."""
        voice = self.get_voice(voice_id)
        if voice is None:
            return None
        match = next((r for r in voice.emotion_refs if r.ref_id == ref_id), None)
        if match is None or not self.resolve_emotion_ref_path(voice, ref_id):
            return None
        voice.ref_audio_path = match.rel_path
        voice.ref_text = match.text.strip()
        return self.save_voice(voice)

    @_locked
    def sync_gag(self, voice_id: str) -> Path:
        from studio.core.gag_sync import sync_voice_to_gag
        voice = self.get_voice(voice_id)
        if not voice or not self.settings.gsv_root:
            raise ValueError("角色或整合包不存在")
        result = sync_voice_to_gag(self.settings.gsv_root, voice, studio_root=self.settings.studio_root)
        voice.gag_synced = True
        self.save_voice(voice)
        return result

    @_locked
    def delete_voice(self, voice_id: str) -> bool:
        vdir = self._safe_voice_dir(voice_id)
        if not vdir or self.get_voice(voice_id) is None:
            return False
        remove_private_tree(vdir)
        return True

    @_locked
    def scan_existing_package(self) -> int:
        """Discover existing GAG_config.json presets & weight pairs inside `gsv_root`."""
        gsv = self.settings.gsv_root
        if gsv is None or not gsv.is_dir():
            return 0
        existing = self.list_voices()
        existing_keys = {(v.gpt_weight, v.sovits_weight) for v in existing}
        existing_ver_stems = {
            (v.version, re.sub(r"-e\d+$", "", Path(v.gpt_weight).stem))
            for v in existing
            if v.gpt_weight
        }
        added = 0

        # 1. Scan GAG_config.json presets (skip Default / empty)
        gag_cfg = gsv / "GAG_config.json"
        if gag_cfg.is_file():
            try:
                data = json.loads(gag_cfg.read_text(encoding="utf-8-sig"))
                presets = data.get("presets", {})
                for pname, pval in presets.items():
                    if pname == "Default" or not isinstance(pval, dict):
                        continue
                    gpt_w = str(pval.get("gpt_model", "")).replace("\\", "/")
                    sov_w = str(pval.get("sovits_model", "")).replace("\\", "/")
                    if not gpt_w or not sov_w:
                        continue
                    gpt_w = to_portable_path(resolve_portable_path(gpt_w, gsv), gsv)
                    sov_w = to_portable_path(resolve_portable_path(sov_w, gsv), gsv)
                    if (gpt_w, sov_w) in existing_keys:
                        continue
                    ver = "v2ProPlus" if "v2ProPlus" in sov_w else ("v2Pro" if "v2Pro" in sov_w else ("v4" if "v4" in sov_w else "v2"))
                    stem = re.sub(r"-e\d+$", "", Path(gpt_w).stem)
                    if (ver, stem) in existing_ver_stems:
                        continue
                    ref_p = str(pval.get("ref_audio_path", ""))
                    if ref_p and not Path(ref_p).is_absolute():
                        # Resolve relative to gsv_root if possible
                        cand = gsv / ref_p
                        if cand.is_file():
                            ref_p = str(cand)
                    lang_raw = str(pval.get("prompt_lang", "zh")).replace("all_", "")
                    vid = f"gag_{_slugify(pname)}_{uuid.uuid4().hex[:4]}"
                    prof = VoiceProfile(
                        voice_id=vid,
                        name=pname,
                        version=ver,
                        language=lang_raw,
                        gpt_weight=gpt_w,
                        sovits_weight=sov_w,
                        ref_audio_path=ref_p,
                        aux_ref_audio_paths=[str(x) for x in (pval.get("aux_ref_audio_paths") or [])],
                        ref_text=str(pval.get("prompt_text", "")),
                        ref_lang=lang_raw,
                        source="gag_import",
                        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        gag_synced=True,
                    )
                    self.save_voice(prof)
                    existing_keys.add((gpt_w, sov_w))
                    existing_ver_stems.add((ver, stem))
                    added += 1
            except Exception:
                pass

        def _epoch_num(name: str) -> int:
            m = re.search(r"[-_]e(\d+)(?:_s\d+)?(?:_l\d+)?\.(?:ckpt|pth)$", name)
            return int(m.group(1)) if m else -1

        # 2. Scan matched weight stems across v2Pro / v2ProPlus / v2 / v4 dirs (deduplicated per version+stem, newest epoch first)
        for ver in ("v2ProPlus", "v2Pro", "v2", "v4"):
            g_dir = gsv / GPT_WEIGHT_DIR_REL[ver]
            s_dir = gsv / SOVITS_WEIGHT_DIR_REL[ver]
            if not g_dir.is_dir() or not s_dir.is_dir():
                continue
            g_files = sorted(g_dir.glob("*.ckpt"), key=lambda p: (_epoch_num(p.name), p.stat().st_mtime), reverse=True)
            s_files = sorted(s_dir.glob("*.pth"), key=lambda p: (_epoch_num(p.name), p.stat().st_mtime), reverse=True)
            s_by_prefix: Dict[str, Path] = {}
            for sf_path in s_files:
                stem = re.sub(r"_e\d+(?:_s\d+)?(?:_l\d+)?$", "", sf_path.stem)
                if stem not in s_by_prefix:
                    s_by_prefix[stem] = sf_path
            seen_g_stems = set()
            for gf_path in g_files:
                stem = re.sub(r"-e\d+$", "", gf_path.stem)
                if stem in seen_g_stems or (ver, stem) in existing_ver_stems:
                    continue
                if stem not in s_by_prefix:
                    continue
                seen_g_stems.add(stem)
                gpt_rel = gf_path.relative_to(gsv).as_posix()
                sov_rel = s_by_prefix[stem].relative_to(gsv).as_posix()
                if (gpt_rel, sov_rel) in existing_keys:
                    continue
                vid = f"scan_{ver}_{_slugify(stem)}_{uuid.uuid4().hex[:4]}"
                prof = VoiceProfile(
                    voice_id=vid,
                    name=f"{stem} ({ver})",
                    version=ver,
                    language="zh",
                    gpt_weight=gpt_rel,
                    sovits_weight=sov_rel,
                    source="scanned",
                    created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    gag_synced=False,
                )
                self.save_voice(prof)
                existing_keys.add((gpt_rel, sov_rel))
                existing_ver_stems.add((ver, stem))
                added += 1

        return added
