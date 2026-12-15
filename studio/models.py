# -*- coding: utf-8 -*-
"""Pydantic v2 schemas strictly compatible with Python 3.9 typing annotations."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from studio.core.file_safety import valid_name


class GpuProfileInfo(BaseModel):
    has_gpu: bool = False
    gpu_name: str = "CPU"
    vram_gb: float = 0.0
    sm_version: float = 0.0
    tier_label: str = "CPU"
    batch_size_sovits: int = 2
    batch_size_gpt: int = 2
    is_half: bool = False
    grad_ckpt: bool = False
    warning: str = ""


class PreflightCheckItem(BaseModel):
    key: str
    label: str
    ok: bool
    detail: str = ""
    required: bool = True


class SystemPreflightResponse(BaseModel):
    gsv_root: str = ""
    gsv_ready: bool = False
    python_exec: str = ""
    ffmpeg_ok: bool = False
    path_has_non_ascii_or_space: bool = False
    path_warning: str = ""
    gpu: GpuProfileInfo = Field(default_factory=GpuProfileInfo)
    checks: List[PreflightCheckItem] = Field(default_factory=list)
    available_versions: List[str] = Field(default_factory=list)
    indextts2_installed: bool = False
    gag_available: bool = False


class SystemConfigUpdate(BaseModel):
    gsv_root: Optional[str] = None
    allow_network_downloads: Optional[bool] = None


class SrtSegment(BaseModel):
    index: int
    start_sec: float = Field(ge=0, lt=3600000, allow_inf_nan=False)
    end_sec: float = Field(gt=0, lt=3600000, allow_inf_nan=False)
    text: str


class SrtUpdatePayload(BaseModel):
    segments: List[SrtSegment] = Field(default_factory=list)


class SrtApplyHotwordsPayload(BaseModel):
    hotwords: str = Field(default="", max_length=4096)
    segments: Optional[List[SrtSegment]] = None


class TrainJobCreate(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    speaker_name: str = Field(max_length=80)
    version: str = Field(default="v2Pro", pattern=r"^(v2|v2Pro|v2ProPlus|v4)$")

    @field_validator("uvr5_vocal_model", "uvr5_dereverb_model", "whisper_size")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        if value and not valid_name(value):
            raise ValueError("模型名称必须为单个文件名")
        return value

    language: str = "zh"
    asr_engine: str = Field(default="auto", pattern=r"^(auto|funasr|faster_whisper)$")
    whisper_size: str = "large-v3-turbo"
    asr_hotwords: str = Field(default="", max_length=4096)
    enable_uvr5: bool = False
    uvr5_vocal_model: str = "model_bs_roformer_ep_317_sdr_12.9755"
    uvr5_dereverb_model: str = ""
    pause_for_srt_review: bool = False
    auto_optimize_srt: bool = True
    use_filename_as_srt: bool = False
    merge_gap_sec: float = 0.5
    auto_analyze_emotions: bool = True
    emotion_model_size: str = "large"
    sovits_epochs: int = Field(default=8, ge=1, le=50)
    gpt_epochs: int = Field(default=15, ge=1, le=60)
    batch_size_sovits: Optional[int] = None
    batch_size_gpt: Optional[int] = None
    save_every_epoch: int = Field(default=4, ge=1, le=50)
    sync_gag: bool = True


class AudioMergeOptions(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    output_name: str = "merged_voice"
    gap_sec: float = 0.50
    trim_silence: bool = True
    silence_thresh_db: float = Field(default=-40.0, ge=-120, le=0)
    normalize_loudness: bool = True
    target_rms_db: float = Field(default=-18.0, ge=-120, le=0)
    min_clip_sec: float = 0.35
    sort_mode: str = "natural"
    use_filename_as_srt: bool = False


class MergedClipSegmentModel(BaseModel):
    index: int
    source_name: str
    start_sec: float
    end_sec: float
    duration: float
    orig_duration: float
    rms: float
    status: str
    reason: str = ""
    srt_text: str = ""


class AudioMergeResponse(BaseModel):
    merge_id: str
    output_name: str
    created_at: str
    total_duration: float
    included_count: int
    skipped_count: int
    use_filename_as_srt: bool = False
    wav_url: str
    srt_url: str
    segments: List[MergedClipSegmentModel] = Field(default_factory=list)


class SliceSummary(BaseModel):
    filename: str
    duration: float
    text: str
    lang: str
    score: float = 0.0
    is_primary_ref: bool = False


class TrainJobState(BaseModel):
    job_id: str
    speaker_name: str
    version: str
    language: str
    status: str
    stage: str
    progress: float = 0.0
    message: str = ""
    created_at: str
    updated_at: str
    input_media_path: str = ""
    input_srt_path: str = ""
    pause_for_srt_review: bool = False
    srt_count: int = 0
    slice_count: int = 0
    slices: List[SliceSummary] = Field(default_factory=list)
    voice_id: Optional[str] = None
    gpt_weight: str = ""
    sovits_weight: str = ""
    ref_audio_path: str = ""
    ref_text: str = ""
    gag_synced: bool = False
    emotion_counts: Dict[str, int] = Field(default_factory=dict)
    error: str = ""
    logs: List[str] = Field(default_factory=list)
    config: Dict[str, Any] = Field(default_factory=dict)


class EmotionRefItem(BaseModel):
    ref_id: str
    emotion_key: str
    emotion_zh: str
    confidence: float = 0.0
    filename: str
    rel_path: str
    text: str = ""
    duration: float = 0.0
    quality_score: float = 0.0
    all_scores: Dict[str, float] = Field(default_factory=dict)


class EmotionAnalyzeOptions(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_size: str = "large"  # large | base
    auto_slice_long: bool = True
    use_filename_as_text: bool = True
    auto_asr_missing_text: bool = False
    top_k_per_emotion: int = 3
    save_to_voice: bool = True


class EmotionBatchItemModel(BaseModel):
    item_id: str
    filename: str
    clip_url: str
    emotion_key: str
    emotion_zh: str
    confidence: float
    duration: float
    quality_score: float
    text: str = ""
    is_top_pick: bool = False
    all_scores: Dict[str, float] = Field(default_factory=dict)


class EmotionBatchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    batch_id: str
    created_at: str
    model_size: str
    total_analyzed: int
    counts_by_emotion: Dict[str, int] = Field(default_factory=dict)
    items: List[EmotionBatchItemModel] = Field(default_factory=list)
    zip_url: str
    bound_voice_id: Optional[str] = None


class VoiceProfile(BaseModel):
    voice_id: str
    name: str
    version: str = "v2Pro"
    language: str = "zh"
    gpt_weight: str = ""
    sovits_weight: str = ""
    ref_audio_path: str = ""
    aux_ref_audio_paths: List[str] = Field(default_factory=list)
    emotion_refs: List[EmotionRefItem] = Field(default_factory=list)
    ref_text: str = ""
    ref_lang: str = "zh"
    tts_infer_yaml: str = ""
    source: str = "trained"
    created_at: str = ""
    gag_synced: bool = False


class _SynthesisOptions(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    voice_id: str
    text_lang: str = "auto"
    speed_factor: float = Field(default=1.0, gt=0, le=5)
    top_k: int = Field(default=15, ge=1, le=1024)
    top_p: float = Field(default=1.0, gt=0, le=1)
    temperature: float = Field(default=1.0, gt=0, le=5)
    repetition_penalty: float = Field(default=1.35, gt=0, le=10)
    text_split_method: str = "cut5"
    seed: int = -1


class SynthesizeRequest(_SynthesisOptions):
    text: str = Field(min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("合成台词不能为空")
        return value


class BatchSynthesizeRequest(_SynthesisOptions):
    engine: Literal["gsv", "indextts2"] = "gsv"
    lines: List[str] = Field(default_factory=list, max_length=1000)


class IndexTTSEmotionConfig(BaseModel):
    mode: str = "same"  # same | audio | vector | text
    emo_alpha: float = 0.8
    emo_vector: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    emo_text: str = ""


class EngineStatusResponse(BaseModel):
    active_engine: str = "none"
    gsv_running: bool = False
    gsv_port: int = 9880
    gsv_loaded_voice: str = ""
    indextts2_installed: bool = False
    indextts2_running: bool = False
    indextts2_port: int = 9882
    indextts2_model_version: str = ""
    indextts2_source_dir: str = ""
