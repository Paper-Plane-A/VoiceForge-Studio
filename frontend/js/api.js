/* Typed API client & SSE wrapper for VoiceForge Studio */

window.VoiceForgeAPI = {
  async request(url, options = {}) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      // Read the body only once: calling resp.text() after a failed resp.json() throws "body already used"
      let txt = "";
      try {
        txt = await resp.text();
      } catch (_) {}
      if (txt) {
        try {
          const data = JSON.parse(txt);
          const detail = data.detail || data.message;
          if (typeof detail === "string") {
            msg = detail;
          } else if (detail) {
            msg = JSON.stringify(detail);
          }
        } catch (_) {
          msg = txt.slice(0, 500);
        }
      }
      const error = new Error(msg);
      error.status = resp.status;
      throw error;
    }
    const ct = resp.headers.get("content-type") || "";
    if (ct.includes("application/json")) return await resp.json();
    return resp;
  },

  getPreflight() {
    return this.request("/api/system/preflight");
  },

  updateConfig(payload) {
    return this.request("/api/system/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  getEnginesStatus() {
    return this.request("/api/engines/status");
  },

  unloadEngines() {
    return this.request("/api/engines/unload", { method: "POST" });
  },

  createTrainJob(formData) {
    return this.request("/api/train/jobs", { method: "POST", body: formData });
  },

  mergeAudioFiles(formData) {
    return this.request("/api/audio/merge", { method: "POST", body: formData });
  },

  listMerges() {
    return this.request("/api/audio/merges");
  },

  deleteMerge(mergeId) {
    return this.request(`/api/audio/merges/${encodeURIComponent(mergeId)}`, { method: "DELETE" });
  },

  listTrainJobs() {
    return this.request("/api/train/jobs");
  },

  getTrainJob(jobId) {
    return this.request(`/api/train/jobs/${encodeURIComponent(jobId)}`);
  },

  getJobSrt(jobId) {
    return this.request(`/api/train/jobs/${encodeURIComponent(jobId)}/srt`);
  },

  updateJobSrt(jobId, segments) {
    return this.request(`/api/train/jobs/${encodeURIComponent(jobId)}/srt`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ segments }),
    });
  },

  continueJob(jobId) {
    return this.request(`/api/train/jobs/${encodeURIComponent(jobId)}/continue`, { method: "POST" });
  },

  cancelJob(jobId) {
    return this.request(`/api/train/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
  },

  getJobAudioClipUrl(jobId, startSec, endSec) {
    return `/api/train/jobs/${encodeURIComponent(jobId)}/audio-clip?start=${encodeURIComponent(startSec)}&end=${encodeURIComponent(endSec)}`;
  },

  applyJobSrtHotwords(jobId, hotwords, segments = null) {
    return this.request(`/api/train/jobs/${encodeURIComponent(jobId)}/srt/apply-hotwords`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hotwords, segments }),
    });
  },

  listVoices() {
    return this.request("/api/voices");
  },

  scanVoices() {
    return this.request("/api/voices/scan", { method: "POST" });
  },

  deleteVoice(voiceId) {
    return this.request(`/api/voices/${encodeURIComponent(voiceId)}`, { method: "DELETE" });
  },

  syncVoiceGag(voiceId) {
    return this.request(`/api/voices/${encodeURIComponent(voiceId)}/sync-gag`, { method: "POST" });
  },

  updateVoiceReference(voiceId, formData) {
    return this.request(`/api/voices/${encodeURIComponent(voiceId)}/reference`, {
      method: "POST",
      body: formData,
    });
  },

  autoTranscribeVoiceRef(voiceId, formData) {
    return this.request(`/api/voices/${encodeURIComponent(voiceId)}/auto-transcribe-ref`, {
      method: "POST",
      body: formData,
    });
  },

  applyVoiceEmotionRef(voiceId, refId) {
    return this.request(`/api/voices/${encodeURIComponent(voiceId)}/emotion-refs/${encodeURIComponent(refId)}/apply`, {
      method: "POST",
    });
  },

  analyzeEmotions(formData) {
    return this.request("/api/emotions/analyze", { method: "POST", body: formData });
  },

  listEmotionBatches() {
    return this.request("/api/emotions/batches");
  },

  bindEmotionBatchToVoice(batchId, voiceId) {
    const fd = new FormData();
    fd.append("voice_id", voiceId);
    fd.append("only_top_picks", "true");
    return this.request(`/api/emotions/batches/${encodeURIComponent(batchId)}/bind-to-voice`, {
      method: "POST",
      body: fd,
    });
  },

  launchGag() {
    return this.request("/api/voices/launch-gag", { method: "POST" });
  },

  async synthesizeVoice(payload) {
    const resp = await this.request("/api/tts/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return await resp.blob();
  },

  async batchSynthesizeZip(payload) {
    const resp = await this.request("/api/tts/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.headers?.get("Content-Type")?.toLowerCase().includes("application/zip")) {
      throw new Error("配音服务没有返回 ZIP 文件");
    }
    const zip = await resp.blob();
    const size = resp.headers.get("Content-Length");
    // These exports always have at least one WAV and a comment-free end record.
    if (zip.size < 26 || (size && !resp.headers.get("Content-Encoding") && Number(size) !== zip.size)) {
      throw new Error("配音 ZIP 长度异常，请重新导出");
    }
    const start = new DataView(await zip.slice(0, 4).arrayBuffer());
    const end = new DataView(await zip.slice(-22).arrayBuffer());
    if (start.getUint32(0, true) !== 0x04034b50 || end.getUint32(0, true) !== 0x06054b50) {
      throw new Error("配音 ZIP 不完整，请重新导出");
    }
    return zip;
  },

  autoTranscribeRef(formData) {
    return this.request("/api/tts/auto-transcribe", { method: "POST", body: formData });
  },

  async synthesizeZeroShot(formData) {
    const resp = await this.request("/api/tts/zero-shot", { method: "POST", body: formData });
    return await resp.blob();
  },
};
