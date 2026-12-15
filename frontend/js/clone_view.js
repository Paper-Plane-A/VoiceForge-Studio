/* Tab 2 (Tab 3 in nav): Ultra-Short (3-10s) Zero-Shot Cloning (GPT-SoVITS v2Pro Zero-Shot & IndexTTS-2.5) */

window.CloneView = {
  emoMode: "same",
  lastBlobUrl: null,
  lastRefPreviewUrl: null,
  indexttsInstalled: false,
  injectedRefFile: null,
  injectedEmoFile: null,

  attachMergedReferenceBlob(blob, filename) {
    const file = new File([blob], filename || "merged_ref.wav", { type: "audio/wav" });
    document.getElementById("cl-ref-file").value = "";
    this.injectedRefFile = file;
    this._previewRefFile(file, `已载入合并参考音频: ${file.name}`);
  },

  _getRefFile() {
    const refInput = document.getElementById("cl-ref-file");
    if (refInput.files && refInput.files[0]) return refInput.files[0];
    return this.injectedRefFile;
  },

  _getEmoFile() {
    const emoInput = document.getElementById("cl-emo-file");
    if (emoInput.files && emoInput.files[0]) return emoInput.files[0];
    return this.injectedEmoFile;
  },

  _previewRefFile(file, customLabel = null) {
    const drop = document.getElementById("cl-ref-drop");
    const label = document.getElementById("cl-ref-label");
    const wrap = document.getElementById("cl-ref-preview-wrap");
    const preview = document.getElementById("cl-ref-preview");
    const durPill = document.getElementById("cl-ref-dur-pill");

    if (this.lastRefPreviewUrl) {
      document.getElementById("cl-prompt-text").value = "";
      URL.revokeObjectURL(this.lastRefPreviewUrl);
      this.lastRefPreviewUrl = null;
    }

    if (!file) {
      if (drop) drop.classList.remove("has-file");
      label.textContent = "拖入或点击选择 3~10 秒干净角色原声片段";
      if (wrap) wrap.classList.add("hidden");
      return;
    }

    if (drop) drop.classList.add("has-file");
    label.textContent = customLabel || `已选择参考音频: ${file.name}`;
    if (wrap) wrap.classList.remove("hidden");
    const objUrl = URL.createObjectURL(file);
    this.lastRefPreviewUrl = objUrl;
    preview.onloadedmetadata = () => {
      const d = preview.duration || 0;
      if (durPill) {
        if (d >= 3.0 && d <= 10.0) {
          durPill.className = "pill pill-ok num";
          durPill.textContent = `时长 ${d.toFixed(1)}s · 黄金参考区间`;
        } else if (d > 0) {
          durPill.className = "pill pill-warn num";
          durPill.textContent = `时长 ${d.toFixed(1)}s · 建议裁剪至 3~10s 效果更稳`;
        }
      }
    };
    preview.src = objUrl;
    if (window.VoiceForgeWave) {
      window.VoiceForgeWave.render("cl-ref-wave", file);
    }
  },

  init() {
    document.querySelectorAll('input[name="clone-engine"]').forEach((r) => {
      r.addEventListener("change", () => this.onEngineChange());
    });

    const refInput = document.getElementById("cl-ref-file");
    const refDrop = document.getElementById("cl-ref-drop");
    refInput.addEventListener("change", () => {
      const f = refInput.files && refInput.files[0];
      if (f) this.injectedRefFile = null;
      this._previewRefFile(f || null);
    });
    VoiceForgeApp.bindDropzone(refDrop, refInput, (files) => {
      if (files && files[0]) {
        this.injectedRefFile = files[0];
        this._previewRefFile(files[0]);
      }
    });

    const emoInput = document.getElementById("cl-emo-file");
    const emoDrop = document.getElementById("cl-emo-drop");
    const updateEmoFile = (f) => {
      if (emoDrop) emoDrop.classList.toggle("has-file", Boolean(f));
      document.getElementById("cl-emo-label").textContent = f
        ? `已选择情绪参考音频: ${f.name}`
        : "拖入另一段负责提供哭腔/怒气/开心情绪的音频";
    };
    emoInput.addEventListener("change", () => {
      const f = emoInput.files && emoInput.files[0];
      if (f) this.injectedEmoFile = null;
      updateEmoFile(f || null);
    });
    VoiceForgeApp.bindDropzone(emoDrop, emoInput, (files) => {
      if (files && files[0]) {
        this.injectedEmoFile = files[0];
        updateEmoFile(files[0]);
      }
    });

    document.querySelectorAll(".emo-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.emoMode = btn.dataset.emo;
        document.querySelectorAll(".emo-tab").forEach((b) => b.classList.toggle("active", b === btn));
        document.getElementById("emo-sub-audio").classList.toggle("hidden", this.emoMode !== "audio");
        document.getElementById("emo-sub-vector").classList.toggle("hidden", this.emoMode !== "vector");
        document.getElementById("emo-sub-text").classList.toggle("hidden", this.emoMode !== "text");
      });
    });

    const alphaSlider = document.getElementById("cl-emo-alpha");
    alphaSlider.addEventListener("input", () => {
      document.getElementById("cl-emo-alpha-val").textContent = Number(alphaSlider.value).toFixed(2);
    });

    const vecSliders = Array.from(document.querySelectorAll(".emo-vec"));
    vecSliders.forEach((sl) => {
      sl.addEventListener("input", () => {
        sl.nextElementSibling.textContent = sl.value;
      });
    });

    document.querySelectorAll(".preset-chip[data-preset]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const vals = (chip.dataset.preset || "").split(",").map((x) => parseFloat(x) || 0);
        vecSliders.forEach((sl, idx) => {
          const v = vals[idx] !== undefined ? vals[idx] : 0;
          sl.value = String(v);
          sl.nextElementSibling.textContent = String(v);
        });
        VoiceForgeApp.toast(`已应用「${chip.textContent}」情绪组合`);
      });
    });

    const spdSlider = document.getElementById("cl-speed");
    spdSlider.addEventListener("input", () => {
      document.getElementById("cl-speed-val").textContent = Number(spdSlider.value).toFixed(2);
    });

    document.getElementById("btn-auto-asr-ref").addEventListener("click", () => this.autoTranscribeRef());

    document.getElementById("cl-target-text").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        this.runZeroShot();
      }
    });

    document.getElementById("clone-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this.runZeroShot();
    });

    this.onEngineChange();
  },

  updateEngineStatus(eng) {
    this.indexttsInstalled = Boolean(eng && eng.indextts2_installed);
    const desc = document.getElementById("clone-idx-status");
    if (desc) {
      desc.textContent = this.indexttsInstalled
        ? "已内置就绪：支持独立情绪音频 / 8维滑块 / 文本情绪"
        : "未检测到内置权重（请检查 engines/indextts2 目录）";
    }
    this.onEngineChange();
  },

  onEngineChange() {
    const selected = document.querySelector('input[name="clone-engine"]:checked')?.value || "gsv_v2pro";
    const isIdx = selected === "indextts2";
    document.getElementById("cl-prompt-box").classList.toggle("hidden", isIdx);
    document.getElementById("cl-indextts-emo-box").classList.toggle("hidden", !isIdx);
    document.getElementById("idx-not-installed-tip").classList.toggle("hidden", !isIdx || this.indexttsInstalled);
  },

  async autoTranscribeRef() {
    const refFile = this._getRefFile();
    if (!refFile) {
      VoiceForgeApp.toast("请先选择参考音频", "err");
      return;
    }
    const btn = document.getElementById("btn-auto-asr-ref");
    btn.disabled = true;
    btn.textContent = "识别中...";
    try {
      const fd = new FormData();
      fd.append("ref_audio", refFile);
      fd.append("lang", document.getElementById("cl-prompt-lang").value);
      const before = document.getElementById("cl-prompt-text").value;
      const res = await VoiceForgeAPI.autoTranscribeRef(fd);
      if (this._getRefFile() !== refFile || document.getElementById("cl-prompt-text").value !== before ||
          document.getElementById("cl-prompt-lang").value !== fd.get("lang")) return;
      if (fd.get("lang") === "auto" && ["zh", "ja", "en", "yue"].includes(res.lang)) {
        document.getElementById("cl-prompt-lang").value = res.lang;
      }
      document.getElementById("cl-prompt-text").value = res.text || "";
      VoiceForgeApp.toast("参考台词识别完成");
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "自动识别参考音频台词";
    }
  },

  async runZeroShot() {
    if (document.getElementById("btn-run-clone").disabled) return;
    if (!document.getElementById("cl-target-text").value.trim()) {
      VoiceForgeApp.toast("请输入合成台词", "err");
      return;
    }
    const refFile = this._getRefFile();
    if (!refFile) {
      VoiceForgeApp.toast("请拖入 3~10 秒参考音频", "err");
      return;
    }
    const engine = document.querySelector('input[name="clone-engine"]:checked')?.value || "gsv_v2pro";
    if (engine === "indextts2" && !this.indexttsInstalled) {
      VoiceForgeApp.toast("未检测到内置 IndexTTS-2.5 权重，请检查 engines/indextts2 目录", "err");
      return;
    }

    const fd = new FormData();
    fd.append("ref_audio", refFile);
    const emoFile = this._getEmoFile();
    if (emoFile && engine === "indextts2" && this.emoMode === "audio") {
      fd.append("emo_audio", emoFile);
    }
    fd.append("engine", engine);
    fd.append("target_text", document.getElementById("cl-target-text").value);
    fd.append("target_lang", document.getElementById("cl-target-lang").value);
    fd.append("prompt_text", document.getElementById("cl-prompt-text").value);
    fd.append("prompt_lang", document.getElementById("cl-prompt-lang").value);
    fd.append("speed_factor", document.getElementById("cl-speed").value);
    fd.append("emo_mode", this.emoMode);
    fd.append("emo_alpha", document.getElementById("cl-emo-alpha").value);
    fd.append("emo_text", document.getElementById("cl-emo-text").value);

    const vec = Array.from(document.querySelectorAll(".emo-vec")).map((el) => parseFloat(el.value) || 0);
    fd.append("emo_vector_json", JSON.stringify(vec));

    const btn = document.getElementById("btn-run-clone");
    const tag = document.getElementById("cl-status-tag");
    const t0 = performance.now();
    btn.disabled = true;
    btn.textContent = "正在推理合成...";
    tag.className = "pill pill-warn";
    tag.textContent = "推理中";

    try {
      const blob = await VoiceForgeAPI.synthesizeZeroShot(fd);
      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
      if (this.lastBlobUrl) URL.revokeObjectURL(this.lastBlobUrl);
      this.lastBlobUrl = URL.createObjectURL(blob);

      document.getElementById("cl-empty-box").classList.add("hidden");
      document.getElementById("cl-result-box").classList.remove("hidden");
      const elapsedEl = document.getElementById("cl-elapsed-pill");
      if (elapsedEl) elapsedEl.textContent = `推理耗时 ${elapsedSec}s`;

      const audioEl = document.getElementById("cl-out-audio");
      audioEl.src = this.lastBlobUrl;
      audioEl.play().catch(() => {});
      document.getElementById("cl-download-link").href = this.lastBlobUrl;
      if (window.VoiceForgeWave) {
        window.VoiceForgeWave.render("cl-out-wave", blob);
      }

      tag.className = "pill pill-ok";
      tag.textContent = "合成成功";
      VoiceForgeApp.toast("一句话克隆生成完成！");
      VoiceForgeApp.refreshGlobalStatus();
    } catch (err) {
      tag.className = "pill pill-danger";
      tag.textContent = "合成失败";
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "立即克隆生成配音";
    }
  },
};
