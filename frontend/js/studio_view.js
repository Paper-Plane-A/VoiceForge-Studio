/* Tab 3: Voice Library, Reference Picker, Emotion Gallery & AI Emotion Analyzer */

window.StudioView = {
  voices: [],
  selectedVoiceId: null,
  voiceRequest: 0,
  lastAudioUrl: null,
  lastRefPreviewUrl: null,
  refDirty: false,

  galleryEmoFilter: "all",
  voiceSearch: "",
  voiceFilter: "all",
  activeSubtab: "dubbing",
  emoInputFiles: [],
  emoBatch: null,
  emoBatchFilter: "all",
  previewAudio: null,

  _isSupportedAudio(file) {
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    return ["wav", "mp3", "flac", "m4a", "ogg", "aac", "wma", "opus", "mp4", "mkv", "mov", "webm"].includes(ext);
  },

  init() {
    this.previewAudio = new Audio();

    document.getElementById("btn-scan-voices").addEventListener("click", async () => {
      try {
        const res = await VoiceForgeAPI.scanVoices();
        this.voices = res.voices || [];
        this.renderVoices();
        VoiceForgeApp.toast(`扫描完成，新发现 ${res.added || 0} 个角色音色`);
      } catch (err) {
        VoiceForgeApp.toast(err.message, "err");
      }
    });

    document.getElementById("btn-launch-gag").addEventListener("click", async () => {
      try {
        const res = await VoiceForgeAPI.launchGag();
        VoiceForgeApp.toast(`已拉起 ${res.launched}`);
      } catch (err) {
        VoiceForgeApp.toast(err.message, "err");
      }
    });

    const spd = document.getElementById("st-speed");
    spd.addEventListener("input", () => {
      document.getElementById("st-speed-val").textContent = Number(spd.value).toFixed(2);
    });

    const refFileInput = document.getElementById("st-ref-file");
    const refDrop = document.getElementById("st-ref-drop");
    const handleRefFile = (f) => {
      const label = document.getElementById("st-ref-file-label");
      const player = document.getElementById("st-ref-player");
      if (refDrop) refDrop.classList.toggle("has-file", Boolean(f));
      if (f) {
        this.refDirty = true;
        label.textContent = `待保存新参考音频: ${f.name}`;
        if (this.lastRefPreviewUrl) {
          URL.revokeObjectURL(this.lastRefPreviewUrl);
          this.lastRefPreviewUrl = null;
        }
        this.lastRefPreviewUrl = URL.createObjectURL(f);
        player.src = this.lastRefPreviewUrl;
        player.classList.remove("hidden");
        const textInp = document.getElementById("st-ref-text");
        textInp.value = this._cleanFileNameText(f.name);
      } else {
        if (this.lastRefPreviewUrl) {
          URL.revokeObjectURL(this.lastRefPreviewUrl);
          this.lastRefPreviewUrl = null;
        }
        label.textContent = "选择或拖入 3~10 秒参考音频以绑定或更换";
      }
    };
    refFileInput.addEventListener("change", () => {
      handleRefFile((refFileInput.files && refFileInput.files[0]) || null);
    });
    VoiceForgeApp.bindDropzone(refDrop, refFileInput, (files) => {
      if (files && files[0]) handleRefFile(files[0]);
    });

    // Studio right workspace sub-tabs
    document.querySelectorAll(".studio-subtab[data-subtab]").forEach((btn) => {
      btn.addEventListener("click", () => this.switchSubtab(btn.dataset.subtab));
    });
    const jumpRefBtn = document.getElementById("btn-st-jump-ref");
    if (jumpRefBtn) {
      jumpRefBtn.addEventListener("click", () => this.switchSubtab("ref"));
    }

    // Voice library search & filter pills
    const searchInp = document.getElementById("st-voice-search");
    if (searchInp) {
      searchInp.addEventListener("input", () => {
        this.voiceSearch = searchInp.value.trim().toLowerCase();
        this.renderVoices(false);
      });
    }
    document.querySelectorAll("#st-voice-filters [data-vfilter]").forEach((pill) => {
      pill.addEventListener("click", () => {
        this.voiceFilter = pill.dataset.vfilter || "all";
        document.querySelectorAll("#st-voice-filters [data-vfilter]").forEach((p) => {
          p.classList.toggle("active", p === pill);
        });
        this.renderVoices(false);
      });
    });

    document.getElementById("st-single-text").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        this.synthesizeSingle();
      }
    });

    document.getElementById("st-ref-text").addEventListener("input", () => {
      this.refDirty = true;
    });
    document.getElementById("st-ref-lang").addEventListener("change", () => {
      this.refDirty = true;
    });

    document.getElementById("btn-st-ref-from-name").addEventListener("click", () => {
      const f = refFileInput.files && refFileInput.files[0];
      const sel = this.voices.find((v) => v.voice_id === this.selectedVoiceId);
      const rawName = f ? f.name : (sel && sel.ref_audio_path ? sel.ref_audio_path.split(/[/\\]/).pop() : "");
      if (!rawName) {
        VoiceForgeApp.toast("当前还没有可用的参考音频文件名", "err");
        return;
      }
      document.getElementById("st-ref-text").value = this._cleanFileNameText(rawName);
      this.refDirty = true;
      VoiceForgeApp.toast("已从音频文件名填入台词");
    });

    document.getElementById("btn-st-ref-asr").addEventListener("click", () => this.autoTranscribeCurrentRef());
    document.getElementById("btn-st-ref-save").addEventListener("click", () => this.saveReference(false));

    document.getElementById("btn-st-synth").addEventListener("click", () => this.synthesizeSingle());
    document.getElementById("btn-st-batch").addEventListener("click", () => this.synthesizeBatch());

    // Emotion analyzer bindings
    const emoFilesInp = document.getElementById("emo-files-input");
    const emoFolderInp = document.getElementById("emo-folder-input");
    const emoDrop = document.getElementById("emo-files-drop");

    emoFilesInp.addEventListener("change", () => {
      this._addEmoFiles(emoFilesInp.files);
      emoFilesInp.value = "";
    });
    emoFolderInp.addEventListener("change", () => {
      this._addEmoFiles(emoFolderInp.files);
      emoFolderInp.value = "";
    });
    if (emoDrop) {
      emoDrop.addEventListener("dragover", (e) => {
        e.preventDefault();
        emoDrop.classList.add("dragover");
      });
      emoDrop.addEventListener("dragleave", () => emoDrop.classList.remove("dragover"));
      emoDrop.addEventListener("drop", (e) => {
        e.preventDefault();
        emoDrop.classList.remove("dragover");
        if (e.dataTransfer && e.dataTransfer.files) {
          this._addEmoFiles(e.dataTransfer.files);
        }
      });
    }

    document.getElementById("btn-emo-clear-files").addEventListener("click", () => {
      this.emoInputFiles = [];
      this._updateEmoFileCount();
    });
    document.getElementById("btn-emo-run").addEventListener("click", () => this.runEmotionAnalyze());
    document.getElementById("btn-emo-bind-cur").addEventListener("click", () => this.bindCurrentBatchToVoice());

    this.loadVoices();
    this.refreshEmotionJobOptions();
  },

  _cleanFileNameText(filename) {
    const stem = filename.replace(/\.[^.]+$/, "");
    return stem.replace(/^\d{1,5}[_\-.\s]+(?=\S)/, "").trim();
  },

  _addEmoFiles(fileList) {
    if (!fileList || fileList.length === 0) return;
    const seen = new Set(this.emoInputFiles.map((f) => `${f.name}:${f.size}`));
    let added = 0;
    Array.from(fileList).forEach((f) => {
      if (!this._isSupportedAudio(f)) return;
      const k = `${f.name}:${f.size}`;
      if (seen.has(k)) return;
      seen.add(k);
      this.emoInputFiles.push(f);
      added++;
    });
    this._updateEmoFileCount();
    if (added > 0) {
      document.getElementById("emo-job-select").value = "";
      VoiceForgeApp.toast(`已加入 ${added} 个待分析音频`);
    }
  },

  _updateEmoFileCount() {
    document.getElementById("emo-files-count").textContent = `已选 ${this.emoInputFiles.length} 个文件`;
    document.getElementById("emo-files-label").textContent =
      this.emoInputFiles.length > 0
        ? `已加入 ${this.emoInputFiles.length} 个音频文件（点开始分析即可识别情绪）`
        : "方式 B：拖入多条音频 / 单个长音频文件（可搭配文件夹按钮）";
  },

  async refreshEmotionJobOptions() {
    try {
      const jobs = await VoiceForgeAPI.listTrainJobs();
      const sel = document.getElementById("emo-job-select");
      const prev = sel.value;
      sel.innerHTML = '<option value="">（不选任务，改为分析下方上传的音频）</option>';
      jobs
        .filter((j) => j.slice_count > 0)
        .forEach((j) => {
          const opt = document.createElement("option");
          opt.value = j.job_id;
          opt.textContent = `${j.speaker_name} (${j.slice_count}条已切好切片 · ${j.created_at})`;
          sel.appendChild(opt);
        });
      if (prev) sel.value = prev;
    } catch (err) { VoiceForgeApp.toast(err.message, "err"); }
  },

  async loadVoices(preferId = null) {
    try {
      const sequence = ++this.voiceRequest;
      const originalVoice = this.selectedVoiceId;
      const voices = await VoiceForgeAPI.listVoices();
      if (sequence !== this.voiceRequest || originalVoice !== this.selectedVoiceId) return;
      this.voices = voices;
      if (!this.voices.some((v) => v.voice_id === this.selectedVoiceId)) this.selectedVoiceId = null;
      if (preferId && this.voices.some((v) => v.voice_id === preferId)) {
        this.selectedVoiceId = preferId;
      } else if (!this.selectedVoiceId && this.voices.length > 0) {
        this.selectedVoiceId = this.voices[0].voice_id;
      }
      this.renderVoices(!this.refDirty || originalVoice !== this.selectedVoiceId);
      this.refreshEmotionJobOptions();
    } catch (err) { VoiceForgeApp.toast(err.message, "err"); }
  },

  switchSubtab(subName) {
    this.activeSubtab = subName;
    document.querySelectorAll(".studio-subtab[data-subtab]").forEach((b) => {
      b.classList.toggle("active", b.dataset.subtab === subName);
    });
    ["dubbing", "ref", "emotion"].forEach((name) => {
      const el = document.getElementById(`st-sub-${name}`);
      if (el) el.classList.toggle("hidden", name !== subName);
    });
  },

  renderVoices(syncRef = true) {
    const box = document.getElementById("voices-list");
    const countEl = document.getElementById("st-voice-count");
    box.innerHTML = "";
    if (countEl) countEl.textContent = `共 ${this.voices.length} 个角色`;

    if (this.voices.length === 0) {
      box.innerHTML = '<div class="result-placeholder">暂无入库音色。你可以去「一键训练」训一个，或点击右上角「扫描整合包已有模型」。</div>';
      document.getElementById("st-selected-badge").textContent = "请先入库角色";
      this._syncRefPanel(null);
      return;
    }

    const sel = this.voices.find((v) => v.voice_id === this.selectedVoiceId) || this.voices[0];
    this.selectedVoiceId = sel.voice_id;
    document.getElementById("st-selected-badge").textContent = `当前角色: ${sel.name} (${sel.version})`;
    // Search/filter re-renders must not wipe a reference file the user picked but has not saved yet
    if (syncRef) this._syncRefPanel(sel);

    const filtered = this.voices.filter((v) => {
      if (this.voiceFilter === "has_ref" && !v.ref_audio_path) return false;
      if (this.voiceFilter === "has_emo" && !(v.emotion_refs && v.emotion_refs.length > 0)) return false;
      if (this.voiceSearch) {
        const hay = `${v.name} ${v.version} ${v.ref_text || ""}`.toLowerCase();
        if (!hay.includes(this.voiceSearch)) return false;
      }
      return true;
    });

    if (filtered.length === 0) {
      box.innerHTML = '<div class="result-placeholder">当前筛选或搜索条件下无匹配角色</div>';
      return;
    }

    filtered.forEach((v) => {
      const card = document.createElement("div");
      card.className = `voice-card ${v.voice_id === this.selectedVoiceId ? "selected" : ""}`;
      const hasRef = Boolean(v.ref_audio_path);
      const emoCount = (v.emotion_refs || []).length;
      const esc = VoiceForgeApp.escHtml;
      card.innerHTML = `
        <div class="voice-card-top">
          <div>
            <span class="voice-name">${esc(v.name)}</span>
            <span class="pill pill-neutral">${esc(v.version)}</span>
            ${v.gag_synced ? '<span class="pill pill-ok">GAG已同步</span>' : ""}
            ${emoCount > 0 ? `<span class="pill pill-ok">情绪库 ${emoCount}条</span>` : ""}
            ${!hasRef ? '<span class="pill pill-warn">需配参考音频</span>' : ""}
          </div>
          <div class="actions-row">
            ${hasRef ? '<button type="button" class="btn btn-ghost btn-sm" data-act="playref">试听原声</button>' : ""}
            <button type="button" class="btn btn-ghost btn-sm" data-act="gag">同步GAG</button>
            <button type="button" class="btn btn-danger btn-sm" data-act="del">删除</button>
          </div>
        </div>
        <div class="voice-ref-text">参考台词: ${v.ref_text ? esc(v.ref_text) : (hasRef ? "（已绑音频，可补充台词）" : "（未绑定参考音频，请在右侧选一条）")}</div>
        <div class="check-detail">${esc(v.gpt_weight || "")} | ${esc(v.sovits_weight || "")}</div>
      `;

      card.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        this.selectedVoiceId = v.voice_id;
        this.galleryEmoFilter = "all";
        this.renderVoices();
      });

      const playRefBtn = card.querySelector('[data-act="playref"]');
      if (playRefBtn) {
        playRefBtn.addEventListener("click", () => {
          this.previewAudio.src = `/api/voices/${encodeURIComponent(v.voice_id)}/ref-audio?t=${Date.now()}`;
          this.previewAudio.play().catch(() => {});
        });
      }

      card.querySelector('[data-act="gag"]').addEventListener("click", async () => {
        try {
          await VoiceForgeAPI.syncVoiceGag(v.voice_id);
          VoiceForgeApp.toast(`已将「${v.name}」写入 GAG_config.json 并设为当前预设`);
          this.loadVoices(v.voice_id);
        } catch (err) {
          VoiceForgeApp.toast(err.message, "err");
        }
      });

      card.querySelector('[data-act="del"]').addEventListener("click", async () => {
        try {
          await VoiceForgeAPI.deleteVoice(v.voice_id);
          if (this.selectedVoiceId === v.voice_id) this.selectedVoiceId = null;
          VoiceForgeApp.toast(`已删除角色「${v.name}」`);
          this.loadVoices();
        } catch (err) {
          VoiceForgeApp.toast(err.message, "err");
        }
      });

      box.appendChild(card);
    });
  },

  _syncRefPanel(voice) {
    this.refDirty = false;
    if (this.lastRefPreviewUrl) {
      URL.revokeObjectURL(this.lastRefPreviewUrl);
      this.lastRefPreviewUrl = null;
    }
    const fileInput = document.getElementById("st-ref-file");
    const fileLabel = document.getElementById("st-ref-file-label");
    const statusPill = document.getElementById("st-ref-status");
    const player = document.getElementById("st-ref-player");
    const textInp = document.getElementById("st-ref-text");
    const langSel = document.getElementById("st-ref-lang");
    const galleryBox = document.getElementById("st-emo-gallery");

    fileInput.value = "";
    fileLabel.textContent = "选择或拖入 3~10 秒参考音频以绑定或更换";

    const miniPill = document.getElementById("st-ref-mini-pill");
    const miniText = document.getElementById("st-ref-mini-text");
    const refDrop = document.getElementById("st-ref-drop");
    if (refDrop) refDrop.classList.remove("has-file");

    if (!voice) {
      statusPill.className = "pill pill-neutral";
      statusPill.textContent = "未选择角色";
      player.classList.add("hidden");
      player.removeAttribute("src");
      textInp.value = "";
      galleryBox.classList.add("hidden");
      if (miniPill) { miniPill.className = "pill pill-neutral"; miniPill.textContent = "未选择"; }
      if (miniText) miniText.textContent = "请先在左侧点选角色";
      return;
    }

    textInp.value = voice.ref_text || "";
    const langVal = (voice.ref_lang || voice.language || "zh").replace("all_", "");
    langSel.value = ["zh", "ja", "en", "yue", "auto"].includes(langVal) ? langVal : "zh";

    if (voice.ref_audio_path) {
      statusPill.className = "pill pill-ok";
      statusPill.textContent = "已绑定参考音频";
      player.src = `/api/voices/${encodeURIComponent(voice.voice_id)}/ref-audio?t=${Date.now()}`;
      player.classList.remove("hidden");
      if (miniPill) { miniPill.className = "pill pill-ok"; miniPill.textContent = "已就绪"; }
      if (miniText) miniText.textContent = voice.ref_text || voice.ref_audio_path;
    } else {
      statusPill.className = "pill pill-warn";
      statusPill.textContent = "缺少参考音频 (请选一条)";
      player.classList.add("hidden");
      player.removeAttribute("src");
      if (miniPill) { miniPill.className = "pill pill-warn"; miniPill.textContent = "缺参考音频"; }
      if (miniText) miniText.textContent = "请点右侧按钮上传或从情绪库挑选参考音频";
    }

    this._renderVoiceEmotionGallery(voice);
  },

  _renderVoiceEmotionGallery(voice) {
    const gallery = document.getElementById("st-emo-gallery");
    const refs = voice.emotion_refs || [];
    if (refs.length === 0) {
      gallery.classList.add("hidden");
      return;
    }
    gallery.classList.remove("hidden");
    document.getElementById("st-emo-count-badge").textContent = `${refs.length} 条可用`;

    const counts = {};
    refs.forEach((r) => {
      counts[r.emotion_zh] = (counts[r.emotion_zh] || 0) + 1;
    });

    const filterBar = document.getElementById("st-emo-filter-bar");
    filterBar.innerHTML = "";
    const keys = ["all", ...Object.keys(counts)];
    keys.forEach((k) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `emo-filter-pill ${this.galleryEmoFilter === k ? "active" : ""}`;
      btn.textContent = k === "all" ? `全部 (${refs.length})` : `${k} (${counts[k]})`;
      btn.addEventListener("click", () => {
        this.galleryEmoFilter = k;
        this._renderVoiceEmotionGallery(voice);
      });
      filterBar.appendChild(btn);
    });

    const listBox = document.getElementById("st-emo-items");
    listBox.innerHTML = "";
    const visible = this.galleryEmoFilter === "all"
      ? refs
      : refs.filter((r) => r.emotion_zh === this.galleryEmoFilter);

    visible.forEach((r) => {
      const row = document.createElement("div");
      row.className = "file-queue-item";
      const pct = Math.round((r.confidence || 0) * 100);
      const esc = VoiceForgeApp.escHtml;
      const disp = esc(r.text || r.filename);
      row.innerHTML = `
        <span class="pill pill-ok">${esc(r.emotion_zh)} ${pct}%</span>
        <span class="file-queue-name" title="${disp}">${disp} (${Number(r.duration || 0).toFixed(1)}s)</span>
        <div class="actions-row">
          <button type="button" class="btn btn-ghost btn-sm" data-act="play">试听</button>
          <button type="button" class="btn btn-primary btn-sm" data-act="apply">选用</button>
        </div>
      `;
      row.querySelector('[data-act="play"]').addEventListener("click", () => {
        this.previewAudio.src = `/api/voices/${encodeURIComponent(voice.voice_id)}/emotion-refs/${encodeURIComponent(r.ref_id)}/audio`;
        this.previewAudio.play().catch(() => {});
      });
      row.querySelector('[data-act="apply"]').addEventListener("click", async () => {
        try {
          const updated = await VoiceForgeAPI.applyVoiceEmotionRef(voice.voice_id, r.ref_id);
          if (updated.voice_id === this.selectedVoiceId) await this.loadVoices(updated.voice_id);
          VoiceForgeApp.toast(`已切换参考音频为「${r.emotion_zh}」语气`);
        } catch (err) {
          VoiceForgeApp.toast(err.message, "err");
        }
      });
      listBox.appendChild(row);
    });
  },

  async runEmotionAnalyze() {
    const jobId = document.getElementById("emo-job-select").value.trim();
    if (!jobId && this.emoInputFiles.length === 0) {
      VoiceForgeApp.toast("请上传音频文件，或从上方选择一个已训练任务", "err");
      return;
    }

    const opts = {
      model_size: document.getElementById("emo-model-size").value,
      auto_slice_long: document.getElementById("emo-slice-long").checked,
      use_filename_as_text: document.getElementById("emo-fn-text").checked,
      auto_asr_missing_text: document.getElementById("emo-auto-asr").checked,
      save_to_voice: document.getElementById("emo-save-voice").checked,
      top_k_per_emotion: 3,
    };

    const fd = new FormData();
    this.emoInputFiles.forEach((f) => fd.append("files", f));
    if (jobId) fd.append("source_job_id", jobId);
    if (this.selectedVoiceId && opts.save_to_voice) fd.append("voice_id", this.selectedVoiceId);
    fd.append("options_json", JSON.stringify(opts));

    const btn = document.getElementById("btn-emo-run");
    const badge = document.getElementById("emo-batch-status");
    btn.disabled = true;
    btn.textContent = "AI 正在离线识别情绪...";
    badge.className = "pill pill-warn";
    badge.textContent = "分析中";

    try {
      const res = await VoiceForgeAPI.analyzeEmotions(fd);
      this.emoBatchFilter = "all";
      this.renderEmotionBatch(res);
      badge.className = "pill pill-ok";
      badge.textContent = `完成 (${res.total_analyzed}条)`;
      if (res.bound_voice_id) {
        if (res.bound_voice_id === this.selectedVoiceId) await this.loadVoices(res.bound_voice_id);
        VoiceForgeApp.toast(`识别完成并已写入当前角色情绪库！`);
      } else {
        VoiceForgeApp.toast(`情绪分析完成，共识别 ${res.total_analyzed} 条片段`);
      }
      VoiceForgeApp.refreshGlobalStatus();
    } catch (err) {
      badge.className = "pill pill-danger";
      badge.textContent = "分析失败";
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "开始 AI 情绪分析";
    }
  },

  renderEmotionBatch(res) {
    this.emoBatch = res;
    document.getElementById("emo-res-empty").classList.add("hidden");
    document.getElementById("emo-res-box").classList.remove("hidden");
    document.getElementById("btn-emo-zip").href = res.zip_url;

    const filterBar = document.getElementById("emo-res-filter-bar");
    filterBar.innerHTML = "";
    const counts = res.counts_by_emotion || {};
    ["all", ...Object.keys(counts)].forEach((k) => {
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = `emo-filter-pill ${this.emoBatchFilter === k ? "active" : ""}`;
      pill.textContent = k === "all" ? `全部 (${res.total_analyzed})` : `${k} (${counts[k]})`;
      pill.addEventListener("click", () => {
        this.emoBatchFilter = k;
        this.renderEmotionBatch(res);
      });
      filterBar.appendChild(pill);
    });

    const tbody = document.getElementById("emo-res-tbody");
    tbody.innerHTML = "";
    const items = (res.items || []).filter((it) => this.emoBatchFilter === "all" || it.emotion_zh === this.emoBatchFilter);
    items.forEach((it) => {
      const tr = document.createElement("tr");
      const pct = Math.round((it.confidence || 0) * 100);
      const esc = VoiceForgeApp.escHtml;
      tr.innerHTML = `
        <td>
          <span class="pill ${it.is_top_pick ? "pill-ok" : "pill-neutral"}">${esc(it.emotion_zh)}</span>
        </td>
        <td>${pct}%</td>
        <td>
          <div title="${esc(it.filename)}">${esc(it.text || it.filename)}</div>
          <div class="muted">${esc(it.filename)} · ${Number(it.duration).toFixed(1)}s · 质检 ${Math.round(it.quality_score)}</div>
        </td>
        <td>
          <div class="actions-row">
            <button type="button" class="btn btn-ghost btn-sm" data-act="play">试听</button>
            <button type="button" class="btn btn-primary btn-sm" data-act="use">设为参考</button>
          </div>
        </td>
      `;
      tr.querySelector('[data-act="play"]').addEventListener("click", () => {
        this.previewAudio.src = it.clip_url;
        this.previewAudio.play().catch(() => {});
      });
      tr.querySelector('[data-act="use"]').addEventListener("click", () => this.useBatchClipAsRef(it));
      tbody.appendChild(tr);
    });
  },

  async useBatchClipAsRef(item) {
    if (!this.selectedVoiceId) {
      VoiceForgeApp.toast("请先在上方左侧列表选中一个角色音色", "err");
      return;
    }
    try {
      const voiceId = this.selectedVoiceId;
      const resp = await fetch(item.clip_url);
      if (!resp.ok) throw new Error(`读取切片音频失败 (HTTP ${resp.status})`);
      const blob = await resp.blob();
      if (this.selectedVoiceId !== voiceId) return;
      const fd = new FormData();
      fd.append("ref_audio", new File([blob], item.filename, { type: "audio/wav" }));
      fd.append("ref_text", item.text || "");
      fd.append("ref_lang", document.getElementById("st-ref-lang").value || "zh");
      const updated = await VoiceForgeAPI.updateVoiceReference(this.selectedVoiceId, fd);
      if (updated.voice_id === this.selectedVoiceId) await this.loadVoices(updated.voice_id);
      VoiceForgeApp.toast(`已将「${item.emotion_zh}」片段设为角色参考音频`);
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    }
  },

  async bindCurrentBatchToVoice() {
    if (!this.emoBatch) return;
    if (!this.selectedVoiceId) {
      VoiceForgeApp.toast("请先在上方左侧选中目标角色音色", "err");
      return;
    }
    try {
      const updated = await VoiceForgeAPI.bindEmotionBatchToVoice(this.emoBatch.batch_id, this.selectedVoiceId);
      if (updated.voice_id === this.selectedVoiceId) await this.loadVoices(updated.voice_id);
      VoiceForgeApp.toast(`已将精选情绪切片归入「${updated.name}」的情绪参考库`);
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    }
  },

  async autoTranscribeCurrentRef() {
    if (!this.selectedVoiceId) {
      VoiceForgeApp.toast("请先在左侧选择一个角色音色", "err");
      return;
    }
    const sel = this.voices.find((v) => v.voice_id === this.selectedVoiceId);
    const fileInput = document.getElementById("st-ref-file");
    const newFile = fileInput.files && fileInput.files[0];
    if (!newFile && !(sel && sel.ref_audio_path)) {
      VoiceForgeApp.toast("请先选择参考音频文件", "err");
      return;
    }

    const btn = document.getElementById("btn-st-ref-asr");
    btn.disabled = true;
    btn.textContent = "识别中...";
    try {
      const fd = new FormData();
      if (newFile) fd.append("ref_audio", newFile);
      fd.append("lang", document.getElementById("st-ref-lang").value);
      const voiceId = this.selectedVoiceId;
      const before = document.getElementById("st-ref-text").value;
      const res = await VoiceForgeAPI.autoTranscribeVoiceRef(voiceId, fd);
      if (voiceId !== this.selectedVoiceId || fileInput.files[0] !== newFile ||
          before !== document.getElementById("st-ref-text").value ||
          fd.get("lang") !== document.getElementById("st-ref-lang").value) return;
      if (fd.get("lang") === "auto" && ["zh", "ja", "en", "yue"].includes(res.lang)) {
        document.getElementById("st-ref-lang").value = res.lang;
      }
      document.getElementById("st-ref-text").value = res.text || "";
      this.refDirty = true;
      VoiceForgeApp.toast("参考台词自动识别完成，请点击保存或直接试听");
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "自动识别台词";
    }
  },

  async saveReference(silent = false) {
    if (!this.selectedVoiceId) {
      VoiceForgeApp.toast("请先在左侧选择一个角色音色", "err");
      return null;
    }
    const sel = this.voices.find((v) => v.voice_id === this.selectedVoiceId);
    const fileInput = document.getElementById("st-ref-file");
    const newFile = fileInput.files && fileInput.files[0];
    if (!newFile && !(sel && sel.ref_audio_path)) {
      if (!silent) VoiceForgeApp.toast("请先选一条 3~10 秒参考音频", "err");
      return null;
    }

    const fd = new FormData();
    if (newFile) fd.append("ref_audio", newFile);
    fd.append("ref_text", document.getElementById("st-ref-text").value);
    fd.append("ref_lang", document.getElementById("st-ref-lang").value);

    const btn = document.getElementById("btn-st-ref-save");
    if (btn.disabled) return null;
    btn.disabled = true;
    try {
      const updated = await VoiceForgeAPI.updateVoiceReference(this.selectedVoiceId, fd);
      if (updated.voice_id !== this.selectedVoiceId || fileInput.files[0] !== newFile ||
          fd.get("ref_text") !== document.getElementById("st-ref-text").value ||
          fd.get("ref_lang") !== document.getElementById("st-ref-lang").value) return null;
      this.refDirty = false;
      await this.loadVoices(updated.voice_id);
      if (!silent) VoiceForgeApp.toast(`已更新角色「${updated.name}」的参考音频`);
      return updated;
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
      return null;
    } finally {
      btn.disabled = false;
    }
  },

  async _ensureVoiceReadyForSynthesis() {
    if (!this.selectedVoiceId) {
      VoiceForgeApp.toast("请先选择一个角色音色", "err");
      return false;
    }
    const fileInput = document.getElementById("st-ref-file");
    const hasNewFile = Boolean(fileInput.files && fileInput.files[0]);
    if (this.refDirty || hasNewFile) {
      const saved = await this.saveReference(true);
      if (!saved) return false;
    }
    const sel = this.voices.find((v) => v.voice_id === this.selectedVoiceId);
    if (!sel || !sel.ref_audio_path) {
      VoiceForgeApp.toast("该旧模型尚未绑定参考音频，请先在上方选一条 3~10 秒干声", "err");
      return false;
    }
    return true;
  },

  async synthesizeSingle() {
    if (document.getElementById("btn-st-synth").disabled) return;
    const voiceId = this.selectedVoiceId;
    const text = document.getElementById("st-single-text").value.trim();
    if (!text) {
      VoiceForgeApp.toast("请输入要合成的台词", "err");
      return;
    }
    const btn = document.getElementById("btn-st-synth");
    btn.disabled = true;
    btn.textContent = "生成中...";
    try {
      if (!(await this._ensureVoiceReadyForSynthesis()) || voiceId !== this.selectedVoiceId) return;
      const blob = await VoiceForgeAPI.synthesizeVoice({
        voice_id: this.selectedVoiceId,
        text,
        text_lang: document.getElementById("st-lang").value,
        text_split_method: document.getElementById("st-split").value,
        speed_factor: parseFloat(document.getElementById("st-speed").value) || 1.0,
      });
      if (voiceId !== this.selectedVoiceId) return;
      if (this.lastAudioUrl) URL.revokeObjectURL(this.lastAudioUrl);
      this.lastAudioUrl = URL.createObjectURL(blob);
      const audio = document.getElementById("st-out-audio");
      const waveWrap = document.getElementById("st-out-wave-wrap");
      audio.src = this.lastAudioUrl;
      audio.classList.remove("hidden");
      if (waveWrap && window.VoiceForgeWave) {
        waveWrap.classList.remove("hidden");
        window.VoiceForgeWave.render("st-out-wave", blob);
      }
      audio.play().catch(() => {});
      VoiceForgeApp.refreshGlobalStatus();
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "生成试听";
    }
  },

  async synthesizeBatch() {
    if (document.getElementById("btn-st-batch").disabled) return;
    const voiceId = this.selectedVoiceId;
    const engine = document.getElementById("st-batch-engine").value;
    const lines = document
      .getElementById("st-batch-text")
      .value.split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (lines.length === 0) {
      VoiceForgeApp.toast("请至少输入一行台词", "err");
      return;
    }
    const btn = document.getElementById("btn-st-batch");
    btn.disabled = true;
    btn.textContent = `批量合成 ${lines.length} 句中...`;
    try {
      if (!(await this._ensureVoiceReadyForSynthesis()) || voiceId !== this.selectedVoiceId) return;
      const zipBlob = await VoiceForgeAPI.batchSynthesizeZip({
        voice_id: this.selectedVoiceId,
        engine,
        lines,
        text_lang: document.getElementById("st-lang").value,
        text_split_method: document.getElementById("st-split").value,
        speed_factor: parseFloat(document.getElementById("st-speed").value) || 1.0,
      });
      const url = URL.createObjectURL(zipBlob);
      let a;
      try {
        a = document.createElement("a");
        a.href = url;
        a.download = `dubbing_${voiceId}.zip`;
        document.body.appendChild(a);
        a.click();
      } finally {
        setTimeout(() => URL.revokeObjectURL(url), 5000);
        a?.remove();
      }
      VoiceForgeApp.toast(`批量导出成功（共 ${lines.length} 句 + SRT 时间轴）`);
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "批量合成并下载 ZIP 压缩包";
    }
  },
};
