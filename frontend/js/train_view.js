/* Tab 1: One-Click SRT -> GPT-SoVITS Training & Interactive SRT Review */

window.TrainView = {
  currentJobId: null,
  currentJobConfig: null,
  _loadedSrtJobId: null,
  playingRowIdx: null,
  eventSource: null,
  retryTimer: null,
  loadSequence: 0,
  savingSrt: false,
  jobStatus: null,
  gpuProfileApplied: false,
  srtRows: [],
  completedVoiceId: null,
  mergedHandoff: null,

  init() {
    this.bindMediaDrop();
    this.bindFileDrop("tr-srt-file", "tr-srt-label", "可选：已有 .srt 字幕文件（不传则自动 AI 生成）");

    document.getElementById("btn-tr-clear-handoff").addEventListener("click", () => {
      this.clearMergedHandoff();
    });

    document.getElementById("train-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this.startJob();
    });

    document.getElementById("btn-cancel-train").addEventListener("click", async () => {
      if (!this.currentJobId) return;
      try {
        const res = await VoiceForgeAPI.cancelJob(this.currentJobId);
        if (res && res.ok === false) {
          VoiceForgeApp.toast("该任务已完成或模型已入库，无法再中止（正在做收尾的情绪分析）", "err");
        } else {
          VoiceForgeApp.toast("已发送中止信号");
        }
      } catch (err) {
        VoiceForgeApp.toast(err.message, "err");
      }
    });

    document.getElementById("btn-save-srt").addEventListener("click", () => this.saveSrt(false));
    document.getElementById("btn-continue-srt").addEventListener("click", () => this.saveSrt(true));

    const hwBox = document.getElementById("tr-hotwords");
    if (hwBox) {
      try {
        const savedHw = localStorage.getItem("voiceforge_asr_hotwords");
        if (savedHw) hwBox.value = savedHw;
      } catch (_) {}
      hwBox.addEventListener("input", () => {
        try {
          localStorage.setItem("voiceforge_asr_hotwords", hwBox.value);
        } catch (_) {}
      });
    }

    const addSpkBtn = document.getElementById("btn-tr-add-speaker-hw");
    if (addSpkBtn && hwBox) {
      addSpkBtn.addEventListener("click", () => {
        const spk = (document.getElementById("tr-speaker")?.value || "").trim();
        if (!spk) {
          VoiceForgeApp.toast("请先填写角色名称", "err");
          return;
        }
        const existing = hwBox.value.split(/[\r\n,，、;；\t]+/).map((s) => s.trim()).filter(Boolean);
        if (!existing.includes(spk)) {
          hwBox.value = hwBox.value.trim() ? `${hwBox.value.trim()}、${spk}` : spk;
          try {
            localStorage.setItem("voiceforge_asr_hotwords", hwBox.value);
          } catch (_) {}
          VoiceForgeApp.toast(`已加入热词「${spk}」`);
        } else {
          VoiceForgeApp.toast(`热词中已包含「${spk}」`);
        }
      });
    }

    const applyHwBtn = document.getElementById("btn-srt-apply-hotwords");
    if (applyHwBtn) {
      applyHwBtn.addEventListener("click", () => this.applyHotwordsOnSrt());
    }
    const replaceAllBtn = document.getElementById("btn-srt-replace-all");
    if (replaceAllBtn) {
      replaceAllBtn.addEventListener("click", () => this.replaceAllInSrt());
    }

    const previewAudio = document.getElementById("srt-preview-audio");
    if (previewAudio) {
      const clearPlaying = () => {
        if (this.playingRowIdx !== null) {
          this.playingRowIdx = null;
          this.updatePlayingRowUi();
        }
      };
      previewAudio.addEventListener("ended", clearPlaying);
      previewAudio.addEventListener("pause", () => {
        if (previewAudio.ended) clearPlaying();
      });
      previewAudio.addEventListener("error", clearPlaying);
    }

    document.getElementById("tr-history-select").addEventListener("change", (e) => {
      const jid = e.target.value;
      if (jid) this.loadJob(jid);
    });

    document.getElementById("btn-go-dubbing").addEventListener("click", () => {
      VoiceForgeApp.switchTab("studio");
      if (window.StudioView) {
        window.StudioView.loadVoices(this.completedVoiceId);
      }
    });

    const copyBtn = document.getElementById("btn-tr-copy-logs");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const txt = document.getElementById("tr-logs").textContent || "";
        if (!txt) {
          VoiceForgeApp.toast("当前暂无可复制的日志", "err");
          return;
        }
        try {
          await navigator.clipboard.writeText(txt);
          VoiceForgeApp.toast("已复制运行日志到剪贴板");
        } catch (_) {
          VoiceForgeApp.toast("复制失败，请手动选中复制", "err");
        }
      });
    }

    this.refreshHistory();
  },

  bindMediaDrop() {
    const input = document.getElementById("tr-media-file");
    const label = document.getElementById("tr-media-label");
    const zone = input.closest(".dropzone");
    const defaultText = "拖拽或点击选择角色原音频 / 视频（支持多选，自动整理合并）";
    const updateLabel = (files) => {
      if (files.length === 1) {
        this.clearMergedHandoff();
        label.textContent = `已选择: ${files[0].name} (${(files[0].size / 1024 / 1024).toFixed(2)} MB)`;
        if (zone) zone.classList.add("has-file");
      } else if (files.length >= 2) {
        this.clearMergedHandoff();
        const totalMb = files.reduce((s, f) => s + f.size, 0) / 1024 / 1024;
        label.textContent = `已多选 ${files.length} 条语音 (${totalMb.toFixed(2)} MB) —— 开练时自动整理合并为一条`;
        if (zone) zone.classList.add("has-file");
      } else {
        label.textContent = defaultText;
        if (zone) zone.classList.remove("has-file");
      }
    };
    input.addEventListener("change", () => {
      const files = input.files ? Array.from(input.files) : [];
      updateLabel(files);
    });
    VoiceForgeApp.bindDropzone(zone, input, (files) => updateLabel(Array.from(files)));
  },

  attachMergedAudio(mergeResp, useFilenameSrt) {
    this.mergedHandoff = {
      merge_id: mergeResp.merge_id,
      output_name: mergeResp.output_name,
      total_duration: mergeResp.total_duration,
      included_count: mergeResp.included_count,
      use_merged_srt: Boolean(useFilenameSrt),
    };
    const input = document.getElementById("tr-media-file");
    const zone = input.closest(".dropzone");
    input.value = "";
    document.getElementById("tr-media-label").textContent = "已直接载入来自「多条语音整理」的合并音频（也可重选文件覆盖）";
    if (zone) zone.classList.add("has-file");
    document.getElementById("tr-handoff-banner").classList.remove("hidden");
    document.getElementById("tr-handoff-text").textContent =
      `已接入合并音频：${mergeResp.output_name}（${mergeResp.included_count}条 · ${mergeResp.total_duration}s）`;
    document.getElementById("tr-use-fn-srt").checked = Boolean(useFilenameSrt);
  },

  clearMergedHandoff() {
    this.mergedHandoff = null;
    document.getElementById("tr-handoff-banner").classList.add("hidden");
    document.getElementById("tr-handoff-text").textContent = "";
  },

  bindFileDrop(inputId, labelId, defaultText) {
    const input = document.getElementById(inputId);
    const label = document.getElementById(labelId);
    const zone = input.closest(".dropzone");
    const updateLabel = (files) => {
      const f = files && files[0];
      label.textContent = f ? `已选择: ${f.name} (${(f.size / 1024 / 1024).toFixed(2)} MB)` : defaultText;
      if (zone) zone.classList.toggle("has-file", Boolean(f));
    };
    input.addEventListener("change", () => updateLabel(input.files));
    VoiceForgeApp.bindDropzone(zone, input, updateLabel);
  },

  applyGpuProfile(gpu) {
    if (!gpu || this.gpuProfileApplied) return;
    document.getElementById("tr-bs-s2").value = gpu.batch_size_sovits || 4;
    document.getElementById("tr-bs-s1").value = gpu.batch_size_gpt || 4;
    this.gpuProfileApplied = true;
  },

  async startJob() {
    if (document.getElementById("btn-start-train").disabled) return;
    const mediaInput = document.getElementById("tr-media-file");
    const files = mediaInput.files ? Array.from(mediaInput.files) : [];
    if (files.length === 0 && !this.mergedHandoff) {
      VoiceForgeApp.toast("请先选择音频/视频文件，或从「多条语音整理」发送音频过来", "err");
      return;
    }

    const opts = {
      speaker_name: document.getElementById("tr-speaker").value.trim() || "新角色",
      version: document.getElementById("tr-version").value,
      language: document.getElementById("tr-lang").value,
      asr_engine: document.getElementById("tr-asr-engine").value,
      asr_hotwords: (document.getElementById("tr-hotwords")?.value || "").trim(),
      enable_uvr5: document.getElementById("tr-uvr5").checked,
      uvr5_vocal_model: document.getElementById("tr-uvr5-vocal").value,
      uvr5_dereverb_model: document.getElementById("tr-uvr5-dereverb").value,
      pause_for_srt_review: document.getElementById("tr-pause-srt").checked,
      auto_optimize_srt: document.getElementById("tr-opt-srt").checked,
      use_filename_as_srt: document.getElementById("tr-use-fn-srt").checked,
      auto_analyze_emotions: document.getElementById("tr-auto-emotion").checked,
      sync_gag: document.getElementById("tr-sync-gag").checked,
      sovits_epochs: parseInt(document.getElementById("tr-s2-epochs").value, 10) || 8,
      gpt_epochs: parseInt(document.getElementById("tr-s1-epochs").value, 10) || 15,
      batch_size_sovits: parseInt(document.getElementById("tr-bs-s2").value, 10) || 4,
      batch_size_gpt: parseInt(document.getElementById("tr-bs-s1").value, 10) || 4,
    };

    const fd = new FormData();
    if (files.length > 0) {
      files.forEach((f) => fd.append("media_files", f));
    } else if (this.mergedHandoff) {
      fd.append("merged_id", this.mergedHandoff.merge_id);
      fd.append("use_merged_srt", opts.use_filename_as_srt ? "true" : "false");
    }
    const srtInput = document.getElementById("tr-srt-file");
    if (srtInput.files && srtInput.files[0]) {
      fd.append("srt_file", srtInput.files[0]);
    }
    fd.append("options_json", JSON.stringify(opts));

    const btn = document.getElementById("btn-start-train");
    btn.disabled = true;
    try {
      const job = await VoiceForgeAPI.createTrainJob(fd);
      VoiceForgeApp.toast(`任务「${job.speaker_name}」已启动`);
      document.getElementById("tr-logs").textContent = "";
      document.getElementById("tr-complete-card").classList.add("hidden");
      document.getElementById("srt-review-card").classList.add("hidden");
      this.attachJob(job);
      await this.refreshHistory();
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
      btn.disabled = false;
    }
  },

  async refreshHistory() {
    try {
      const jobs = await VoiceForgeAPI.listTrainJobs();
      const sel = document.getElementById("tr-history-select");
      sel.innerHTML = '<option value="">历史任务切换...</option>';
      jobs.forEach((j) => {
        const opt = document.createElement("option");
        opt.value = j.job_id;
        opt.textContent = `${j.speaker_name} (${j.version}) - ${j.status}`;
        sel.appendChild(opt);
      });
      if (!this.currentJobId && jobs.length > 0) {
        const active = jobs.find((job) => ["running", "queued", "awaiting_srt_review"].includes(job.status));
        this.loadJob((active || jobs[0]).job_id);
      }
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    }
  },

  async loadJob(jobId) {
    const sequence = ++this.loadSequence;
    try {
      const job = await VoiceForgeAPI.getTrainJob(jobId);
      if (sequence !== this.loadSequence) return;
      document.getElementById("tr-logs").textContent = (job.logs || []).join("\n");
      this.attachJob(job);
    } catch (err) {
      if (sequence === this.loadSequence) VoiceForgeApp.toast(err.message, "err");
    }
  },

  attachJob(job) {
    this.loadSequence++;
    clearTimeout(this.retryTimer);
    if (this.currentJobId !== job.job_id) {
      this._loadedSrtJobId = null;
      this.stopSrtPreview();
    }
    this.currentJobId = job.job_id;
    this.currentJobConfig = job.config || null;
    document.getElementById("tr-complete-card").classList.add("hidden");
    if (job.status !== "awaiting_srt_review") {
      document.getElementById("srt-review-card").classList.add("hidden");
    }
    this.renderJobState(job);
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
    if (["queued", "running", "awaiting_srt_review"].includes(job.status)) {
      if (job.status === "awaiting_srt_review" && this._loadedSrtJobId !== job.job_id) {
        this._loadedSrtJobId = job.job_id;
        this.loadSrtReview(job.job_id);
      }
      const es = new EventSource(`/api/train/jobs/${encodeURIComponent(job.job_id)}/events`);
      this.eventSource = es;
      let sseErrCount = 0;
      es.onmessage = (ev) => {
        if (this.eventSource !== es) return;
        sseErrCount = 0;
        try {
          const data = JSON.parse(ev.data);
          if (data.logs && Array.isArray(data.logs)) {
            const logEl = document.getElementById("tr-logs");
            logEl.textContent = data.logs.join("\n");
            logEl.scrollTop = logEl.scrollHeight;
          } else if (data.log_line) {
            const logEl = document.getElementById("tr-logs");
            const nextTxt = logEl.textContent ? `${logEl.textContent}\n${data.log_line}` : data.log_line;
            logEl.textContent = nextTxt.length > 120000 ? nextTxt.slice(-80000) : nextTxt;
            logEl.scrollTop = logEl.scrollHeight;
          }
          this.renderJobState(data);
          if (data.status === "awaiting_srt_review" && this._loadedSrtJobId !== job.job_id) {
            this._loadedSrtJobId = job.job_id;
            this.loadSrtReview(job.job_id);
          }
          if (["completed", "failed", "cancelled"].includes(data.status)) {
            es.close();
            this.eventSource = null;
            this.onTerminalState(job.job_id).catch((err) => VoiceForgeApp.toast(err.message, "err"));
          }
        } catch (_) {}
      };
      es.onerror = () => {
        if (this.eventSource !== es) return;
        if (++sseErrCount < 5 && es.readyState !== EventSource.CLOSED) return;
        es.close();
        this.eventSource = null;
        VoiceForgeApp.toast("进度连接中断，正在重新获取任务状态", "err");
        this.retryJob(job.job_id);
      };
    } else if (job.status === "completed") {
      this.showCompleteBox(job);
    }
  },

  retryJob(jobId) {
    clearTimeout(this.retryTimer);
    this.retryTimer = setTimeout(async () => {
      if (jobId !== this.currentJobId || this.eventSource) return;
      try {
        const job = await VoiceForgeAPI.getTrainJob(jobId);
        if (jobId === this.currentJobId && !this.eventSource) this.attachJob(job);
      } catch (err) {
        if (jobId !== this.currentJobId || this.eventSource) return;
        if (err.status === 404) {
          document.getElementById("btn-start-train").disabled = false;
          VoiceForgeApp.toast(err.message, "err");
          return;
        }
        this.retryJob(jobId);
      }
    }, 3000);
  },

  async onTerminalState(jobId) {
    document.getElementById("btn-start-train").disabled = false;
    document.getElementById("btn-cancel-train").classList.add("hidden");
    const full = await VoiceForgeAPI.getTrainJob(jobId);
    if (this.currentJobId !== jobId) return;
    this.renderJobState(full);
    if (full.status === "completed") {
      this.showCompleteBox(full);
      if (window.StudioView) window.StudioView.loadVoices(full.voice_id);
      VoiceForgeApp.toast(`角色「${full.speaker_name}」训练成功并已入库！`);
    } else if (full.status === "failed") {
      VoiceForgeApp.toast(`训练失败: ${full.error}`, "err");
    }
    this.refreshHistory();
  },

  renderJobState(st) {
    this.jobStatus = st.status;
    if (st.status !== "awaiting_srt_review" && this._loadedSrtJobId) {
      this._loadedSrtJobId = null;
      this.stopSrtPreview();
      document.getElementById("srt-review-card").classList.add("hidden");
    }
    const pct = Math.round(st.progress || 0);
    const fill = document.getElementById("tr-progress-fill");
    fill.style.width = `${pct}%`;
    fill.classList.toggle("running", ["queued", "running"].includes(st.status));
    document.getElementById("tr-progress-pct").textContent = `${pct}%`;
    document.getElementById("tr-stage-text").textContent = st.message || st.stage || "";

    const badge = document.getElementById("tr-job-badge");
    const btnStart = document.getElementById("btn-start-train");
    const btnCancel = document.getElementById("btn-cancel-train");

    if (st.status === "completed") {
      badge.className = "pill pill-ok";
      badge.textContent = "训练完成";
      btnStart.disabled = false;
      btnCancel.classList.add("hidden");
    } else if (st.status === "failed") {
      badge.className = "pill pill-danger";
      badge.textContent = "训练失败";
      btnStart.disabled = false;
      btnCancel.classList.add("hidden");
    } else if (st.status === "cancelled") {
      badge.className = "pill pill-warn";
      badge.textContent = "已取消";
      btnStart.disabled = false;
      btnCancel.classList.add("hidden");
    } else if (st.status === "awaiting_srt_review") {
      badge.className = "pill pill-warn";
      badge.textContent = "等待字幕微调确认";
      btnStart.disabled = true;
      btnCancel.classList.remove("hidden");
    } else {
      badge.className = "pill pill-ok";
      badge.textContent = "运行中";
      btnStart.disabled = true;
      btnCancel.classList.remove("hidden");
    }

    const order = ["extracting", "uvr5", "asr", "slicing", "prep_1abc", "train_sovits", "train_gpt", "completed"];
    const curStage = st.stage === "awaiting_srt_review" ? "asr" : st.stage === "finalizing" ? "train_gpt" : st.stage;
    const curIdx = order.indexOf(curStage);
    document.querySelectorAll("#tr-stepper .step").forEach((el) => {
      const idx = order.indexOf(el.dataset.stage);
      el.classList.remove("active", "done");
      if (st.status === "completed" || (curIdx >= 0 && idx < curIdx)) {
        el.classList.add("done");
      } else if (idx === curIdx && ["running", "awaiting_srt_review"].includes(st.status)) {
        el.classList.add("active");
      }
    });
  },

  showCompleteBox(job) {
    this.completedVoiceId = job.voice_id;
    const box = document.getElementById("tr-complete-card");
    box.classList.remove("hidden");
    const emoSummary = job.emotion_counts && Object.keys(job.emotion_counts).length > 0
      ? Object.entries(job.emotion_counts).map(([k, v]) => `${k} ${v}`).join(" / ")
      : "";
    const esc = VoiceForgeApp.escHtml;
    document.getElementById("tr-complete-meta").innerHTML =
      `<div>GPT 权重: <code>${esc(job.gpt_weight || "")}</code></div>` +
      `<div>SoVITS 权重: <code>${esc(job.sovits_weight || "")}</code></div>` +
      `<div>自动筛选参考台词: ${esc(job.ref_text || "")}</div>` +
      (emoSummary ? `<div>自动情绪识别统计: <strong>${esc(emoSummary)}</strong>（可在配音台直接按情绪挑选）</div>` : "") +
      `<div>GAG_config.json 同步: <strong>${job.gag_synced ? "已自动写入并设为当前预设" : "未同步"}</strong></div>`;
    const audio = document.getElementById("tr-ref-audio");
    const waveWrap = document.getElementById("tr-ref-wave-wrap");
    if (job.voice_id) {
      const refUrl = `/api/voices/${encodeURIComponent(job.voice_id)}/ref-audio`;
      audio.src = refUrl;
      if (waveWrap && window.VoiceForgeWave) {
        waveWrap.classList.remove("hidden");
        window.VoiceForgeWave.render("tr-ref-wave", refUrl);
      }
    }
  },

  async loadSrtReview(jobId) {
    try {
      this.stopSrtPreview();
      const segs = await VoiceForgeAPI.getJobSrt(jobId);
      if (jobId !== this.currentJobId || this.jobStatus !== "awaiting_srt_review") return;
      this.srtRows = segs;
      const hwInput = document.getElementById("srt-hotwords-input");
      if (hwInput) {
        const cfgHw = (this.currentJobConfig && this.currentJobConfig.asr_hotwords) || "";
        const formHw = document.getElementById("tr-hotwords")?.value || "";
        let storedHw = "";
        try {
          storedHw = localStorage.getItem("voiceforge_asr_hotwords") || "";
        } catch (_) {}
        hwInput.value = (cfgHw || formHw || storedHw).trim();
      }
      document.getElementById("srt-review-card").classList.remove("hidden");
      this.renderSrtTable();
    } catch (err) {
      if (jobId !== this.currentJobId) return;
      this._loadedSrtJobId = null;
      VoiceForgeApp.toast(err.message, "err");
      clearTimeout(this.retryTimer);
      this.retryTimer = setTimeout(() => {
        if (jobId === this.currentJobId && this.jobStatus === "awaiting_srt_review" && !this._loadedSrtJobId) {
          this._loadedSrtJobId = jobId;
          this.loadSrtReview(jobId);
        }
      }, 3000);
    }
  },

  stopSrtPreview() {
    this.playingRowIdx = null;
    const audio = document.getElementById("srt-preview-audio");
    if (audio) {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
    }
    const label = document.getElementById("srt-playing-label");
    if (label) {
      label.textContent = "点击任意行「试听」可播放对应区间原声（修改起止秒数后即时生效）";
    }
    this.updatePlayingRowUi();
  },

  updatePlayingRowUi() {
    const tbody = document.getElementById("srt-tbody");
    if (!tbody) return;
    tbody.querySelectorAll("tr").forEach((tr, idx) => {
      const playing = this.playingRowIdx === idx;
      tr.classList.toggle("srt-row-playing", playing);
      const btn = tr.querySelector("button[data-act='play']");
      if (btn) {
        btn.classList.toggle("is-playing", playing);
        btn.textContent = playing ? "停止" : "试听";
      }
    });
  },

  async playSrtRow(idx) {
    if (!this.currentJobId || !this.srtRows[idx]) return;
    const audio = document.getElementById("srt-preview-audio");
    const label = document.getElementById("srt-playing-label");
    if (this.playingRowIdx === idx && audio && !audio.paused) {
      this.stopSrtPreview();
      return;
    }
    const row = this.srtRows[idx];
    const start = Number(row.start_sec) || 0;
    const end = Math.max(start + 0.1, Number(row.end_sec) || start + 0.1);
    if (audio) {
      audio.pause();
      this.playingRowIdx = idx;
      this.updatePlayingRowUi();
      const url = `${VoiceForgeAPI.getJobAudioClipUrl(this.currentJobId, start, end)}&_t=${Date.now()}`;
      audio.src = url;
      if (label) {
        label.textContent = `正在试听第 #${idx + 1} 句 (${start.toFixed(2)}s - ${end.toFixed(2)}s): ${row.text || ""}`;
      }
      try {
        await audio.play();
      } catch (err) {
        VoiceForgeApp.toast(`原声试听失败: ${err.message || err}`, "err");
        this.stopSrtPreview();
      }
    }
  },

  async applyHotwordsOnSrt() {
    if (!this.currentJobId) return;
    const hw = (document.getElementById("srt-hotwords-input")?.value || "").trim();
    if (!hw) {
      VoiceForgeApp.toast("请先输入热词或替换规则（例如：星璃、青岚学院、星者=>星主）", "err");
      return;
    }
    const trHw = document.getElementById("tr-hotwords");
    if (trHw && !trHw.value.trim()) trHw.value = hw;
    try {
      const payloadSegs = this.srtRows.map((r, i) => ({
        index: i + 1,
        start_sec: Number(r.start_sec),
        end_sec: Number(r.end_sec),
        text: String(r.text || ""),
      }));
      const jobId = this.currentJobId;
      const original = JSON.stringify(this.srtRows);
      const res = await VoiceForgeAPI.applyJobSrtHotwords(jobId, hw, payloadSegs);
      if (this.currentJobId !== jobId || JSON.stringify(this.srtRows) !== original) return;
      if (Array.isArray(res.segments)) {
        this.srtRows = res.segments;
        this.renderSrtTable();
      }
      if (res.replaced_count > 0) {
        VoiceForgeApp.toast(`热词纠错完成：共修正 ${res.replaced_count} 处（涉及 ${res.affected_rows} 行）`);
      } else {
        VoiceForgeApp.toast("未匹配到需要按热词修正的同音错词");
      }
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    }
  },

  replaceAllInSrt() {
    const findStr = document.getElementById("srt-find-input")?.value || "";
    const repStr = document.getElementById("srt-replace-input")?.value || "";
    if (!findStr) {
      VoiceForgeApp.toast("请先输入要查找的错词", "err");
      return;
    }
    let count = 0;
    this.srtRows.forEach((row) => {
      const txt = String(row.text || "");
      if (txt.includes(findStr)) {
        const parts = txt.split(findStr);
        count += parts.length - 1;
        row.text = parts.join(repStr);
      }
    });
    if (count > 0) {
      this.renderSrtTable();
      VoiceForgeApp.toast(`已全部替换 ${count} 处「${findStr}」`);
    } else {
      VoiceForgeApp.toast(`字幕中未找到「${findStr}」`);
    }
  },

  renderSrtTable() {
    const tbody = document.getElementById("srt-tbody");
    tbody.innerHTML = "";
    this.srtRows.forEach((row, idx) => {
      const tr = document.createElement("tr");
      const dur = Math.max(0, (row.end_sec || 0) - (row.start_sec || 0)).toFixed(2);
      const isPlaying = this.playingRowIdx === idx;
      if (isPlaying) tr.classList.add("srt-row-playing");
      tr.innerHTML = `
        <td>${idx + 1}</td>
        <td><button type="button" class="btn btn-ghost btn-sm srt-play-btn ${isPlaying ? "is-playing" : ""}" data-act="play" data-idx="${idx}">${isPlaying ? "停止" : "试听"}</button></td>
        <td><input type="number" step="0.1" value="${row.start_sec}" data-field="start_sec" data-idx="${idx}" /></td>
        <td><input type="number" step="0.1" value="${row.end_sec}" data-field="end_sec" data-idx="${idx}" /></td>
        <td>${dur}s</td>
        <td><input type="text" value="${VoiceForgeApp.escHtml(row.text || "")}" data-field="text" data-idx="${idx}" /></td>
        <td>
          <div class="actions-row">
            ${idx > 0 ? `<button type="button" class="btn btn-ghost btn-sm" data-act="merge" data-idx="${idx}">并入上句</button>` : ""}
            <button type="button" class="btn btn-danger btn-sm" data-act="del" data-idx="${idx}">删除</button>
          </div>
        </td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll("input").forEach((inp) => {
      inp.addEventListener("input", () => {
        if (inp.dataset.field === "text") {
          const i = parseInt(inp.dataset.idx, 10);
          this.srtRows[i].text = inp.value;
        }
      });
      inp.addEventListener("change", () => {
        const i = parseInt(inp.dataset.idx, 10);
        const f = inp.dataset.field;
        this.srtRows[i][f] = f === "text" ? inp.value : parseFloat(inp.value) || 0;
        if (f !== "text") this.renderSrtTable();
      });
    });

    tbody.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const i = parseInt(btn.dataset.idx, 10);
        const act = btn.dataset.act;
        if (act === "play") {
          this.playSrtRow(i);
        } else if (act === "del") {
          this.stopSrtPreview();
          this.srtRows.splice(i, 1);
          this.renderSrtTable();
        } else if (act === "merge" && i > 0) {
          this.stopSrtPreview();
          this.srtRows[i - 1].end_sec = this.srtRows[i].end_sec;
          this.srtRows[i - 1].text = `${this.srtRows[i - 1].text} ${this.srtRows[i].text}`.trim();
          this.srtRows.splice(i, 1);
          this.renderSrtTable();
        }
      });
    });
  },

  async saveSrt(andContinue) {
    if (!this.currentJobId || this.savingSrt) return;
    const jobId = this.currentJobId;
    const controls = document.querySelectorAll("#srt-review-card button, #srt-review-card input");
    this.savingSrt = true;
    controls.forEach((el) => { el.disabled = true; });
    try {
      const payload = this.srtRows.map((r, i) => ({
        index: i + 1,
        start_sec: Number(r.start_sec),
        end_sec: Number(r.end_sec),
        text: String(r.text || ""),
      }));
      await VoiceForgeAPI.updateJobSrt(jobId, payload);
      if (jobId !== this.currentJobId) return;
      if (andContinue) {
        this.stopSrtPreview();
        const result = await VoiceForgeAPI.continueJob(jobId);
        if (jobId !== this.currentJobId) return;
        if (!result.ok) throw new Error("当前任务已不在等待校对状态，请刷新任务");
        document.getElementById("srt-review-card").classList.add("hidden");
        VoiceForgeApp.toast("字幕已保存，流水线继续向切分与训练前进！");
      } else {
        VoiceForgeApp.toast("字幕修改已保存");
      }
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      this.savingSrt = false;
      controls.forEach((el) => { el.disabled = false; });
    }
  },
};
