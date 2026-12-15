/* Multi-Clip Audio Consolidator Tab */

window.MergeView = {
  queueFiles: [],
  currentResult: null,

  _isSupportedMedia(file) {
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    return ["wav", "mp3", "flac", "m4a", "ogg", "aac", "wma", "opus", "mp4", "mkv", "mov", "webm"].includes(ext);
  },

  _naturalCompare(a, b) {
    return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });
  },

  init() {
    const filesInput = document.getElementById("mg-files-input");
    const folderInput = document.getElementById("mg-folder-input");
    const dropZone = document.getElementById("mg-files-drop");

    filesInput.addEventListener("change", () => {
      this.addFiles(filesInput.files);
      filesInput.value = "";
    });
    folderInput.addEventListener("change", () => {
      this.addFiles(folderInput.files);
      folderInput.value = "";
    });

    if (dropZone) {
      dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
      });
      dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
      dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer && e.dataTransfer.files) {
          this.addFiles(e.dataTransfer.files);
        }
      });
    }

    document.getElementById("btn-mg-sort").addEventListener("click", () => {
      this.queueFiles.sort((a, b) => this._naturalCompare(a, b));
      this.renderQueue();
      VoiceForgeApp.toast("已按文件名自然顺序重排");
    });

    document.getElementById("btn-mg-clear").addEventListener("click", () => {
      this.queueFiles = [];
      this.renderQueue();
    });

    document.getElementById("merge-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this.runMerge();
    });

    document.getElementById("mg-history-select").addEventListener("change", (e) => {
      const id = e.target.value;
      if (!id) return;
      this.loadHistoryItem(id);
    });

    document.getElementById("btn-mg-to-train").addEventListener("click", () => {
      if (!this.currentResult) return;
      VoiceForgeApp.switchTab("train");
      if (window.TrainView && window.TrainView.attachMergedAudio) {
        window.TrainView.attachMergedAudio(this.currentResult, this.currentResult.use_filename_as_srt);
      }
      VoiceForgeApp.toast("已将整理好的音频直接送入「一键训练」");
    });

    document.getElementById("btn-mg-to-clone").addEventListener("click", async () => {
      if (!this.currentResult) return;
      try {
        const selected = this.currentResult;
        const resp = await fetch(selected.wav_url);
        if (!resp.ok) throw new Error(`读取合并音频失败 (HTTP ${resp.status})`);
        const blob = await resp.blob();
        if (selected !== this.currentResult) return;
        VoiceForgeApp.switchTab("clone");
        if (window.CloneView && window.CloneView.attachMergedReferenceBlob) {
          window.CloneView.attachMergedReferenceBlob(blob, `${this.currentResult.output_name}.wav`);
        }
        VoiceForgeApp.toast("已将合并音频设为「一句话克隆」参考音频");
      } catch (err) {
        VoiceForgeApp.toast(`发送失败: ${err.message}`, "err");
      }
    });

    this.refreshHistory();
  },

  addFiles(fileList) {
    if (!fileList || fileList.length === 0) return;
    let added = 0;
    const seen = new Set(this.queueFiles.map((f) => `${f.name}:${f.size}`));
    Array.from(fileList).forEach((f) => {
      if (!this._isSupportedMedia(f)) return;
      const key = `${f.name}:${f.size}`;
      if (seen.has(key)) return;
      seen.add(key);
      this.queueFiles.push(f);
      added++;
    });
    if (document.getElementById("mg-natural-sort").checked) {
      this.queueFiles.sort((a, b) => this._naturalCompare(a, b));
    }
    this.renderQueue();
    if (added > 0) {
      VoiceForgeApp.toast(`已加入 ${added} 条语音，共 ${this.queueFiles.length} 条`);
    } else {
      VoiceForgeApp.toast("未新增有效音频（或文件已在列表中）", "err");
    }
  },

  renderQueue() {
    document.getElementById("mg-queue-count").textContent = `已选 ${this.queueFiles.length} 条`;
    const totalMb = this.queueFiles.reduce((s, f) => s + (f.size || 0), 0) / (1024 * 1024);
    const sizeEl = document.getElementById("mg-queue-size");
    if (sizeEl) sizeEl.textContent = `${totalMb.toFixed(2)} MB`;
    const drop = document.getElementById("mg-files-drop");
    if (drop) drop.classList.toggle("has-file", this.queueFiles.length > 0);

    const box = document.getElementById("mg-file-list");
    box.innerHTML = "";
    if (this.queueFiles.length === 0) {
      box.innerHTML = '<div class="muted" style="padding:10px;text-align:center;">队列为空，请从上方选入或拖入多条语音</div>';
      return;
    }

    this.queueFiles.forEach((f, idx) => {
      const row = document.createElement("div");
      row.className = "file-queue-item";
      const safeName = VoiceForgeApp.escHtml(f.name);
      row.innerHTML = `
        <span class="muted">${idx + 1}.</span>
        <span class="file-queue-name" title="${safeName}">${safeName}</span>
        <span class="muted">${(f.size / 1024).toFixed(0)} KB</span>
        <div class="actions-row">
          ${idx > 0 ? `<button type="button" class="btn btn-ghost btn-sm" data-act="up" data-idx="${idx}">上移</button>` : ""}
          ${idx < this.queueFiles.length - 1 ? `<button type="button" class="btn btn-ghost btn-sm" data-act="down" data-idx="${idx}">下移</button>` : ""}
          <button type="button" class="btn btn-danger btn-sm" data-act="del" data-idx="${idx}">移除</button>
        </div>
      `;
      row.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          const i = parseInt(btn.dataset.idx, 10);
          const act = btn.dataset.act;
          if (act === "del") {
            this.queueFiles.splice(i, 1);
          } else if (act === "up" && i > 0) {
            const tmp = this.queueFiles[i - 1];
            this.queueFiles[i - 1] = this.queueFiles[i];
            this.queueFiles[i] = tmp;
          } else if (act === "down" && i < this.queueFiles.length - 1) {
            const tmp = this.queueFiles[i + 1];
            this.queueFiles[i + 1] = this.queueFiles[i];
            this.queueFiles[i] = tmp;
          }
          this.renderQueue();
        });
      });
      box.appendChild(row);
    });
  },

  async runMerge() {
    if (document.getElementById("btn-mg-run").disabled) return;
    if (this.queueFiles.length === 0) {
      VoiceForgeApp.toast("请先加入至少一条语音文件", "err");
      return;
    }

    const opts = {
      output_name: document.getElementById("mg-out-name").value.trim() || "整理合并音频",
      gap_sec: parseFloat(document.getElementById("mg-gap").value) || 0.0,
      trim_silence: document.getElementById("mg-trim").checked,
      silence_thresh_db: parseFloat(document.getElementById("mg-thresh").value) || -40.0,
      normalize_loudness: document.getElementById("mg-norm").checked,
      min_clip_sec: parseFloat(document.getElementById("mg-min-sec").value) || 0.35,
      sort_mode: document.getElementById("mg-natural-sort").checked ? "natural" : "keep",
      use_filename_as_srt: document.getElementById("mg-fn-srt").checked,
    };

    const fd = new FormData();
    this.queueFiles.forEach((f) => fd.append("files", f));
    fd.append("options_json", JSON.stringify(opts));

    const btn = document.getElementById("btn-mg-run");
    btn.disabled = true;
    btn.textContent = `正在整理合并 ${this.queueFiles.length} 条语音...`;
    try {
      const res = await VoiceForgeAPI.mergeAudioFiles(fd);
      this.renderResult(res);
      await this.refreshHistory(res.merge_id);
      VoiceForgeApp.toast(`合并完成！收录 ${res.included_count} 条，总时长 ${res.total_duration}s`);
    } catch (err) {
      VoiceForgeApp.toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "一键整理并合并为一条 WAV";
    }
  },

  renderResult(res) {
    const base = "/api/audio/merges/" + encodeURIComponent(res.merge_id);
    res.wav_url = base + "/wav";
    res.srt_url = base + "/srt";
    this.currentResult = res;
    document.getElementById("mg-empty-box").classList.add("hidden");
    document.getElementById("mg-result-box").classList.remove("hidden");

    document.getElementById("mg-stat-dur").textContent = `总时长 ${res.total_duration}s`;
    document.getElementById("mg-stat-inc").textContent = `成功收录 ${res.included_count} 条`;
    const skipPill = document.getElementById("mg-stat-skip");
    skipPill.className = res.skipped_count > 0 ? "pill pill-warn" : "pill pill-neutral";
    skipPill.textContent = `自动过滤 ${res.skipped_count} 条`;

    const audio = document.getElementById("mg-audio-player");
    audio.src = res.wav_url;
    if (window.VoiceForgeWave) {
      window.VoiceForgeWave.render("mg-out-wave", res.wav_url);
    }
    document.getElementById("mg-dl-wav").href = res.wav_url;
    document.getElementById("mg-dl-srt").href = res.srt_url;

    const tbody = document.getElementById("mg-seg-tbody");
    tbody.innerHTML = "";
    (res.segments || []).forEach((seg) => {
      const tr = document.createElement("tr");
      const timeRange = seg.status === "included" ? `${seg.start_sec.toFixed(2)}s ~ ${seg.end_sec.toFixed(2)}s` : "-";
      const badgeCls = seg.status === "included" ? "pill-ok" : "pill-warn";
      const statusText = seg.status === "included" ? "已收录" : (seg.reason || seg.status);
      const esc = VoiceForgeApp.escHtml;
      tr.innerHTML = `
        <td>${seg.index}</td>
        <td title="${esc(seg.srt_text || seg.source_name)}">${esc(seg.source_name)}</td>
        <td>${timeRange}</td>
        <td>${seg.duration.toFixed(2)}s</td>
        <td><span class="pill ${badgeCls}">${esc(statusText)}</span></td>
      `;
      tbody.appendChild(tr);
    });
  },

  async refreshHistory(selectId = null) {
    try {
      const items = await VoiceForgeAPI.listMerges();
      const sel = document.getElementById("mg-history-select");
      sel.innerHTML = '<option value="">历史合并记录...</option>';
      items.forEach((it) => {
        const opt = document.createElement("option");
        opt.value = it.merge_id;
        opt.textContent = `${it.output_name} (${it.included_count}条 · ${it.total_duration}s)`;
        sel.appendChild(opt);
      });
      if (selectId) sel.value = selectId;
      this._historyCache = items;
    } catch (err) { VoiceForgeApp.toast(err.message, "err"); }
  },

  loadHistoryItem(mergeId) {
    const found = (this._historyCache || []).find((x) => x.merge_id === mergeId);
    if (found) this.renderResult(found);
  },
};
