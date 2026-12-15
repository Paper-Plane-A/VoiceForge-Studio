/* Global app shell, tab routing, toast notifications, and status bar refresh */

window.VoiceForgeApp = {
  preflight: null,
  engineStatus: null,

  escHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  },

  toast(message, kind = "ok") {
    const box = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${kind === "err" ? "toast-err" : "toast-ok"}`;
    el.textContent = message;
    box.appendChild(el);
    setTimeout(() => el.remove(), 3800);
  },

  switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `tab-${tabName}`);
    });
  },

  bindDropzone(zoneEl, inputEl, onFiles) {
    if (!zoneEl || !inputEl) return;
    zoneEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      zoneEl.classList.add("dragover");
    });
    zoneEl.addEventListener("dragleave", () => zoneEl.classList.remove("dragover"));
    zoneEl.addEventListener("drop", (e) => {
      e.preventDefault();
      zoneEl.classList.remove("dragover");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (!files || files.length === 0) return;
      try {
        const dt = new DataTransfer();
        Array.from(files).forEach((f) => dt.items.add(f));
        inputEl.files = dt.files;
      } catch (_) {
        this.toast("浏览器无法接收拖放文件，请点击选择文件。", "err");
        return;
      }
      if (typeof onFiles === "function") onFiles(files);
    });
  },

  async refreshGlobalStatus() {
    if (this.refreshing) return;
    this.refreshing = true;
    try {
      const [pf, eng] = await Promise.all([
        VoiceForgeAPI.getPreflight(),
        VoiceForgeAPI.getEnginesStatus(),
      ]);
      this.preflight = pf;
      this.engineStatus = eng;

      const gpuBadge = document.getElementById("gpu-badge");
      if (pf.gpu && pf.gpu.has_gpu) {
        const shortGpu = this.escHtml((pf.gpu.gpu_name || "GPU").replace(/^NVIDIA GeForce\s+/i, ""));
        const vramStr = this.escHtml(pf.gpu.vram_gb);
        gpuBadge.className = "pill pill-ok";
        gpuBadge.title = `${pf.gpu.gpu_name} · ${pf.gpu.vram_gb}GB (${pf.gpu.tier_label})`;
        gpuBadge.innerHTML = `<span class="status-dot"></span><span>${shortGpu} · ${vramStr}GB</span>`;
      } else {
        gpuBadge.className = "pill pill-warn";
        gpuBadge.innerHTML = `<span class="status-dot"></span><span>CPU 模式 (未检测到 CUDA 显卡)</span>`;
      }

      const engBadge = document.getElementById("engine-badge");
      if (eng.active_engine === "none") {
        engBadge.className = "pill pill-neutral";
        engBadge.innerHTML = `<span class="status-dot"></span><span>引擎: 待机</span>`;
      } else {
        engBadge.className = "pill pill-ok";
        const engLabel =
          eng.active_engine === "indextts2"
            ? "引擎: IndexTTS-2.5 运行中"
            : `引擎: GPT-SoVITS (${eng.gsv_loaded_voice || "就绪"})`;
        engBadge.innerHTML = `<span class="status-dot pulse"></span><span>${this.escHtml(engLabel)}</span>`;
      }

      const banner = document.getElementById("global-alert");
      if (!pf.gsv_ready) {
        banner.classList.remove("hidden");
        banner.textContent =
          "提示：当前尚未检测到完整的 GPT-SoVITS 整合包目录，请前往「环境体检与引擎中心」确认目录路径。";
      } else if (pf.path_warning) {
        banner.classList.remove("hidden");
        banner.textContent = pf.path_warning;
      } else {
        banner.classList.add("hidden");
      }

      if (window.TrainView && window.TrainView.applyGpuProfile) {
        window.TrainView.applyGpuProfile(pf.gpu);
      }
      if (window.CloneView && window.CloneView.updateEngineStatus) {
        window.CloneView.updateEngineStatus(eng);
      }
      if (window.SystemView && window.SystemView.renderPreflight) {
        window.SystemView.renderPreflight(pf, eng);
      }
    } catch (err) {
      const banner = document.getElementById("global-alert");
      banner.classList.remove("hidden");
      banner.textContent = "环境状态刷新失败，请确认服务仍在运行。" + err.message;
    } finally {
      this.refreshing = false;
    }
  },

  async init() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => this.switchTab(btn.dataset.tab));
    });

    document.getElementById("btn-unload-vram").addEventListener("click", async () => {
      try {
        await VoiceForgeAPI.unloadEngines();
        this.toast("已通知所有推理引擎释放显存");
        await this.refreshGlobalStatus();
      } catch (e) {
        this.toast(e.message, "err");
      }
    });

    if (window.MergeView) window.MergeView.init();
    if (window.TrainView) window.TrainView.init();
    if (window.CloneView) window.CloneView.init();
    if (window.StudioView) window.StudioView.init();
    if (window.SystemView) window.SystemView.init();

    await this.refreshGlobalStatus();
    setInterval(() => {
      if (!document.hidden) {
        this.refreshGlobalStatus();
      }
    }, 15000);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        this.refreshGlobalStatus();
      }
    });
  },
};

document.addEventListener("DOMContentLoaded", () => {
  window.VoiceForgeApp.init();
});

window.addEventListener("pagehide", (event) => {
  if (event.persisted) return;
  for (const view of [window.CloneView, window.StudioView]) {
    if (!view) continue;
    for (const key of ["lastBlobUrl", "lastAudioUrl", "lastRefPreviewUrl"]) {
      if (view[key]) URL.revokeObjectURL(view[key]);
      view[key] = null;
    }
  }
  window.TrainView?.eventSource?.close();
  clearTimeout(window.TrainView?.retryTimer);
  window.VoiceForgeWave?._ctx?.close().catch(() => {});
});
