/* Tab 5: Preflight Diagnostics, GSV Root Config, and Offline Engine & VRAM Status */

window.SystemView = {
  init() {
    document.getElementById("btn-refresh-preflight").addEventListener("click", () => {
      VoiceForgeApp.refreshGlobalStatus();
    });

    const recheckBtn = document.getElementById("btn-sys-recheck");
    if (recheckBtn) {
      recheckBtn.addEventListener("click", () => {
        VoiceForgeApp.refreshGlobalStatus();
        VoiceForgeApp.toast("已重新检测本地内置模型与环境");
      });
    }

    const unloadBtn = document.getElementById("btn-sys-unload-vram");
    if (unloadBtn) {
      unloadBtn.addEventListener("click", async () => {
        try {
          await VoiceForgeAPI.unloadEngines();
          VoiceForgeApp.toast("已通知所有推理引擎释放显存");
          VoiceForgeApp.refreshGlobalStatus();
        } catch (err) {
          VoiceForgeApp.toast(err.message, "err");
        }
      });
    }

    document.getElementById("btn-save-gsv-root").addEventListener("click", async () => {
      const path = document.getElementById("sys-gsv-root").value.trim();
      if (!path) return;
      try {
        await VoiceForgeAPI.updateConfig({ gsv_root: path });
        VoiceForgeApp.toast("整合包路径已保存并重新体检");
        VoiceForgeApp.refreshGlobalStatus();
      } catch (err) {
        VoiceForgeApp.toast(err.message, "err");
      }
    });
  },

  renderPreflight(pf, eng) {
    if (!pf) return;
    const rootInput = document.getElementById("sys-gsv-root");
    if (document.activeElement !== rootInput && (!rootInput.value || rootInput.value === this.lastRoot)) {
      this.lastRoot = pf.gsv_root || "";
      rootInput.value = pf.gsv_root || "";
    }

    const checks = pf.checks || [];
    const okCount = checks.filter((c) => c.ok).length;
    const totalCount = checks.length || 1;
    const pct = Math.round((okCount * 100) / totalCount);

    const heroCount = document.getElementById("sys-hero-count");
    const heroBar = document.getElementById("sys-hero-bar");
    if (heroCount) {
      heroCount.className = `pill num ${okCount === totalCount ? "pill-ok" : "pill-warn"}`;
      heroCount.textContent = `${okCount} / ${totalCount} 项已就绪`;
    }
    if (heroBar) {
      heroBar.style.width = `${pct}%`;
    }

    if (pf.gpu) {
      const cGpu = document.getElementById("sys-chip-gpu");
      const cVram = document.getElementById("sys-chip-vram");
      const cTier = document.getElementById("sys-chip-tier");
      if (cGpu) {
        cGpu.className = `pill ${pf.gpu.has_gpu ? "pill-ok" : "pill-warn"}`;
        cGpu.textContent = `显卡: ${pf.gpu.gpu_name || "CPU"}`;
      }
      if (cVram) {
        cVram.className = "pill pill-neutral num";
        cVram.textContent = `显存: ${pf.gpu.vram_gb || 0} GB`;
      }
      if (cTier) {
        cTier.className = "pill pill-neutral num";
        cTier.textContent = `推荐批大小: SoVITS ${pf.gpu.batch_size_sovits || 4} / GPT ${pf.gpu.batch_size_gpt || 4}`;
      }
    }

    const list = document.getElementById("sys-checks-list");
    list.innerHTML = "";
    const esc = VoiceForgeApp.escHtml;
    checks.forEach((chk) => {
      const row = document.createElement("div");
      row.className = "check-item";
      row.innerHTML = `
        <div>
          <div class="check-title">${esc(chk.label)}</div>
          <div class="check-detail">${esc(chk.detail || "")}</div>
        </div>
        <span class="pill ${chk.ok ? "pill-ok" : chk.required ? "pill-danger" : "pill-warn"}">
          ${chk.ok ? "就绪" : chk.required ? "缺失" : "可选/未就绪"}
        </span>
      `;
      list.appendChild(row);
    });

    const idxBadge = document.getElementById("sys-idx-badge");
    if (pf.indextts2_installed) {
      idxBadge.className = "pill pill-ok";
      idxBadge.textContent = `已内置就绪${eng && eng.indextts2_model_version ? " (v" + eng.indextts2_model_version + ")" : ""}`;
    } else {
      idxBadge.className = "pill pill-warn";
      idxBadge.textContent = "缺失权重";
    }

    const activeText = document.getElementById("sys-active-engine-text");
    const activePill = document.getElementById("sys-active-engine-pill");
    if (activeText && activePill && eng) {
      if (eng.active_engine === "none") {
        activePill.className = "pill pill-neutral";
        activePill.textContent = "待机";
        activeText.textContent = "当前无常驻推理进程，显存空闲中（发起合成时自动按需拉起）";
      } else if (eng.active_engine === "indextts2") {
        activePill.className = "pill pill-ok";
        activePill.textContent = "IndexTTS-2.5 运行中";
        activeText.textContent = `端口 ${eng.indextts2_port} 服务中，点击下方按钮可随时卸载释放显存`;
      } else {
        activePill.className = "pill pill-ok";
        activePill.textContent = "GPT-SoVITS 运行中";
        activeText.textContent = `端口 ${eng.gsv_port} 服务中（当前音色: ${eng.gsv_loaded_voice || "就绪"}）`;
      }
    }
  },
};
