/* Offline DOM and asynchronous request regression checks. */
const assert = require("node:assert/strict");
const nodes = new Map();
const listeners = {};
const errors = [];
const revoked = [];
const button = { disabled: false };
function getElementById(id) {
  if (!nodes.has(id)) {
    nodes.set(id, { value: "", files: [], classList: { add() {}, remove() {} } });
  }
  return nodes.get(id);
}
global.window = global;
global.document = { getElementById, querySelectorAll() { return [button]; }, addEventListener() {} };
global.addEventListener = (name, fn) => { listeners[name] = fn; };
global.VoiceForgeAPI = {};
global.EventSource = class {
  static CLOSED = 2;
  close() { this.closed = true; }
};
global.File = class { constructor(parts, name) { this.name = name; } };
URL.createObjectURL = file => "blob:" + file.name;
URL.revokeObjectURL = value => revoked.push(value);

require("../frontend/js/app.js");
require("../frontend/js/train_view.js");
require("../frontend/js/clone_view.js");
require("../frontend/js/studio_view.js");
VoiceForgeApp.toast = (msg, kind) => { if (kind === "err") errors.push(msg); };
TrainView.stopSrtPreview = () => {};
TrainView.renderJobState = () => {};

async function run() {
  assert.equal(VoiceForgeApp.escHtml("<b>&\"'"), "&lt;b&gt;&amp;&quot;&#39;");
  let resolveOld;
  VoiceForgeAPI.getTrainJob = id => new Promise(resolve => {
    if (id === "a") resolveOld = resolve;
    else resolve({job_id: id, status: "running"});
  });
  const pending = TrainView.loadJob("a");
  await TrainView.loadJob("b");
  resolveOld({job_id: "a", status: "running"});
  await pending;
  assert.equal(TrainView.currentJobId, "b");
  const old = TrainView.eventSource;
  TrainView.attachJob({job_id: "c", status: "running"});
  assert.equal(old.closed, true);
  old.onmessage({data: '{"status":"failed","logs":["stale"]}'});
  assert.notEqual(getElementById("tr-logs").textContent, "stale");
  let retried;
  TrainView.retryJob = id => { retried = id; };
  TrainView.eventSource.readyState = EventSource.CLOSED;
  TrainView.eventSource.onerror();
  assert.equal(retried, "c");
  assert.equal(TrainView.eventSource, null);

  let saves = 0;
  let resume = 0;
  let finish;
  TrainView.srtRows = [{start_sec: 0, end_sec: 4, text: "first"}];
  VoiceForgeAPI.updateJobSrt = () => { saves++; return new Promise(resolve => { finish = resolve; }); };
  VoiceForgeAPI.continueJob = async () => { resume++; return {ok: false}; };
  const first = TrainView.saveSrt(true);
  await TrainView.saveSrt(true);
  assert.equal(button.disabled, true);
  assert.equal(saves, 1);
  finish();
  await first;
  assert.equal(resume, 1);
  assert.equal(button.disabled, false);
  assert.match(errors.at(-1), /校对/);

  const ref = getElementById("cl-ref-file");
  ref.files = [{name: "old.wav"}];
  Object.defineProperty(ref, "value", {set(value) { if (!value) this.files = []; }});
  getElementById("cl-prompt-text").value = "first";
  CloneView._previewRefFile(ref.files[0]);
  assert.equal(getElementById("cl-prompt-text").value, "first");
  CloneView.attachMergedReferenceBlob({}, "new.wav");
  assert.equal(CloneView._getRefFile().name, "new.wav");
  assert.equal(getElementById("cl-prompt-text").value, "");
  const text = getElementById("cl-prompt-text");
  getElementById("cl-prompt-lang").value = "auto";
  VoiceForgeAPI.autoTranscribeRef = async () => {
    text.value = "manual edit";
    return {text: "automatic", lang: "en"};
  };
  await CloneView.autoTranscribeRef();
  assert.equal(text.value, "manual edit");
  StudioView.selectedVoiceId = "existing";
  StudioView.refDirty = true;
  let synced;
  StudioView.renderVoices = sync => { synced = sync; };
  StudioView.refreshEmotionJobOptions = () => {};
  VoiceForgeAPI.listVoices = async () => [{voice_id: "existing"}];
  await StudioView.loadVoices();
  assert.equal(synced, false);
  VoiceForgeAPI.listVoices = async () => [{voice_id: "remaining"}];
  await StudioView.loadVoices();
  assert.equal(synced, true);
  assert.equal(StudioView.selectedVoiceId, "remaining");
  CloneView.lastBlobUrl = "blob:result";
  listeners.pagehide({persisted: true});
  assert.deepEqual(revoked, ["blob:old.wav"]);
  listeners.pagehide({persisted: false});
  assert.deepEqual(revoked.sort(), ["blob:new.wav", "blob:old.wav", "blob:result"]);
  // Double-clicking, a failed browser download and a truncated response.
  StudioView._ensureVoiceReadyForSynthesis = async () => true;
  getElementById("st-batch-engine").value = "indextts2";
  getElementById("st-batch-text").value = "第一句\r\n\n第二句\n第二句";
  const sent = [];
  VoiceForgeAPI.batchSynthesizeZip = async data => { sent.push(data); return {name: "archive"}; };
  document.body = {appendChild() {}};
  let removed = false;
  document.createElement = () => ({
    click() { throw new Error("download failed"); },
    remove() { removed = true; },
  });
  const realTimer = global.setTimeout;
  global.setTimeout = callback => { callback(); };
  try {
    await Promise.all([StudioView.synthesizeBatch(), StudioView.synthesizeBatch()]);
    assert.equal(sent.length, 1);
    assert.equal(sent[0].engine, "indextts2");
    assert.deepEqual(sent[0].lines, ["第一句", "第二句", "第二句"]);
    assert.equal(errors.at(-1), "download failed");
    assert.equal(removed, true);
    assert.equal(revoked.at(-1), "blob:archive");
    assert.equal(getElementById("btn-st-batch").disabled, false);
  } finally {
    global.setTimeout = realTimer;
  }

  require("../frontend/js/api.js");
  const zipBytes = Buffer.from("UEsDBBQAAAAAAAAAIQCDugOtBwAAAAcAAAAHAAAAMDAxLndhdmNoZWNrZWRQSwECFAAUAAAAAAAAACEAg7oDrQcAAAAHAAAABwAAAAAAAAAAAAAAgAEAAAAAMDAxLndhdlBLBQYAAAAAAQABADUAAAAsAAAAAAA=", "base64");
  function respond(bytes, type = "application/zip", length = bytes.length) {
    const headers = {"Content-Type":type, "Content-Length":String(length)};
    VoiceForgeAPI.request = async () => ({
      headers: {get(key) { return headers[key]; }},
      blob: async () => new Blob([bytes]),
    });
  }
  respond(zipBytes);
  assert.equal((await VoiceForgeAPI.batchSynthesizeZip({})).size, zipBytes.length);
  respond(zipBytes, "text/html");
  await assert.rejects(VoiceForgeAPI.batchSynthesizeZip({}), /ZIP/);
  respond(zipBytes.subarray(0, -1));
  await assert.rejects(VoiceForgeAPI.batchSynthesizeZip({}), /不完整/);
  respond(zipBytes, "application/zip", zipBytes.length + 1);
  await assert.rejects(VoiceForgeAPI.batchSynthesizeZip({}), /长度异常/);
}
run().catch(error => { console.error(error); process.exitCode = 1; });
