/* Main Dashboard Controller for all 6 pages */
const homeChart = new EEGChart("home-eeg-canvas", 512);
const colChart = new EEGChart("col-eeg-canvas", 512);
let selectedRecLabel = "1";
let recTimerInterval = null;
let trainPollInterval = null;

// --- Navigation ---
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".page").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`page-${btn.dataset.page}`).classList.add("active");
  });
});

// --- WebSocket Live Stream ---
new LiveSocket(
  (msg) => {
    if (msg.type === "eeg_stream" && Array.isArray(msg.samples)) {
      homeChart.pushSamples(msg.samples);
      colChart.pushSamples(msg.samples);
    } else if (msg.type === "prediction" && msg.data) {
      renderPrediction(msg.data);
    }
  },
  (connected) => {
    const el = document.getElementById("sidebar-ws-status");
    el.textContent = connected ? "WS: Connected" : "WS: Reconnecting...";
  }
);

function renderPrediction(pred) {
  const confPct = `${Math.round((pred.confidence || 0) * 100)}%`;
  document.getElementById("home-emotion").textContent = pred.prediction;
  document.getElementById("home-confidence").textContent = `Confidence: ${confPct}`;

  const hero = document.getElementById("emotion-hero");
  hero.className = "emotion-hero";
  const labelEl = document.getElementById("hero-label");
  const thaiEl = document.getElementById("hero-thai");

  if (pred.prediction === "POSITIVE") {
    hero.classList.add("state-positive");
    labelEl.textContent = "POSITIVE";
    thaiEl.textContent = "คุณกำลังอยู่ในกลุ่มอารมณ์เชิงบวก";
  } else if (pred.prediction === "NEGATIVE") {
    hero.classList.add("state-negative");
    labelEl.textContent = "NEGATIVE";
    thaiEl.textContent = "คุณกำลังอยู่ในกลุ่มอารมณ์เชิงลบ";
  } else {
    hero.classList.add("state-uncertain");
    labelEl.textContent = "UNABLE TO CLASSIFY";
    thaiEl.textContent = pred.prediction === "INVALID_SIGNAL"
      ? "สัญญาณไม่เสถียร กรุณาตรวจสอบอิเล็กโทรด"
      : "ความมั่นใจต่ำกว่าเกณฑ์ (Uncertain)";
  }

  document.getElementById("hero-confidence").textContent = `Confidence: ${confPct}`;
  document.getElementById("hero-quality").textContent = `Signal Quality: ${pred.signal_quality}`;

  const list = document.getElementById("pred-history-list");
  const item = document.createElement("div");
  item.className = "history-item";
  item.innerHTML = `<span><strong>${pred.prediction}</strong> (${confPct})</span><span>${pred.signal_quality} | ${new Date(pred.timestamp).toLocaleTimeString()}</span>`;
  list.prepend(item);
  while (list.children.length > 20) list.removeChild(list.lastChild);
}

// --- Periodic Status Polling ---
async function refreshStatuses() {
  try {
    const [sensor, sys] = await Promise.all([API.getSensorStatus(), API.getSystemStatus()]);
    document.getElementById("sidebar-sensor-status").textContent = sensor.connected ? `TGAM: ${sensor.port}` : "TGAM: Disconnected";
    document.getElementById("home-conn-status").textContent = sensor.connected ? "Connected" : "Disconnected";
    document.getElementById("home-conn-detail").textContent = `Port: ${sensor.port || "-"} | Baud: ${sensor.baud_rate || "-"}`;
    document.getElementById("home-signal-quality").textContent = sensor.signal_quality_label;
    document.getElementById("home-poor-signal").textContent = `Poor Signal: ${sensor.poor_signal} | Fs: ${sensor.measured_sampling_rate} Hz`;
    document.getElementById("col-signal-badge").textContent = `Signal: ${sensor.signal_quality_label} (${sensor.poor_signal})`;

    document.getElementById("home-cpu-ram").textContent = `CPU ${sys.cpu_percent}% | RAM ${sys.ram_percent}%`;
    document.getElementById("home-temp").textContent = `Temp: ${sys.temperature_c ?? "-"} °C | Disk: ${sys.disk_percent}%`;
  } catch (e) {
    console.warn("Status poll error", e);
  }
}
setInterval(refreshStatuses, 2000);
refreshStatuses();

// --- Quick Connect / Disconnect ---
document.getElementById("btn-quick-connect").onclick = async () => {
  try {
    await API.connectSensor();
    refreshStatuses();
  } catch (e) { alert("Connect failed: " + e.message); }
};
document.getElementById("btn-quick-disconnect").onclick = async () => {
  await API.disconnectSensor();
  refreshStatuses();
};

// --- Emotion Detection Controls ---
document.getElementById("btn-start-pred").onclick = async () => {
  const pid = document.getElementById("pred-participant-id").value || "NEW001";
  try { await API.startPrediction(pid); }
  catch (e) { alert(e.message); }
};
document.getElementById("btn-stop-pred").onclick = () => API.stopPrediction();

// --- Data Collection ---
async function loadParticipantsAndTrials() {
  const [pData, tData, dData] = await Promise.all([
    API.getParticipants(),
    API.getTrials(),
    API.getDatasetSummary(),
  ]);
  const select = document.getElementById("rec-participant");
  select.innerHTML = "";
  const list = document.getElementById("participant-list");
  list.innerHTML = "";
  for (const p of pData.participants) {
    const opt = document.createElement("option");
    opt.value = p.participant_id;
    opt.textContent = p.participant_id;
    select.appendChild(opt);
    const row = document.createElement("div");
    row.className = "muted";
    row.textContent = `${p.participant_id} (${p.gender || "-"}, ${p.age || "-"})`;
    list.appendChild(row);
  }

  const wrap = document.getElementById("trials-table-wrap");
  if (!tData.trials.length) {
    wrap.innerHTML = "<p class='muted'>No recorded trials yet.</p>";
  } else {
    let html = "<table><thead><tr><th>Trial</th><th>Participant</th><th>Label</th><th>Samples</th><th>Good %</th></tr></thead><tbody>";
    for (const t of tData.trials.slice(0, 20)) {
      html += `<tr><td>${t.trial_id}</td><td>${t.participant_id}</td><td>${t.label_name}</td><td>${t.sample_count}</td><td>${Math.round((t.good_signal_ratio || 0) * 100)}%</td></tr>`;
    }
    html += "</tbody></table>";
    wrap.innerHTML = html;
  }

  document.getElementById("train-dataset-summary").innerHTML = dData.exists
    ? `<strong>Windows:</strong> ${dData.total_windows} | <strong>Positive:</strong> ${dData.positive_windows} | <strong>Negative:</strong> ${dData.negative_windows}<br/><strong>Participants:</strong> ${dData.participants.join(", ") || "-"}`
    : "No feature dataset built yet. Record trials and click Build Feature Dataset.";
}
loadParticipantsAndTrials();

document.getElementById("btn-add-participant").onclick = async () => {
  try {
    await API.createParticipant({
      participant_id: document.getElementById("col-pid").value,
      age: parseInt(document.getElementById("col-age").value, 10) || null,
      gender: document.getElementById("col-gender").value || null,
      consent_given: document.getElementById("col-consent").checked,
    });
    document.getElementById("col-pid").value = "";
    loadParticipantsAndTrials();
  } catch (e) { alert(e.message); }
};

document.querySelectorAll(".label-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".label-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedRecLabel = btn.dataset.label;
  };
});

document.getElementById("btn-rec-start").onclick = async () => {
  const pid = document.getElementById("rec-participant").value;
  if (!pid) return alert("Please add/select a participant first.");
  const isBase = selectedRecLabel === "baseline";
  try {
    await API.startRecording({
      participant_id: pid,
      label: isBase ? "-1" : selectedRecLabel,
      stimulus_type: document.getElementById("rec-stimulus").value,
      duration_sec: parseFloat(document.getElementById("rec-duration").value) || 60,
      is_baseline: isBase,
    });
    document.getElementById("btn-rec-start").disabled = true;
    document.getElementById("btn-rec-stop").disabled = false;
    recTimerInterval = setInterval(async () => {
      const st = await API.getRecordingStatus();
      const sec = Math.floor(st.elapsed_sec || 0);
      const mm = String(Math.floor(sec / 60)).padStart(2, "0");
      const ss = String(sec % 60).padStart(2, "0");
      document.getElementById("rec-timer").textContent = `${mm}:${ss}`;
      document.getElementById("rec-samples").textContent = `Samples: ${st.sample_count}`;
    }, 500);
  } catch (e) { alert(e.message); }
};

document.getElementById("btn-rec-stop").onclick = async () => {
  clearInterval(recTimerInterval);
  try {
    await API.stopRecording({
      self_report_emotion: document.getElementById("rec-self-report").value || null,
    });
    document.getElementById("btn-rec-start").disabled = false;
    document.getElementById("btn-rec-stop").disabled = true;
    loadParticipantsAndTrials();
  } catch (e) { alert(e.message); }
};

document.getElementById("btn-build-dataset").onclick = async () => {
  const res = await API.buildDataset();
  alert(`Dataset built: ${res.total_windows} windows (${res.positive_windows} Pos, ${res.negative_windows} Neg)`);
  loadParticipantsAndTrials();
};

// --- Training & Evaluation ---
document.getElementById("btn-start-train").onclick = async () => {
  const models = Array.from(document.querySelectorAll(".train-model-cb:checked")).map((c) => c.value);
  const scaler = document.getElementById("train-scaler").value;
  try {
    await API.startTraining({ model_names: models, scaler_method: scaler });
    clearInterval(trainPollInterval);
    trainPollInterval = setInterval(async () => {
      const st = await API.getTrainingStatus();
      document.getElementById("train-progress-bar").style.width = `${Math.round((st.progress || 0) * 100)}%`;
      document.getElementById("train-status-msg").textContent = st.message;
      if (st.status === "completed" || st.status === "failed") {
        clearInterval(trainPollInterval);
        document.getElementById("train-result-box").textContent = st.error
          ? `Error: ${st.error}`
          : `Best Model: ${st.result.best_model} | F1: ${st.result.evaluation_report.overall_metrics.f1_score} | Acc: ${st.result.evaluation_report.overall_metrics.accuracy}`;
        loadEvaluation();
      }
    }, 800);
  } catch (e) { alert(e.message); }
};

async function loadEvaluation() {
  const data = await API.getEvaluation();
  const box = document.getElementById("eval-content");
  if (!data.available) {
    box.innerHTML = "<p class='muted'>No trained model evaluation report found yet.</p>";
    return;
  }
  const rep = data.evaluation_report;
  const m = rep.overall_metrics;
  const cm = m.confusion_matrix;
  box.innerHTML = `
    <div class="grid-4" style="margin-bottom: 16px;">
      <div class="info-box"><strong>Algorithm</strong><br/>${rep.model_name}</div>
      <div class="info-box"><strong>Validation</strong><br/>${rep.cv_strategy} (${rep.num_participants} participants)</div>
      <div class="info-box"><strong>Accuracy / F1</strong><br/>${(m.accuracy * 100).toFixed(1)}% / ${(m.f1_score * 100).toFixed(1)}%</div>
      <div class="info-box"><strong>Precision / Recall / Spec</strong><br/>${m.precision} / ${m.recall} / ${m.specificity}</div>
    </div>
    <h4>Confusion Matrix (Cross-Subject)</h4>
    <table>
      <thead><tr><th>Actual \\ Predicted</th><th>NEGATIVE (0)</th><th>POSITIVE (1)</th></tr></thead>
      <tbody>
        <tr><td>NEGATIVE (0)</td><td>${cm.tn}</td><td>${cm.fp}</td></tr>
        <tr><td>POSITIVE (1)</td><td>${cm.fn}</td><td>${cm.tp}</td></tr>
      </tbody>
    </table>
  `;
}
loadEvaluation();
document.getElementById("btn-refresh-eval").onclick = loadEvaluation;

// --- Settings ---
async function loadSettingsUI() {
  const [cfgData, portData] = await Promise.all([API.getSettings(), API.getPorts()]);
  const s = cfgData.settings;
  const portSel = document.getElementById("set-port-select");
  portSel.innerHTML = `<option value="AUTO">AUTO</option>`;
  for (const p of portData.ports) {
    const opt = document.createElement("option");
    opt.value = p.device;
    opt.textContent = `${p.device} (${p.description})`;
    portSel.appendChild(opt);
  }
  portSel.value = s.serial_port;
  document.getElementById("set-baud").value = s.baud_rate;
  document.getElementById("set-fs").value = s.expected_sampling_rate;
  document.getElementById("set-poor-thr").value = s.poor_signal_threshold;
  document.getElementById("set-bp-low").value = s.bandpass_low_hz;
  document.getElementById("set-bp-high").value = s.bandpass_high_hz;
  document.getElementById("set-notch").value = s.notch_freq_hz;
  document.getElementById("set-win-sec").value = s.window_seconds;
  document.getElementById("set-conf-thr").value = s.confidence_threshold;

  const modSel = document.getElementById("set-model");
  modSel.innerHTML = "";
  for (const m of cfgData.available_models) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    modSel.appendChild(opt);
  }
}
loadSettingsUI();

document.getElementById("btn-scan-ports").onclick = loadSettingsUI;
document.getElementById("btn-probe-baud").onclick = async () => {
  const port = document.getElementById("set-port-select").value;
  if (port === "AUTO") return alert("Select a specific port before probing.");
  const out = document.getElementById("probe-output");
  out.style.display = "block";
  out.textContent = "Probing baud rates on " + port + "...";
  try {
    const res = await API.probeBaud(port);
    out.textContent = JSON.stringify(res, null, 2);
  } catch (e) { out.textContent = "Error: " + e.message; }
};

document.getElementById("btn-save-settings").onclick = async () => {
  await API.saveSettings({
    serial_port: document.getElementById("set-port-select").value,
    baud_rate: parseInt(document.getElementById("set-baud").value, 10),
    expected_sampling_rate: parseFloat(document.getElementById("set-fs").value),
    poor_signal_threshold: parseInt(document.getElementById("set-poor-thr").value, 10),
    bandpass_low_hz: parseFloat(document.getElementById("set-bp-low").value),
    bandpass_high_hz: parseFloat(document.getElementById("set-bp-high").value),
    notch_freq_hz: parseFloat(document.getElementById("set-notch").value),
    window_seconds: parseFloat(document.getElementById("set-win-sec").value),
    confidence_threshold: parseFloat(document.getElementById("set-conf-thr").value),
  });
  document.getElementById("settings-save-msg").textContent = "Saved!";
};
