/* REST API client for TGAM AI Emotion Recognition */
const API = {
  async request(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  },

  getPorts: () => API.request("/api/sensor/ports"),
  probeBaud: (port) => API.request("/api/sensor/probe", { method: "POST", body: JSON.stringify({ port }) }),
  connectSensor: (port, baud_rate) => API.request("/api/sensor/connect", { method: "POST", body: JSON.stringify({ port, baud_rate }) }),
  disconnectSensor: () => API.request("/api/sensor/disconnect", { method: "POST" }),
  getSensorStatus: () => API.request("/api/sensor/status"),

  getSystemStatus: () => API.request("/api/system/status"),

  getParticipants: () => API.request("/api/recording/participants"),
  createParticipant: (payload) => API.request("/api/recording/participants", { method: "POST", body: JSON.stringify(payload) }),
  startRecording: (payload) => API.request("/api/recording/start", { method: "POST", body: JSON.stringify(payload) }),
  stopRecording: (payload) => API.request("/api/recording/stop", { method: "POST", body: JSON.stringify(payload) }),
  getRecordingStatus: () => API.request("/api/recording/status"),
  getTrials: () => API.request("/api/recording/trials"),
  buildDataset: () => API.request("/api/recording/dataset/build", { method: "POST" }),
  getDatasetSummary: () => API.request("/api/recording/dataset/summary"),

  startTraining: (payload) => API.request("/api/training/start", { method: "POST", body: JSON.stringify(payload) }),
  getTrainingStatus: () => API.request("/api/training/status"),
  getEvaluation: () => API.request("/api/training/evaluation"),

  startPrediction: (participant_id) => API.request("/api/prediction/start", { method: "POST", body: JSON.stringify({ participant_id }) }),
  stopPrediction: () => API.request("/api/prediction/stop", { method: "POST" }),
  getLatestPrediction: () => API.request("/api/prediction/latest"),

  getSettings: () => API.request("/api/settings"),
  saveSettings: (patch) => API.request("/api/settings", { method: "PUT", body: JSON.stringify(patch) }),
};
