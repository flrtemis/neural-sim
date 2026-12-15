/* Shared, dependency-free validation for Audio Dream Lab session exports. */
(function registerAudioDreamSession(root, createApi) {
  const api = createApi();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.AudioDreamSession = api;
  }
})(typeof globalThis === "object" ? globalThis : window, function createAudioDreamSessionApi() {
  const SESSION_FORMAT = "audio-dream-lab-session-v2";
  const LEGACY_SESSION_FORMAT = "audio-dream-lab-session-v1";
  const MAX_IMPORT_BYTES = 4 * 1024 * 1024;
  const MAX_IMPORT_SAMPLES = 100000;
  const MAX_IMPORT_MARKERS = 10000;
  const SAMPLE_FIELDS = Object.freeze(["energy", "low", "mid", "high", "flux", "activation"]);
  const MARKER_FIELDS = Object.freeze(["energy", "low", "flux", "activation"]);
  const MAX_SESSION_SECONDS = 7 * 24 * 60 * 60;

  function validateSessionPayload(payload) {
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
      throw new Error("The file must contain a JSON session object.");
    }
    if (![SESSION_FORMAT, LEGACY_SESSION_FORMAT].includes(payload.format)) {
      throw new Error("Unsupported session format. Choose an Audio Dream Lab v1 or v2 JSON export.");
    }
    if (!Array.isArray(payload.samples) || !Array.isArray(payload.selfReportedPeaks)) {
      throw new Error("Session is missing its samples or self-reported markers list.");
    }
    if (payload.samples.length > MAX_IMPORT_SAMPLES || payload.selfReportedPeaks.length > MAX_IMPORT_MARKERS) {
      throw new Error("This session exceeds the safe import limits.");
    }

    const validateRecord = (record, fields, label) => {
      if (!record || typeof record !== "object" || Array.isArray(record)) {
        throw new Error(`Invalid ${label} entry.`);
      }
      const time = record.time;
      if (typeof time !== "number" || !Number.isFinite(time) || time < 0 || time > MAX_SESSION_SECONDS) {
        throw new Error(`${label} timestamps must be finite and within seven days.`);
      }
      const normalized = { time };
      for (const field of fields) {
        const value = record[field];
        if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1) {
          throw new Error(`${label} field “${field}” must be a number from 0 to 1.`);
        }
        normalized[field] = value;
      }
      return normalized;
    };

    const samples = payload.samples.map((item) => validateRecord(item, SAMPLE_FIELDS, "Sample"));
    const selfReportedPeaks = payload.selfReportedPeaks.map((item) => validateRecord(item, MARKER_FIELDS, "Marker"));
    for (let i = 1; i < samples.length; i++) {
      if (samples[i].time < samples[i - 1].time) {
        throw new Error("Sample timestamps must be in chronological order.");
      }
    }
    return {
      fileName: typeof payload.fileName === "string" ? payload.fileName.slice(0, 240) : "Imported session",
      samples,
      selfReportedPeaks,
    };
  }

  return Object.freeze({
    SESSION_FORMAT,
    LEGACY_SESSION_FORMAT,
    MAX_IMPORT_BYTES,
    MAX_IMPORT_SAMPLES,
    MAX_IMPORT_MARKERS,
    validateSessionPayload,
  });
});
