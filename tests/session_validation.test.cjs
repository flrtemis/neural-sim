const test = require("node:test");
const assert = require("node:assert/strict");
const {
  LEGACY_SESSION_FORMAT,
  MAX_IMPORT_MARKERS,
  MAX_IMPORT_SAMPLES,
  SESSION_FORMAT,
  validateSessionPayload,
} = require("../session_validation.js");

const sample = {
  time: 0.25,
  energy: 0.4,
  low: 0.2,
  mid: 0.3,
  high: 0.5,
  flux: 0.1,
  activation: 0.7,
};
const marker = {
  time: 0.4,
  activation: 0.75,
  energy: 0.45,
  flux: 0.15,
  low: 0.22,
};
const session = (overrides = {}) => ({
  format: SESSION_FORMAT,
  fileName: "demo.wav",
  samples: [{ ...sample }],
  selfReportedPeaks: [{ ...marker }],
  ...overrides,
});

test("normalizes v2 samples and markers to the supported fields", () => {
  const result = validateSessionPayload(session());
  assert.equal(result.fileName, "demo.wav");
  assert.deepEqual(result.samples, [sample]);
  assert.deepEqual(result.selfReportedPeaks, [marker]);
});

test("accepts v1 exports for migration and defaults a missing file name", () => {
  const result = validateSessionPayload(session({ format: LEGACY_SESSION_FORMAT, fileName: undefined }));
  assert.equal(result.fileName, "Imported session");
  assert.deepEqual(result.samples, [sample]);
});

test("rejects unsupported shapes and formats", () => {
  assert.throws(() => validateSessionPayload(null), /JSON session object/);
  assert.throws(() => validateSessionPayload([]), /JSON session object/);
  assert.throws(() => validateSessionPayload(session({ format: "unknown" })), /Unsupported session format/);
  assert.throws(() => validateSessionPayload({ format: SESSION_FORMAT, samples: [] }), /missing its samples/);
});

test("rejects non-numeric, non-finite, and out-of-range feature values", () => {
  for (const activation of ["0.7", NaN, Infinity, -0.01, 1.01]) {
    assert.throws(
      () => validateSessionPayload(session({ samples: [{ ...sample, activation }] })),
      /Sample field “activation”/,
    );
  }
});

test("rejects invalid and unordered timestamps", () => {
  assert.throws(() => validateSessionPayload(session({ samples: [{ ...sample, time: "0.25" }] })), /timestamps must be finite/);
  assert.throws(() => validateSessionPayload(session({ samples: [{ ...sample, time: -1 }] })), /timestamps must be finite/);
  assert.throws(() => validateSessionPayload(session({ samples: [{ ...sample, time: 7 * 24 * 60 * 60 + 1 }] })), /timestamps must be finite/);
  assert.throws(
    () => validateSessionPayload(session({ samples: [{ ...sample, time: 1 }, { ...sample, time: 0 }] })),
    /chronological order/,
  );
});

test("enforces defensive list-size limits before normalizing records", () => {
  assert.throws(
    () => validateSessionPayload(session({ samples: Array(MAX_IMPORT_SAMPLES + 1) })),
    /safe import limits/,
  );
  assert.throws(
    () => validateSessionPayload(session({ selfReportedPeaks: Array(MAX_IMPORT_MARKERS + 1) })),
    /safe import limits/,
  );
});

test("bounds imported file names without interpreting them as markup", () => {
  const longName = "x".repeat(500);
  const result = validateSessionPayload(session({ fileName: longName }));
  assert.equal(result.fileName.length, 240);
});
