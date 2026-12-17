// Browser-wide exception capture for the local ARTEMIS Command Center.
const SEEN = new Map();
let recentCount = 0;
let windowStart = Date.now();

function report(level, source, message, stack = '', line = null, column = null) {
  if (!message) return;
  const now = Date.now();
  if (now - windowStart > 60_000) { windowStart = now; recentCount = 0; }
  if (recentCount >= 40) return;
  const text = String(message).slice(0, 2000);
  const fingerprint = `${source}|${text}|${String(stack).slice(0, 180)}`;
  const prev = SEEN.get(fingerprint) || 0;
  if (now - prev < 10_000) return;
  SEEN.set(fingerprint, now);
  if (SEEN.size > 100) SEEN.clear();
  recentCount += 1;
  fetch('/api/diagnostics/event', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      level, source, message: text, stack: String(stack || '').slice(0, 4000),
      line, column, url: location.href.slice(0, 500), user_agent: navigator.userAgent.slice(0, 300),
    }),
    keepalive: true,
  }).catch(() => {});
}

export function installClientDiagnostics() {
  if (window.__artemisDiagnosticsInstalled) return;
  window.__artemisDiagnosticsInstalled = true;
  window.artemisReportDiagnostic = report;
  window.addEventListener('error', (event) => {
    const target = event.target;
    const resource = target && target !== window ? (target.src || target.href || '') : '';
    report('ERROR', resource ? 'resource-load' : 'window-error', event.message || `Failed to load ${resource || 'page resource'}`,
      event.error?.stack || '', event.lineno || null, event.colno || null);
  }, true);
  window.addEventListener('unhandledrejection', (event) => {
    const reason = event.reason;
    report('ERROR', 'unhandled-rejection', reason?.message || String(reason || 'Unhandled promise rejection'), reason?.stack || '');
  });
  const originalError = console.error.bind(console);
  console.error = (...args) => {
    try { report('ERROR', 'console.error', args.map((v) => v instanceof Error ? `${v.name}: ${v.message}` : String(v)).join(' ').slice(0, 2000)); }
    catch { /* Error reporting must not disrupt the page's console. */ }
    originalError(...args);
  };
}
