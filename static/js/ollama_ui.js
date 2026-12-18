const SELECTED_MODEL_KEY = 'artemis.ollama.selected-model.v1';
const SYSTEM_PROMPTS_KEY = 'artemis.ollama.system-prompts.v1';

function getSavedSystemPrompts() {
  try {
    const value = JSON.parse(localStorage.getItem(SYSTEM_PROMPTS_KEY) || '{}');
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  } catch { return {}; }
}

export function getSelectedOllamaModel() {
  try { return localStorage.getItem(SELECTED_MODEL_KEY) || ''; } catch { return ''; }
}

export function createOllamaUI() {
  const $ = (id) => document.getElementById(id);
  const modal = $('ollama-modal');
  const list = $('ollama-model-list');
  const status = $('ollama-status');
  const selectedLabel = $('ollama-selected');
  const voiceDock = $('ollama-voice-dock');
  if (!modal || !list || !status || !voiceDock) return { openMenu() {}, closeMenu() {}, isMenuOpen() { return false; } };

  let selected = getSelectedOllamaModel();
  let systemPrompts = getSavedSystemPrompts();
  let returnFocus = null;
  let messages = [];
  let activeChatController = null;
  let recognition = null;
  let listening = false;
  let busy = false;
  let speakingReply = false;
  let replyAudio = null;
  let replyAudioUrl = '';
  let speechController = null;
  let availableModels = [];

  const sayStatus = (text) => { status.textContent = text; };
  const voiceStatus = (text) => { const el = $('ollama-voice-status'); if (el) el.textContent = text; };

  function closeMenu() {
    modal.classList.remove('open');
    modal.setAttribute('aria-hidden', 'true');
    if (returnFocus?.isConnected) returnFocus.focus();
  }

  function isMenuOpen() { return modal.classList.contains('open'); }

  function stopReplyAudio() {
    if (speechController) speechController.abort();
    speechController = null;
    if (replyAudio) {
      replyAudio.onended = null;
      replyAudio.onerror = null;
      replyAudio.onplay = null;
      replyAudio.pause();
      replyAudio.removeAttribute('src');
      replyAudio.load();
    }
    replyAudio = null;
    if (replyAudioUrl) URL.revokeObjectURL(replyAudioUrl);
    replyAudioUrl = '';
    speakingReply = false;
  }

  function cancelChat() {
    if (activeChatController) activeChatController.abort();
    activeChatController = null;
    busy = false;
    stopReplyAudio();
  }

  function trimConversation() {
    while (messages.length > 40 || messages.reduce((sum, item) => sum + item.content.length, 0) > 60_000) {
      messages.shift();
    }
  }

  function appendLine(role, text) {
    const host = $('ollama-voice-log');
    if (!host) return;
    const row = document.createElement('div');
    row.className = `ollama-chat-line ${role}`;
    row.textContent = text;
    host.appendChild(row);
    host.scrollTop = host.scrollHeight;
  }

  function syncSystemPromptField() {
    const input = $('ollama-system-prompt');
    if (!input) return;
    input.disabled = !selected;
    const saved = selected ? systemPrompts[selected] : '';
    input.value = typeof saved === 'string' ? saved : '';
  }

  function saveSystemPrompt() {
    if (!selected) return;
    const input = $('ollama-system-prompt');
    if (!input) return;
    const value = input.value;
    if (value.trim()) systemPrompts[selected] = value;
    else delete systemPrompts[selected];
    try { localStorage.setItem(SYSTEM_PROMPTS_KEY, JSON.stringify(systemPrompts)); } catch {}
  }

  function updateVoiceLabel() {
    const label = $('ollama-voice-model');
    if (label) label.textContent = selected ? `Model: ${selected}` : 'No model selected';
    const openButton = $('ollama-voice-open');
    if (openButton) openButton.disabled = !selected;
    if (selectedLabel) selectedLabel.textContent = selected ? `Selected model: ${selected}` : 'No model selected';
  }

  function renderModels(models) {
    availableModels = Array.isArray(models) ? models.filter((name) => typeof name === 'string' && name.trim()) : [];
    list.replaceChildren();
    if (!availableModels.length) {
      const empty = document.createElement('p');
      empty.className = 'ollama-empty';
      empty.textContent = 'No Ollama models were found yet.';
      list.appendChild(empty);
      updateVoiceLabel();
      return;
    }
    for (const name of availableModels) {
      const row = document.createElement('div');
      row.className = `ollama-model-row${name === selected ? ' selected' : ''}`;
      const modelName = document.createElement('span');
      modelName.className = 'ollama-model-name';
      modelName.textContent = name;
      const choose = document.createElement('button');
      choose.type = 'button';
      choose.className = 'tp-btn';
      choose.textContent = name === selected ? 'Selected' : 'Use model';
      choose.disabled = name === selected;
      choose.addEventListener('click', () => {
        cancelChat();
        selected = name;
        messages = [];
        $('ollama-voice-log')?.replaceChildren();
        try { localStorage.setItem(SELECTED_MODEL_KEY, selected); } catch {}
        updateVoiceLabel();
        syncSystemPromptField();
        renderModels(availableModels);
        voiceStatus(`Ready with ${selected}.`);
        window.dispatchEvent(new CustomEvent('artemis:ollama-model-selected', { detail: { model: selected } }));
      });
      row.append(modelName, choose);
      list.appendChild(row);
    }
    updateVoiceLabel();
  }

  async function fetchModels() {
    const response = await fetch('/api/ollama/models', { cache: 'no-store' });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Model discovery failed (${response.status})`);
    renderModels(data.models || []);
    if (data.available && selected && !data.models?.includes(selected)) {
      cancelChat();
      selected = '';
      messages = [];
      $('ollama-voice-log')?.replaceChildren();
      try { localStorage.removeItem(SELECTED_MODEL_KEY); } catch {}
      window.dispatchEvent(new CustomEvent('artemis:ollama-model-selected', { detail: { model: '' } }));
      updateVoiceLabel();
      syncSystemPromptField();
    }
    if (data.available) {
      sayStatus(data.models?.length
        ? `Found ${data.models.length} local model${data.models.length === 1 ? '' : 's'}.`
        : 'Ollama is running, but no models are installed yet. Install one, then Rescan.');
      return true;
    }
    sayStatus(data.error || 'Ollama is starting; checking again…');
    return false;
  }

  async function startAndDiscover() {
    list.replaceChildren();
    sayStatus('Starting the WSL Ollama launcher…');
    const exitButton = $('ollama-exit');
    if (exitButton) exitButton.disabled = true;
    let startError = '';
    try {
      const response = await fetch('/api/ollama/start', { method: 'POST' });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || `Ollama start failed (${response.status})`);
      sayStatus('Ollama launcher started. Looking for installed models…');
    } catch (error) {
      startError = error.message || 'Could not start the WSL Ollama launcher.';
    } finally {
      if (exitButton) exitButton.disabled = false;
    }
    if (startError) {
      sayStatus(startError);
      try {
        const found = await fetchModels();
        if (found) sayStatus(`Launcher unavailable: ${startError} Ollama is already reachable.`);
        else sayStatus(startError);
      } catch { sayStatus(startError); }
      return;
    }
    const deadline = Date.now() + 60_000;
    while (Date.now() < deadline && isMenuOpen()) {
      try { if (await fetchModels()) return; }
      catch (error) { sayStatus(error.message || 'Could not query local Ollama.'); }
      await new Promise((resolve) => setTimeout(resolve, 1800));
    }
    if (isMenuOpen()) sayStatus('Still waiting for Ollama. Use Rescan to check again, or close this list.');
  }

  async function rescan() {
    sayStatus('Searching for local Ollama models…');
    try { await fetchModels(); }
    catch (error) { sayStatus(error.message || 'Could not query local Ollama.'); }
  }

  async function openMenu() {
    returnFocus = document.activeElement;
    modal.classList.add('open');
    modal.setAttribute('aria-hidden', 'false');
    updateVoiceLabel();
    $('ollama-refresh')?.focus();
    await startAndDiscover();
  }

  function hideVoiceDock() {
    stopListening();
    voiceDock.hidden = true;
  }

  async function requestChat(userText) {
    const text = String(userText || '').trim();
    if (!text || busy) return;
    if (!selected) { voiceStatus('Choose an Ollama model first.'); return; }
    stopReplyAudio();
    busy = true;
    const chatModel = selected;
    const controller = new AbortController();
    activeChatController = controller;
    if (recognition && listening) {
      try { recognition.stop(); } catch {}
    }
    appendLine('user', text);
    messages.push({ role: 'user', content: text });
    trimConversation();
    const systemPrompt = String($('ollama-system-prompt')?.value || systemPrompts[chatModel] || '').trim();
    const chatMessages = systemPrompt
      ? [{ role: 'system', content: systemPrompt }, ...messages]
      : messages;
    voiceStatus(`Waiting for ${selected}…`);
    try {
      const response = await fetch('/api/ollama/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: chatModel, messages: chatMessages }),
        signal: controller.signal,
      });
      if (controller.signal.aborted || selected !== chatModel) return;
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || `Chat failed (${response.status})`);
      const answer = String(data.response || '').trim();
      if (!answer) throw new Error('Ollama returned an empty response.');
      messages.push({ role: 'assistant', content: answer });
      trimConversation();
      appendLine('assistant', answer);
      speak(answer);
    } catch (error) {
      if (!controller.signal.aborted) {
        messages.pop();
        voiceStatus(error.message || 'Speech-to-Speech request failed.');
      }
    } finally {
      if (activeChatController === controller) {
        activeChatController = null;
        busy = false;
        if (!speakingReply) {
          voiceStatus(listening ? 'Listening…' : 'Ready.');
          restartListening();
        }
      }
    }
  }

  async function speak(text) {
    stopReplyAudio();
    const controller = new AbortController();
    speechController = controller;
    speakingReply = true;
    voiceStatus('Preparing your local XTTS voice…');
    try {
      const response = await fetch('/api/ollama/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || `Local voice synthesis failed (${response.status})`);
      }
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      replyAudioUrl = URL.createObjectURL(blob);
      const audio = new Audio(replyAudioUrl);
      replyAudio = audio;
      const finish = (error = '') => {
        if (replyAudio !== audio) return;
        replyAudio = null;
        if (replyAudioUrl) URL.revokeObjectURL(replyAudioUrl);
        replyAudioUrl = '';
        speechController = null;
        speakingReply = false;
        voiceStatus(error || (listening ? 'Listening…' : 'Ready.'));
        restartListening();
      };
      audio.onplay = () => voiceStatus('Speaking with your local voice…');
      audio.onended = () => finish();
      audio.onerror = () => finish('Local voice playback failed.');
      await audio.play();
    } catch (error) {
      if (controller.signal.aborted) return;
      if (speechController === controller) stopReplyAudio();
      voiceStatus(error.message || 'Local XTTS speech output failed.');
      restartListening();
    }
  }

  function restartListening() {
    if (!listening || busy || speakingReply || !recognition) return;
    try { recognition.start(); } catch { /* start may race the browser's onend event */ }
  }

  function startListening() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      voiceStatus('Speech recognition is not supported here; you can still type messages.');
      return;
    }
    if (!recognition) {
      recognition = new SpeechRecognition();
      recognition.lang = 'en-US';
      recognition.continuous = false;
      recognition.interimResults = false;
      recognition.onresult = (event) => {
        const result = event.results?.[event.results.length - 1];
        const transcript = result?.[0]?.transcript || '';
        if (transcript.trim()) void requestChat(transcript);
      };
      recognition.onerror = (event) => {
        if (event.error !== 'no-speech' && event.error !== 'aborted') voiceStatus(`Microphone: ${event.error}`);
      };
      recognition.onend = () => {
        if (listening && !busy && !speakingReply) {
          setTimeout(restartListening, 250);
        }
      };
    }
    listening = true;
    const button = $('ollama-listen');
    if (button) button.textContent = 'Stop microphone';
    voiceStatus('Requesting microphone access…');
    restartListening();
  }

  function stopListening() {
    listening = false;
    if (recognition) {
      try { recognition.stop(); } catch {}
    }
    stopReplyAudio();
    const button = $('ollama-listen');
    if (button) button.textContent = 'Start microphone';
    if (!busy) voiceStatus('Ready.');
  }

  function openVoiceChat() {
    if (!selected) return;
    voiceDock.hidden = false;
    updateVoiceLabel();
    syncSystemPromptField();
    startListening();
  }

  $('ollama-x')?.addEventListener('click', closeMenu);
  $('ollama-close')?.addEventListener('click', closeMenu);
  $('ollama-exit')?.addEventListener('click', async (event) => {
    const exitButton = event.currentTarget;
    if (exitButton) exitButton.disabled = true;
    cancelChat();
    stopListening();
    sayStatus('Running the WSL shutdown sequence…');
    try {
      const response = await fetch('/api/ollama/exit', { method: 'POST' });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || `Shutdown request failed (${response.status})`);
      cancelChat();
      selected = '';
      messages = [];
      $('ollama-voice-log')?.replaceChildren();
      try { localStorage.removeItem(SELECTED_MODEL_KEY); } catch {}
      hideVoiceDock();
      updateVoiceLabel();
      syncSystemPromptField();
      window.dispatchEvent(new CustomEvent('artemis:ollama-model-selected', { detail: { model: '' } }));
      closeMenu();
    } catch (error) {
      sayStatus(error.message || 'Could not shut down WSL.');
    } finally {
      if (exitButton) exitButton.disabled = false;
    }
  });
  $('ollama-refresh')?.addEventListener('click', rescan);
  $('ollama-voice-open')?.addEventListener('click', openVoiceChat);
  $('ollama-voice-hide')?.addEventListener('click', () => { stopListening(); voiceDock.hidden = true; });
  $('ollama-listen')?.addEventListener('click', () => listening ? stopListening() : startListening());
  $('ollama-chat-form')?.addEventListener('submit', (event) => {
    event.preventDefault();
    const input = $('ollama-chat-input');
    const text = input?.value || '';
    if (input) input.value = '';
    void requestChat(text);
  });
  $('ollama-chat-input')?.addEventListener('keydown', (event) => event.stopPropagation());
  $('ollama-system-prompt')?.addEventListener('input', saveSystemPrompt);
  $('ollama-system-prompt')?.addEventListener('keydown', (event) => event.stopPropagation());
  modal.addEventListener('click', (event) => { if (event.target === modal) closeMenu(); });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && isMenuOpen()) closeMenu();
  });

  updateVoiceLabel();
  syncSystemPromptField();
  if (selected) voiceStatus(`Ready with ${selected}.`);
  return { openMenu, closeMenu, isMenuOpen, getSelectedModel: () => selected };
}
