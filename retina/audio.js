// Vespera procedural audio engine. All sound is synthesised in Blood (audio/audio.blood) and
// played through Web Audio with zero audio files. Runs entirely on the presentation side:
// simulation truth never waits for, or depends on, playback. `?noaudio=1` disables everything.

export const CUE = Object.freeze({
  UI_CLICK: 1, UI_BACK: 2,
  FOOT_GRASS: 3, FOOT_DIRT: 4, FOOT_COBBLE: 5, FOOT_WOOD: 6, FOOT_SAND: 7, FOOT_SNOW: 8, FOOT_WATER: 9,
  JUMP: 10, LAND: 11, SWING: 12, HIT: 13, KILL: 14, SLIME_BITE: 15,
  HURT: 16, DEATH: 17, RESPAWN: 18, GATHER: 19, TONIC: 20, WELL: 21, CRATE: 22, BOARD: 23,
  QUEST_DONE: 24, SLOT: 25, EMPTY: 26,
});

const AMB_WIND = 0, AMB_PAD = 1, AMB_NIGHT = 2;
const SAMPLE_RATE = 48000;
const STORE_KEY = 'vespera.audio.v1';
const DEFAULTS = Object.freeze({ master: 0.85, sfx: 0.9, ambience: 0.55, music: 0.5, voice: 0.9, muted: false, subtitles: true });
const WIND_FREQ = [860, 500, 1380, 640, 380];
const WIND_RATE = [0.96, 0.86, 1.04, 0.9, 0.82];
const PAD_RATE = [1.0, 0.8909, 0.7492, 1.1225, 0.6674]; // transpose the pad to each realm's root
const MAX_ACTIVE = 28;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function variantCount(cue) {
  if (cue >= CUE.FOOT_GRASS && cue <= CUE.FOOT_WATER) return 4;
  if (cue === CUE.HIT || cue === CUE.KILL || cue === CUE.SLIME_BITE || cue === CUE.HURT) return 4;
  if (cue === CUE.GATHER || cue === CUE.TONIC || cue === CUE.CRATE || cue === CUE.BOARD || cue === CUE.UI_CLICK) return 2;
  return 1;
}

export class AudioEngine {
  constructor(wasm, scratchPtr, scratchLen) {
    this.wasm = wasm;
    this.scratchPtr = scratchPtr;
    this.scratchLen = scratchLen;
    this.disabled = location.search.includes('noaudio');
    this.ctx = null;
    this.master = null;
    this.bus = {};
    this.buffers = new Map();
    this.loops = null;
    this.started = false;
    this.active = 0;
    this.seq = 0;
    this.voiceSeq = 0;
    this.listener = { x: 0, y: 0, z: 0, yaw: 0 };
    this.scene = { preset: 0, night: 0, mode: 'cine' };
    this.settings = { ...DEFAULTS };
    this._loadSettings();
    if (!this.disabled) this._hookVisibility();
  }

  _loadSettings() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      for (const k of Object.keys(DEFAULTS)) {
        if (typeof data[k] === typeof DEFAULTS[k] && Number.isFinite(Number(data[k])) === (typeof DEFAULTS[k] === 'number')) {
          this.settings[k] = typeof DEFAULTS[k] === 'boolean' ? !!data[k] : clamp(Number(data[k]), 0, 1.2);
        }
      }
      if (this.settings.master > 1) this.settings.master = 1;
    } catch (_) { /* private mode or corrupt storage: defaults are fine */ }
  }

  _saveSettings() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(this.settings)); } catch (_) { /* ignore */ }
  }

  _hookVisibility() {
    document.addEventListener('visibilitychange', () => {
      if (!this.ctx) return;
      try {
        if (document.visibilityState === 'hidden') this.ctx.suspend();
        else this.ctx.resume();
      } catch (_) { /* ignore */ }
    });
  }

  /** Must be called from a user gesture (pointer/key/touch) before audio can start. */
  unlock() {
    if (this.disabled) return false;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) { this.disabled = true; return false; }
    if (!this.ctx) {
      try {
        this.ctx = new AC({ latencyHint: 'interactive' });
        this.master = this.ctx.createGain();
        const comp = this.ctx.createDynamicsCompressor();
        comp.threshold.value = -16; comp.knee.value = 22; comp.ratio.value = 3.5;
        comp.attack.value = 0.003; comp.release.value = 0.22;
        this.master.connect(comp); comp.connect(this.ctx.destination);
        for (const name of ['sfx', 'ambience', 'music', 'voice']) {
          const g = this.ctx.createGain();
          g.connect(this.master);
          this.bus[name] = g;
        }
        this._applyGains(true);
      } catch (_) {
        this.ctx = null; this.master = null; this.bus = {};
        this.disabled = true;
        return false;
      }
    }
    if (this.ctx.state === 'suspended') {
      const p = this.ctx.resume();
      if (p && p.catch) p.catch(() => {});
    }
    if (!this.started) {
      this.started = true;
      this._startLoops();
    }
    return true;
  }

  _applyGains(immediate = false) {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const s = this.settings;
    const set = (node, v) => {
      if (!node) return;
      try {
        if (immediate) node.gain.setValueAtTime(v, now);
        else node.gain.setTargetAtTime(v, now, 0.03);
      } catch (_) { node.gain.value = v; }
    };
    set(this.master, s.muted ? 0 : s.master);
    set(this.bus.sfx, s.sfx);
    set(this.bus.ambience, s.ambience);
    set(this.bus.music, s.music);
    set(this.bus.voice, s.voice);
  }

  getSettings() { return { ...this.settings }; }
  get subtitles() { return this.settings.subtitles !== false; }

  setSetting(key, value) {
    if (!(key in DEFAULTS)) return this.getSettings();
    if (typeof DEFAULTS[key] === 'boolean') this.settings[key] = !!value;
    else this.settings[key] = clamp(Number(value) || 0, 0, 1);
    this._saveSettings();
    this._applyGains();
    return this.getSettings();
  }

  toggleMute() {
    this.setSetting('muted', !this.settings.muted);
    return this.settings.muted;
  }

  // ── Listener + scene ambience ──────────────────────────────────────────────────────────────
  setListener(pos, yaw) {
    this.listener.x = pos[0]; this.listener.y = pos[1]; this.listener.z = pos[2]; this.listener.yaw = yaw;
  }

  setScene(preset, night, mode = 'cine') {
    this.scene.preset = clamp(preset | 0, 0, 4);
    this.scene.night = clamp(night || 0, 0, 1);
    this.scene.mode = mode;
    this._applySceneGains();
  }

  _applySceneGains() {
    if (!this.loops || !this.ctx) return;
    const now = this.ctx.currentTime;
    const { preset, night } = this.scene;
    const wind = this.loops.wind, pad = this.loops.pad, nightLoop = this.loops.night;
    if (wind) {
      try { wind.filter.frequency.setTargetAtTime(WIND_FREQ[preset] * (1 - night * 0.28), now, 0.6); } catch (_) {}
      try { wind.src.playbackRate.setTargetAtTime(WIND_RATE[preset] * (1 - night * 0.08), now, 0.8); } catch (_) {}
      this._ramp(wind.gain, 0.58 + night * 0.2 - Math.min(preset === 3 ? 0.12 : 0, 0.2), now, 0.8);
    }
    if (pad) {
      try { pad.src.playbackRate.setTargetAtTime(PAD_RATE[preset], now, 1.0); } catch (_) {}
      this._ramp(pad.gain, 0.34 + night * 0.42, now, 1.0);
    }
    if (nightLoop) {
      const level = preset === 4 ? 0.58 + night * 0.22 : (night > 0.42 ? 0.56 : 0.0);
      this._ramp(nightLoop.gain, level, now, 0.9);
    }
  }

  _ramp(node, value, now, tau) {
    try { node.gain.setTargetAtTime(value, now, tau); } catch (_) { node.gain.value = value; }
  }

  _render(cue, variant) {
    const n = Number(this.wasm.vespera_audio_samples(BigInt(cue), BigInt(variant), this.scratchPtr, this.scratchLen));
    if (!n || n > this.scratchLen) return null;
    return new Float32Array(this.wasm.memory.buffer, this.scratchPtr, n).slice();
  }

  _renderVoice(role, variant) {
    const n = Number(this.wasm.vespera_audio_voice(BigInt(role), BigInt(variant), this.scratchPtr, this.scratchLen));
    if (!n || n > this.scratchLen) return null;
    return new Float32Array(this.wasm.memory.buffer, this.scratchPtr, n).slice();
  }

  _renderLoop(kind, variant) {
    const n = Number(this.wasm.vespera_audio_ambience(BigInt(kind), BigInt(variant), this.scratchPtr, this.scratchLen));
    if (!n || n > this.scratchLen) return null;
    return new Float32Array(this.wasm.memory.buffer, this.scratchPtr, n).slice();
  }

  _toBuffer(samples) {
    const buf = this.ctx.createBuffer(1, samples.length, SAMPLE_RATE);
    buf.copyToChannel(samples, 0);
    return buf;
  }

  _startLoops() {
    if (!this.ctx || this.loops) return;
    const preset = this.scene.preset;
    const make = (kind, variant, busName, cutoff) => {
      const samples = this._renderLoop(kind, variant);
      if (!samples) return null;
      const src = this.ctx.createBufferSource();
      src.buffer = this._toBuffer(samples);
      src.loop = true;
      const filter = this.ctx.createBiquadFilter();
      filter.type = 'lowpass'; filter.frequency.value = cutoff; filter.Q.value = 0.5;
      const gain = this.ctx.createGain();
      gain.gain.value = 0;
      src.connect(filter); filter.connect(gain); gain.connect(this.bus[busName]);
      try { src.start(); } catch (_) { return null; }
      return { src, filter, gain };
    };
    const wind = make(AMB_WIND, preset, 'ambience', WIND_FREQ[preset]);
    const pad = make(AMB_PAD, preset, 'music', 12000);
    const night = make(AMB_NIGHT, preset === 4 ? 1 : 0, 'ambience', 14000);
    this.loops = { wind, pad, night };
    this._applySceneGains();
  }

  // ── One-shots ──────────────────────────────────────────────────────────────────────────────
  _cueBuffer(cue, variant) {
    const v = ((variant % variantCount(cue)) + variantCount(cue)) % variantCount(cue);
    const key = `${cue}:${v}`;
    let buf = this.buffers.get(key);
    if (buf) return buf;
    const samples = this._render(cue, v);
    if (!samples) return null;
    buf = this._toBuffer(samples);
    this.buffers.set(key, buf);
    return buf;
  }

  _spatial(position) {
    if (!position) return { gain: 1, pan: 0, dist: 0 };
    const dx = position[0] - this.listener.x, dz = position[2] - this.listener.z;
    const dist = Math.hypot(dx, dz);
    if (dist > 48) return { gain: 0, pan: 0, dist };
    const c = Math.cos(this.listener.yaw), s = Math.sin(this.listener.yaw);
    const pan = clamp((dx * c - dz * s) / Math.max(dist, 1.2) * 0.85, -0.85, 0.85);
    return { gain: 1 / (1 + (dist / 9.5) * (dist / 9.5)), pan, dist };
  }

  _play(buf, busName, gain, pitch, pan, lowpassHz = 0) {
    if (!this.ctx || !buf || gain <= 0.001) return null;
    if (this.active >= MAX_ACTIVE) return null;
    const c = this.ctx, now = c.currentTime;
    const src = c.createBufferSource();
    src.buffer = buf;
    try { src.playbackRate.value = clamp(pitch, 0.5, 2.0); } catch (_) {}
    const g = c.createGain();
    g.gain.value = gain;
    let node = src;
    src.connect(g);
    if (lowpassHz > 0 && lowpassHz < 16000) {
      const lp = c.createBiquadFilter();
      lp.type = 'lowpass'; lp.frequency.value = lowpassHz; lp.Q.value = 0.4;
      g.connect(lp);
      node = lp;
    } else {
      node = g;
    }
    let panner = null;
    if (typeof c.createStereoPanner === 'function') {
      panner = c.createStereoPanner();
      panner.pan.value = clamp(pan || 0, -1, 1);
      node.connect(panner);
      node = panner;
    }
    node.connect(this.bus[busName] || this.bus.sfx);
    this.active++;
    src.onended = () => {
      this.active = Math.max(0, this.active - 1);
      try { src.disconnect(); g.disconnect(); panner?.disconnect(); } catch (_) {}
    };
    try { src.start(now); } catch (_) { this.active = Math.max(0, this.active - 1); return null; }
    return src;
  }

  playCue(cue, opts = {}) {
    if (this.disabled || !this.ctx || !this.started) return null;
    const sp = this._spatial(opts.position || null);
    const gain = (opts.gain ?? 1) * sp.gain;
    if (gain <= 0.01) return null;
    const variant = opts.variant ?? (this.seq++);
    const buf = this._cueBuffer(cue, variant);
    if (!buf) return null;
    const pitch = (opts.pitch ?? 1) * (1 + (((this.seq * 2654435761) >>> 0) % 1000 / 1000 - 0.5) * 0.05);
    const lowpass = sp.dist > 2 ? Math.max(1800, 16000 / (1 + sp.dist / 11)) : 0;
    return this._play(buf, opts.bus || 'sfx', gain, pitch, sp.pan + (opts.pan || 0), lowpass);
  }

  playAt(cue, position, opts = {}) {
    return this.playCue(cue, { ...opts, position });
  }

  ui(kind = 'click') {
    return this.playCue(kind === 'back' ? CUE.UI_BACK : CUE.UI_CLICK, { gain: 0.55 });
  }

  speak(role, variant, position) {
    if (this.disabled || !this.ctx || !this.started) return 0;
    const r = ((role | 0) % 6 + 6) % 6;
    const v = ((variant | 0) % 8 + 8) % 8;
    const key = `voice:${r}:${v}`;
    let buf = this.buffers.get(key);
    if (!buf) {
      const samples = this._renderVoice(r, v);
      if (!samples) return 0;
      buf = this._toBuffer(samples);
      this.buffers.set(key, buf);
    }
    const sp = this._spatial(position);
    const gain = 0.95 * Math.max(0.35, sp.gain);
    this._play(buf, 'voice', gain, 1 + ((this.voiceSeq++ % 3) - 1) * 0.025, sp.pan, sp.dist > 2 ? Math.max(2400, 16000 / (1 + sp.dist / 11)) : 0);
    return buf.duration;
  }

  debug() {
    return {
      disabled: this.disabled,
      started: this.started,
      context: this.ctx ? this.ctx.state : 'none',
      active: this.active,
      cached: this.buffers.size,
      loops: !!this.loops,
      settings: this.getSettings(),
      scene: { ...this.scene },
    };
  }
}
