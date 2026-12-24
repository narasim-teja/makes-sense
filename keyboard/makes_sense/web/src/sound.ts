// What a key press sounds like: a low knock for a finger, a short high tick for one of
// the keyboard's own. Made here from noise, not recorded. Silent until switched on, and
// the only sounds are keys that were pressed.

import type { By } from "./session";

const VOICE: Record<By, { pitch: number; sharp: number; ms: number; loud: number; thump: number }> = {
  you: { pitch: 1100, sharp: 0.9, ms: 55, loud: 0.5, thump: 0.35 },
  keyboard: { pitch: 3400, sharp: 2.2, ms: 16, loud: 0.3, thump: 0 },
};

export class Sound {
  on = false;
  private context: AudioContext | null = null;
  private noise: AudioBuffer | null = null;

  /** Switch the sound on or off; returns whether it is now on. Call from a click: browsers require it. */
  toggle(): boolean {
    if (!this.context) {
      this.context = new AudioContext();
      this.noise = this.context.createBuffer(1, this.context.sampleRate * 0.1, this.context.sampleRate);
      const samples = this.noise.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    }
    this.on = !this.on;
    if (this.on) void this.context.resume();
    else void this.context.suspend();
    return this.on;
  }

  /** A key goes down `inMs` from now, pressed `by` a finger or the keyboard. */
  key(by: By, inMs: number): void {
    const context = this.context;
    if (!this.on || !context) return;
    const voice = VOICE[by];
    const at = context.currentTime + Math.max(0, inMs) / 1000;
    const end = at + voice.ms / 1000;
    const out = context.createGain();
    out.gain.setValueAtTime(voice.loud, at);
    out.gain.exponentialRampToValueAtTime(0.001, end);
    out.connect(context.destination);

    const click = context.createBufferSource();
    click.buffer = this.noise;
    click.playbackRate.value = 0.9 + Math.random() * 0.2; // no two presses quite alike
    const band = context.createBiquadFilter();
    band.type = "bandpass";
    band.frequency.value = voice.pitch;
    band.Q.value = voice.sharp;
    click.connect(band).connect(out);
    click.start(at, Math.random() * 0.04);
    click.stop(end);

    if (voice.thump) {
      // The key reaching the bottom.
      const thump = context.createOscillator();
      thump.frequency.setValueAtTime(150, at);
      thump.frequency.exponentialRampToValueAtTime(70, end);
      const level = context.createGain();
      level.gain.value = voice.thump;
      thump.connect(level).connect(out);
      thump.start(at);
      thump.stop(end);
    }
  }
}
