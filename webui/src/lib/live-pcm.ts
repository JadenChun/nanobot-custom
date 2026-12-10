/**
 * Raw microphone PCM for live transcription.
 *
 * Taps an existing audio graph (the recorder's waveform context), resamples to
 * 16 kHz mono and emits base64 16-bit little-endian chunks. A ScriptProcessor is
 * used on purpose: AudioWorklet modules need a separately loaded script, which
 * the desktop webviews' content security policy does not reliably allow.
 */

export const LIVE_PCM_SAMPLE_RATE = 16_000;
const DEFAULT_CHUNK_MS = 400;
const PROCESSOR_FRAMES = 4096;

export interface PcmTap {
  /** Stop tapping and emit whatever audio is still buffered. */
  stop(): void;
}

/** Box-filter decimator from the context rate down to 16 kHz. */
export class Pcm16Resampler {
  private readonly ratio: number;
  private position = 0;
  private sum = 0;
  private count = 0;

  constructor(inputRate: number, outputRate: number = LIVE_PCM_SAMPLE_RATE) {
    this.ratio = Math.max(1, inputRate / outputRate);
  }

  push(input: Float32Array): Int16Array {
    const out = new Int16Array(Math.ceil(input.length / this.ratio) + 1);
    let written = 0;
    for (let index = 0; index < input.length; index += 1) {
      this.sum += input[index];
      this.count += 1;
      this.position += 1;
      if (this.position >= this.ratio) {
        this.position -= this.ratio;
        const sample = Math.max(-1, Math.min(1, this.sum / this.count));
        out[written] = sample < 0 ? Math.round(sample * 0x8000) : Math.round(sample * 0x7fff);
        written += 1;
        this.sum = 0;
        this.count = 0;
      }
    }
    return out.subarray(0, written);
  }
}

export function int16ToBase64(samples: Int16Array): string {
  const bytes = new Uint8Array(samples.length * 2);
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < samples.length; index += 1) {
    view.setInt16(index * 2, samples[index], true);
  }
  let binary = "";
  const step = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += step) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + step));
  }
  return btoa(binary);
}

export function startPcmTap(
  context: AudioContext,
  source: AudioNode,
  onChunk: (pcmBase64: string) => void,
  chunkMs: number = DEFAULT_CHUNK_MS,
): PcmTap | null {
  if (typeof context.createScriptProcessor !== "function") return null;
  let processor: ScriptProcessorNode;
  try {
    processor = context.createScriptProcessor(PROCESSOR_FRAMES, 1, 1);
  } catch {
    return null;
  }
  const resampler = new Pcm16Resampler(context.sampleRate);
  const chunkSamples = Math.round((LIVE_PCM_SAMPLE_RATE * chunkMs) / 1000);
  let pending: Int16Array[] = [];
  let pendingLength = 0;
  let stopped = false;

  const flush = (force: boolean) => {
    if (pendingLength === 0 || (!force && pendingLength < chunkSamples)) return;
    const merged = new Int16Array(pendingLength);
    let offset = 0;
    for (const part of pending) {
      merged.set(part, offset);
      offset += part.length;
    }
    pending = [];
    pendingLength = 0;
    onChunk(int16ToBase64(merged));
  };

  processor.onaudioprocess = (event) => {
    if (stopped) return;
    const samples = resampler.push(event.inputBuffer.getChannelData(0));
    if (samples.length > 0) {
      pending.push(samples);
      pendingLength += samples.length;
    }
    flush(false);
  };
  try {
    source.connect(processor);
    // The processor writes nothing, so this only keeps it scheduled (silent).
    processor.connect(context.destination);
  } catch {
    processor.onaudioprocess = null;
    return null;
  }

  return {
    stop() {
      if (stopped) return;
      stopped = true;
      processor.onaudioprocess = null;
      try {
        source.disconnect(processor);
      } catch {
        // already disconnected by the browser
      }
      try {
        processor.disconnect();
      } catch {
        // already disconnected by the browser
      }
      flush(true);
    },
  };
}
