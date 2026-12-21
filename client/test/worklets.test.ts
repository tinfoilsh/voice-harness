import { describe, expect, it } from "vitest";

import type { EchoReadings } from "../src/echo.js";
import { OUTPUT_SAMPLE_RATE } from "../src/protocol.js";
import { CAPTURE_PROCESSOR, CAPTURE_WORKLET, PLAYER_PROCESSOR, PLAYER_WORKLET, addWorklet } from "../src/worklets.js";
import { NEAR_WALL, RATE, decibels, echo, power, voice } from "./signals.js";

/** A render quantum of the Web Audio API, in frames. */
const QUANTUM = 128;
const CD_SAMPLE_RATE = 44100;

interface Message {
  type: string;
  pcm?: ArrayBuffer;
  played?: number;
  readings?: EchoReadings;
}

interface Processor {
  port: { onmessage: ((event: { data: unknown }) => void) | null };
  posted: Message[];
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}

/** Runs a worklet's source the way an audio context at `rate` would, and returns the processor it registers. */
function load(source: string, name: string, rate: number, options: unknown = {}): Processor {
  class AudioWorkletProcessor {
    posted: Message[] = [];
    port = { onmessage: null, postMessage: (message: Message) => void this.posted.push(message) };
  }
  let registered: (new (options: unknown) => Processor) | undefined;
  const register = (registeredName: string, processor: new (options: unknown) => Processor) => {
    if (registeredName === name) registered = processor;
  };
  new Function("AudioWorkletProcessor", "registerProcessor", "sampleRate", "currentTime", source)(AudioWorkletProcessor, register, rate, 0);
  if (!registered) throw new Error(`${name} was not registered`);
  return new registered(options);
}

const send = (processor: Processor, data: unknown) => processor.port.onmessage?.({ data });

/** Plays a reply of 24 kHz samples in a context at `rate` and returns what was rendered. */
function play(samples: Float32Array, rate: number): { rendered: Float32Array; processor: Processor } {
  const processor = load(PLAYER_WORKLET, PLAYER_PROCESSOR, rate);
  const pcm = Int16Array.from(samples, (sample) => Math.round(sample * 32767));
  send(processor, { type: "begin", num: 1, sourceRate: 24000, prebufferMs: 0 });
  send(processor, { type: "audio", num: 1, pcm: pcm.buffer });
  send(processor, { type: "end", num: 1 });
  const rendered = new Float32Array(Math.ceil((samples.length * rate) / 24000 / QUANTUM + 2) * QUANTUM);
  for (let from = 0; from < rendered.length; from += QUANTUM) processor.process([], [[rendered.subarray(from, from + QUANTUM)]]);
  return { rendered, processor };
}

const tone = (hertz: number, rate: number, length: number, delay = 0) =>
  Float32Array.from({ length }, (_, i) => 0.4 * Math.sin((2 * Math.PI * hertz * (i - delay)) / rate));

describe("the player", () => {
  it("reports interrupted playback in source samples at a fractional device rate", () => {
    const processor = load(PLAYER_WORKLET, PLAYER_PROCESSOR, CD_SAMPLE_RATE);
    const num = 1;
    const output = new Float32Array(QUANTUM);
    const blocks = Math.floor(CD_SAMPLE_RATE / QUANTUM / 2);
    send(processor, { type: "begin", num, sourceRate: OUTPUT_SAMPLE_RATE, prebufferMs: 0 });
    send(processor, { type: "audio", num, pcm: new Int16Array(OUTPUT_SAMPLE_RATE).buffer });
    for (let i = 0; i < blocks; i++) processor.process([], [[output]]);
    send(processor, { type: "flush", num });
    expect(processor.posted.at(-1)).toMatchObject({ type: "flushed", played: Math.floor(blocks * QUANTUM * OUTPUT_SAMPLE_RATE / CD_SAMPLE_RATE) });
  });

  it("renders a reply sample for sample in a context at the reply's rate", () => {
    const reply = tone(1000, 24000, 2400);
    const { rendered, processor } = play(reply, 24000);
    for (let i = 0; i < reply.length; i++) expect(rendered[i]).toBeCloseTo(Math.round(reply[i]! * 32767) / 32768, 6);
    expect(processor.posted.find((message) => message.type === "drained")?.played).toBe(reply.length);
  });

  it("keeps a high tone clean in a context at twice the reply's rate", () => {
    const hertz = 5000;
    const { rendered, processor } = play(tone(hertz, 24000, 24000), 48000);
    // The filter spans 32 samples of the reply and renders 15 of them late.
    const expected = tone(hertz, 48000, rendered.length, 30);
    let error = 0;
    let signal = 0;
    for (let i = 4800; i < 43200; i++) {
      error += (rendered[i]! - expected[i]!) ** 2;
      signal += expected[i]! ** 2;
    }
    expect(decibels(error / signal)).toBeLessThan(-50);
    expect(processor.posted.find((message) => message.type === "drained")?.played).toBe(24000);
  });
});

/** Repeats each sample of a 16 kHz signal to make it one at 48 kHz; capture filters out what that adds. */
const tripled = (signal: Float32Array) => Float32Array.from({ length: signal.length * 3 }, (_, i) => signal[Math.floor(i / 3)]!);

/** Runs capture at 48 kHz over a microphone and what the page plays, and returns the 16 kHz samples it posts. */
function capture(microphone: Float32Array, played: Float32Array | undefined): Float32Array {
  const processor = load(CAPTURE_WORKLET, CAPTURE_PROCESSOR, 48000, { processorOptions: { cancelEcho: played !== undefined } });
  send(processor, { type: "enable", on: true, reset: true });
  for (let from = 0; from + QUANTUM <= microphone.length; from += QUANTUM) {
    const inputs = [[microphone.subarray(from, from + QUANTUM)]];
    if (played) inputs.push([played.subarray(from, from + QUANTUM)]);
    processor.process(inputs, [[new Float32Array(QUANTUM)]]);
  }
  const frames = processor.posted.filter((message) => message.type === "frame").map((message) => new Int16Array(message.pcm!));
  const out = new Float32Array(frames.length * 512);
  frames.forEach((frame, index) => out.set(Float32Array.from(frame, (sample) => sample / 32768), index * 512));
  return out;
}

describe("capture", () => {
  const SECONDS = 6;
  const assistant = voice(SECONDS, 120, 1);
  const heard = echo(assistant, NEAR_WALL);

  it("posts what the microphone hears at 16 kHz", () => {
    const out = capture(tripled(heard), undefined);
    expect(out.length).toBeGreaterThan((SECONDS - 0.1) * RATE);
    expect(Math.abs(decibels(power(out, 1, SECONDS - 0.1) / power(heard, 1, SECONDS - 0.1)))).toBeLessThan(0.5);
  });

  it("takes out what the page plays when it is told to cancel echo", () => {
    const out = capture(tripled(heard), tripled(assistant));
    expect(out.length).toBeGreaterThan((SECONDS - 0.1) * RATE);
    expect(decibels(power(out, 2, SECONDS - 0.1) / power(heard, 2, SECONDS - 0.1))).toBeLessThan(-40);
  });

  /** Runs capture at 48 kHz and returns what its node puts out. */
  function output(microphone: Float32Array, played: Float32Array | undefined, enabled: boolean): Float32Array {
    const processor = load(CAPTURE_WORKLET, CAPTURE_PROCESSOR, 48000, { processorOptions: { cancelEcho: played !== undefined } });
    if (enabled) send(processor, { type: "enable", on: true, reset: true });
    const out = new Float32Array(microphone.length);
    for (let from = 0; from + QUANTUM <= microphone.length; from += QUANTUM) {
      const inputs = [[microphone.subarray(from, from + QUANTUM)]];
      if (played) inputs.push([played.subarray(from, from + QUANTUM)]);
      processor.process(inputs, [[out.subarray(from, from + QUANTUM)]]);
    }
    return out;
  }

  it("puts out what it captures, for an analyser to read", () => {
    const hertz = 1000;
    const out = output(tone(hertz, 48000, 96000), undefined, true);
    // The same tone a little late: find how late, then compare.
    let best = 0;
    for (let late = 1500; late < 2100; late++) {
      const expected = tone(hertz, 48000, 48000, late);
      let cross = 0;
      let mine = 0;
      let theirs = 0;
      for (let i = 0; i < 48000; i++) {
        const sample = out[48000 + i]!;
        cross += sample * expected[(48000 + i) % 48000]!;
        mine += sample * sample;
        theirs += expected[i]! ** 2;
      }
      best = Math.max(best, cross / Math.sqrt(mine * theirs));
    }
    expect(best).toBeGreaterThan(0.95);
  });

  it("puts out nothing while capture is off", () => {
    const out = output(tone(1000, 48000, 48000), undefined, false);
    expect(out.every((sample) => sample === 0)).toBe(true);
  });

  it("puts out nothing of the page's own voice once its echo is learned", () => {
    const microphone = tripled(heard);
    const out = output(microphone, tripled(assistant), true);
    const level = (signal: Float32Array) => signal.subarray(2 * 48000).reduce((sum, sample) => sum + sample * sample, 0);
    expect(decibels(level(out) / level(microphone))).toBeLessThan(-40);
  });

  it("goes on learning the echo while capture is off, and posts nothing then", () => {
    const processor = load(CAPTURE_WORKLET, CAPTURE_PROCESSOR, 48000, { processorOptions: { cancelEcho: true } });
    const microphone = tripled(heard);
    const played = tripled(assistant);
    const run = (from: number, to: number) => {
      for (let at = from * 48000; at + QUANTUM <= to * 48000; at += QUANTUM) {
        processor.process([[microphone.subarray(at, at + QUANTUM)], [played.subarray(at, at + QUANTUM)]], [[new Float32Array(QUANTUM)]]);
      }
    };
    run(0, 3);
    expect(processor.posted.filter((message) => message.type === "frame")).toHaveLength(0);
    send(processor, { type: "enable", on: true, reset: true });
    run(3, SECONDS);
    expect(processor.posted.filter((message) => message.type === "echo").at(-1)?.readings).toMatchObject({ learned: true, delayMs: 40 });
    const frames = processor.posted.filter((message) => message.type === "frame").map((message) => new Int16Array(message.pcm!));
    const out = Float32Array.from(frames.flatMap((frame) => [...frame]), (sample) => sample / 32768);
    expect(out.length).toBeGreaterThan(2.9 * RATE);
    // Already silent in the first second after capture was turned on.
    expect(decibels(power(out, 0, 1) / power(heard, 3, 4))).toBeLessThan(-40);
  });
});

describe("addWorklet", () => {
  it("loads a worklet from the page's own file when the page names one, and from a Blob URL otherwise", async () => {
    const added: string[] = [];
    const context = { audioWorklet: { addModule: async (url: string | URL) => void added.push(String(url)) } } as unknown as BaseAudioContext;
    await addWorklet(context, PLAYER_WORKLET, "/voice/player-worklet.js");
    await addWorklet(context, PLAYER_WORKLET);
    expect(added[0]).toBe("/voice/player-worklet.js");
    expect(added[1]).toMatch(/^blob:/);
  });
});
