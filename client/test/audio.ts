import { vi } from "vitest";

import { PLAYER_PROCESSOR } from "../src/worklets.js";

/** A microphone track as a test's browser gives one. */
export interface Track {
  stop: ReturnType<typeof vi.fn>;
  onended: (() => void) | null;
}

/**
 * Stands in for the audio of a browser where the tests run: contexts and
 * worklet nodes that do nothing, and a microphone the test grants when it
 * chooses to.
 */
export function stubAudio(played = 0) {
  const modules: (string | URL)[] = [];
  const gains: number[] = [];
  const setGain = (value: number) => gains.push(value);
  const node = () => ({ connect: (to: unknown) => to, disconnect: () => {}, gain: { value: 1 } });
  const contexts: { closed: boolean; options?: AudioContextOptions }[] = [];
  class FakeAudioContext {
    closed = false;
    readonly state = "running";
    readonly currentTime = 0;
    readonly sampleRate = 48000;
    readonly destination = node();
    readonly audioWorklet = { addModule: async (url: string | URL) => { modules.push(url); } };
    constructor(readonly options?: AudioContextOptions) {
      contexts.push(this);
    }
    createGain = () => ({ ...node(), gain: { value: 1, cancelScheduledValues: () => {}, setValueAtTime: setGain, setTargetAtTime: setGain } });
    createAnalyser = node;
    createMediaStreamSource = node;
    async resume() {}
    async close() {
      this.closed = true;
    }
  }
  let player: FakeAudioWorkletNode | undefined;
  class FakeAudioWorkletNode {
    constructor(_context: unknown, processor: string) {
      if (processor === PLAYER_PROCESSOR) player = this;
    }
    readonly port = {
      onmessage: null as ((event: { data: unknown }) => void) | null,
      postMessage: ({ type, num }: { type: string; num: number }) => {
        if (type === "flush") this.port.onmessage?.({ data: { type: "flushed", num, played } });
      },
    };
    connect = (to: unknown) => to;
    disconnect = () => {};
  }
  const asked: ((track: Track) => void)[] = [];
  const getUserMedia = vi.fn(
    () =>
      new Promise<{ getTracks(): Track[]; getAudioTracks(): Track[] }>((resolve) => {
        asked.push((track) => resolve({ getTracks: () => [track], getAudioTracks: () => [track] }));
      }),
  );
  vi.stubGlobal("AudioContext", FakeAudioContext);
  vi.stubGlobal("AudioWorkletNode", FakeAudioWorkletNode);
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia } });
  return {
    contexts,
    modules,
    gains,
    getUserMedia,
    /** Tells the page what the player's worklet reports of a reply's playback. */
    report(data: { type: string; num: number; played: number }): void {
      player?.port.onmessage?.({ data });
    },
    /** Gives the page the microphone it asked for longest ago, and returns its track. */
    grant(): Track {
      const track: Track = { stop: vi.fn(), onended: null };
      asked.shift()!(track);
      return track;
    },
  };
}
