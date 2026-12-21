import { OUTPUT_SAMPLE_RATE } from "./protocol.js";
import { PLAYER_PROCESSOR, PLAYER_WORKLET, addWorklet } from "./worklets.js";

/** How long a flush waits for the audio thread before using the last report. */
const FLUSH_WAIT_MS = 300;
/** The volume of a reply while it is ducked, and how fast it gets there and back. */
const DUCKED_GAIN = 0.25;
const DUCK_SECONDS = 0.03;
const RESTORE_SECONDS = 0.08;
/** The limiter behind replies that are played louder than they come: it keeps their peaks under full scale. */
const LIMITER_THRESHOLD_DB = -6;
const LIMITER_KNEE_DB = 0;
const LIMITER_RATIO = 20;
const LIMITER_ATTACK_SECONDS = 0.003;
const LIMITER_RELEASE_SECONDS = 0.1;

export interface PlayerHandlers {
  /** The first sample of a reply was rendered. */
  onStarted: (reply: number, played: number) => void;
  /** Samples rendered so far, about ten times a second. */
  onProgress: (reply: number, played: number) => void;
  /** Every sample of a reply that ended was rendered. */
  onDrained: (reply: number, played: number) => void;
  /** The sample marked with `mark` was rendered. */
  onMark?: (reply: number, sample: number) => void;
  /** Playback ran out of audio before the reply ended, or picked up again. */
  onStall?: (reply: number, stalled: boolean) => void;
}

interface PlayerMessage {
  type: "started" | "progress" | "drained" | "underrun" | "resumed" | "mark" | "flushed";
  num: number;
  played: number;
  sample?: number;
}

/**
 * Plays one reply at a time through a jitter buffer. The samples it reports
 * as played were rendered by the audio thread, not merely scheduled.
 */
export class Player {
  readonly context: AudioContext;
  readonly output: AudioWorkletNode;
  private readonly volume: GainNode;
  /** The last node before the loudspeaker. */
  private readonly last: AudioNode;
  private readonly prebufferMs: number;
  private reply = 0;
  private played = 0;
  private heard: AnalyserNode | undefined;
  private flushes: { reply: number; resolve: (played: number) => void }[] = [];

  private constructor(context: AudioContext, output: AudioWorkletNode, volume: GainNode, last: AudioNode, prebufferMs: number, handlers: PlayerHandlers) {
    this.context = context;
    this.output = output;
    this.volume = volume;
    this.last = last;
    this.prebufferMs = prebufferMs;
    output.port.onmessage = (event: MessageEvent) => {
      const data = event.data as PlayerMessage;
      if (data.type === "flushed") {
        for (const flush of this.flushes.filter((waiting) => waiting.reply === data.num)) flush.resolve(data.played);
        return;
      }
      if (data.num !== this.reply) return;
      this.played = data.played;
      if (data.type === "started") handlers.onStarted(data.num, data.played);
      else if (data.type === "progress") handlers.onProgress(data.num, data.played);
      else if (data.type === "drained") handlers.onDrained(data.num, data.played);
      else if (data.type === "mark") handlers.onMark?.(data.num, data.sample ?? 0);
      else handlers.onStall?.(data.num, data.type === "underrun");
    };
  }

  /**
   * The context runs at the device's rate, and the worklet brings the replies
   * to it. A browser's echo canceller does not hear a context that runs at a
   * rate of its own in every browser, and not every browser lets a
   * microphone enter one.
   *
   * `loudness`: the gain replies are played with. Above 1 a limiter follows
   * it, which itself makes up for what it takes from the peaks.
   *
   * `worklet`: where the page serves the player worklet, when it does.
   */
  static create(handlers: PlayerHandlers, prebufferMs?: number, loudness?: number, worklet?: string | URL): Promise<Player>;
  /** @deprecated Playback always uses the device rate. Omit the ownRate argument. */
  static create(handlers: PlayerHandlers, prebufferMs?: number, ownRate?: boolean, loudness?: number, worklet?: string | URL): Promise<Player>;
  static async create(handlers: PlayerHandlers, prebufferMs = 200, volumeOrRate?: number | boolean, fileOrVolume?: string | URL | number, file?: string | URL): Promise<Player> {
    const loudness = typeof volumeOrRate === "number" ? volumeOrRate : typeof fileOrVolume === "number" ? fileOrVolume : 1;
    const worklet = typeof fileOrVolume === "number" ? file : fileOrVolume ?? file;
    const context = new AudioContext({ latencyHint: "interactive" });
    await addWorklet(context, PLAYER_WORKLET, worklet);
    const output = new AudioWorkletNode(context, PLAYER_PROCESSOR, { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1] });
    const volume = context.createGain();
    let last: AudioNode = output.connect(volume);
    if (loudness !== 1) {
      const louder = context.createGain();
      louder.gain.value = loudness;
      last = last.connect(louder);
    }
    if (loudness > 1) {
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = LIMITER_THRESHOLD_DB;
      limiter.knee.value = LIMITER_KNEE_DB;
      limiter.ratio.value = LIMITER_RATIO;
      limiter.attack.value = LIMITER_ATTACK_SECONDS;
      limiter.release.value = LIMITER_RELEASE_SECONDS;
      last = last.connect(limiter);
    }
    last.connect(context.destination);
    return new Player(context, output, volume, last, prebufferMs, handlers);
  }

  /** The node that carries what is played, at the volume it is played at. */
  get rendered(): AudioNode {
    return this.last;
  }

  /** An analyser of what is played. */
  get analyser(): AnalyserNode {
    if (!this.heard) {
      this.heard = this.context.createAnalyser();
      this.last.connect(this.heard);
    }
    return this.heard;
  }

  /** Whether the browser lets the page play audio yet. */
  get running(): boolean {
    return this.context.state === "running";
  }

  /** Starts a reply and returns the number that names it. */
  begin(): number {
    this.reply++;
    this.played = 0;
    this.volume.gain.cancelScheduledValues(this.context.currentTime);
    this.volume.gain.setValueAtTime(1, this.context.currentTime);
    this.output.port.postMessage({ type: "begin", num: this.reply, sourceRate: OUTPUT_SAMPLE_RATE, prebufferMs: this.prebufferMs });
    return this.reply;
  }

  push(reply: number, pcm: Int16Array): void {
    const copy = pcm.slice().buffer;
    this.output.port.postMessage({ type: "audio", num: reply, pcm: copy }, [copy]);
  }

  /** Asks to be told when `sample` of the reply has been rendered. */
  mark(reply: number, sample: number): void {
    this.output.port.postMessage({ type: "mark", num: reply, sample });
  }

  /** No more audio follows for the reply. */
  end(reply: number): void {
    this.output.port.postMessage({ type: "end", num: reply });
  }

  /** Plays the reply lower, or at its own volume again. */
  duck(reply: number, lower: boolean): void {
    if (reply !== this.reply) return;
    this.volume.gain.setTargetAtTime(lower ? DUCKED_GAIN : 1, this.context.currentTime, lower ? DUCK_SECONDS : RESTORE_SECONDS);
  }

  /** Stops the reply at once and resolves with the samples that were rendered. */
  flush(reply: number): Promise<number> {
    if (!this.running) return Promise.resolve(reply === this.reply ? this.played : 0);
    return new Promise((resolve) => {
      const waiting = {
        reply,
        resolve: (played: number) => {
          this.flushes = this.flushes.filter((other) => other !== waiting);
          clearTimeout(timer);
          resolve(played);
        },
      };
      const timer = setTimeout(() => waiting.resolve(reply === this.reply ? this.played : 0), FLUSH_WAIT_MS);
      this.flushes.push(waiting);
      this.output.port.postMessage({ type: "flush", num: reply });
    });
  }

  async close(): Promise<void> {
    await this.context.close();
  }
}
