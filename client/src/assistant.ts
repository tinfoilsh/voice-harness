import { Capture } from "./capture.js";
import type { EchoReadings } from "./echo.js";
import { VoiceConnection, type ConnectionOptions } from "./connection.js";
import { decodePCM, encodePCM } from "./pcm.js";
import { Player } from "./player.js";
import { INPUT_SAMPLE_RATE, OUTPUT_SAMPLE_RATE, type FunctionTool, type Item, type ResponseUpdate, type ServerEvent, type Session, type SessionUpdate } from "./protocol.js";
import { DEFAULT_CHARS_PER_SECOND, SpokenText, type Spoken } from "./spoken.js";

/** A function the model may call; it runs in the page. */
export interface Tool {
  definition: FunctionTool;
  /** Returns what the model reads as the result. */
  run: (args: Record<string, unknown>) => unknown | Promise<unknown>;
}

/** What the assistant is doing, for a page to show. */
export type Activity = "idle" | "listening" | "hearing" | "thinking" | "speaking";

export interface AssistantOptions extends Pick<ConnectionOptions, "url" | "serverKey" | "credential" | "connect" | "returns" | "onReturning"> {
  /** Settings the session opens with. */
  session?: SessionUpdate;
  /** An earlier conversation to go on from: the `items` of the assistant that held it. */
  items?: Item[];
  tools?: Tool[];
  /** Audio buffered before a reply starts playing. */
  prebufferMs?: number;
  /**
   * The gain replies are played with, 1 unless set. Above 1 a limiter keeps
   * the peaks under full scale: for a loudspeaker that is too quiet at its
   * loudest.
   */
  loudness?: number;
  /** Lower playback during a possible interruption (default true). Confirmed interruptions still stop playback. */
  ducking?: boolean;
  /**
   * Who keeps the assistant's own voice out of the microphone. `"browser"`,
   * the default, leaves it to the browser; some devices then play everything
   * through their telephone path. `"own"` opens the microphone as it is and
   * cancels the echo in the page.
   */
  echoCancellation?: "browser" | "own";
  /**
   * Where the page serves the client's two worklets, the files
   * `capture-worklet.js` and `player-worklet.js` of this package's `dist`.
   * For a page whose content security policy keeps scripts to its own
   * origin: without it the worklets are loaded from Blob URLs.
   */
  worklets?: { capture: string | URL; player: string | URL };
  /** Every event of the session, as the harness sent it. */
  onEvent?: (event: ServerEvent) => void;
  onActivity?: (activity: Activity) => void;
  /**
   * The words of a reply's item that playback has reached, called with more
   * of them as the reply is played: for a page that shows a reply as it is
   * spoken. Sentences are placed where the harness says their audio is; the
   * words inside one are spread evenly over it.
   */
  onSpoken?: (words: Spoken & { response_id: string }) => void;
  /** The session ended; `error` is set unless the page closed it. */
  onClose?: (error?: Error) => void;
  onLevel?: (rms: number) => void;
  /**
   * The audio as it is sent to the harness, 16 kHz samples a frame at a
   * time: for a page that keeps a recording of its own. The places the
   * harness names in the audio (`audio_start_ms`, a segment's `start`) are
   * places in what this was called with.
   */
  onAudio?: (pcm: Int16Array) => void;
  onMicrophoneEnded?: () => void;
  /** With `echoCancellation: "own"`: what the canceller tells of its work, about once a second. */
  onEcho?: (readings: EchoReadings) => void;
}

interface Reply {
  id: string;
  /** The player's number for the reply, once the page may play audio. */
  playing: number | undefined;
  /** Set once playback was stopped: the samples played until then. Audio that still arrives is dropped. */
  stopped: Promise<number> | undefined;
  done: boolean;
  /** The first sample was played. */
  audible: boolean;
  words: SpokenText;
  /** Characters of each item that `onSpoken` was called with. */
  reported: Map<string, number>;
  /**
   * The session that wrote the reply was lost. The one that came back is
   * told nothing of its playback: it numbers its own replies from one again.
   */
  lost?: boolean;
}

/** What asking a session that ended for its microphone is refused with. */
const SESSION_OVER = "the session is over";

/**
 * A spoken conversation with the harness from a web page. The page sends what
 * its microphone captures and plays what comes back; the harness finds the
 * turns, decides when to answer and when a reply is interrupted.
 */
export class VoiceAssistant {
  /** The session's settings. */
  session!: Session;
  /** The conversation as the caller heard it; pass it as `items` to go on from it in a later session. */
  items: Item[] = [];
  /** The audio sent so far, in milliseconds. The harness names places in it: `audio_start_ms`, `audio_end_ms`. */
  audioSentMs = 0;

  private readonly options: AssistantOptions;
  private readonly connection: VoiceConnection;
  private readonly tools: Map<string, Tool>;
  private capture: Capture | undefined;
  private player: Player | undefined;
  private reply: Reply | undefined;
  private activity: Activity = "idle";
  private listening = false;
  private hearing = false;
  /** The session ended and its audio was let go of: none is prepared again. */
  private over = false;
  /** The rate the last reply was spoken at, in characters per millisecond. */
  private charsPerMs: number | undefined;

  private constructor(options: AssistantOptions) {
    this.options = options;
    this.tools = new Map((options.tools ?? []).map((tool) => [tool.definition.name, tool]));
    const session: SessionUpdate = { ...options.session };
    if (options.tools?.length) session.tools = options.tools.map((tool) => tool.definition);
    this.connection = new VoiceConnection({
      url: options.url,
      serverKey: options.serverKey,
      credential: options.credential,
      connect: options.connect,
      returns: options.returns,
      onReturning: (returning) => {
        if (returning) this.lose();
        options.onReturning?.(returning);
      },
      session,
      onEvent: (event) => this.onEvent(event),
      onClose: (error) => {
        void this.release();
        options.onClose?.(error);
      },
    });
  }

  /** Opens a session. Call from a click, so that the browser lets the page play audio. */
  static async create(options: AssistantOptions): Promise<VoiceAssistant> {
    const assistant = new VoiceAssistant(options);
    assistant.session = await assistant.connection.open();
    try {
      for (const item of options.items ?? []) assistant.connection.send({ type: "conversation.item.create", item });
      await assistant.unlockAudio();
    } catch (error) {
      // The page gets no assistant to close, so the session ends here.
      await assistant.close();
      throw error;
    }
    return assistant;
  }

  /**
   * Prepares playback and asks the browser to start it. A browser grants that
   * only once the page was clicked, so call this again from a click; a reply
   * that arrives before is not played.
   */
  async unlockAudio(): Promise<void> {
    this.player ??= await Player.create(
      {
        onStarted: (playing, played) => {
          this.onPlayback(playing, (reply) => ({ type: "playback.started", response_id: reply.id }));
          if (this.reply?.playing === playing) this.reply.audible = true;
          this.reportSpoken(playing, played);
        },
        onProgress: (playing, played) => this.reportSpoken(playing, played),
        onDrained: (playing, played) => {
          this.reportSpoken(playing, played);
          this.onPlayback(playing, (reply) => ({ type: "playback.stopped", response_id: reply.id, audio_end_ms: milliseconds(played) }));
        },
      },
      this.options.prebufferMs,
      this.options.loudness,
      this.options.worklets?.player,
    );
    if (this.over) return this.release();
    // Not awaited: the browser leaves the request pending until the page was clicked.
    void this.player.context.resume().catch(() => {});
  }

  get microphone(): MediaStreamTrack | undefined {
    return this.capture?.microphone;
  }

  /**
   * An analyser of what the microphone sends or of what is played, for a page
   * that shows the two voices. Undefined until that side's audio is prepared:
   * playback by `unlockAudio`, the microphone by `startMicrophone`.
   */
  analyser(of: "microphone" | "playback"): AnalyserNode | undefined {
    return of === "microphone" ? this.capture?.analyser : this.player?.analyser;
  }

  /** The node that captured audio enters; connect another source to replay a recording. */
  async captureInput(): Promise<AudioWorkletNode> {
    return (await this.prepareCapture()).input;
  }

  async startMicrophone(constraints?: MediaTrackConstraints): Promise<void> {
    const capture = await this.prepareCapture();
    await capture.startMicrophone(constraints);
    if (this.over) throw new Error(SESSION_OVER);
    this.listen(true);
  }

  stopMicrophone(): void {
    this.capture?.stopMicrophone();
    this.listen(false);
  }

  /** Starts or stops sending captured audio. The harness ends a turn that is open when the audio stops. */
  listen(on: boolean): void {
    if (on === this.listening) return;
    this.listening = on;
    this.capture?.enable(on, on);
    if (!on) this.hearing = false;
    this.rest();
  }

  /** Sends a typed turn and asks for its reply, with the settings `response` names for that reply alone. */
  sendText(text: string, response?: ResponseUpdate): void {
    this.connection.send(
      { type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text }] } },
      { type: "response.create", response },
    );
  }

  /**
   * Asks for a reply to the conversation so far: with `respond: "on_request"`
   * nothing else starts one. `response` names settings for that reply alone.
   */
  respond(response?: ResponseUpdate): void {
    this.connection.send({ type: "response.create", response });
  }

  /** Ends the caller's turn, for a session whose `turn_detection` is `null`. */
  endTurn(): void {
    this.connection.send({ type: "input_audio_buffer.commit" });
  }

  /** Changes settings; a reply under way keeps the ones it started with. */
  update(settings: SessionUpdate): void {
    this.connection.send({ type: "session.update", session: settings });
  }

  /** Stops the reply under way. */
  async stop(): Promise<void> {
    const reply = this.reply;
    if (!reply || reply.done) return;
    this.connection.send({ type: "response.cancel", response_id: reply.id });
    await this.silence(reply);
  }

  async close(): Promise<void> {
    this.connection.close();
    await this.release();
  }

  /**
   * Lets go of what a lost session was doing: its reply is over and it
   * hears nobody. The microphone and the player stay as they are for the
   * session that comes back.
   */
  private lose(): void {
    const reply = this.reply;
    if (reply) reply.lost = true;
    if (reply && !reply.done) {
      void this.silence(reply);
      reply.done = true;
    }
    this.hearing = false;
    this.rest();
  }

  private async release(): Promise<void> {
    this.over = true;
    this.listening = false;
    const { capture, player } = this;
    this.capture = this.player = undefined;
    await Promise.allSettled([capture?.close(), player?.close()]);
  }

  private async prepareCapture(): Promise<Capture> {
    if (this.options.echoCancellation === "own" && !this.player) await this.unlockAudio();
    const played = this.options.echoCancellation === "own" && this.player ? { context: this.player.context, node: this.player.rendered } : undefined;
    this.capture ??= await Capture.create(
      {
        onFrame: (pcm) => {
          if (!this.listening) return;
          this.connection.send({ type: "input_audio_buffer.append", audio: encodePCM(pcm) });
          this.audioSentMs += (pcm.length * 1000) / INPUT_SAMPLE_RATE;
          this.options.onAudio?.(pcm);
        },
        onLevel: this.options.onLevel,
        onMicrophoneEnded: () => {
          this.stopMicrophone();
          this.options.onMicrophoneEnded?.();
        },
        onEcho: this.options.onEcho,
      },
      played,
      this.options.worklets?.capture,
    );
    if (this.over) {
      await this.release();
      throw new Error(SESSION_OVER);
    }
    await this.capture.context.resume();
    return this.capture;
  }

  private setActivity(activity: Activity): void {
    if (activity === this.activity) return;
    this.activity = activity;
    this.options.onActivity?.(activity);
  }

  /** Shows what the assistant does when no reply is under way. */
  private rest(): void {
    if (this.reply && !this.reply.done) return;
    if (this.hearing) this.setActivity("hearing");
    else this.setActivity(this.listening ? "listening" : "idle");
  }

  /** Stops a reply's playback at once and resolves with the samples that were played. */
  private silence(reply: Reply): Promise<number> {
    reply.stopped ??= reply.playing !== undefined && this.player ? this.player.flush(reply.playing) : Promise.resolve(0);
    return reply.stopped;
  }

  private onPlayback(playing: number, report: (reply: Reply) => Parameters<VoiceConnection["send"]>[number]): void {
    const reply = this.reply;
    if (!reply || reply.playing !== playing || reply.stopped) return;
    const event = report(reply);
    if (event.type === "playback.started" && !reply.done) this.setActivity("speaking");
    if (!reply.lost) this.connection.send(event);
  }

  /** Tells the page the words that playback has reached, when there are more of them. */
  private reportSpoken(playing: number, played: number): void {
    const reply = this.reply;
    // The player reports its progress while it still buffers a reply's first audio.
    if (!this.options.onSpoken || !reply || reply.playing !== playing || reply.stopped || !reply.audible) return;
    for (const spoken of reply.words.at(milliseconds(played))) {
      if (spoken.text.length <= (reply.reported.get(spoken.item_id) ?? 0)) continue;
      reply.reported.set(spoken.item_id, spoken.text.length);
      this.options.onSpoken({ response_id: reply.id, ...spoken });
    }
  }

  private onEvent(event: ServerEvent): void {
    switch (event.type) {
      case "session.created":
        // A session that came back reports the conversation it was given,
        // and counts the audio it is sent from its own start.
        this.session = event.session;
        this.items = [];
        this.audioSentMs = 0;
        break;
      case "session.updated":
        this.session = event.session;
        break;
      case "input_audio_buffer.speech_started":
        this.hearing = this.listening;
        this.rest();
        break;
      case "input_audio_buffer.speech_stopped":
        this.hearing = false;
        this.rest();
        break;
      case "conversation.item.done":
        this.items.push(event.item);
        break;
      case "conversation.item.deleted":
        this.items = this.items.filter((item) => item.id !== event.item_id);
        break;
      case "response.created": {
        const previous = this.reply;
        if (previous && !previous.done) void this.silence(previous);
        this.reply = {
          id: event.response.id,
          playing: this.player?.running ? this.player.begin() : undefined,
          stopped: undefined,
          done: false,
          audible: false,
          words: new SpokenText(this.charsPerMs ?? (DEFAULT_CHARS_PER_SECOND * this.session.audio.output.speed) / 1000),
          reported: new Map(),
        };
        this.setActivity("thinking");
        break;
      }
      case "response.output_audio_transcript.delta":
        if (this.reply?.id === event.response_id) this.reply.words.addWords(event.item_id, event.delta);
        break;
      case "response.output_audio.delta": {
        const reply = this.current(event.response_id);
        if (reply?.playing === undefined) break;
        const pcm = decodePCM(event.delta);
        reply.words.addAudio((pcm.length * 1000) / OUTPUT_SAMPLE_RATE);
        this.player?.push(reply.playing, pcm);
        break;
      }
      case "response.output_audio_sentence.done":
        if (this.reply?.id === event.response_id) {
          this.reply.words.addSegment(event.item_id, event.text, event.audio_start_ms, event.audio_end_ms);
        }
        break;
      case "response.output_audio.done": {
        const reply = this.current(event.response_id);
        if (reply?.playing === undefined) break;
        reply.words.endAudio();
        this.charsPerMs = reply.words.rate ?? this.charsPerMs;
        this.player?.end(reply.playing);
        break;
      }
      case "playback.clear": {
        const reply = this.reply?.id === event.response_id && !this.reply.lost ? this.reply : undefined;
        void (reply ? this.silence(reply) : Promise.resolve(0)).then((played) =>
          this.connection.send({ type: "playback.cleared", response_id: event.response_id, audio_end_ms: milliseconds(played) }),
        );
        break;
      }
      case "playback.duck":
      case "playback.restore": {
        if (this.options.ducking === false) break;
        const reply = this.current(event.response_id);
        if (reply?.playing !== undefined) this.player?.duck(reply.playing, event.type === "playback.duck");
        break;
      }
      case "response.function_call_arguments.done":
        void this.runTool(event.call_id, event.name, event.arguments);
        break;
      case "response.done":
        if (this.reply?.id === event.response.id) {
          this.reply.done = true;
          this.rest();
        }
        break;
    }
    this.options.onEvent?.(event);
  }

  /** The reply under way, if `id` names it and its playback was not stopped. */
  private current(id: string): Reply | undefined {
    return this.reply?.id === id && !this.reply.stopped ? this.reply : undefined;
  }

  private async runTool(call: string, name: string, args: string): Promise<void> {
    let output: unknown;
    try {
      const tool = this.tools.get(name);
      if (!tool) throw new Error(`no tool named ${name}`);
      output = await tool.run(JSON.parse(args || "{}") as Record<string, unknown>);
    } catch (error) {
      output = { error: error instanceof Error ? error.message : String(error) };
    }
    this.connection.send({
      type: "conversation.item.create",
      item: { type: "function_call_output", call_id: call, output: typeof output === "string" ? output : JSON.stringify(output ?? null) },
    });
  }
}

/** The place in a reply's audio that `samples` played samples reach. */
function milliseconds(samples: number): number {
  return Math.round((samples * 1000) / OUTPUT_SAMPLE_RATE);
}
