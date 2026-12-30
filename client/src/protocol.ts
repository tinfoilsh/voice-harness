/**
 * The events a client and the harness exchange. They are named and shaped
 * after OpenAI's Realtime API where the two do the same thing; what the
 * Realtime API does not have is marked.
 */

/** Rate of the mono 16-bit PCM a client sends. */
export const INPUT_SAMPLE_RATE = 16000;
/** Rate of the mono 16-bit PCM a client plays. */
export const OUTPUT_SAMPLE_RATE = 24000;

export interface AudioFormat {
  type: "audio/pcm";
  rate: number;
}

/**
 * How the harness finds the end of a turn in the audio. With `semantic_vad` a
 * turn whose words do not sound finished is given longer to go on, and
 * `eagerness` is how soon the assistant answers: with `low`, for someone who
 * thinks aloud, it also waits a few seconds unless the words ask for a
 * reply. `question`, with `low`, is the application's own wording of what
 * the decision model is asked then, about the latest line of the
 * conversation, which it reads marked `>>>`: yes when a reply should come at
 * once. `max_hold_ms` and `max_pause_ms`, with `low`, let the decision
 * model's certainty stretch the waits up to these: for a turn that breaks off
 * (from 6 s, at most 30 s), and for a finished one whose speaker may go on
 * (from 3 s, at most `max_hold_ms`). With `server_vad` silence alone decides.
 */
export type TurnDetection =
  | {
      type: "semantic_vad";
      eagerness?: "low" | "medium" | "high" | "auto";
      question?: string;
      max_hold_ms?: number;
      max_pause_ms?: number;
    }
  | { type: "server_vad"; threshold?: number; prefix_padding_ms?: number; silence_duration_ms?: number };

/** A function the model may call: the client runs it and returns its result. */
export interface FunctionTool {
  type: "function";
  name: string;
  description?: string;
  /** JSON Schema of the arguments. */
  parameters?: unknown;
}

/** What a client chooses for its session. */
export interface Session {
  type: "realtime";
  instructions: string;
  model: string;
  reasoning: { effort: string };
  tools: FunctionTool[];
  /** What a reply is made of: audio with its transcript, or text alone. */
  output_modalities: ["audio"] | ["text"];
  /** The most tokens a reply may have, from 1 to 4096; a model that thinks has an allowance for it on top. */
  max_output_tokens: number;
  /**
   * What the session is told on top of a reply: what the decision model found
   * about the turn it answers (`judgment`), and what was heard of it and how
   * long its steps took (`metrics`). For someone who studies a conversation;
   * these change more freely than the rest.
   */
  include: ("response.judgment" | "response.metrics")[];
  /**
   * What the service that writes the replies needs to know of the
   * conversation, when the enclave has such a service of its own: it gets
   * the object as it is, and no model service of the router does. At most
   * 16 KiB; `{}` clears it.
   */
  metadata?: Record<string, unknown>;
  audio: {
    input: {
      format: AudioFormat;
      /** The realtime recognizer. */
      transcription: { model: string };
      /** `null`: the client ends each turn with `input_audio_buffer.commit`. */
      turn_detection: TurnDetection | null;
      /**
       * Raises the audio of a quiet microphone before anything hears it: one
       * gain for the session, found from how loud the sound in the audio is.
       * For a microphone far from the people who speak, or one without a gain
       * control of its own. Not in the Realtime API.
       */
      gain_control: { type: "auto" } | null;
      /**
       * Tells the people who speak apart by their voices: a spoken turn then
       * comes in the parts that one speaker said each. `model` may be left
       * out. Not in the Realtime API.
       */
      diarization: { model: string } | null;
    };
    /** The voice: the speech model, one of its voices, and the playback speed. */
    output: { format: AudioFormat; model: string; voice: string; speed: number };
  };
  // The settings below are not in the Realtime API.
  /** What people call the assistant. */
  assistant_name: string;
  /**
   * When a spoken turn is answered: always, only when it is meant for the
   * assistant (for several people in a room), only on `response.create`, or
   * always until a session that tells speakers apart has heard two people
   * and from then on only when it is meant for the assistant.
   */
  respond: "always" | "when_addressed" | "on_request" | "auto";
  /**
   * What stops a reply that is being played: any sound the detector takes
   * for a voice, any words, only words meant for the assistant, or nothing,
   * the microphone being ignored until the reply ends (for speakers without
   * echo cancellation). While words are awaited the reply is played lower.
   */
  interruptions: "any_sound" | "any_speech" | "intentional" | "off";
}

type DeepPartial<T> = T extends (infer _)[] ? T : T extends object ? { [K in keyof T]?: DeepPartial<T[K]> } : T;

/** Changes the settings it names. `turn_detection` is replaced as a whole. */
export type SessionUpdate = DeepPartial<Session>;

/** The settings a `response.create` changes for its reply alone. */
export type ResponseUpdate = DeepPartial<Pick<Session, "instructions" | "model" | "reasoning" | "tools" | "output_modalities" | "max_output_tokens">> & {
  metadata?: Record<string, unknown>;
  audio?: { output?: Partial<Session["audio"]["output"]> };
};

/**
 * A part of a spoken turn that one speaker said: where two people alternate
 * it may be a single word. `speaker` is the speaker's label, which the
 * language model reads before the words: "Speaker 1" for the first voice the
 * diarizer heard, a name when a client that knows it supplies the item, and
 * missing when the speaker is not known. `start` and `end` are where the
 * part is in the audio the client has sent, in seconds; the recognizer gives
 * no times, so they are estimates.
 */
export interface Segment {
  speaker?: string;
  text: string;
  start: number;
  end: number;
}

/** Words of a message: `text` when they were typed or written, `transcript` when they were spoken. */
export interface Content {
  type: "input_text" | "input_audio" | "output_text" | "output_audio";
  text?: string;
  transcript?: string;
  /** A spoken turn's transcript as the parts that one speaker said each, when its speakers were told apart. Not in the Realtime API. */
  segments?: Segment[];
}

/** One entry of a conversation, as it was heard. */
export type Item =
  | {
      id?: string;
      type: "message";
      role: "user" | "assistant";
      /** `incomplete`: a reply that was cut off; its words end where playback stopped. */
      status?: "completed" | "incomplete" | "in_progress";
      content: Content[];
    }
  | { id?: string; type: "function_call"; status?: string; call_id: string; name: string; arguments: string }
  | { id?: string; type: "function_call_output"; status?: string; call_id: string; output: string };

export type ClientEvent = { event_id?: string } & (
  | { type: "session.update"; session?: SessionUpdate; credential?: string }
  /** Audio of the microphone, all of it: the harness finds the speech. */
  | { type: "input_audio_buffer.append"; audio: string }
  /** With turn detection off: the caller's turn ends here. */
  | { type: "input_audio_buffer.commit" }
  /** Drops the speech under way. */
  | { type: "input_audio_buffer.clear" }
  /** A typed turn, the result of a function call, or an entry of an earlier conversation. */
  | { type: "conversation.item.create"; item: Item }
  | { type: "conversation.item.delete"; item_id: string }
  | { type: "response.create"; response?: ResponseUpdate }
  | { type: "response.cancel"; response_id?: string }
  /** The first sample of a reply was played. */
  | { type: "playback.started"; response_id: string }
  /** All of a reply's audio was played. */
  | { type: "playback.stopped"; response_id: string; audio_end_ms?: number }
  /** Playback was stopped where the harness asked, after this much audio. */
  | { type: "playback.cleared"; response_id: string; audio_end_ms: number }
);

export interface ErrorDetail {
  type: "invalid_request_error" | "server_error";
  /** `session_ended` comes last: the session is over. */
  code: "invalid_event" | "invalid_settings" | "transcription_failed" | "response_failed" | "session_ended";
  message: string;
  event_id?: string;
}

/**
 * What the decision model found about a turn, as far as each was asked: how
 * likely the turn was meant for the assistant, how likely it was finished,
 * how likely its speaker was waiting for a reply, and how likely it was
 * meant to stop the reply it was said over. `held`: the reply waited for the
 * turn to go on, `wait_ms` how long after the silence that ended it. Not in
 * the Realtime API.
 */
export interface Judgment {
  addressed?: number;
  complete?: number;
  invited?: number;
  interruption?: number;
  held?: boolean;
  wait_ms?: number;
  note?: string;
}

/** What the caller heard of a reply and how long its steps took. Not in the Realtime API. */
export interface Metrics {
  reason: string;
  text_generated: string;
  text_heard: string;
  heard_all: boolean;
  heard_text_is_estimate: boolean;
  position_source: string;
  played_ms: number;
  audio_ms: number;
  onset_ms: number | null;
  tool_calls: string[];
  reasoning_tokens: number;
  timings_ms: Record<string, number>;
}

export interface Response {
  id: string;
  object: "realtime.response";
  status: "in_progress" | "completed" | "cancelled" | "failed" | "incomplete";
  status_details?: { type: string; reason?: "turn_detected" | "client_cancelled" | "max_output_tokens"; error?: ErrorDetail };
  /** The reply's items as the caller heard them. */
  output: Item[];
  output_modalities: ["audio"] | ["text"];
  judgment?: Judgment;
  metrics?: Metrics;
}

export type ServerEvent =
  /** `protocol_revision` rises with each change to what clients and the harness say to each other. */
  | { type: "session.created"; protocol_revision: number; session: Session }
  | { type: "session.updated"; session: Session }
  /** Someone is talking; the times are places in the audio the client has sent. */
  | { type: "input_audio_buffer.speech_started"; item_id: string; audio_start_ms: number }
  | { type: "input_audio_buffer.speech_stopped"; item_id: string; audio_end_ms: number }
  /** A turn ended. */
  | { type: "input_audio_buffer.committed"; item_id: string }
  | { type: "conversation.item.input_audio_transcription.delta"; item_id: string; delta: string }
  /** A part of a turn that one speaker said, before the turn's `completed`. */
  | ({ type: "conversation.item.input_audio_transcription.segment"; item_id: string; content_index: number; id: string } & Segment)
  /** The words of a turn; an empty transcript means nothing was said. */
  | { type: "conversation.item.input_audio_transcription.completed"; item_id: string; transcript?: string }
  | { type: "conversation.item.input_audio_transcription.failed"; item_id: string; error: ErrorDetail }
  /** An item is part of the conversation, as it was heard. */
  | { type: "conversation.item.done"; item: Item }
  | { type: "conversation.item.deleted"; item_id: string }
  | { type: "response.created"; response: Response }
  | { type: "response.reasoning_text.delta"; response_id: string; delta: string }
  | { type: "response.output_item.added"; response_id: string; item: Item }
  /** Words of the reply. */
  | { type: "response.output_audio_transcript.delta"; response_id: string; item_id: string; delta: string }
  /** Audio of the reply, as base64. */
  | { type: "response.output_audio.delta"; response_id: string; item_id: string; delta: string }
  /** No more audio follows for the reply. */
  | { type: "response.output_audio.done"; response_id: string }
  /** Words of a reply that is text only, then all the words of one of its items. */
  | { type: "response.output_text.delta"; response_id: string; item_id: string; delta: string }
  | { type: "response.output_text.done"; response_id: string; item_id: string; text: string }
  /** The model calls a function: answer with a `function_call_output` item. */
  | { type: "response.function_call_arguments.done"; response_id: string; item_id: string; call_id: string; name: string; arguments: string }
  | { type: "response.done"; response: Response }
  | { type: "error"; error: ErrorDetail }
  // The events below are not in the Realtime API.
  /** A turn gets no reply. */
  | { type: "response.skipped"; item_id: string; reason: "not_addressed" | "turn_continued" | "not_an_interruption"; judgment?: Judgment }
  /** The session takes a spoken turn as not said to the assistant; it says so as soon as it does, before the turn's reply is skipped. */
  | { type: "conversation.item.overheard"; item_id: string }
  /** Stop playing the reply now, and answer with `playback.cleared`. */
  | { type: "playback.clear"; response_id: string }
  /** Play the reply lower while the words said over it are awaited, then at its own volume again. */
  | { type: "playback.duck"; response_id: string }
  | { type: "playback.restore"; response_id: string }
  /** A sentence of the reply, as it is in the item's transcript, and where its audio is in the reply's audio. */
  | { type: "response.output_audio_sentence.done"; response_id: string; item_id: string; text: string; audio_start_ms: number; audio_end_ms: number }
  | { type: "service.status"; service: "transcription" | "diarization"; state: "connecting" | "ready" | "error"; message?: string };
