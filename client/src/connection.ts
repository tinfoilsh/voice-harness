import { Handshake, type Transport } from "@tinfoilsh/noise";
import type { ClientEvent, Item, ServerEvent, Session, SessionUpdate } from "./protocol.js";

const SUBPROTOCOL = "tinfoil-noise-v1";
const PROTOCOL = "Noise_NK_25519_ChaChaPoly_BLAKE2s";
const PROLOGUE = "tinfoil realtime session v1";
/** A frame is a flag byte, then a piece of one event filling the rest of a Noise message. */
const FRAME_BYTES = 65518;
const FRAME_MORE = 0;
const FRAME_LAST = 1;
/**
 * An event is padded with spaces to a multiple of this many bytes before it
 * is sealed, so that the size of a message does not give away the length of
 * what was typed or said.
 */
const PAD_BYTES = 256;
const PAD_BYTE = 0x20;
/** An X25519 public key in the form an attestation endorses it: this prefix, then the key. */
const SPKI_PREFIX = "302a300506032b656e032100";
const KEY_BYTES = 32;
/** How often the credential is read again, to pass on one that was refreshed. */
const CREDENTIAL_CHECK_MS = 30_000;
/** Events held for a network that stopped taking them, before the session is given up. */
const MAX_BUFFERED_BYTES = 4 << 20;
/**
 * Instructions longer than this are sent once the session is open. A session
 * has a few seconds to open, and a slow network takes longer than that to
 * send long instructions.
 */
const LATE_INSTRUCTIONS_CHARS = 16 << 10;
/** How long a session may take to open. */
const OPEN_MS = 30_000;
/** The most bytes of one event, as the harness bounds the events it takes. */
const MAX_EVENT_BYTES = 8 << 20;
/** How long a session that is opened again after its connection was lost may take to open. */
const RETURN_OPEN_MS = 4_000;
/**
 * How long the connection waits before it tries a second time to open a lost
 * session again; the first try is made at once. Each wait after is twice the
 * one before, up to RETURN_MAX_WAIT_MS. Three tries so end within fifteen
 * seconds of the loss.
 */
const RETURN_WAIT_MS = 1_000;
const RETURN_MAX_WAIT_MS = 4_000;
/**
 * Why a connection closed, by the WebSocket close code the harness gives.
 * The reason sent in words is not shown: whatever carries the connection can
 * write it.
 */
const REFUSED_CODE = 1008;
const CLOSED = new Map([
  [REFUSED_CODE, "the harness refused the handshake"],
  [1013, "the harness is running as many sessions as it can"],
]);
const CLOSED_OTHERWISE = "the connection to the harness closed";

/**
 * The network took a connection or would not carry one. Any other failure
 * is the harness's word or a broken channel, and is not tried again.
 */
class Lost extends Error {}

/** The id and format of the session key in the enclave's verified attestation. */
export const SESSION_KEY_ID = "voice-session";
export const SESSION_KEY_FORMAT = "https://tinfoil.sh/key/spki/v1";

/**
 * The enclave's session key from its verified attestation: pass
 * `verifiedFacts.cryptoMaterialData(SESSION_KEY_ID, SESSION_KEY_FORMAT)`.
 */
export function sessionKey(spki: string | undefined): Uint8Array {
  const hex = spki?.toLowerCase() ?? "";
  if (!hex.startsWith(SPKI_PREFIX) || !/^[0-9a-f]+$/.test(hex) || hex.length !== SPKI_PREFIX.length + 2 * KEY_BYTES) {
    throw new Error("the attestation endorses no X25519 session key");
  }
  const key = new Uint8Array(KEY_BYTES);
  for (let index = 0; index < KEY_BYTES; index++) {
    key[index] = Number.parseInt(hex.substr(SPKI_PREFIX.length + 2 * index, 2), 16);
  }
  return key;
}

/** The part of a WebSocket that a connection uses. */
export interface Socket {
  binaryType: string;
  readonly readyState: number;
  readonly bufferedAmount: number;
  onopen: ((event: unknown) => void) | null;
  onmessage: ((event: { data: unknown }) => void) | null;
  onclose: ((event: { code?: number }) => void) | null;
  send(data: Uint8Array): void;
  close(): void;
}

export interface ConnectionOptions {
  /**
   * WebSocket URL of the harness's session endpoint, or of a relay in front
   * of it. Whatever carries the connection sees sealed messages only.
   */
  url: string;
  /** The enclave's session key, which only a verified attestation may supply: see `sessionKey`. */
  serverKey: Uint8Array;
  /**
   * The caller's Tinfoil API key or access token. It travels inside the
   * sealed channel and is read again from time to time, so that a refreshed
   * token is passed on. Leave out when a relay adds its own to the request.
   */
  credential?: () => string | undefined | Promise<string | undefined>;
  /** Settings the session opens with. */
  session?: SessionUpdate;
  onEvent: (event: ServerEvent) => void;
  /** Called once when the session ends; `error` is set unless the client closed it. */
  onClose: (error?: Error) => void;
  /**
   * How many times in a row the connection opens a session again when the
   * network takes the one it had, before it gives the session up; none
   * unless set. What comes back is a new session of the harness. It is given
   * the settings of the lost one and the conversation the harness had
   * reported (its `conversation.item.done` events), and `onEvent` is called
   * with its `session.created`. A reply that was under way is gone, and so
   * is what was said while the connection was away. A session the harness
   * ended or refuses, and one whose channel is broken, is not opened again.
   */
  returns?: number;
  /** Called with true when the session is lost and is being opened again, and with false once it is back. */
  onReturning?: (returning: boolean) => void;
  /** Opens the socket; the default is the page's WebSocket. */
  connect?: (url: string, protocol: string) => Socket;
}

const OPEN = 1;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** One session with the harness: a channel sealed to the enclave's attested key. */
export class VoiceConnection {
  private readonly options: ConnectionOptions;
  private socket: Socket | undefined;
  private transport: Transport | undefined;
  private parts: Uint8Array[] = [];
  /** Messages that arrived while the session was opening. */
  private inbox: Uint8Array[] = [];
  private ready = false;
  private closed = false;
  /** Why the session could not open. */
  private failure: Error | undefined;
  private wake: (() => void) | undefined;
  private credential: string | undefined;
  private refresh: ReturnType<typeof setInterval> | undefined;
  /** The session was lost and is being opened again. */
  private returning = false;
  /** The client closed the session while it was being opened again. */
  private left = false;
  /** The settings sent since the session opened, which a session that comes back is given again. */
  private updates: SessionUpdate[] = [];
  /**
   * The conversation as the harness reported it, which a session that comes
   * back is given again. That session reports each entry as its own.
   */
  private items: Item[] = [];

  constructor(options: ConnectionOptions) {
    this.options = options;
  }

  /** Opens the session and resolves with its settings once the harness is ready. */
  async open(): Promise<Session> {
    try {
      return await this.establish(OPEN_MS, []);
    } catch (error) {
      this.closed = true;
      throw error;
    }
  }

  /**
   * Opens a session of the harness on a socket of its own, within openMs, and
   * gives it the settings sent so far and the conversation in items.
   */
  private async establish(openMs: number, items: Item[]): Promise<Session> {
    const connect = this.options.connect ?? ((url, protocol) => new WebSocket(url, protocol) as unknown as Socket);
    const socket = connect(this.options.url, SUBPROTOCOL);
    this.socket = socket;
    this.transport = this.failure = undefined;
    this.parts = [];
    this.inbox = [];
    socket.binaryType = "arraybuffer";
    let opened = false;
    // A socket that was given up says nothing more of the session.
    socket.onopen = () => {
      if (this.socket !== socket) return;
      opened = true;
      this.wake?.();
    };
    socket.onmessage = ({ data }) => {
      if (this.socket !== socket) return;
      if (data instanceof ArrayBuffer) this.receive(new Uint8Array(data));
      else this.end(new Error("the harness sent a message that is not sealed"));
    };
    socket.onclose = ({ code }) => {
      if (this.socket !== socket) return;
      const why = CLOSED.get(code ?? 0) ?? CLOSED_OTHERWISE;
      this.end(code === REFUSED_CODE ? new Error(why) : new Lost(why));
    };
    const deadline = setTimeout(() => this.end(new Lost("the session took too long to open")), openMs);
    try {
      await this.until(() => opened || undefined);
      const handshake = Handshake.initiator({
        protocol: PROTOCOL,
        prologue: encoder.encode(PROLOGUE),
        remoteStaticPublicKey: this.options.serverKey,
      });
      socket.send(handshake.writeMessage());
      handshake.readMessage(await this.until(() => this.inbox.shift()));
      this.transport = handshake.intoTransport();

      this.credential = await this.options.credential?.();
      const { instructions, ...settings } = this.options.session ?? {};
      const late = instructions !== undefined && instructions.length > LATE_INSTRUCTIONS_CHARS;
      this.write({ type: "session.update", credential: this.credential, session: late ? settings : (this.options.session ?? {}) });
      let first: ServerEvent | undefined;
      while (!first) first = this.unseal(await this.until(() => this.inbox.shift()));
      if (first.type !== "session.created") {
        throw new Error(first.type === "error" ? first.error.message : "the harness did not start the session");
      }
      if (late) this.write({ type: "session.update", session: { instructions } });
      for (const session of this.updates) this.write({ type: "session.update", session });
      for (const item of items) this.write({ type: "conversation.item.create", item });
      this.items = [];
      this.ready = true;
      this.refresh = setInterval(() => void this.passCredential(), CREDENTIAL_CHECK_MS);
      this.options.onEvent(first);
      for (const early of this.inbox.splice(0)) this.receive(early);
      return first.session;
    } catch (error) {
      if (this.socket === socket) this.socket = undefined;
      socket.close();
      throw error;
    } finally {
      clearTimeout(deadline);
    }
  }

  /**
   * Opens the session again after the network took it, as often as the
   * options allow, and ends it when none of the tries opens one.
   */
  private async comeBack(lost: Error): Promise<void> {
    const items = this.items;
    this.returning = true;
    this.ready = false;
    const gone = this.socket;
    this.socket = undefined;
    gone?.close();
    this.options.onReturning?.(true);
    let error = lost;
    for (let attempt = 0; attempt < (this.options.returns ?? 0) && !this.left; attempt++) {
      if (attempt > 0) await this.pause(Math.min(RETURN_WAIT_MS << (attempt - 1), RETURN_MAX_WAIT_MS));
      if (this.left) break;
      try {
        await this.establish(RETURN_OPEN_MS, items);
        this.returning = false;
        this.options.onReturning?.(false);
        return;
      } catch (failure) {
        error = failure instanceof Error ? failure : new Error(String(failure));
        if (!(error instanceof Lost)) break;
      }
    }
    this.returning = false;
    this.closed = true;
    this.options.onClose(this.left ? undefined : error);
  }

  /** Waits for ms, or until the client closes the session. */
  private pause(ms: number): Promise<void> {
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, ms);
      this.wake = () => {
        clearTimeout(timer);
        resolve();
      };
    });
  }

  /**
   * Sends events; they reach the harness in the order they were sent. While
   * a lost session is being opened again nothing is sent, and of what would
   * have been only settings are kept for the session that comes back.
   */
  send(...events: ClientEvent[]): void {
    if (this.closed || (!this.ready && !this.returning)) return;
    try {
      for (const event of events) {
        if (this.ready) this.write(event);
        // A copy: the page may go on changing what it passed.
        if (event.type === "session.update" && event.session && this.options.returns) {
          this.updates.push(JSON.parse(JSON.stringify(event.session)) as SessionUpdate);
        }
      }
    } catch (error) {
      this.end(error instanceof Error ? error : new Error(String(error)));
    }
  }

  close(): void {
    this.left = this.returning;
    this.end();
  }

  /** Waits until check returns a value or the session fails to open. */
  private async until<T>(check: () => T | undefined): Promise<T> {
    for (;;) {
      if (this.failure) throw this.failure;
      const value = check();
      if (value !== undefined) return value;
      await new Promise<void>((resolve) => (this.wake = resolve));
    }
  }

  /**
   * Ends the session, or what is opening it. One the network took is opened
   * again when the options ask for that.
   */
  private end(error?: Error): void {
    if (this.closed) return;
    if (!this.ready) {
      this.failure = error ?? new Error("the session was closed while it opened");
      this.wake?.();
      return;
    }
    clearInterval(this.refresh);
    if (error instanceof Lost && this.options.returns) {
      void this.comeBack(error);
      return;
    }
    this.closed = true;
    this.socket?.close();
    this.options.onClose(error);
  }

  /** Seals one event into as many messages as it needs. */
  private write(event: ClientEvent): void {
    const socket = this.socket;
    if (!socket || !this.transport || socket.readyState !== OPEN) throw new Lost(CLOSED_OTHERWISE);
    if (socket.bufferedAmount > MAX_BUFFERED_BYTES) throw new Lost("the network stopped taking the session's events");
    const text = encoder.encode(JSON.stringify(event));
    const data = new Uint8Array(Math.ceil(text.length / PAD_BYTES) * PAD_BYTES).fill(PAD_BYTE);
    data.set(text);
    for (let at = 0; ; at += FRAME_BYTES) {
      const last = at + FRAME_BYTES >= data.length;
      const frame = new Uint8Array(1 + Math.min(FRAME_BYTES, data.length - at));
      frame[0] = last ? FRAME_LAST : FRAME_MORE;
      frame.set(data.subarray(at, at + FRAME_BYTES), 1);
      socket.send(this.transport.writeMessage(frame));
      if (last) return;
    }
  }

  private receive(message: Uint8Array): void {
    if (this.closed) return;
    if (!this.ready) {
      this.inbox.push(message);
      this.wake?.();
      return;
    }
    let event: ServerEvent | undefined;
    try {
      event = this.unseal(message);
    } catch (error) {
      this.end(error instanceof Error ? error : new Error(String(error)));
      return;
    }
    if (!event) return;
    this.remember(event);
    this.options.onEvent(event);
    if (event.type === "error" && event.error.code === "session_ended") this.end(new Error(event.error.message));
  }

  /** Keeps the conversation as the harness reports it, for a session that comes back. */
  private remember(event: ServerEvent): void {
    if (!this.options.returns) return;
    if (event.type === "conversation.item.done") {
      this.items.push(event.item);
    } else if (event.type === "conversation.item.deleted") {
      this.items = this.items.filter((item) => item.id !== event.item_id);
    }
  }

  /** Opens one sealed message and returns the event it completes, if any. */
  private unseal(message: Uint8Array): ServerEvent | undefined {
    if (!this.transport) throw new Error("the harness spoke before the channel was open");
    const frame = this.transport.readMessage(message);
    if (frame.length === 0 || (frame[0] !== FRAME_LAST && frame[0] !== FRAME_MORE)) {
      throw new Error("the harness sent a malformed message");
    }
    this.parts.push(frame.subarray(1));
    const bytes = this.parts.reduce((total, part) => total + part.length, 0);
    if (bytes > MAX_EVENT_BYTES) throw new Error("the harness sent an event that is too long");
    if (frame[0] !== FRAME_LAST) return undefined;
    const whole = new Uint8Array(bytes);
    let at = 0;
    for (const part of this.parts) {
      whole.set(part, at);
      at += part.length;
    }
    this.parts = [];
    return JSON.parse(decoder.decode(whole)) as ServerEvent;
  }

  private async passCredential(): Promise<void> {
    const credential = await this.options.credential?.();
    if (!credential || credential === this.credential) return;
    this.credential = credential;
    this.send({ type: "session.update", credential });
  }
}
