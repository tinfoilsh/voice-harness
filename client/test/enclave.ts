import { generateKeypair, Handshake, type Transport } from "@tinfoilsh/noise";

import type { Socket } from "../src/connection.js";

const PROTOCOL = "Noise_NK_25519_ChaChaPoly_BLAKE2s";
const PROLOGUE = new TextEncoder().encode("tinfoil realtime session v1");
export const FRAME_BYTES = 65518;
/** WebSocket close codes of the harness: it refused the handshake, or it is full. */
export const REFUSED = 1008;
export const BUSY = 1013;
const CLOSED = 3;
export const CREATED = { type: "session.created", session: { assistant_name: "Kevin" } };

export type Received = { type: string; credential?: string; session?: unknown; audio?: string; item?: unknown };

/** Stands in for the enclave: the answering end of the channel over a socket in memory. */
export class Enclave {
  readonly key = generateKeypair();
  readonly received: Received[] = [];
  /** Sealed messages as they crossed the network. */
  readonly wire: Uint8Array[] = [];
  protocol = "";
  private transport: Transport | undefined;
  private parts: Uint8Array[] = [];
  private client!: Socket;

  /** How many connections were opened; each is a channel of its own. */
  connections = 0;

  connect = (_url: string, protocol: string): Socket => {
    this.protocol = protocol;
    this.connections++;
    this.transport = undefined;
    this.parts = [];
    const socket: Socket = {
      binaryType: "",
      readyState: 1,
      bufferedAmount: 0,
      onopen: null,
      onmessage: null,
      onclose: null,
      // What a socket that was replaced still had to send is not the new channel's.
      send: (data) => queueMicrotask(() => this.client === socket && this.take(data)),
      close: () => {
        (socket as { readyState: number }).readyState = CLOSED;
      },
    };
    this.client = socket;
    queueMicrotask(() => socket.onopen?.({}));
    return socket;
  };

  private deliver(message: Uint8Array): void {
    this.client.onmessage?.({ data: message.buffer });
  }

  private take(message: Uint8Array): void {
    this.wire.push(message);
    if (!this.transport) {
      const handshake = Handshake.responder({ protocol: PROTOCOL, prologue: PROLOGUE, staticPrivateKey: this.key.privateKey });
      try {
        handshake.readMessage(message);
      } catch {
        this.close(REFUSED);
        return;
      }
      this.deliver(handshake.writeMessage());
      this.transport = handshake.intoTransport();
      return;
    }
    const frame = this.transport.readMessage(message);
    this.parts.push(frame.subarray(1));
    if (frame[0] !== 1) return;
    const text = this.parts.map((part) => new TextDecoder().decode(part)).join("");
    this.parts = [];
    this.received.push(JSON.parse(text) as Received);
  }

  /** Sends an event in pieces of at most `size` bytes. */
  emit(event: object, size = FRAME_BYTES): void {
    const data = new TextEncoder().encode(JSON.stringify(event));
    for (let at = 0; ; at += size) {
      const last = at + size >= data.length;
      const frame = new Uint8Array([last ? 1 : 0, ...data.subarray(at, at + size)]);
      this.deliver(this.transport!.writeMessage(frame));
      if (last) return;
    }
  }

  raw(message: Uint8Array): void {
    this.deliver(message);
  }

  /** Delivers a text frame, which a channel of sealed messages never carries. */
  text(message: string): void {
    this.client.onmessage?.({ data: message });
  }

  /** Closes the connection as a WebSocket does, with a code and a reason in words. */
  close(code?: number, reason = ""): void {
    this.client.onclose?.({ code, reason } as { code?: number });
  }

  /** Whether the client closed its socket. */
  get left(): boolean {
    return this.client.readyState === CLOSED;
  }
}

export const settle = () => new Promise((resolve) => setTimeout(resolve, 10));
