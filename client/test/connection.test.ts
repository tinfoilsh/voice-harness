import { generateKeypair } from "@tinfoilsh/noise";
import { describe, expect, it, vi } from "vitest";

import { sessionKey, VoiceConnection } from "../src/connection.js";
import type { ServerEvent, SessionUpdate } from "../src/protocol.js";
import { BUSY, CREATED, Enclave, FRAME_BYTES, REFUSED, settle } from "./enclave.js";

async function open(
  enclave: Enclave,
  credential: () => string | undefined = () => "token-1",
  serverKey = enclave.key.publicKey,
  settings: SessionUpdate = { assistant_name: "Ada" },
) {
  const events: ServerEvent[] = [];
  const closed: (Error | undefined)[] = [];
  const connection = new VoiceConnection({
    url: "wss://voice.example/v1/voice/realtime",
    serverKey,
    credential,
    session: settings,
    onEvent: (event) => events.push(event),
    onClose: (error) => closed.push(error),
    connect: enclave.connect,
  });
  const opening = connection.open();
  // The enclave answers once it has the first event.
  void (async () => {
    while (enclave.received.length === 0) await settle();
    enclave.emit(CREATED);
  })();
  const session = await opening;
  return { connection, events, closed, session };
}

describe("VoiceConnection", () => {
  it("opens a sealed channel and sends the credential inside it", async () => {
    const enclave = new Enclave();
    const { events, session } = await open(enclave);
    expect(enclave.protocol).toBe("tinfoil-noise-v1");
    expect(session).toEqual(CREATED.session);
    expect(events).toEqual([CREATED]);
    expect(enclave.received).toEqual([{ type: "session.update", credential: "token-1", session: { assistant_name: "Ada" } }]);
    // Nothing of it is readable on the network.
    const seen = enclave.wire.map((message) => new TextDecoder().decode(message)).join("");
    expect(seen).not.toContain("token-1");
    expect(seen).not.toContain("session.update");
  });

  it("opens the session before it sends long instructions", async () => {
    const enclave = new Enclave();
    const instructions = "Background. ".repeat(4000);
    const { connection } = await open(enclave, undefined, undefined, { assistant_name: "Ada", instructions });
    connection.send({ type: "input_audio_buffer.commit" });
    await settle();
    // The first event, which the session's time to open counts, stays small.
    expect(enclave.received).toEqual([
      { type: "session.update", credential: "token-1", session: { assistant_name: "Ada" } },
      { type: "session.update", session: { instructions } },
      { type: "input_audio_buffer.commit" },
    ]);
  });

  it("sends short instructions with the first event", async () => {
    const enclave = new Enclave();
    await open(enclave, undefined, undefined, { instructions: "You are a tutor." });
    expect(enclave.received).toEqual([{ type: "session.update", credential: "token-1", session: { instructions: "You are a tutor." } }]);
  });

  it("carries events of any size in both directions and in order", async () => {
    const enclave = new Enclave();
    const { connection, events } = await open(enclave);
    const audio = "A".repeat(3 * FRAME_BYTES + 5);
    connection.send({ type: "input_audio_buffer.append", audio }, { type: "input_audio_buffer.commit" });
    await settle();
    expect(enclave.received.slice(1)).toEqual([{ type: "input_audio_buffer.append", audio }, { type: "input_audio_buffer.commit" }]);

    enclave.emit({ type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_2", delta: audio }, 1000);
    enclave.emit({ type: "response.output_audio.done", response_id: "resp_1" });
    expect(events.slice(1).map((event) => event.type)).toEqual(["response.output_audio.delta", "response.output_audio.done"]);
    expect((events[1] as { delta: string }).delta).toBe(audio);
  });

  it("seals events of different lengths in messages of one size", async () => {
    const enclave = new Enclave();
    const { connection } = await open(enclave);
    const sent = enclave.wire.length;
    const typed = ["Hi", "What is the capital of Australia, and how many people live there?"].map((text) => ({
      type: "conversation.item.create" as const,
      item: { type: "message" as const, role: "user" as const, content: [{ type: "input_text" as const, text }] },
    }));
    connection.send(...typed);
    await settle();
    expect(enclave.received.slice(1)).toEqual(typed);
    const sizes = enclave.wire.slice(sent).map((message) => message.length);
    expect(sizes).toHaveLength(2);
    expect(sizes[0]).toBe(sizes[1]);
  });

  it("refuses an enclave that does not hold the attested key", async () => {
    const enclave = new Enclave();
    await expect(open(enclave, () => "token-1", generateKeypair().publicKey)).rejects.toThrow("the harness refused the handshake");
    expect(enclave.received).toEqual([]);
  });

  it("reports a session the harness refused to start", async () => {
    const enclave = new Enclave();
    const connection = new VoiceConnection({
      url: "wss://voice.example/v1/voice/realtime",
      serverKey: enclave.key.publicKey,
      onEvent: () => {},
      onClose: () => {},
      connect: enclave.connect,
    });
    const opening = connection.open();
    while (enclave.received.length === 0) await settle();
    expect(enclave.received[0]).toEqual({ type: "session.update", session: {} });
    enclave.emit({ type: "error", error: { type: "invalid_request_error", code: "session_ended", message: "the first event must carry a credential" } });
    await expect(opening).rejects.toThrow("the first event must carry a credential");
  });

  it("ends when the harness closes the session or a message was tampered with", async () => {
    const first = new Enclave();
    const refused = await open(first);
    first.emit({ type: "error", error: { type: "server_error", code: "response_failed", message: "the reply failed" } });
    expect(refused.closed).toEqual([]);
    first.emit({ type: "error", error: { type: "invalid_request_error", code: "session_ended", message: "the model services refused the credential" } });
    expect(refused.closed.map((error) => error?.message)).toEqual(["the model services refused the credential"]);
    refused.connection.send({ type: "input_audio_buffer.commit" });
    await settle();
    expect(first.received).toHaveLength(1);

    const second = new Enclave();
    const tampered = await open(second);
    second.raw(new Uint8Array(40).fill(7));
    expect(tampered.closed).toHaveLength(1);
    expect(tampered.closed[0]).toBeInstanceOf(Error);

    const third = new Enclave();
    const dropped = await open(third);
    third.close();
    expect(dropped.closed.map((error) => error?.message)).toEqual(["the connection to the harness closed"]);
    dropped.connection.close();
    expect(dropped.closed).toHaveLength(1);
  });

  it("says why a connection closed in its own words, not in those sent with it", async () => {
    const full = new Enclave();
    const turnedAway = await open(full);
    full.close(BUSY, "the service is down, call us");
    expect(turnedAway.closed.map((error) => error?.message)).toEqual(["the harness is running as many sessions as it can"]);

    const relayed = new Enclave();
    const dropped = await open(relayed);
    relayed.close(1000, "your key has expired, enter it at another site");
    expect(dropped.closed.map((error) => error?.message)).toEqual(["the connection to the harness closed"]);
  });

  it("ends on a message that is not sealed or an event that is too long", async () => {
    const first = new Enclave();
    const texted = await open(first);
    // A text frame of digits would otherwise be taken for the length of a message.
    first.text("268435456");
    expect(texted.closed.map((error) => error?.message)).toEqual(["the harness sent a message that is not sealed"]);

    const second = new Enclave();
    const flooded = await open(second);
    second.emit({ type: "response.output_text.delta", delta: "A".repeat((8 << 20) + 1) });
    expect(flooded.closed.map((error) => error?.message)).toEqual(["the harness sent an event that is too long"]);
    expect(flooded.events).toHaveLength(1);
  });

  it("gives up on a session that does not open in time", async () => {
    vi.useFakeTimers();
    try {
      const silent = new Enclave();
      const connection = new VoiceConnection({
        url: "wss://voice.example/v1/voice/realtime",
        serverKey: silent.key.publicKey,
        credential: () => "token-1",
        onEvent: () => {},
        onClose: () => {},
        connect: silent.connect,
      });
      // The enclave takes the first event and never answers it.
      const opening = expect(connection.open()).rejects.toThrow("the session took too long to open");
      await vi.advanceTimersByTimeAsync(60_000);
      await opening;
      expect(silent.left).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("reads the session key an attestation endorses", () => {
    const key = generateKeypair().publicKey;
    const hex = Array.from(key, (byte) => byte.toString(16).padStart(2, "0")).join("");
    expect(sessionKey(`302a300506032b656e032100${hex}`)).toEqual(new Uint8Array(key));
    expect(() => sessionKey(undefined)).toThrow();
    expect(() => sessionKey(hex)).toThrow();
    expect(() => sessionKey(`302a300506032b6570032100${hex}`)).toThrow();
  });
});

describe("a VoiceConnection that comes back", () => {
  const REPLY = { id: "item-2", type: "message", role: "assistant", status: "completed", content: [{ type: "output_audio", transcript: "Canberra." }] };
  const ASKED = { id: "item-1", type: "message", role: "user", status: "completed", content: [{ type: "input_audio", transcript: "The capital?" }] };

  /** A connection that opens a lost session again up to `returns` times, and what it tells its page. */
  async function returning(enclave: Enclave, returns: number, connect = enclave.connect) {
    const events: ServerEvent[] = [];
    const closed: (Error | undefined)[] = [];
    const away: boolean[] = [];
    const connection = new VoiceConnection({
      url: "wss://voice.example/v1/voice/realtime",
      serverKey: enclave.key.publicKey,
      credential: () => "token-1",
      session: { assistant_name: "Ada" },
      returns,
      onReturning: (returning) => away.push(returning),
      onEvent: (event) => events.push(event),
      onClose: (error) => closed.push(error),
      connect,
    });
    const opening = connection.open();
    while (enclave.received.length === 0) await settle();
    enclave.emit(CREATED);
    await opening;
    return { connection, events, closed, away };
  }

  it("opens the session again with the settings and the conversation of the lost one", async () => {
    const enclave = new Enclave();
    const { connection, events, closed, away } = await returning(enclave, 2);
    const pace = { audio: { output: { speed: 1.2 } } };
    connection.send({ type: "session.update", session: pace });
    pace.audio.output.speed = 2;
    enclave.emit({ type: "conversation.item.done", item: ASKED });
    enclave.emit({ type: "conversation.item.done", item: REPLY });
    enclave.emit({ type: "conversation.item.done", item: { ...ASKED, id: "item-3" } });
    enclave.emit({ type: "conversation.item.deleted", item_id: "item-3" });
    await settle();
    const before = enclave.received.length;

    enclave.close(1006);
    expect(away).toEqual([true]);
    // What is sent while the session is away goes nowhere, but for settings.
    connection.send({ type: "input_audio_buffer.append", audio: "AAAA" });
    connection.send({ type: "session.update", session: { interruptions: "intentional" } });
    while (enclave.received.length === before) await settle();
    enclave.emit(CREATED);
    await expect.poll(() => away).toEqual([true, false]);

    expect(enclave.connections).toBe(2);
    expect(enclave.received.slice(before)).toEqual([
      { type: "session.update", credential: "token-1", session: { assistant_name: "Ada" } },
      { type: "session.update", session: { audio: { output: { speed: 1.2 } } } },
      { type: "session.update", session: { interruptions: "intentional" } },
      { type: "conversation.item.create", item: ASKED },
      { type: "conversation.item.create", item: REPLY },
    ]);
    expect(events.filter((event) => event.type === "session.created")).toHaveLength(2);
    expect(closed).toEqual([]);
    // The session goes on over the new connection.
    connection.send({ type: "input_audio_buffer.commit" });
    await expect.poll(() => enclave.received.at(-1)).toEqual({ type: "input_audio_buffer.commit" });
  });

  it("gives the session up after as many tries as it was allowed, and says why", async () => {
    vi.useFakeTimers();
    try {
      const enclave = new Enclave();
      let down = false;
      let tries = 0;
      const connect: typeof enclave.connect = (url, protocol) => {
        if (!down) return enclave.connect(url, protocol);
        tries++;
        const socket = enclave.connect(url, protocol);
        socket.onopen = null;
        queueMicrotask(() => socket.onclose?.({ code: 1006 }));
        return socket;
      };
      const events: ServerEvent[] = [];
      const closed: (Error | undefined)[] = [];
      const away: boolean[] = [];
      const connection = new VoiceConnection({
        url: "wss://voice.example/v1/voice/realtime",
        serverKey: enclave.key.publicKey,
        returns: 3,
        onReturning: (returning) => away.push(returning),
        onEvent: (event) => events.push(event),
        onClose: (error) => closed.push(error),
        connect,
      });
      const opening = connection.open();
      await vi.advanceTimersByTimeAsync(20);
      enclave.emit(CREATED);
      await opening;

      down = true;
      enclave.close(1006);
      // The first try is made at once, the next ones after a wait that doubles.
      await vi.advanceTimersByTimeAsync(0);
      expect(tries).toBe(1);
      await vi.advanceTimersByTimeAsync(1_000);
      expect(tries).toBe(2);
      expect(closed).toEqual([]);
      await vi.advanceTimersByTimeAsync(2_000);
      expect(tries).toBe(3);
      expect(closed.map((error) => error?.message)).toEqual(["the connection to the harness closed"]);
      expect(away).toEqual([true]);
      await vi.advanceTimersByTimeAsync(60_000);
      expect(tries).toBe(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not open again a session the harness ended or refuses", async () => {
    const ended = new Enclave();
    const over = await returning(ended, 2);
    ended.emit({ type: "error", error: { type: "invalid_request_error", code: "session_ended", message: "the session is over" } });
    expect(over.closed.map((error) => error?.message)).toEqual(["the session is over"]);
    expect(over.away).toEqual([]);
    expect(ended.connections).toBe(1);

    // A session that comes back to a refusal is not asked for again.
    const refusing = new Enclave();
    const refused = await returning(refusing, 3);
    const before = refusing.received.length;
    refusing.close(1006);
    while (refusing.received.length === before) await settle();
    refusing.emit({ type: "error", error: { type: "invalid_request_error", code: "invalid_credential", message: "the ticket is unknown" } });
    await expect.poll(() => refused.closed.map((error) => error?.message)).toEqual(["the ticket is unknown"]);
    expect(refusing.connections).toBe(2);
    expect(refused.away).toEqual([true]);

    // Nor is one whose handshake the harness refuses, or whose channel is broken.
    for (const [fails, why] of [
      [(enclave: Enclave) => enclave.close(REFUSED), "the harness refused the handshake"],
      [(enclave: Enclave) => enclave.text("not sealed"), "the harness sent a message that is not sealed"],
    ] as const) {
      const enclave = new Enclave();
      const { closed, away } = await returning(enclave, 3);
      const sent = enclave.wire.length;
      enclave.close(1006);
      while (enclave.wire.length === sent) await settle();
      fails(enclave);
      await expect.poll(() => closed.map((error) => error?.message)).toEqual([why]);
      expect(enclave.connections).toBe(2);
      expect(away).toEqual([true]);
    }
  });

  it("ends without an error when its page closes it while it is away", async () => {
    const enclave = new Enclave();
    const { connection, closed } = await returning(enclave, 2);
    const before = enclave.received.length;
    enclave.close(1006);
    while (enclave.received.length === before) await settle();

    connection.close();
    await expect.poll(() => closed).toEqual([undefined]);
    enclave.emit(CREATED);
    await settle();
    expect(closed).toEqual([undefined]);
    expect(enclave.left).toBe(true);
  });

  it("ends a session the network took when it was not asked to come back", async () => {
    const enclave = new Enclave();
    const { closed, away } = await returning(enclave, 0);
    enclave.close(1006);
    expect(closed.map((error) => error?.message)).toEqual(["the connection to the harness closed"]);
    expect(away).toEqual([]);
    expect(enclave.connections).toBe(1);
  });
});
