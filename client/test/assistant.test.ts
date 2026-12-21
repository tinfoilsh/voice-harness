import { afterEach, describe, expect, it, vi } from "vitest";

import { VoiceAssistant } from "../src/assistant.js";
import { Player } from "../src/player.js";
import { OUTPUT_SAMPLE_RATE } from "../src/protocol.js";
import { stubAudio } from "./audio.js";
import { CREATED, Enclave, settle } from "./enclave.js";

afterEach(() => vi.unstubAllGlobals());

/** An assistant whose session the enclave opened, where the browser's audio is the test's. */
async function opened(enclave: Enclave, echoCancellation: "browser" | "own", ducking?: boolean) {
  const creating = VoiceAssistant.create({
    url: "wss://voice.example/v1/voice/realtime",
    serverKey: enclave.key.publicKey,
    credential: () => "token-1",
    connect: enclave.connect,
    echoCancellation,
    ducking,
  });
  while (enclave.received.length === 0) await settle();
  enclave.emit({ ...CREATED, session: { ...CREATED.session, audio: { output: { speed: 1 } } } });
  return creating;
}

describe("Player", () => {
  it.each([true, false, undefined])("keeps volume and worklet placement for callers passing ownRate=%s", async (rate) => {
    const audio = stubAudio();
    const volume = 0.5;
    const worklet = "/voice/player-worklet.js";
    const player = await Player.create({ onStarted: vi.fn(), onProgress: vi.fn(), onDrained: vi.fn() }, undefined, rate, volume, worklet);
    expect(audio.modules).toEqual([worklet]);
    expect((player.rendered as GainNode).gain.value).toBe(volume);
    expect(audio.contexts.map((context) => context.options?.sampleRate)).toEqual([undefined]);
    await player.close();
  });
});

describe("VoiceAssistant", () => {
  it.each([
    { ducking: undefined, gains: [1, 0.25, 1] },
    { ducking: false, gains: [1] },
  ])("applies the requested volume policy and still stops on interruption (ducking: $ducking)", async ({ ducking, gains }) => {
    const audio = stubAudio(OUTPUT_SAMPLE_RATE);
    const enclave = new Enclave();
    const assistant = await opened(enclave, "browser", ducking);
    const id = "reply-1";
    enclave.emit({ type: "response.created", response: { id } });
    enclave.emit({ type: "playback.duck", response_id: id });
    enclave.emit({ type: "playback.restore", response_id: id });
    expect(audio.gains).toEqual(gains);

    enclave.emit({ type: "playback.clear", response_id: id });
    await expect.poll(() => enclave.received.at(-1)).toEqual({ type: "playback.cleared", response_id: id, audio_end_ms: 1000 });
    await assistant.close();
  });

  it.each(["browser", "own"] as const)("gives back a microphone it is given after it was closed (echo cancellation: %s)", async (echoCancellation) => {
    const audio = stubAudio();
    const assistant = await opened(new Enclave(), echoCancellation);
    const starting = assistant.startMicrophone();
    while (audio.getUserMedia.mock.calls.length === 0) await settle();

    await assistant.close();
    const track = audio.grant();

    await expect(starting).rejects.toThrow("the session is over");
    expect(track.stop).toHaveBeenCalledOnce();
    expect(assistant.microphone).toBeUndefined();
    expect(audio.contexts.every((context) => context.closed)).toBe(true);
  });

  it("plays replies at the device's rate, where the browser's echo canceller hears them", async () => {
    const audio = stubAudio();
    const assistant = await opened(new Enclave(), "browser");
    await assistant.unlockAudio();

    expect(audio.contexts.map((context) => context.options?.sampleRate)).toEqual([undefined]);
    await assistant.close();
  });

  it("asks for no microphone once it was closed", async () => {
    const audio = stubAudio();
    const assistant = await opened(new Enclave(), "own");
    await assistant.close();

    await expect(assistant.startMicrophone()).rejects.toThrow("the session is over");

    expect(audio.getUserMedia).not.toHaveBeenCalled();
    expect(audio.contexts.every((context) => context.closed)).toBe(true);
  });

  it("ends the session when it cannot be created once the session is open", async () => {
    const enclave = new Enclave();
    const closed: (Error | undefined)[] = [];
    // Nothing plays audio where the tests run, so playback cannot be prepared.
    const creating = VoiceAssistant.create({
      url: "wss://voice.example/v1/voice/realtime",
      serverKey: enclave.key.publicKey,
      credential: () => "token-1",
      connect: enclave.connect,
      onEvent: () => {},
      onClose: (error) => closed.push(error),
    });
    while (enclave.received.length === 0) await settle();
    enclave.emit(CREATED);
    await expect(creating).rejects.toThrow();
    expect(enclave.left).toBe(true);
    expect(closed).toEqual([undefined]);
  });
});
