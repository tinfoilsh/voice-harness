# Tinfoil Voice

Tinfoil Voice is the browser client for the [voice harness](..). It gives a web page a spoken conversation with a model: it captures the microphone and streams it to the harness, plays the reply as it arrives, and reports what was played. The harness finds the turns, answers them and stops a reply the caller talks over. What the caller says and hears is plaintext only in the page and in enclaves.

```ts
import { EnclaveHTTPClient } from "tinfoil";
import { SESSION_KEY_FORMAT, SESSION_KEY_ID, sessionKey, VoiceAssistant } from "tinfoil-voice";

const enclave = await EnclaveHTTPClient.create("voice.example.com", { kind: "repoPin", repo: "owner/name" });
const report = await enclave.ensureVerified();

const assistant = await VoiceAssistant.create({
  url: "wss://voice.example.com/v1/voice/realtime",
  serverKey: sessionKey(report.verifiedFacts?.cryptoMaterialData(SESSION_KEY_ID, SESSION_KEY_FORMAT)),
  credential: () => accessToken,
  session: { instructions: "You are a tutor.", audio: { output: { speed: 1.1 } }, interruptions: "intentional" },
  tools: [{ definition: { type: "function", name: "open_lesson", parameters: { type: "object", properties: {} } }, run: () => openLesson() }],
  onEvent: (event) => render(event),
  onActivity: (activity) => show(activity),
  onClose: (error) => reconnect(error),
});
await assistant.startMicrophone();
```

Create the assistant from a click, so that the browser lets the page play audio. `serverKey` is the session key that the enclave's verified attestation endorses. `credential` returns the caller's Tinfoil API key or access token and is read again from time to time; leave it out when a relay of yours adds the key. Tools run in the page. `assistant.items` holds the conversation as the caller heard it; pass it as `items` to continue it in a new session. With `returns: 3`, a session the network takes is opened again up to three times in a row before `onClose` is called: the new session gets the settings and the conversation of the lost one, the microphone and the player stay as they are, and `onReturning` tells the page when the session is away and when it is back. A reply that was under way is gone, and so is what was said meanwhile.

A reply's words arrive ahead of its audio. `onSpoken` is called with the words that playback has reached, each time with more of them, for a page that shows a reply as it is spoken: `onSpoken: ({ item_id, text }) => show(item_id, text)`.

`session` takes the harness's [settings](../README.md#settings), and `assistant.update` changes them later: how a turn's end is found, which turns are answered (`respond`), what talking over a reply does (`interruptions`), whether speakers are told apart (`audio.input.diarization`). `assistant.sendText` sends a typed turn, `assistant.respond` asks for a reply when `respond` is `on_request`, `assistant.endTurn` ends a turn when turn detection is off, and `assistant.stop` stops a reply. `onAudio` is called with the audio as it is sent, for an application that keeps a recording of its own: the places the harness names in the audio are places in that recording.

The browser keeps the assistant's own voice out of the microphone unless told otherwise. Some devices, an iPhone among them, then play everything through their telephone path. With `echoCancellation: "own"` the client opens the microphone as it is and cancels the echo in the page; `onEcho` tells about once a second whether it has learned the echo and how much it removes.

`loudness` is the gain replies are played with, for a loudspeaker that is too quiet at its loudest; above 1 a limiter keeps the peaks under full scale. The assistant's own voice then comes back louder to the microphone too.

The client's two audio worklets are loaded from Blob URLs, which a content security policy that keeps scripts to the page's own origin refuses. Such a page serves the files `capture-worklet.js` and `player-worklet.js` of this package's `dist` itself and names them: `worklets: { capture: "/voice/capture-worklet.js", player: "/voice/player-worklet.js" }`.

`assistant.analyser("microphone")` and `assistant.analyser("playback")` give an `AnalyserNode` of what the microphone sends and of what is played, for a page that shows the two voices.

`VoiceConnection`, `Capture` and `Player` are exported for a page that wants only some of the parts, and [src/protocol.ts](src/protocol.ts) types every event.

## Development

```sh
npm install
npm test
npm run typecheck
TINFOIL_API_KEY=... npm run dev
```

`npm run dev` serves the demo in [demo](demo). The page verifies Tinfoil's enclave against the registry project `tinfoil/voice-harness` and talks to it through the development server, which adds the API key so that the page never holds it and relays sealed messages only. `VITE_VOICE_ENCLAVE` names another enclave, verified against `VITE_VOICE_PROJECT`, `VITE_VOICE_REPO` or the configuration in `VITE_VOICE_CONFIG`. For a harness on the same machine, which no attestation endorses, set `VOICE_HARNESS_PUBLIC_KEY` to its `public_key.pem`, and `VOICE_HARNESS_URL` if it does not listen on `127.0.0.1:8443`.

## Reporting Vulnerabilities

Please report security vulnerabilities by either:

- Emailing [security@tinfoil.sh](mailto:security@tinfoil.sh)
- Opening an issue on GitHub on this repository

We aim to respond to (legitimate) security reports within 24 hours.
