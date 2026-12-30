# Voice Harness

The voice harness is an enclave that runs a spoken conversation for any front end. A client streams its microphone and plays what comes back. The harness finds the caller's turns in the audio, transcribes them, decides whether and when to answer, asks the language model, has the reply spoken sentence by sentence, stops it when the caller interrupts, and keeps the conversation as the caller actually heard it. It reaches the model services through Tinfoil's attested inference router with the caller's own credential.

The page, the microphone and playback stay with the client; [client](client) holds a browser library for them and a demo page. What a caller says and hears is plaintext only in the client and in enclaves. The harness logs no speech, text or credential, writes nothing to disk, and holds a conversation in memory only until its session ends.

## API

A client opens the WebSocket at `/v1/voice/realtime` with the subprotocol `tinfoil-noise-v1` and runs a Noise handshake (`Noise_NK_25519_ChaChaPoly_BLAKE2s`, prologue `tinfoil realtime session v1`) against the X25519 key that the enclave's attestation endorses under the id `voice-session`. Every later message is binary and sealed in that channel: a flag byte (`0` more, `1` last) followed by a piece of one JSON event. Both ends pad an event with spaces to a multiple of 256 bytes before they seal it, so that the size of a message does not give away the length of a word; when messages are sent, and how many, stays visible to whatever carries them. The harness pads the requests it makes to the model services in the same way; the size of what they answer is theirs.

The events are named and shaped after [OpenAI's Realtime API](https://platform.openai.com/docs/api-reference/realtime) where the two do the same thing, so that a client written for one reads naturally for the other. It is not that API: [the differences](#differences-from-the-realtime-api) are listed below, and [internal/voice/protocol.go](internal/voice/protocol.go) defines every event and setting.

The first event is `session.update` with the session's settings and a `credential`, a Tinfoil API key or access token; the harness answers `session.created`, which also carries `protocol_revision`, a number raised with each change to what the two say to each other, so that a client knows what the harness it reached can do. A later `session.update` with a `credential` replaces it, which is how a client keeps a short-lived token fresh. A session ends when a model service refuses its credential, or when none has taken it within 15 s. It also ends after 30 minutes without speech, a reply, or an event from the client other than audio, and after 12 hours; the last event then is an `error` with the code `session_ended`. A site that relays the WebSocket may put the credential in the `Authorization` header of the upgrade request instead; the relay then sees that credential and, of the session, only the sizes and timing of its sealed messages.

Audio is mono 16-bit PCM in base64, 16 kHz from the client and 24 kHz to it. A session may be 30 s of audio ahead of the clock, as when its client sends a recording; beyond that its events are taken up at twice the speed at which a microphone sends audio. The client sends all of its microphone's audio, speech or not, as it is captured:

| Client event | |
|---|---|
| `session.update` | Changes the settings it names; a reply under way keeps the ones it started with |
| `input_audio_buffer.append` | Audio of the microphone |
| `input_audio_buffer.commit` | Ends the caller's turn, when `turn_detection` is `null` |
| `input_audio_buffer.clear` | Drops the speech under way |
| `conversation.item.create` | A typed turn, the output of a function call, or an item of an earlier conversation to go on from |
| `conversation.item.delete` | Removes an item from the conversation |
| `response.create` | Asks for a reply to the conversation so far; its `response` may name settings for that reply alone |
| `response.cancel` | Stops the reply under way |
| `playback.started`, `.stopped`, `.cleared` | The client's player began a reply, played all of it, or stopped it where the harness asked (`audio_end_ms`: how much of it was played) |

| Server event | |
|---|---|
| `session.created`, `session.updated` | The session's settings |
| `input_audio_buffer.speech_started`, `.speech_stopped` | Someone is talking; `audio_start_ms` and `audio_end_ms` are places in the audio the client sent |
| `input_audio_buffer.committed` | A turn ended |
| `conversation.item.input_audio_transcription.delta`, `.completed`, `.failed` | The words of a turn as they are recognized, then all of them; an empty transcript means nothing was said |
| `conversation.item.input_audio_transcription.segment` | With `audio.input.diarization`, a part of a turn that one speaker said (`text`, `speaker`, and its `start` and `end` in the audio the client sent, in seconds), before the turn's `completed` |
| `conversation.item.done`, `conversation.item.deleted` | An item joined or left the conversation |
| `response.created` | A reply is on its way |
| `response.output_audio_transcript.delta`, `response.output_audio.delta`, `response.output_audio.done` | The reply's words and audio |
| `response.output_audio_sentence.done` | A sentence of the reply (`text`) and where its audio is in the reply's audio (`audio_start_ms`, `audio_end_ms`), for a client that shows the words as they are spoken |
| `response.output_text.delta`, `.done` | The words of a reply that is text only, then all of them |
| `response.reasoning_text.delta` | The model's thinking, which is not spoken or kept |
| `response.function_call_arguments.done` | The model calls one of the client's functions; the client answers with a `function_call_output` item and the reply goes on |
| `response.done` | The reply ended; its `output` holds the items as the caller heard them |
| `response.skipped` | A turn gets no reply, and why |
| `playback.clear` | Stop playing the reply now and answer `playback.cleared` |
| `playback.duck`, `.restore` | Play the reply lower while the words said over it are awaited, then at its own volume again |
| `service.status` | The recognizer or the diarizer is connecting, ready or failing |
| `error` | An event was refused or a service failed; the code `session_ended` comes last |

### Settings

| Setting | Default | |
|---|---|---|
| `instructions` | a short spoken-assistant prompt | The system prompt |
| `model` | `deepseek-v4-1-flash` | The language model: any chat model of the router |
| `reasoning.effort` | `none` | How much the model thinks before it answers. It is sent the way the router's list of models says the model takes it: an effort the model names as it is, `low`, `medium` or `high` otherwise as the model's own word for it, and `none` as the model's switch for thinking off where it has one (a model without one thinks anyway). A model the list says nothing of is sent it as `reasoning_effort`, as given: `gpt-oss-120b` refuses `none`. So is every model until the worker has the list, which it asks for as it starts: a reply that comes before the list is sent it as `reasoning_effort`. Empty leaves it to the model |
| `tools` | none | Functions the model may call: `{type: "function", name, description, parameters}`. The client runs them |
| `output_modalities` | `["audio"]` | What a reply is made of: `["audio"]` is speech with its transcript, `["text"]` text with no audio |
| `max_output_tokens` | `1024` | The most tokens a reply may have, from 1 to 4096; a reply that reaches it ends there, `incomplete`. A model that thinks has an allowance for it on top |
| `include` | `[]` | What a session is told on top: `response.judgment`, what the decision model found about the turn a reply answers, and `response.metrics`, what was heard of a reply and how long its steps took. They are for someone who studies a conversation and change more freely than the rest |
| `metadata` | none | An object that the harness hands, as it is, to the service that writes the replies when the enclave has one of its own (see [Deployment](#deployment)): what that service needs to know of the conversation. No model service of the router gets it. At most 16 KiB; `{}` clears it |
| `audio.input.transcription.model` | `voxtral-mini-4b-realtime` | The recognizer |
| `audio.input.turn_detection` | `{type: "semantic_vad", eagerness: "auto"}` | How a turn's end is found, see below |
| `audio.input.gain_control` | `null` | `{type: "auto"}` raises the audio of a quiet microphone before anything hears it: one gain for the session, of at most 24 dB, found from how loud the sound in the audio is. For a microphone far from the people who speak, or a client that sends audio without a gain control of its own |
| `audio.input.diarization` | `null` | `{}`, or `{model}` to name another diarization model of the router, tells the people who speak apart by voice: a spoken turn comes in the parts that one speaker said each, labelled "Speaker 1", "Speaker 2" in the order they were first heard, and the model reads a line for each |
| `audio.output.model`, `.voice`, `.speed` | `qwen3-tts`, its first voice, `1` | The voice and how fast it speaks |
| `assistant_name` | `Tinfoil` | What people call the assistant |
| `respond` | `always` | Which spoken turns are answered: `always`, `when_addressed` (only turns meant for the assistant, for several people in a room), `on_request` (only on `response.create`), or `auto` (`always` until the session has heard two people, then `when_addressed`) |
| `interruptions` | `any_speech` | What stops a reply that is being played: `any_sound` is any sound the detector takes for a voice, `any_speech` any recognized word, `intentional` only words meant for the assistant, and `off` nothing, the microphone being ignored until the reply ends (for speakers without echo cancellation) |

A setting the harness does not have is refused with `invalid_settings`.

**Turn detection.** The harness runs a speech detector over the audio. With `semantic_vad`, a turn ends after a short silence (640 ms; 480 ms with `eagerness: "high"`, 960 ms with `"low"`), and a decision model then reads its words: a turn that does not sound finished is given until 1.5 s of silence (1 s, 6 s) to go on before it is answered. The reply is already being written meanwhile, so the wait for the verdict costs nothing when the turn was finished. `eagerness: "low"` is for someone who thinks aloud, as in a journal: the decision model also judges whether the speaker is waiting for a reply (a question, a request, a hand-over such as "what do you think", a short answer to the assistant's question), and a finished sentence that is none of these is given 3 s of silence before it is answered. An application can word that question itself, with what it knows of its users, in `turn_detection.question`: the decision model reads the last lines of the conversation with the latest marked `>>>`, and answers yes when a reply should come at once. With `eagerness: "low"`, `max_hold_ms` and `max_pause_ms` let the decision model's certainty stretch these waits: the surer it is that a turn breaks off, the closer its 6 s grows to `max_hold_ms` (at most 30 s), and the surer it is that the speaker of a finished turn will go on, the closer its 3 s grows to `max_pause_ms` (at most `max_hold_ms`); a reply's `judgment.wait_ms` says how long it waited. Speech in that time still ends the reply. With `server_vad` silence alone decides (`threshold`, `prefix_padding_ms`, `silence_duration_ms`). With `null` the client ends each turn.

**Text replies.** With `output_modalities: ["text"]` nothing is spoken: the reply's words come as `response.output_text.delta` and it is done once the model is. It is kept in the conversation as far as it was sent, and a caller who talks while it is written stops it.

**Answering.** With `respond: "when_addressed"` the decision model also judges whether a spoken turn is meant for the assistant: it is named, the turn follows up on its answer, or the request is one for an assistant. A turn that is not gets `response.skipped` and stays in the conversation as speech the assistant heard. Typed turns are always answered. With `respond: "auto"` and `audio.input.diarization`, the session answers every turn while one person speaks and makes that change by itself for the rest of the session once two speakers have each said four words in a row, beginning with the turn in which the second one did.

**Interruptions.** A reply that is not audible yet is dropped as soon as the caller goes on talking. Once it is audible, `interruptions` decides. With `any_sound` it stops after 280 ms of what the detector takes for a voice, a cough or a noise included. Otherwise the words decide, and they come from the recognizer about a second behind the voice: the harness asks the client to play the reply lower (`playback.duck`) until then. With `any_speech` the first recognized word stops the reply, and a sound without words brings it back (`playback.restore`). With `intentional` the decision model reads the words as they come: a word of agreement or a remark to someone else brings the reply back and is kept in the conversation (`response.skipped` with `not_an_interruption`). Speech that gets no word within 3 s stops the reply.

If a turn holds three or more consecutive words from the reply played since the turn's speech began, at its start or after at most two other words, the harness treats them as echo, and likewise each later stretch that goes on in the reply after at most two other words. A word counts as the reply's when it is the same, differs by one letter in a word of five letters or more, or, for the turn's first word, lacks its beginning with three letters or more left. The harness excludes echo from the caller's transcript and the interruption judgment; the other words stay the caller's. A turn whose speech begins within a second after a reply stopped playing is checked against that reply's last words in the same way. A turn containing only echo ends with an empty transcript and creates no conversation item or reply. With `intentional` interruptions, words without a verdict stop the reply unless each of them is a word the reply said since the turn's speech began.

**Speakers.** With `audio.input.diarization` the session's audio also goes to the router's diarization service, with the caller's credential like every other request. A turn's words are told apart one by one, so that two people who speak without a pause between them are not one speaker: each run of words by one speaker comes as a `segment` event, and the turn's item keeps them as the `segments` of its content part. A client that knows who the speakers are may give its own labels in the items it supplies: the model reads "Ada: …" where the label is a name. The recognizer gives no times. A word is placed by when the recognizer sent it, and takes the speaker the diarizer heard there; a sentence in which one speaker has most of the words goes to that speaker whole. A segment's `start` and `end` are therefore estimates, and a word at a change of speaker can go to the wrong side of it.

### Differences from the Realtime API

- The transport is a Noise channel to an attested key, not TLS to a provider, and the credential travels inside it.
- A reply is audio with a transcript or text alone; there are no images. `response.create` takes `instructions`, `model`, `reasoning`, `tools`, `output_modalities`, `max_output_tokens`, `metadata` and `audio.output` for its reply, and has no `conversation` or `input`: every reply answers the conversation and joins it.
- `max_output_tokens` is a number; there is no `inf`.
- `turn_detection` has no `create_response` and `interrupt_response`: `respond` and `interruptions` say the same and more.
- Not in the Realtime API: the settings `assistant_name`, `respond` and `interruptions`; `audio.input.gain_control` and `audio.input.diarization`; `question`, `max_hold_ms` and `max_pause_ms` in `turn_detection`; `segments` on a spoken turn's content part; `protocol_revision`; the events `response.skipped`, `response.output_audio_sentence.done`, `service.status` and all of `playback`; and what `include` adds to a response, `judgment` and `metrics`.
- `include` takes the two values above, and not the Realtime API's.
- Playback is the client's, and the events about it have names of their own: the client reports `playback.started`, `.stopped` and `.cleared`, and the harness asks it to stop with `playback.clear`. The Realtime API's `output_audio_buffer` events go the other way and are not used. An interrupted reply's item ends where playback stopped, without a `conversation.item.truncate` from the client.
- Items have one content part. `conversation.item.create` takes user and assistant messages and function calls with their outputs, and adds them at the end.

## Isolation

The process that holds the callers' connections relays sealed messages and cannot open them. Each caller is served by a process of its own, which ends the channel, holds that caller's credential and conversation, and exits with the session. Before a worker reads anything from a caller it gives up the file system, TCP connections to any port but 443 and those of the enclave's own services, new processes, and the means to inspect or disturb another process ([internal/confine](internal/confine)). It keeps UDP, which name resolution needs: which hosts a worker reaches is the enclave's egress rule to decide, not the worker's confinement. All workers share the container's memory and its limit on threads.

## Development

```sh
GOWORK=off go test -race ./...
GOWORK=off go vet ./...
openssl genpkey -algorithm X25519 -out key.pem
GOWORK=off go run . -addr 127.0.0.1:8443 -key key.pem
```

A harness outside an enclave has no attestation: its client is given the public half of `key.pem` directly.

## Deployment

[tinfoil-config.json](tinfoil-config.json) is the measured configuration, in the canonical form that a client verifies the enclave against. A version tag builds the image, and the configuration is pinned to that image's digest. `TINFOIL_ROUTER_ENCLAVE` names the inference router, which every worker attests before it serves a caller and which is the only host the enclave may reach; a worker also reads the router's list of models, without the caller's credential, for how each model takes a reasoning effort, and reads it again after ten minutes; `VOICE_MAX_SESSIONS` bounds the sessions served at once (384 by default). `VOICE_RESPONDER_URL` names a chat completions service that the same enclave runs beside the harness, an agent for instance, to write the replies in place of the router's language model: a worker sends it what it would send that model, with the reasoning effort as `reasoning_effort`, the caller's credential and the session's `metadata`, and speaks the stream it answers with. Where the session tells speakers apart, each message of the user it is sent also holds as `spoken` the parts that one speaker said each, `{"speaker", "name", "text"}`: the number of a speaker the diarizer told apart, or the name a client gave one. A sentence that the turn's segments split between two speakers is one part there, of the speaker who said most of its words. It is also told, as `audio.output`, the voice the reply is spoken with, and it may change that voice: an event `{"audio": {"output": {…}}}` in its stream sets the `model`, `voice` or `speed` it names, as a `session.update` does. The sentences the reply finishes after the event are spoken with the new voice. Once the reply has ended, the replies after it are too, and the client is told with `session.updated`, unless nobody heard anything of the reply or the client set a voice meanwhile. The recognizer, the decision model, the diarizer and the voice stay the router's. `VOICE_SESSION_DEFAULTS` holds settings that every session of the deployment starts with in place of the defaults they name, as the `session` object of a `session.update` (`{"interruptions": "intentional", "respond": "auto"}` for instance); a client's own settings still replace them, and a deployment whose settings a `session.update` would refuse does not start. `VOICE_CREDENTIAL_URL` names a service of the same enclave that a worker trades each caller's credential at, for an enclave whose callers hold a credential of its own making and not one the model services take: the worker posts it the caller's credential as `Authorization` and is answered `{"authorization", "headers", "expires_in"}`, the `Authorization` header and the `X-` headers the model services are then shown and the seconds they are good for. It trades as a session starts and again when half of them have passed, whether or not the caller says anything, and when a model service refuses what was traded a while ago; a service that answers 401 or 403 ends the session. The enclave's own services are always shown the caller's own credential. Both services are reached without an attestation of their own, so name only what this configuration starts. A session takes about nine threads, which `pids_limit` must leave room for: the front does not survive running out of them. `VOICE_WORKER_IDS=unique` runs every worker under a user id of its own, so that the kernel as well keeps a worker from the other workers and from the process that holds the connections ([internal/spawn](internal/spawn)); the container then starts as root (`user` `0:0`) with `cap_add` of `SETUID`, `SETGID` and `KILL`, and only the process that starts workers keeps them.

Each release's configuration is published in the Tinfoil registry as `tinfoil/voice-harness`. An enclave launched from it needs to reach the inference router only:

```sh
tinfoil container create voice --project tinfoil/voice-harness --revision v0.0.11 \
  --egress restricted --allow <address of inference.tinfoil.sh>/32/tcp:443=inference.tinfoil.sh
tinfoil attestation verify -e <the enclave's domain> --project tinfoil/voice-harness
```

## License

The service is licensed under [AGPL-3.0](LICENSE). The client in `client/` is licensed under [Apache-2.0](client/LICENSE).

## Reporting Vulnerabilities

Please report security vulnerabilities by either:

- Emailing [security@tinfoil.sh](mailto:security@tinfoil.sh)
- Opening an issue on GitHub on this repository

We aim to respond to (legitimate) security reports within 24 hours.
