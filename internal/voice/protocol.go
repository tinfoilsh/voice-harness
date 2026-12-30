// Package voice runs a spoken conversation: it finds the caller's turns in
// the audio a client streams, sends their speech to the recognizer, the words
// to the language model and the reply to the voice, and keeps the conversation
// as the caller heard it. Nothing a caller says or hears is logged or stored;
// a conversation lives in memory until its session ends.
//
// A client and a session exchange events named and shaped after OpenAI's
// Realtime API where the two do the same thing.
package voice

import "encoding/json"

const (
	// InputSampleRate is the rate of the mono 16-bit PCM a client sends.
	InputSampleRate = 16000
	// OutputSampleRate is the rate of the mono 16-bit PCM a client plays.
	OutputSampleRate = 24000
	// FormatPCM is the one audio format, in both directions.
	FormatPCM = "audio/pcm"
)

// Events a client sends.
// ProtocolRevision counts the changes to what clients and the harness say to
// each other: it is raised with each of them.
const ProtocolRevision = 3

const (
	ClientSessionUpdate = "session.update"
	// Audio of the microphone, all of it: the session finds the speech.
	ClientAudioAppend = "input_audio_buffer.append"
	// With turn detection off, commit ends the caller's turn and clear drops
	// it. With it on, clear drops the speech under way.
	ClientAudioCommit = "input_audio_buffer.commit"
	ClientAudioClear  = "input_audio_buffer.clear"
	// An item is a typed turn, the result of a function call, or an entry of
	// an earlier conversation to continue.
	ClientItemCreate     = "conversation.item.create"
	ClientItemDelete     = "conversation.item.delete"
	ClientResponseCreate = "response.create"
	ClientResponseCancel = "response.cancel"
	// The client's player reports where a reply's audio is: its first sample
	// was played, all of it was, or it was stopped where the session asked.
	ClientPlaybackStarted = "playback.started"
	ClientPlaybackStopped = "playback.stopped"
	ClientPlaybackCleared = "playback.cleared"
)

// Events a session sends.
const (
	ServerSessionCreated      = "session.created"
	ServerSessionUpdated      = "session.updated"
	ServerSpeechStarted       = "input_audio_buffer.speech_started"
	ServerSpeechStopped       = "input_audio_buffer.speech_stopped"
	ServerAudioCommitted      = "input_audio_buffer.committed"
	ServerTranscriptDelta     = "conversation.item.input_audio_transcription.delta"
	ServerTranscriptSegment   = "conversation.item.input_audio_transcription.segment"
	ServerTranscriptCompleted = "conversation.item.input_audio_transcription.completed"
	ServerTranscriptFailed    = "conversation.item.input_audio_transcription.failed"
	// An item is done once it is part of the conversation, as it was heard.
	ServerItemDone        = "conversation.item.done"
	ServerItemDeleted     = "conversation.item.deleted"
	ServerResponseCreated = "response.created"
	ServerReasoningDelta  = "response.reasoning_text.delta"
	ServerOutputItemAdded = "response.output_item.added"
	ServerTextDelta       = "response.output_audio_transcript.delta"
	ServerAudioDelta      = "response.output_audio.delta"
	ServerAudioDone       = "response.output_audio.done"
	ServerWrittenDelta    = "response.output_text.delta"
	ServerWrittenDone     = "response.output_text.done"
	ServerFunctionCall    = "response.function_call_arguments.done"
	ServerResponseDone    = "response.done"
	ServerError           = "error"
	// Events the Realtime API does not have. A turn that gets no reply is
	// skipped; clear asks the client's player to stop; duck asks it to play
	// a reply lower while the words said over it are awaited, and restore to
	// bring it back; a service's status is the state of its connection; a
	// sentence of a reply comes with where its audio is in the reply's
	// audio, so that a client can show the words as they are spoken; a turn
	// is overheard once the session takes it as not said to the assistant,
	// which it tells as soon as it does, before the turn's reply is skipped.
	ServerResponseSkipped = "response.skipped"
	ServerItemOverheard   = "conversation.item.overheard"
	ServerSentenceDone    = "response.output_audio_sentence.done"
	ServerPlaybackClear   = "playback.clear"
	ServerPlaybackDuck    = "playback.duck"
	ServerPlaybackRestore = "playback.restore"
	ServerServiceStatus   = "service.status"
)

// What a reply is made of: audio with its transcript, or text alone.
const (
	ModalityAudio = "audio"
	ModalityText  = "text"
)

// What a session may ask to be told on top of a reply: what the decision
// model found about the turn it answers, and what was heard of it and how
// long its steps took. They are for someone who studies a conversation, and
// change more freely than the rest.
const (
	IncludeJudgment = "response.judgment"
	IncludeMetrics  = "response.metrics"
)

// When the assistant answers a spoken turn. RespondAuto answers each one
// until a session that tells speakers apart has heard two people, and from
// then on as RespondWhenAddressed does.
const (
	RespondAlways        = "always"
	RespondWhenAddressed = "when_addressed"
	RespondOnRequest     = "on_request"
	RespondAuto          = "auto"
)

// What stops a reply that is being played.
const (
	InterruptionsAnySound    = "any_sound"
	InterruptionsAnySpeech   = "any_speech"
	InterruptionsIntentional = "intentional"
	InterruptionsOff         = "off"
)

// How the end of a turn is found.
const (
	TurnSemantic = "semantic_vad"
	TurnSilence  = "server_vad"

	EagernessLow    = "low"
	EagernessMedium = "medium"
	EagernessHigh   = "high"
	EagernessAuto   = "auto"
)

// Kinds of item and of their content.
const (
	ItemMessage      = "message"
	ItemFunctionCall = "function_call"
	ItemFunctionOut  = "function_call_output"

	RoleUser      = "user"
	RoleAssistant = "assistant"

	ContentInputText   = "input_text"
	ContentInputAudio  = "input_audio"
	ContentOutputText  = "output_text"
	ContentOutputAudio = "output_audio"

	ItemCompleted  = "completed"
	ItemIncomplete = "incomplete"
)

// How a reply ended.
const (
	StatusInProgress = "in_progress"
	StatusCompleted  = "completed"
	StatusCancelled  = "cancelled"
	StatusFailed     = "failed"
	StatusIncomplete = "incomplete"

	// Why a reply was cancelled or is incomplete.
	ReasonTurnDetected    = "turn_detected"
	ReasonClientCancelled = "client_cancelled"
	ReasonMaxOutputTokens = "max_output_tokens"
)

// Why a turn got no reply.
const (
	SkippedNotAddressed    = "not_addressed"
	SkippedTurnContinued   = "turn_continued"
	SkippedNotInterruption = "not_an_interruption"
)

// Kinds and codes of error.
const (
	ErrorInvalidRequest = "invalid_request_error"
	ErrorServer         = "server_error"

	CodeInvalidEvent    = "invalid_event"
	CodeInvalidSettings = "invalid_settings"
	CodeTranscription   = "transcription_failed"
	CodeResponse        = "response_failed"
	// CodeSessionEnded comes last: the session is over.
	CodeSessionEnded = "session_ended"
)

// Services whose status a session reports.
const (
	ServiceTranscription = "transcription"
	ServiceDiarization   = "diarization"
)

// Message is one entry of a conversation as the language model reads it, in
// the chat completions format. Spoken is what a session that tells speakers
// apart heard of a user's message, part by part: it is for an enclave whose
// own service writes the replies, and no language model is sent it.
type Message struct {
	Role       string       `json:"role"`
	Content    *string      `json:"content"`
	ToolCalls  []ToolCall   `json:"tool_calls,omitempty"`
	ToolCallID string       `json:"tool_call_id,omitempty"`
	Spoken     []SpokenPart `json:"spoken,omitempty"`
}

// SpokenPart is words of a spoken message that one speaker said. Speaker is
// the speaker's number, from 1 in the order the diarizer first heard the
// voices, and Name the name of a speaker a client named instead. A part of a
// speaker nobody could tell has neither. Overheard is set for words the
// session took as not said to the assistant.
type SpokenPart struct {
	Speaker   int    `json:"speaker,omitempty"`
	Name      string `json:"name,omitempty"`
	Text      string `json:"text"`
	Overheard bool   `json:"overheard,omitempty"`
}

type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Settings are what a client chooses for its session. A reply uses the
// settings in place when it starts.
type Settings struct {
	Type         string `json:"type"`
	Instructions string `json:"instructions"`
	// Model answers; Reasoning.Effort is sent to it as given, and left out
	// when empty.
	Model     string    `json:"model"`
	Reasoning Reasoning `json:"reasoning"`
	// Tools are functions the client runs: it returns each call's result.
	Tools []Tool `json:"tools"`
	Audio Audio  `json:"audio"`
	// OutputModalities holds ModalityAudio, or ModalityText for replies that
	// are text with no audio.
	OutputModalities []string `json:"output_modalities"`
	// MaxOutputTokens bounds a reply's tokens. A model that thinks has an
	// allowance for it on top.
	MaxOutputTokens int `json:"max_output_tokens"`
	// Include names what the session is told on top: IncludeJudgment,
	// IncludeMetrics. The Realtime API has the setting, with values of its
	// own.
	Include []string `json:"include"`
	// Metadata is an object the harness hands, as it is, to the service
	// that writes the replies when the enclave has one of its own: what
	// that service needs to know of the conversation. It goes to no model
	// service of the router.
	Metadata json.RawMessage `json:"metadata,omitempty"`

	// The settings below are not in the Realtime API.

	// AssistantName is what people call the assistant.
	AssistantName string `json:"assistant_name"`
	// Respond is when a spoken turn is answered: always, only when it is
	// meant for the assistant, or only on a response.create.
	Respond string `json:"respond"`
	// Interruptions is what stops a reply that is being played: any sound
	// the detector takes for a voice, any words, only words meant for the
	// assistant, or nothing, the microphone being ignored until the reply
	// ends.
	Interruptions string `json:"interruptions"`
}

type Reasoning struct {
	Effort string `json:"effort"`
}

// Tool is a function definition: a name, what it does, and the JSON Schema of
// its arguments.
type Tool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type Audio struct {
	Input  AudioInput  `json:"input"`
	Output AudioOutput `json:"output"`
}

type AudioInput struct {
	Format        Format        `json:"format"`
	Transcription Transcription `json:"transcription"`
	// TurnDetection is how the session finds the caller's turns in the
	// audio. Without it the client ends each turn with a commit.
	TurnDetection *TurnDetection `json:"turn_detection"`
	// GainControl, when set, raises the audio of a quiet microphone before
	// anything else hears it. Not in the Realtime API.
	GainControl *GainControl `json:"gain_control"`
	// Diarization, when set, tells the people who speak apart by their
	// voices: a spoken turn comes in the parts that one speaker said each.
	// Not in the Realtime API.
	Diarization *Diarization `json:"diarization"`
}

// Diarization names the model that tells speakers apart.
type Diarization struct {
	Model string `json:"model"`
}

// GainControl is how quiet audio is raised: its Type is GainAuto.
type GainControl struct {
	Type string `json:"type"`
}

type Format struct {
	Type string `json:"type"`
	Rate int    `json:"rate"`
}

// Transcription names the realtime recognizer.
type Transcription struct {
	Model string `json:"model"`
}

// TurnDetection ends a turn on silence. With the type semantic_vad a turn
// whose words do not sound finished is given longer to go on, and Eagerness
// is how soon the assistant answers. With server_vad silence alone decides:
// Threshold is the speech probability that counts as speech, PrefixPaddingMS
// the audio kept from before it, SilenceDurationMS the silence that ends a
// turn.
type TurnDetection struct {
	Type      string `json:"type"`
	Eagerness string `json:"eagerness,omitempty"`
	// Question, with the low eagerness, is the application's own wording of
	// what the decision model is asked about a finished turn: yes, and the
	// reply comes at once; no, and the speaker is given time to go on. Not
	// in the Realtime API.
	Question string `json:"question,omitempty"`
	// MaxHoldMS and MaxPauseMS, with the low eagerness, let the decision
	// model's certainty stretch the waits: a turn that does not sound
	// finished is given up to MaxHoldMS of silence to go on, and a finished
	// one whose speaker is not waiting for a reply up to MaxPauseMS, the
	// longer the surer the model is. Not in the Realtime API.
	MaxHoldMS         int     `json:"max_hold_ms,omitempty"`
	MaxPauseMS        int     `json:"max_pause_ms,omitempty"`
	Threshold         float64 `json:"threshold,omitempty"`
	PrefixPaddingMS   int     `json:"prefix_padding_ms,omitempty"`
	SilenceDurationMS int     `json:"silence_duration_ms,omitempty"`
}

// AudioOutput is the voice: the speech model, one of its voices, and the
// playback speed.
type AudioOutput struct {
	Format Format  `json:"format"`
	Model  string  `json:"model"`
	Voice  string  `json:"voice"`
	Speed  float64 `json:"speed"`
}

// SettingsUpdate changes the settings it names.
type SettingsUpdate struct {
	Type             *string          `json:"type"`
	Instructions     *string          `json:"instructions"`
	Model            *string          `json:"model"`
	Reasoning        *ReasoningUpdate `json:"reasoning"`
	Tools            *[]Tool          `json:"tools"`
	OutputModalities *[]string        `json:"output_modalities"`
	MaxOutputTokens  *int             `json:"max_output_tokens"`
	Include          *[]string        `json:"include"`
	Metadata         json.RawMessage  `json:"metadata"`
	Audio            *AudioUpdate     `json:"audio"`
	AssistantName    *string          `json:"assistant_name"`
	Respond          *string          `json:"respond"`
	Interruptions    *string          `json:"interruptions"`
}

type ReasoningUpdate struct {
	Effort *string `json:"effort"`
}

type AudioUpdate struct {
	Input  *AudioInputUpdate  `json:"input"`
	Output *AudioOutputUpdate `json:"output"`
}

type AudioInputUpdate struct {
	Format        *Format              `json:"format"`
	Transcription *TranscriptionUpdate `json:"transcription"`
	// TurnDetection replaces the whole setting; null switches turn detection
	// off.
	TurnDetection json.RawMessage `json:"turn_detection"`
	// GainControl replaces the whole setting; null switches it off.
	GainControl json.RawMessage `json:"gain_control"`
	// Diarization replaces the whole setting; null switches it off.
	Diarization json.RawMessage `json:"diarization"`
}

type TranscriptionUpdate struct {
	Model *string `json:"model"`
}

type AudioOutputUpdate struct {
	Format *Format  `json:"format"`
	Model  *string  `json:"model"`
	Voice  *string  `json:"voice"`
	Speed  *float64 `json:"speed"`
}

// ResponseUpdate is the settings a response.create changes for its reply
// alone.
type ResponseUpdate struct {
	Instructions     *string              `json:"instructions"`
	Model            *string              `json:"model"`
	Reasoning        *ReasoningUpdate     `json:"reasoning"`
	Tools            *[]Tool              `json:"tools"`
	OutputModalities *[]string            `json:"output_modalities"`
	MaxOutputTokens  *int                 `json:"max_output_tokens"`
	Metadata         json.RawMessage      `json:"metadata"`
	Audio            *ResponseAudioUpdate `json:"audio"`
}

type ResponseAudioUpdate struct {
	Output *AudioOutputUpdate `json:"output"`
}

// Item is one entry of a conversation: something a person or the assistant
// said, a function the assistant called, or what the function returned.
type Item struct {
	ID      string    `json:"id,omitempty"`
	Type    string    `json:"type"`
	Role    string    `json:"role,omitempty"`
	Status  string    `json:"status,omitempty"`
	Content []Content `json:"content,omitempty"`
	// A function call and its output share CallID.
	CallID    string  `json:"call_id,omitempty"`
	Name      string  `json:"name,omitempty"`
	Arguments string  `json:"arguments,omitempty"`
	Output    *string `json:"output,omitempty"`
	// overheard is set once the session has taken a spoken turn as not said
	// to the assistant.
	overheard bool
}

// Segment is a part of a spoken turn that one speaker said: where two people
// alternate it may be a single word. Speaker is the speaker's label, which
// the language model reads before the words: "Speaker 1" for the first voice
// the diarizer heard, a name when a client that knows it supplies the item,
// and empty when the speaker is not known. Start and End are where the part
// is in the audio the client has sent, in seconds; the recognizer gives no
// times, so they are estimates.
type Segment struct {
	Speaker string  `json:"speaker,omitempty"`
	Text    string  `json:"text"`
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
}

// Content is the words of a message: Text when they were typed or written,
// Transcript when they were spoken.
type Content struct {
	Type       string `json:"type"`
	Text       string `json:"text,omitempty"`
	Transcript string `json:"transcript,omitempty"`
	// Segments is a spoken turn's transcript as the parts that one speaker
	// said each, when its speakers were told apart. Not in the Realtime API.
	Segments []Segment `json:"segments,omitempty"`
}

// ClientEvent is one message from a client.
type ClientEvent struct {
	Type string `json:"type"`
	// EventID, when the client sets it, comes back with an error the event
	// caused.
	EventID string `json:"event_id,omitempty"`
	// session.update: the settings to change, as a SettingsUpdate.
	Session json.RawMessage `json:"session,omitempty"`
	// input_audio_buffer.append: InputSampleRate PCM.
	Audio []byte `json:"audio,omitempty"`
	// conversation.item.create and conversation.item.delete.
	Item   *Item  `json:"item,omitempty"`
	ItemID string `json:"item_id,omitempty"`
	// response.create: the settings of this reply alone, as a ResponseUpdate.
	Response json.RawMessage `json:"response,omitempty"`
	// The playback events name a reply and, once its audio is played or
	// stopped, how much of it the caller heard.
	ResponseID string `json:"response_id,omitempty"`
	AudioEndMS *int   `json:"audio_end_ms,omitempty"`
}

// ServerEvent is one message to a client. Each type sets the fields it needs.
type ServerEvent struct {
	Type string `json:"type"`
	// session.created: ProtocolRevision, so that a client knows what the
	// harness it reached can do.
	ProtocolRevision int       `json:"protocol_revision,omitempty"`
	Session          *Settings `json:"session,omitempty"`
	ItemID           string    `json:"item_id,omitempty"`
	Item             *Item     `json:"item,omitempty"`
	ResponseID       string    `json:"response_id,omitempty"`
	Response         *Response `json:"response,omitempty"`
	// Delta is new words, or OutputSampleRate PCM in base64.
	Delta      string `json:"delta,omitempty"`
	Transcript string `json:"transcript,omitempty"`
	// response.output_text.done: all the words of a text reply's item.
	// response.output_audio_sentence.done: the words of the sentence, as
	// they are in the item's transcript.
	Text string `json:"text,omitempty"`
	// conversation.item.input_audio_transcription.segment: a part of a
	// spoken turn that one speaker said, with Text. ID names it,
	// ContentIndex is the content part of the item it belongs to, and Start
	// and End are where it is in the audio the client has sent, in seconds.
	ID           string   `json:"id,omitempty"`
	ContentIndex *int     `json:"content_index,omitempty"`
	Speaker      string   `json:"speaker,omitempty"`
	Start        *float64 `json:"start,omitempty"`
	End          *float64 `json:"end,omitempty"`
	// Where speech started and stopped in the audio the client has sent, or
	// where a segment starts and ends in its reply's audio.
	AudioStartMS *int `json:"audio_start_ms,omitempty"`
	AudioEndMS   *int `json:"audio_end_ms,omitempty"`
	// response.function_call_arguments.done
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Error     *Error `json:"error,omitempty"`
	// service.status
	Service string `json:"service,omitempty"`
	State   string `json:"state,omitempty"`
	Message string `json:"message,omitempty"`
	// response.skipped: why, and what the decision model found when the
	// session's settings include that.
	Reason   string    `json:"reason,omitempty"`
	Judgment *Judgment `json:"judgment,omitempty"`
}

type Error struct {
	Type    string `json:"type"`
	Code    string `json:"code"`
	Message string `json:"message"`
	EventID string `json:"event_id,omitempty"`
}

// Response is a reply: its state when it is created, and when it is done
// what of it the caller heard.
type Response struct {
	ID            string         `json:"id"`
	Object        string         `json:"object"`
	Status        string         `json:"status"`
	StatusDetails *StatusDetails `json:"status_details,omitempty"`
	// Output holds the reply's items as the caller heard them.
	Output           []Item   `json:"output"`
	OutputModalities []string `json:"output_modalities"`
	// The fields below are not in the Realtime API, and come only when the
	// session's settings include them. Judgment is what the decision model
	// found about the turn the reply answers.
	Judgment *Judgment `json:"judgment,omitempty"`
	Metrics  *Metrics  `json:"metrics,omitempty"`
}

type StatusDetails struct {
	Type   string `json:"type"`
	Reason string `json:"reason,omitempty"`
	Error  *Error `json:"error,omitempty"`
}

// Judgment is what the decision model found about a turn, as far as each
// was asked: how likely the turn was meant for the assistant, how likely it
// was finished, how likely its speaker was waiting for a reply, and how
// likely it was meant to stop the reply it was said over. Held is set when
// the reply waited for the turn to go on, and WaitMS is how long it waited
// after the silence that ended the turn.
type Judgment struct {
	Addressed    *float64 `json:"addressed,omitempty"`
	Complete     *float64 `json:"complete,omitempty"`
	Invited      *float64 `json:"invited,omitempty"`
	Interruption *float64 `json:"interruption,omitempty"`
	Held         bool     `json:"held,omitempty"`
	WaitMS       int      `json:"wait_ms,omitempty"`
	Note         string   `json:"note,omitempty"`
}

// Metrics is what the caller heard of a reply and how long its steps took.
type Metrics struct {
	Reason        string `json:"reason"`
	TextGenerated string `json:"text_generated"`
	TextHeard     string `json:"text_heard"`
	HeardAll      bool   `json:"heard_all"`
	// HeardTextIsEstimate is set when a sentence was cut by its played
	// duration, which is not aligned to its words.
	HeardTextIsEstimate bool     `json:"heard_text_is_estimate"`
	PositionSource      string   `json:"position_source"`
	PlayedMS            int      `json:"played_ms"`
	AudioMS             int      `json:"audio_ms"`
	OnsetMS             *int     `json:"onset_ms"`
	ToolCalls           []string `json:"tool_calls"`
	ReasoningTokens     int      `json:"reasoning_tokens"`
	// TimingsMS are milliseconds from the reply's start to each step.
	TimingsMS map[string]float64 `json:"timings_ms"`
	Speech    []SpeechTiming     `json:"speech"`
}

// SpeechTiming is one sentence's synthesis.
type SpeechTiming struct {
	Characters    int     `json:"characters"`
	RequestMS     float64 `json:"request_ms"`
	FirstPacketMS float64 `json:"first_packet_ms"`
	DoneMS        float64 `json:"done_ms"`
	SourceSamples int     `json:"source_samples"`
	Samples       int     `json:"samples"`
}
