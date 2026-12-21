package voice

import (
	"context"
	"encoding/json"
)

// Upstream is the model services a session uses, reached with its caller's
// credential.
type Upstream interface {
	// Transcribe opens a recognizer that lasts until it is closed. It calls
	// partial with the words of the segment under way as they are
	// recognized, and state when its connection changes.
	Transcribe(ctx context.Context, model string, partial func(delta string), state func(state, detail string)) Transcriber
	// Chat streams one model turn.
	Chat(ctx context.Context, request ChatRequest, delta func(ChatDelta)) (ChatResult, error)
	// Speak streams a sentence as OutputSampleRate PCM.
	Speak(ctx context.Context, request SpeechRequest, audio func(pcm []byte)) error
	// Decide returns, for each yes-or-no question about a text, how likely
	// its answer is yes, under the question's name.
	Decide(ctx context.Context, request DecisionRequest) (map[string]float64, error)
	// Diarize opens a diarizer that lasts until it is closed. It calls state
	// when its connection changes.
	Diarize(ctx context.Context, model string, state func(state, detail string)) Diarizer
	// Warm gets the connection to the services ready when it has been idle
	// for long enough to be closed, so that a turn's requests find it open.
	Warm(ctx context.Context)
	// Keep holds the caller's place with the services until ctx ends, where
	// a service holds one only for as long as it is asked.
	Keep(ctx context.Context)
}

// Diarizer tells the speakers of a conversation apart, a stretch of speech
// at a time.
type Diarizer interface {
	// Append adds audio to the stretch under way.
	Append(pcm []byte)
	// Commit ends the stretch. The channel receives once who spoke in it.
	Commit() <-chan Voices
	Close()
}

// Voices is who spoke in a stretch. Seconds is how long each speaker spoke in
// it: Seconds[0] is the first speaker the diarizer heard in the conversation.
// Frames names, for each VoiceFrame of the stretch from its start, the
// speaker heard in it most likely, counted from 0, or NoSpeaker. It may stop
// short of the stretch's end: a diarizer labels the last of a stretch only
// once more audio follows.
type Voices struct {
	Seconds []float64
	Frames  []int8
	Err     error
}

// Transcriber recognizes speech a segment at a time.
type Transcriber interface {
	// Append adds audio to the segment under way.
	Append(pcm []byte)
	// Commit ends the segment. The channel receives its transcript once.
	Commit() <-chan Transcript
	Close()
}

type Transcript struct {
	Text string
	Err  error
}

type ChatRequest struct {
	Model           string
	Messages        []Message
	Tools           []json.RawMessage
	ReasoningEffort string
	MaxTokens       int
	// Metadata is the session's, and Voice the voice the reply is spoken
	// with, for an enclave whose own service writes the replies.
	Metadata json.RawMessage
	Voice    AudioOutput
}

type ChatDelta struct {
	Text      string
	Reasoning string
	// Voice is a change of the voice that the enclave's own service makes:
	// what the reply says from here on is spoken with it, and the replies
	// after it.
	Voice        *AudioOutputUpdate
	InvalidVoice bool
}

type ChatResult struct {
	ToolCalls       []ToolCall
	FinishReason    string
	ReasoningTokens int
}

type SpeechRequest struct {
	Model string
	Voice string
	Text  string
}

type DecisionRequest struct {
	Model     string
	Input     string
	Questions []Question
}

// Question is a yes-or-no question and the name its answer comes under.
type Question struct {
	Name         string
	Instructions string
}
