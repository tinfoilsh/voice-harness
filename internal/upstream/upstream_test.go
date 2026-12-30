package upstream

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/tinfoilsh/voice-harness/internal/voice"
)

const (
	testCredential = "Bearer test-credential"
	testWait       = 5 * time.Second
)

func standIn(t *testing.T, handler http.HandlerFunc) voice.Upstream {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != testCredential {
			http.Error(w, "missing credential", http.StatusUnauthorized)
			return
		}
		handler(w, r)
	}))
	t.Cleanup(server.Close)
	return Unverified(server.URL, server.Client()).For(func() string { return testCredential }, func() {}, func() {})
}

func TestChatCollectsTextThinkingAndToolCalls(t *testing.T) {
	var sent chatBody
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != chatPath {
			http.NotFound(w, r)
			return
		}
		json.NewDecoder(r.Body).Decode(&sent)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range []string{
			`{"choices":[{"delta":{"reasoning":"Let me "}}]}`,
			`{"choices":[{"delta":{"reasoning":"think."}}]}`,
			`{"choices":[{"delta":{"content":"Hello "}}]}`,
			`{"choices":[{"delta":{"content":"there."}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"look","arguments":"{\"q\":"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"x\"}"}},{"index":1,"function":{"name":"clock"}}]}}]}`,
			`{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`{"choices":[],"usage":{"completion_tokens_details":{"reasoning_tokens":7}}}`,
			sseDone,
		} {
			fmt.Fprintf(w, "data: %s\n\n", event)
		}
	})
	var text, thinking strings.Builder
	question := "Hi"
	result, err := up.Chat(context.Background(), voice.ChatRequest{
		Model: "gpt-oss-120b", Messages: []voice.Message{{Role: "user", Content: &question}}, ReasoningEffort: "low", MaxTokens: 50,
	}, func(delta voice.ChatDelta) {
		text.WriteString(delta.Text)
		thinking.WriteString(delta.Reasoning)
	})
	if err != nil {
		t.Fatal(err)
	}
	if text.String() != "Hello there." || thinking.String() != "Let me think." {
		t.Fatalf("text %q, thinking %q", text.String(), thinking.String())
	}
	if result.FinishReason != "tool_calls" || result.ReasoningTokens != 7 || len(result.ToolCalls) != 2 {
		t.Fatalf("result %+v", result)
	}
	first, second := result.ToolCalls[0], result.ToolCalls[1]
	if first.ID != "call_a" || first.Function.Name != "look" || first.Function.Arguments != `{"q":"x"}` {
		t.Fatalf("first call %+v", first)
	}
	if second.ID == "" || second.Function.Name != "clock" || second.Function.Arguments != "{}" {
		t.Fatalf("second call %+v", second)
	}
	if !sent.Stream || sent.Model != "gpt-oss-120b" || sent.ReasoningEffort != "low" || sent.MaxTokens != 50 {
		t.Fatalf("request %+v", sent)
	}
}

// revoiced is an event of a reply's stream that changes the voice.
const revoiced = `{"audio":{"output":{"voice":"iris","speed":0.9}}}`

func TestRepliesAreAskedOfTheEnclavesOwnService(t *testing.T) {
	var routed []string
	router := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		routed = append(routed, r.URL.Path)
		w.Header().Set("Content-Type", speechMediaType)
	}))
	t.Cleanup(router.Close)
	var path, credential string
	var asked chatBody
	own := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path, credential = r.URL.Path, r.Header.Get("Authorization")
		json.NewDecoder(r.Body).Decode(&asked)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\ndata: %s\n\ndata: %s\n\n", `{"audio":{"output":{"speed":"fast"}},"choices":[{"delta":{"content":"From the agent."}}]}`, revoiced, sseDone)
	}))
	t.Cleanup(own.Close)
	up := Unverified(router.URL, router.Client()).WithResponder(own.URL+"/turns").For(func() string { return testCredential }, func() {}, func() {})

	var text strings.Builder
	var changes []voice.AudioOutputUpdate
	var invalid int
	question := "Hi"
	reed := voice.AudioOutput{Model: "voxtral-tts", Voice: "reed", Speed: 1.2}
	parts := []voice.SpokenPart{{Speaker: 2, Text: "Hi"}}
	request := voice.ChatRequest{Model: "auto", Messages: []voice.Message{{Role: "user", Content: &question, Spoken: parts}}, Metadata: json.RawMessage(`{"thread":"t1"}`), Voice: reed}
	heed := func(delta voice.ChatDelta) {
		text.WriteString(delta.Text)
		if delta.InvalidVoice {
			invalid++
		}
		if delta.Voice != nil {
			changes = append(changes, *delta.Voice)
		}
	}
	if _, err := up.Chat(context.Background(), request, heed); err != nil {
		t.Fatal(err)
	}
	if text.String() != "From the agent." || path != "/turns" || credential != testCredential || len(routed) != 0 {
		t.Fatalf("reply %q asked at %q with the credential %q; the router was asked %q", text.String(), path, credential, routed)
	}
	if asked.Model != "auto" || len(asked.Messages) != 1 || string(asked.Metadata) != `{"thread":"t1"}` || asked.Audio == nil || asked.Audio.Output != reed {
		t.Fatalf("the enclave's service was asked %+v, with the voice %+v", asked, asked.Audio)
	}
	if !slices.Equal(asked.Messages[0].Spoken, parts) {
		t.Fatalf("the enclave's service was told the parts %+v", asked.Messages[0].Spoken)
	}
	// The service changes the voice in its stream.
	if invalid != 1 || len(changes) != 1 || *changes[0].Voice != "iris" || *changes[0].Speed != 0.9 || changes[0].Model != nil {
		t.Fatalf("the voice was changed to %+v with %d refusals", changes, invalid)
	}
	// The voice stays the router's.
	if err := up.Speak(context.Background(), voice.SpeechRequest{Model: "qwen3-tts", Voice: "serena", Text: "Hello."}, func([]byte) {}); err != nil || !slices.Equal(routed, []string{speechPath}) {
		t.Fatalf("speech: %v, the router was asked %q", err, routed)
	}

	// The router's language model is told nothing of the metadata, the
	// voice or the parts by speaker, and changes no voice.
	var sent chatBody
	var body []byte
	plain := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		json.Unmarshal(body, &sent)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\ndata: %s\n\n", revoiced, sseDone)
	})
	changes = nil
	if _, err := plain.Chat(context.Background(), request, heed); err != nil || sent.Model != "auto" || sent.Metadata != nil || sent.Audio != nil || len(changes) != 0 {
		t.Fatalf("the router's language model was asked %+v and changed the voice to %+v: %v", sent, changes, err)
	}
	if len(sent.Messages) != 1 || sent.Messages[0].Content == nil || *sent.Messages[0].Content != question || bytes.Contains(body, []byte("spoken")) || request.Messages[0].Spoken == nil {
		t.Fatalf("the router's language model was sent %s", body)
	}
}

func TestChatReportsARefusal(t *testing.T) {
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"no such model"}`, http.StatusBadRequest)
	})
	_, err := up.Chat(context.Background(), voice.ChatRequest{Model: "gpt-oss-120b"}, func(voice.ChatDelta) {})
	if err == nil || !strings.Contains(err.Error(), "HTTP 400") || !strings.Contains(err.Error(), "no such model") {
		t.Fatalf("error %v", err)
	}
}

func TestRequestIsNotSentOnToWhereAServiceRedirectsIt(t *testing.T) {
	const elsewhere = "/elsewhere"
	var followed atomic.Int32
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == elsewhere {
			followed.Add(1)
			return
		}
		http.Redirect(w, r, elsewhere, http.StatusTemporaryRedirect)
	})
	_, err := up.Chat(context.Background(), voice.ChatRequest{Model: "gpt-oss-120b"}, func(voice.ChatDelta) {})
	if err == nil || !strings.Contains(err.Error(), "HTTP 307") || followed.Load() != 0 {
		t.Fatalf("error %v, and the request was sent on %d times", err, followed.Load())
	}
}

func TestChatReportsAnErrorEvent(t *testing.T) {
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, "data: {\"error\":{\"message\":\"overloaded\"}}\n\n")
	})
	_, err := up.Chat(context.Background(), voice.ChatRequest{Model: "gpt-oss-120b"}, func(voice.ChatDelta) {})
	if err == nil || !strings.Contains(err.Error(), "overloaded") {
		t.Fatalf("error %v", err)
	}
}

func TestSpeakDeliversWholeSamples(t *testing.T) {
	audio := make([]byte, 4000)
	for index := range audio {
		audio[index] = byte(index)
	}
	var sent speechBody
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != speechPath {
			http.NotFound(w, r)
			return
		}
		json.NewDecoder(r.Body).Decode(&sent)
		w.Header().Set("Content-Type", speechMediaType)
		// Odd-sized writes split samples across reads.
		for rest := audio; len(rest) > 0; {
			size := min(333, len(rest))
			w.Write(rest[:size])
			w.(http.Flusher).Flush()
			rest = rest[size:]
		}
	})
	var received []byte
	err := up.Speak(context.Background(), voice.SpeechRequest{Model: "qwen3-tts", Voice: "serena", Text: "Hello."}, func(pcm []byte) {
		if len(pcm)%2 != 0 {
			t.Errorf("a call received %d bytes", len(pcm))
		}
		received = append(received, pcm...)
	})
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(received, audio) {
		t.Fatalf("received %d bytes of %d, or in another order", len(received), len(audio))
	}
	if sent.Input != "Hello." || sent.Voice != "serena" || sent.ResponseFormat != "pcm" || sent.StreamFormat != "audio" {
		t.Fatalf("request %+v", sent)
	}
}

func TestRequestsOfDifferentLengthsAreOfOneSize(t *testing.T) {
	var sizes []int
	var inputs []string
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		sizes = append(sizes, len(body))
		var sent struct {
			Input string `json:"input"`
		}
		if err := json.Unmarshal(body, &sent); err != nil {
			t.Errorf("the body is not JSON: %v", err)
		}
		inputs = append(inputs, sent.Input)
		switch r.URL.Path {
		case speechPath:
			w.Header().Set("Content-Type", speechMediaType)
		case decisionPath:
			fmt.Fprint(w, `{"answers":[{"name":"first","probability":0.5}]}`)
		}
	})
	// A short sentence and a longer one, and a turn as it grows by a word.
	sentences := []string{"Yes.", "It is in the second drawer on the left."}
	for _, sentence := range sentences {
		if err := up.Speak(context.Background(), voice.SpeechRequest{Model: "qwen3-tts", Voice: "serena", Text: sentence}, func([]byte) {}); err != nil {
			t.Fatal(err)
		}
	}
	turns := []string{"Could you", "Could you remind"}
	for _, turn := range turns {
		if _, err := up.Decide(context.Background(), voice.DecisionRequest{Model: "decision-medium", Input: turn, Questions: []voice.Question{{Name: "first", Instructions: "Is it finished?"}}}); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(inputs, append(sentences, turns...)) {
		t.Fatalf("the services read %q", inputs)
	}
	if sizes[0] != sizes[1] || sizes[2] != sizes[3] || sizes[0]%padBlock != 0 || sizes[2]%padBlock != 0 {
		t.Fatalf("bodies of %v bytes, want one size for the two sentences and one for the two turns, in whole blocks", sizes)
	}
}

func TestSpeakRejectsAnotherFormat(t *testing.T) {
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "audio/mpeg")
		w.Write([]byte("ID3"))
	})
	err := up.Speak(context.Background(), voice.SpeechRequest{Model: "qwen3-tts", Text: "Hello."}, func([]byte) {
		t.Error("audio in another format was passed on")
	})
	if err == nil || !strings.Contains(err.Error(), "audio/mpeg") {
		t.Fatalf("error %v", err)
	}
}

func TestDecideReturnsTheProbabilityOfEachQuestion(t *testing.T) {
	var sent decisionBody
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != decisionPath {
			t.Errorf("path %q", r.URL.Path)
		}
		json.NewDecoder(r.Body).Decode(&sent)
		fmt.Fprint(w, `{"model":"decision-medium","answers":[{"type":"predicate","name":"second","probability":0.75},{"type":"predicate","name":"first","probability":0.25}]}`)
	})
	answers, err := up.Decide(context.Background(), voice.DecisionRequest{Model: "decision-medium", Input: "A line.", Questions: []voice.Question{
		{Name: "first", Instructions: "Is it a line?"}, {Name: "second", Instructions: "Is it short?"},
	}})
	if err != nil || len(answers) != 2 || answers["first"] != 0.25 || answers["second"] != 0.75 {
		t.Fatalf("answers %v, error %v", answers, err)
	}
	if sent.Model != "decision-medium" || sent.Input != "A line." || len(sent.Questions) != 2 || sent.Questions[0].Type != decisionPredicate ||
		sent.Questions[0].Name != "first" || sent.Questions[1].Instructions != "Is it short?" {
		t.Fatalf("sent %+v", sent)
	}
}

func TestDecideRejectsAnAnswerWithoutAProbability(t *testing.T) {
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"answers":[{"type":"choice","name":"question","choice":"yes"}]}`))
	})
	asked := voice.DecisionRequest{Model: "decision-medium", Questions: []voice.Question{{Name: "question"}}}
	if _, err := up.Decide(context.Background(), asked); err == nil || !strings.Contains(err.Error(), "probability") {
		t.Fatalf("error %v", err)
	}
}

// recognizer stands in for the realtime service: it answers every commit with
// the number of audio bytes it received for that segment.
type recognizer struct {
	mu          sync.Mutex
	connections int
	// dropFirst closes the first connection when its first commit arrives.
	dropFirst bool
}

func (s *recognizer) serve(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != realtimePath || r.URL.Query().Get("intent") != "transcription" || r.URL.Query().Get("model") != "voxtral-mini-4b-realtime" {
		http.NotFound(w, r)
		return
	}
	conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{Subprotocols: []string{realtimeSubprotocol}})
	if err != nil {
		return
	}
	defer conn.CloseNow()
	if conn.Subprotocol() != realtimeSubprotocol {
		conn.Close(websocket.StatusPolicyViolation, "subprotocol")
		return
	}
	s.mu.Lock()
	s.connections++
	drop := s.dropFirst && s.connections == 1
	s.mu.Unlock()
	ctx := r.Context()
	configured, received := false, 0
	for {
		_, data, err := conn.Read(ctx)
		if err != nil {
			return
		}
		var event struct {
			Type  string `json:"type"`
			Audio []byte `json:"audio"`
		}
		json.Unmarshal(data, &event)
		switch event.Type {
		case eventSessionUpdate:
			configured = true
		case eventAppend:
			received += len(event.Audio)
			conn.Write(ctx, websocket.MessageText, []byte(`{"type":"`+eventDelta+`","delta":"…"}`))
		case eventCommit:
			if drop {
				return
			}
			reply, _ := json.Marshal(map[string]any{"type": eventCompleted, "transcript": fmt.Sprintf("configured=%v bytes=%d", configured, received)})
			conn.Write(ctx, websocket.MessageText, reply)
			received = 0
		}
	}
}

type states struct {
	mu   sync.Mutex
	seen []string
	next chan string
}

func newStates() *states { return &states{next: make(chan string, 64)} }

func (s *states) report(state, detail string) {
	s.mu.Lock()
	s.seen = append(s.seen, state)
	s.mu.Unlock()
	s.next <- state
}

func (s *states) await(t *testing.T, state string) {
	t.Helper()
	deadline := time.After(testWait)
	for {
		select {
		case seen := <-s.next:
			if seen == state {
				return
			}
		case <-deadline:
			t.Fatalf("the recognizer never reported %q", state)
		}
	}
}

func final(t *testing.T, result <-chan voice.Transcript) voice.Transcript {
	t.Helper()
	select {
	case transcript := <-result:
		return transcript
	case <-time.After(testWait):
		t.Fatal("no transcript arrived")
		return voice.Transcript{}
	}
}

func TestTranscriberSendsSegmentsInOrder(t *testing.T) {
	service := &recognizer{}
	up := standIn(t, service.serve)
	seen, partials := newStates(), make(chan string, 64)
	transcriber := up.Transcribe(context.Background(), "voxtral-mini-4b-realtime", func(delta string) { partials <- delta }, seen.report)
	defer transcriber.Close()

	if empty := final(t, transcriber.Commit()); empty.Text != "" || empty.Err != nil {
		t.Fatalf("a commit without audio returned %+v", empty)
	}
	transcriber.Append(make([]byte, 320))
	transcriber.Append(make([]byte, 320))
	first := transcriber.Commit()
	transcriber.Append(make([]byte, 100))
	second := transcriber.Commit()
	if got := final(t, first); got.Err != nil || got.Text != "configured=true bytes=640" {
		t.Fatalf("first segment %+v", got)
	}
	if got := final(t, second); got.Err != nil || got.Text != "configured=true bytes=100" {
		t.Fatalf("second segment %+v", got)
	}
	select {
	case <-partials:
	case <-time.After(testWait):
		t.Fatal("no partial transcript arrived")
	}
}

func TestTranscriberFailsTheSegmentAndReconnects(t *testing.T) {
	service := &recognizer{dropFirst: true}
	up := standIn(t, service.serve)
	seen := newStates()
	transcriber := up.Transcribe(context.Background(), "voxtral-mini-4b-realtime", func(string) {}, seen.report)
	defer transcriber.Close()

	seen.await(t, StateReady)
	transcriber.Append(make([]byte, 320))
	if lost := final(t, transcriber.Commit()); lost.Err == nil {
		t.Fatalf("the segment on the dropped connection returned %+v", lost)
	}
	seen.await(t, StateError)
	seen.await(t, StateReady)
	transcriber.Append(make([]byte, 200))
	if got := final(t, transcriber.Commit()); got.Err != nil || got.Text != "configured=true bytes=200" {
		t.Fatalf("segment after reconnecting %+v", got)
	}
}

func TestTranscriberReportsARefusedConnection(t *testing.T) {
	up := standIn(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		http.Error(w, "no", http.StatusForbidden)
	})
	seen := newStates()
	transcriber := up.Transcribe(context.Background(), "voxtral-mini-4b-realtime", func(string) {}, seen.report)
	seen.await(t, StateError)
	transcriber.Close()
}

func TestTranscriberBoundsQueuedAudio(t *testing.T) {
	queue := &transcriber{wake: make(chan struct{}, 1)}
	chunk := make([]byte, maxQueuedAudio/4)
	for range 6 {
		queue.Append(chunk)
	}
	if len(queue.queue) != 4 || queue.queued != maxQueuedAudio {
		t.Fatalf("the queue holds %d chunks and %d bytes", len(queue.queue), queue.queued)
	}
}

func TestCredentialAServiceTakesIsReported(t *testing.T) {
	service := &recognizer{}
	server := httptest.NewServer(http.HandlerFunc(service.serve))
	t.Cleanup(server.Close)
	taken := make(chan struct{}, 8)
	services := Unverified(server.URL, server.Client()).For(func() string { return testCredential },
		func() { taken <- struct{}{} }, func() { t.Error("a credential the service took was reported as refused") })
	transcriber := services.Transcribe(t.Context(), "voxtral-mini-4b-realtime", func(string) {}, func(string, string) {})
	defer transcriber.Close()
	select {
	case <-taken:
	case <-time.After(testWait):
		t.Fatal("the recognizer's connection did not report the credential as taken")
	}
}

func TestWarmOpensAConnectionLeftUnused(t *testing.T) {
	var asked atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == healthPath && r.Header.Get("Authorization") == "" {
			asked.Add(1)
		}
	}))
	t.Cleanup(server.Close)
	services := Unverified(server.URL, server.Client()).For(func() string { return testCredential }, func() {}, func() {}).(*caller)

	services.Warm(t.Context())
	services.Warm(t.Context())
	if asked.Load() != 1 {
		t.Fatalf("a new connection was got ready %d times, want once", asked.Load())
	}
	// A request counts as use: nothing more is sent until the connection
	// has been left alone for long enough to be closed.
	services.Decide(t.Context(), voice.DecisionRequest{})
	services.Warm(t.Context())
	if asked.Load() != 1 {
		t.Fatalf("a connection in use was got ready again")
	}
	services.used.Store(time.Now().Add(-2 * warmAfter).UnixNano())
	services.Warm(t.Context())
	if asked.Load() != 2 {
		t.Fatalf("a connection left unused was not got ready")
	}
}

func TestRefusedCredentialIsReported(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "unknown key", http.StatusUnauthorized)
	}))
	t.Cleanup(server.Close)
	refusals := make(chan struct{}, 8)
	services := Unverified(server.URL, server.Client()).For(func() string { return testCredential },
		func() { t.Error("a refused credential was reported as taken") }, func() { refusals <- struct{}{} })

	if _, err := services.Chat(t.Context(), voice.ChatRequest{Model: "gpt-oss-120b"}, func(voice.ChatDelta) {}); err == nil {
		t.Fatal("a refused chat returned no error")
	}
	if err := services.Speak(t.Context(), voice.SpeechRequest{Text: "Hello."}, func([]byte) {}); err == nil {
		t.Fatal("a refused sentence returned no error")
	}
	recognizer := services.Transcribe(t.Context(), "recognizer", func(string) {}, func(string, string) {})
	defer recognizer.Close()
	for range 3 {
		select {
		case <-refusals:
		case <-time.After(5 * time.Second):
			t.Fatal("a refusal was not reported")
		}
	}
}

// The stand-in diarization service labels audio as the model does: a step of
// frames at a time, once it has the audio of its latency and of the window
// that reaches past it.
const (
	listenerStep    = voice.InputSampleRate * 24 / 100
	listenerLatency = voice.InputSampleRate * 32 / 100
	listenerWindow  = voice.InputSampleRate * 125 / 10000
	listenerVoices  = 8
)

// listener stands in for the diarization service. The value of a frame's
// first sample names its speaker, and 0 is silence.
type listener struct {
	mu          sync.Mutex
	connections int
	credentials []string
	// received is the audio of the last connection.
	received []int16
	// dropFirst closes the first connection when its first audio arrives.
	dropFirst bool
	// refuseFirst turns the first connection down.
	refuseFirst bool
	// firstStep is the step the first connection announces, in seconds,
	// when it is not the service's own.
	firstStep *float64
	// quietUntil keeps the answers back until this many samples arrived, as a
	// service does that is slower than the audio.
	quietUntil int
	// firstVoices is how many speakers a row of the first connection tells
	// apart, when it is not the service's own.
	firstVoices int
}

func (l *listener) serve(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != diarizationPath || r.URL.Query().Get("model") != voice.DefaultDiarizer {
		http.NotFound(w, r)
		return
	}
	l.mu.Lock()
	l.connections++
	l.credentials = append(l.credentials, r.Header.Get("Authorization"))
	l.received = nil
	drop := l.dropFirst && l.connections == 1
	refuse := l.refuseFirst && l.connections == 1
	step := float64(listenerStep) / voice.InputSampleRate
	if l.firstStep != nil && l.connections == 1 {
		step = *l.firstStep
	}
	voices := listenerVoices
	if l.firstVoices != 0 && l.connections == 1 {
		voices = l.firstVoices
	}
	l.mu.Unlock()
	if refuse {
		http.Error(w, "busy", http.StatusServiceUnavailable)
		return
	}
	conn, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	defer conn.CloseNow()
	ctx := r.Context()
	ready, _ := json.Marshal(map[string]any{"type": eventReady, "latency": float64(listenerLatency) / voice.InputSampleRate, "step": step})
	conn.Write(ctx, websocket.MessageText, ready)
	var samples []int16
	answered := 0
	for {
		kind, data, err := conn.Read(ctx)
		if err != nil || drop {
			return
		}
		if kind != websocket.MessageBinary {
			continue
		}
		for index := 0; index+1 < len(data); index += 2 {
			samples = append(samples, int16(binary.LittleEndian.Uint16(data[index:])))
		}
		l.mu.Lock()
		l.received = samples
		l.mu.Unlock()
		if len(samples) < l.quietUntil {
			continue
		}
		var rows [][]int
		for answered*frameSamples+listenerLatency+listenerWindow <= len(samples) {
			for range listenerStep / frameSamples {
				row := make([]int, voices)
				if speaker := samples[answered*frameSamples]; speaker > 0 {
					row[speaker-1] = 100
				}
				rows = append(rows, row)
				answered++
			}
		}
		if len(rows) > 0 {
			event, _ := json.Marshal(map[string]any{"type": eventActivity, "probabilities": rows})
			conn.Write(ctx, websocket.MessageText, event)
		}
	}
}

// heardAudio waits until the service has received this many bytes of audio,
// and returns what it received.
func (l *listener) heardAudio(t *testing.T, bytes int) []byte {
	t.Helper()
	deadline := time.Now().Add(testWait)
	for {
		l.mu.Lock()
		samples := l.received
		l.mu.Unlock()
		if 2*len(samples) >= bytes || time.Now().After(deadline) {
			pcm := make([]byte, 2*len(samples))
			for index, sample := range samples {
				binary.LittleEndian.PutUint16(pcm[2*index:], uint16(sample))
			}
			return pcm
		}
		time.Sleep(time.Millisecond)
	}
}

func listening(t *testing.T, service *listener) voice.Upstream {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(service.serve))
	t.Cleanup(server.Close)
	return Unverified(server.URL, server.Client()).For(func() string { return testCredential }, func() {}, func() {})
}

// voiced is PCM in which a speaker talks for some hundredths of a second.
func voiced(speaker int16, hundredths int) []byte {
	pcm := make([]byte, 2*frameSamples*hundredths)
	for index := 0; index < len(pcm); index += 2 {
		binary.LittleEndian.PutUint16(pcm[index:], uint16(speaker))
	}
	return pcm
}

func heard(t *testing.T, result <-chan voice.Voices) voice.Voices {
	t.Helper()
	select {
	case voices := <-result:
		return voices
	case <-time.After(testWait):
		t.Fatal("the stretch was never answered")
		return voice.Voices{}
	}
}

// spoke reports whether the speakers spoke for these hundredths of a second.
func spoke(voices voice.Voices, hundredths ...int) bool {
	if voices.Err != nil || len(voices.Seconds) < len(hundredths) {
		return false
	}
	for speaker, seconds := range voices.Seconds {
		want := 0
		if speaker < len(hundredths) {
			want = hundredths[speaker]
		}
		if math.Abs(seconds-float64(want)/100) > 1e-6 {
			return false
		}
	}
	return true
}

// quiet is the silence that closes a stretch in the page, a little more than
// the service holds back.
var quiet = voiced(0, 35)

func TestDiarizerTimesEachSpeakerOfAStretch(t *testing.T) {
	service := &listener{}
	up := listening(t, service)
	seen := newStates()
	diarizer := up.Diarize(context.Background(), voice.DefaultDiarizer, seen.report)
	defer diarizer.Close()

	if empty := heard(t, diarizer.Commit()); empty.Err != nil || len(empty.Seconds) != 0 {
		t.Fatalf("a commit without audio returned %+v", empty)
	}
	diarizer.Append(voiced(1, 40))
	diarizer.Append(voiced(1, 30))
	diarizer.Append(quiet)
	// The service has no more audio than this when it answers, and at this
	// length it holds back nearly all it may.
	if voices := heard(t, diarizer.Commit()); !spoke(voices, 70) {
		t.Fatalf("first stretch %+v", voices)
	}
	diarizer.Append(voiced(2, 50))
	diarizer.Append(voiced(1, 25))
	diarizer.Append(quiet)
	voices := heard(t, diarizer.Commit())
	if !spoke(voices, 25, 50) {
		t.Fatalf("second stretch %+v", voices)
	}
	// Who was heard in each hundredth of a second: the second speaker, then
	// the first, then nobody as far as the service has answered.
	want := slices.Concat(slices.Repeat([]int8{1}, 50), slices.Repeat([]int8{0}, 25))
	if got := voices.Frames; len(got) < len(want) || !slices.Equal(got[:len(want)], want) || slices.ContainsFunc(got[len(want):], func(speaker int8) bool { return speaker != voice.NoSpeaker }) {
		t.Fatalf("second stretch, frame by frame: %v", got)
	}
	if len(service.credentials) != 1 || service.credentials[0] != testCredential {
		t.Fatalf("the diarization service received the credentials %q", service.credentials)
	}
}

func TestDiarizerSendsTheAudioAndNoSilenceOfItsOwn(t *testing.T) {
	service := &listener{}
	up := listening(t, service)
	diarizer := up.Diarize(context.Background(), voice.DefaultDiarizer, newStates().report)
	defer diarizer.Close()

	var sent []byte
	for _, speaker := range []int16{1, 2} {
		turn := append(voiced(speaker, 60), quiet...)
		sent = append(sent, turn...)
		diarizer.Append(turn)
		heard(t, diarizer.Commit())
	}
	if received := service.heardAudio(t, len(sent)); !bytes.Equal(received, sent) {
		t.Fatalf("the service received %d bytes of audio for %d sent, or other audio", len(received), len(sent))
	}
}

func TestDiarizerKeepsStretchesApartInOneAnswer(t *testing.T) {
	// The service answers so late that one event holds both stretches.
	first, second := voiced(1, 100), voiced(2, 80)
	up := listening(t, &listener{quietUntil: (len(first) + len(second) + 2*len(quiet)) / 2})
	diarizer := up.Diarize(context.Background(), voice.DefaultDiarizer, newStates().report)
	defer diarizer.Close()

	diarizer.Append(first)
	diarizer.Append(quiet)
	one := diarizer.Commit()
	diarizer.Append(second)
	diarizer.Append(quiet)
	two := diarizer.Commit()
	if voices := heard(t, one); !spoke(voices, 100) {
		t.Fatalf("first stretch %+v", voices)
	}
	if voices := heard(t, two); !spoke(voices, 0, 80) {
		t.Fatalf("second stretch %+v", voices)
	}
}

func TestDiarizerLeavesLateFramesOutOfTheNextStretch(t *testing.T) {
	// The service answers for the end of a stretch once the next has begun.
	link := &diarizer{sent: 15 * frameSamples, labelled: 5, open: &stretch{from: 10 * frameSamples}}
	rows := make([][]int, 10)
	for index := range rows {
		rows[index] = []int{100}
	}
	link.label(rows)
	if voices := (voice.Voices{Seconds: link.open.seconds}); !spoke(voices, 5) {
		t.Fatalf("the stretch under way counts %v s for the 0.05 s of it that were answered", link.open.seconds)
	}
}

func TestDiarizerLeavesFramesBeyondTheAudioSentOutOfTheStretch(t *testing.T) {
	link := &diarizer{sent: 12 * frameSamples, labelled: 10, open: &stretch{from: 10 * frameSamples}}
	rows := make([][]int, 10)
	for index := range rows {
		rows[index] = []int{100}
	}
	link.label(rows)
	if frames := len(link.open.frames); frames != 2 {
		t.Fatalf("the stretch under way holds %d frames for the 2 it was sent", frames)
	}
}

func TestDiarizerKeepsAliveWithTheAudioHeardLast(t *testing.T) {
	link := &diarizer{step: listenerStep}
	if link.remember(nil); len(link.recent) != 0 {
		t.Fatalf("a connection without audio has %d bytes to send again", len(link.recent))
	}
	link.remember(voiced(1, 30))
	link.remember(voiced(2, 20))
	want := append(voiced(1, 4), voiced(2, 20)...)
	if !bytes.Equal(link.recent, want) || link.sent != 50*frameSamples {
		t.Fatalf("kept %d bytes of %d samples sent, want the last step of audio", len(link.recent), link.sent)
	}
}

func TestDiarizerFailsTheStretchAndReconnects(t *testing.T) {
	service := &listener{dropFirst: true}
	up := listening(t, service)
	seen := newStates()
	diarizer := up.Diarize(context.Background(), voice.DefaultDiarizer, seen.report)
	defer diarizer.Close()

	seen.await(t, StateReady)
	diarizer.Append(voiced(1, 100))
	diarizer.Append(quiet)
	if lost := heard(t, diarizer.Commit()); lost.Err == nil {
		t.Fatalf("a stretch on a dropped connection returned %+v", lost)
	}
	seen.await(t, StateError)
	seen.await(t, StateReady)
	diarizer.Append(append(voiced(2, 60), quiet...))
	if voices := heard(t, diarizer.Commit()); !spoke(voices, 0, 60) {
		t.Fatalf("after reconnecting: %+v", voices)
	}
}

func TestDiarizerLeavesAConnectionThatAnnouncesAStepOutOfRange(t *testing.T) {
	for _, step := range []float64{-1, 0, 1e300} {
		service := &listener{firstStep: &step}
		seen := newStates()
		diarizer := listening(t, service).Diarize(context.Background(), voice.DefaultDiarizer, seen.report)

		seen.await(t, StateError)
		seen.await(t, StateReady)
		diarizer.Append(append(voiced(1, 60), quiet...))
		if voices := heard(t, diarizer.Commit()); !spoke(voices, 60) {
			t.Fatalf("on the connection after one with a step of %v s: %+v", step, voices)
		}
		diarizer.Close()
	}
}

func TestDiarizerLeavesAConnectionThatTellsTooManySpeakersApart(t *testing.T) {
	// A speaker that a frame cannot name, in a row as wide as it takes.
	const far = 130
	service := &listener{firstVoices: far}
	seen := newStates()
	diarizer := listening(t, service).Diarize(context.Background(), voice.DefaultDiarizer, seen.report)
	defer diarizer.Close()

	seen.await(t, StateReady)
	diarizer.Append(append(voiced(far, 60), quiet...))
	if lost := heard(t, diarizer.Commit()); lost.Err == nil {
		t.Fatalf("a stretch that came with rows of %d speakers returned %+v", far, lost)
	}
	seen.await(t, StateError)
	seen.await(t, StateReady)
	diarizer.Append(append(voiced(2, 60), quiet...))
	if voices := heard(t, diarizer.Commit()); !spoke(voices, 0, 60) {
		t.Fatalf("on the connection after one with rows of %d speakers: %+v", far, voices)
	}
}

func TestDiarizerTriesAgainWhenTheRouterRefuses(t *testing.T) {
	service := &listener{refuseFirst: true}
	seen := newStates()
	diarizer := listening(t, service).Diarize(context.Background(), voice.DefaultDiarizer, seen.report)
	defer diarizer.Close()

	seen.await(t, StateError)
	seen.await(t, StateReady)
	diarizer.Append(append(voiced(1, 60), quiet...))
	if voices := heard(t, diarizer.Commit()); !spoke(voices, 60) {
		t.Fatalf("on the second connection: %+v", voices)
	}
}
