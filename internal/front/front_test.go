package front

import (
	"context"
	"crypto/ecdh"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/tinfoilsh/voice-harness/internal/channel"
	"github.com/tinfoilsh/voice-harness/internal/channel/channeltest"
	"github.com/tinfoilsh/voice-harness/internal/link"
	"github.com/tinfoilsh/voice-harness/internal/voice"
	"github.com/tinfoilsh/voice-harness/internal/worker"
)

const (
	testWait   = 5 * time.Second
	firstKey   = "first"
	secondKey  = "second"
	refusedKey = "refused"
	// unheardKey is a credential no service answers for.
	unheardKey  = "unheard"
	heardWords  = "what was said"
	replyWords  = "A short answer."
	replyPCMLen = 4800
)

// services stands in for the model services and records the credential each
// reply was made with.
type services struct {
	mu          sync.Mutex
	credentials []string
}

func (s *services) upstream(credential func() string, accepted, refused func()) voice.Upstream {
	return &stub{services: s, credential: credential, accepted: accepted, refused: refused}
}

func (s *services) used() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.credentials...)
}

type stub struct {
	services   *services
	credential func() string
	accepted   func()
	refused    func()
}

func (u *stub) Transcribe(ctx context.Context, model string, partial func(string), state func(string, string)) voice.Transcriber {
	if credential := u.credential(); credential != "Bearer "+unheardKey && credential != "Bearer "+refusedKey {
		u.accepted()
	}
	return &stubTranscriber{}
}

func (u *stub) Chat(ctx context.Context, request voice.ChatRequest, delta func(voice.ChatDelta)) (voice.ChatResult, error) {
	credential := u.credential()
	u.services.mu.Lock()
	u.services.credentials = append(u.services.credentials, credential)
	u.services.mu.Unlock()
	if credential == "Bearer "+refusedKey {
		u.refused()
		return voice.ChatResult{}, context.Canceled
	}
	delta(voice.ChatDelta{Text: replyWords})
	return voice.ChatResult{FinishReason: "stop"}, nil
}

func (u *stub) Decide(context.Context, voice.DecisionRequest) (map[string]float64, error) {
	return nil, context.Canceled
}

func (u *stub) Diarize(context.Context, string, func(string, string)) voice.Diarizer { return nil }

func (u *stub) Warm(context.Context) {}
func (u *stub) Keep(context.Context) {}

func (u *stub) Speak(ctx context.Context, request voice.SpeechRequest, audio func([]byte)) error {
	pcm := make([]byte, replyPCMLen)
	for index := 0; index < len(pcm); index += 2 {
		pcm[index+1] = 0x10
	}
	audio(pcm)
	return nil
}

type stubTranscriber struct {
	mu       sync.Mutex
	buffered bool
}

func (t *stubTranscriber) Append([]byte) {
	t.mu.Lock()
	t.buffered = true
	t.mu.Unlock()
}

func (t *stubTranscriber) Commit() <-chan voice.Transcript {
	final := make(chan voice.Transcript, 1)
	t.mu.Lock()
	if t.buffered {
		final <- voice.Transcript{Text: heardWords}
	} else {
		final <- voice.Transcript{}
	}
	t.buffered = false
	t.mu.Unlock()
	return final
}

func (t *stubTranscriber) Close() {}

type harness struct {
	t        *testing.T
	front    *Front
	key      *ecdh.PrivateKey
	services *services
	url      string
	// starts counts the workers started; a worker becomes ready once held
	// is closed.
	starts atomic.Int32
	held   atomic.Pointer[chan struct{}]
	// limits bound how long a session keeps its place, and settings are
	// what the deployment's sessions start with.
	limits   worker.Limits
	settings voice.Settings
	// client opens the callers' connections, when it is not the default one.
	client *http.Client
	// links holds the front's end of each worker's link, in the order the
	// workers were started.
	mu    sync.Mutex
	links []*link.Link
}

// newHarness serves callers with workers that run in the test's process.
func newHarness(t *testing.T, limit int) *harness {
	t.Helper()
	return newHarnessWithin(t, limit, worker.DefaultLimits)
}

// newHarnessWithin is newHarness with sessions that end when they pass one
// of limits.
func newHarnessWithin(t *testing.T, limit int, limits worker.Limits) *harness {
	t.Helper()
	return newHarnessOf(t, limit, limits, voice.DefaultSettings())
}

// newHarnessOf is newHarnessWithin for a deployment whose sessions start
// with settings of its own.
func newHarnessOf(t *testing.T, limit int, limits worker.Limits, settings voice.Settings) *harness {
	t.Helper()
	key, err := ecdh.X25519().GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	h := &harness{t: t, key: key, services: &services{}, limits: limits, settings: settings}
	h.front = New(key, h.startWorker, limit, 1)
	ctx, stop := context.WithCancel(context.Background())
	t.Cleanup(stop)
	go h.front.Run(ctx)
	listener := httptest.NewServer(h.front.Handler())
	t.Cleanup(listener.Close)
	h.url = listener.URL + PathRealtime
	return h
}

func (h *harness) startWorker() (*Worker, error) {
	near, end, err := link.Pair()
	if err != nil {
		return nil, err
	}
	far, err := link.Open(end)
	if err != nil {
		return nil, err
	}
	gone := make(chan struct{})
	h.mu.Lock()
	h.links = append(h.links, near)
	h.mu.Unlock()
	h.starts.Add(1)
	held := h.held.Load()
	go func() {
		defer close(gone)
		if held != nil {
			<-*held
		}
		if far.Send(link.Ready, nil) == nil {
			worker.Serve(context.Background(), far, h.key.PublicKey().Bytes(), h.services.upstream, h.limits, h.settings)
		}
	}()
	return &Worker{Link: near, Stop: func() { far.Close() }, Gone: gone}, nil
}

func (h *harness) awaitStarts(want int32) {
	h.t.Helper()
	deadline := time.Now().Add(testWait)
	for h.starts.Load() != want {
		if time.Now().After(deadline) {
			h.t.Fatalf("%d workers were started, want %d", h.starts.Load(), want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func (h *harness) awaitRunning(want int) {
	h.t.Helper()
	deadline := time.Now().Add(testWait)
	for len(h.front.slots) != want {
		if time.Now().After(deadline) {
			h.t.Fatalf("%d sessions are running, want %d", len(h.front.slots), want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// call is one caller's channel.
type call struct {
	t      *testing.T
	ctx    context.Context
	socket *websocket.Conn
	caller *channeltest.Caller
}

func (h *harness) dial(header http.Header, protocols ...string) (*websocket.Conn, context.Context, error) {
	ctx, cancel := context.WithTimeout(context.Background(), testWait)
	h.t.Cleanup(cancel)
	socket, response, err := websocket.Dial(ctx, h.url, &websocket.DialOptions{HTTPClient: h.client, HTTPHeader: header, Subprotocols: protocols})
	if err != nil {
		if response != nil {
			h.t.Logf("dial returned HTTP %d", response.StatusCode)
		}
		return nil, ctx, err
	}
	h.t.Cleanup(func() { socket.CloseNow() })
	socket.SetReadLimit(channel.MaxMessage)
	return socket, ctx, nil
}

// open completes the handshake of a caller whose request carries header.
func (h *harness) open(header http.Header) *call {
	h.t.Helper()
	socket, ctx, err := h.dial(header, channel.Subprotocol)
	if err != nil {
		h.t.Fatal(err)
	}
	caller, err := channeltest.Call(ctx, channeltest.Socket{Conn: socket}, h.key.PublicKey().Bytes())
	if err != nil {
		h.t.Fatal(err)
	}
	return &call{t: h.t, ctx: ctx, socket: socket, caller: caller}
}

func (c *call) send(event any) {
	c.t.Helper()
	data, _ := json.Marshal(event)
	if err := c.caller.Write(c.ctx, data, channeltest.Piece); err != nil {
		c.t.Fatal(err)
	}
}

// byHand has the caller end its turns itself, so that a test needs no speech.
const byHand = `{"audio":{"input":{"turn_detection":null}}}`

// start is a caller's first event.
func start(credential, settings string) map[string]any {
	first := map[string]any{"type": voice.ClientSessionUpdate}
	if credential != "" {
		first["credential"] = credential
	}
	if settings != "" {
		first["session"] = json.RawMessage(settings)
	}
	return first
}

func (c *call) await(kind string) voice.ServerEvent {
	c.t.Helper()
	for {
		data, err := c.caller.Read(c.ctx)
		if err != nil {
			c.t.Fatalf("no %q event arrived: %v", kind, err)
		}
		var event voice.ServerEvent
		json.Unmarshal(data, &event)
		if event.Type == kind {
			return event
		}
	}
}

// awaitClosed reads until the channel ends and returns the status it closed with.
func (c *call) awaitClosed() websocket.StatusCode {
	c.t.Helper()
	for {
		if _, _, err := c.socket.Read(c.ctx); err != nil {
			return websocket.CloseStatus(err)
		}
	}
}

// turn speaks one turn and returns the conversation once its reply was heard.
func (c *call) turn() []voice.Item {
	c.t.Helper()
	c.send(voice.ClientEvent{Type: voice.ClientAudioAppend, Audio: make([]byte, 640)})
	c.send(voice.ClientEvent{Type: voice.ClientAudioCommit})
	if said := c.await(voice.ServerTranscriptCompleted); said.Transcript != heardWords {
		c.t.Fatalf("transcript %q", said.Transcript)
	}
	heard := []voice.Item{*c.await(voice.ServerItemDone).Item}
	started := c.await(voice.ServerResponseCreated).Response.ID
	if audio, err := base64.StdEncoding.DecodeString(c.await(voice.ServerAudioDelta).Delta); err != nil || len(audio) != replyPCMLen {
		c.t.Fatalf("audio event carries %d bytes: %v", len(audio), err)
	}
	c.await(voice.ServerAudioDone)
	c.send(voice.ClientEvent{Type: voice.ClientPlaybackStarted, ResponseID: started})
	c.send(voice.ClientEvent{Type: voice.ClientPlaybackStopped, ResponseID: started})
	heard = append(heard, *c.await(voice.ServerItemDone).Item)
	if done := c.await(voice.ServerResponseDone).Response; done.Status != voice.StatusCompleted || len(done.Output) != 1 || done.Output[0].Content[0].Transcript != replyWords {
		c.t.Fatalf("reply ended as %+v", done)
	}
	return heard
}

// keepSending sends event again and again until the function it returns is
// called, whatever becomes of the session meanwhile.
func (c *call) keepSending(event any, every time.Duration) (stop func()) {
	data, _ := json.Marshal(event)
	asked, stopped := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(stopped)
		for {
			select {
			case <-asked:
				return
			case <-time.After(every):
				c.caller.Write(c.ctx, data, channeltest.Piece)
			}
		}
	}()
	return func() {
		close(asked)
		<-stopped
	}
}

// typed sends a typed turn.
func (c *call) typed(words string) {
	c.send(voice.ClientEvent{Type: voice.ClientItemCreate, Item: &voice.Item{
		Type: voice.ItemMessage, Role: voice.RoleUser, Content: []voice.Content{{Type: voice.ContentInputText, Text: words}},
	}})
	c.send(voice.ClientEvent{Type: voice.ClientResponseCreate})
}

func TestSpokenTurnsWithTheCredentialInTheChannel(t *testing.T) {
	h := newHarness(t, 4)
	c := h.open(nil)
	c.send(start(firstKey, byHand))
	if created := c.await(voice.ServerSessionCreated); created.Session.Audio.Input.TurnDetection != nil {
		t.Fatalf("settings %+v", created.Session.Audio.Input)
	}
	if heard := c.turn(); len(heard) != 2 || heard[0].Content[0].Transcript != heardWords || heard[1].Content[0].Transcript != replyWords {
		t.Fatalf("conversation %+v", heard)
	}
	// A new credential replaces the first without touching the settings.
	c.send(start(secondKey, ""))
	c.turn()
	if used := h.services.used(); len(used) != 2 || used[0] != "Bearer "+firstKey || used[1] != "Bearer "+secondKey {
		t.Fatalf("credentials used upstream: %q", used)
	}
	c.socket.Close(websocket.StatusNormalClosure, "")
	h.awaitRunning(0)
}

func TestSessionStartsWithItsDeploymentsSettingsUntilTheCallerChangesThem(t *testing.T) {
	settings, err := voice.SettingsFrom(`{"interruptions":"intentional","respond":"auto"}`)
	if err != nil {
		t.Fatal(err)
	}
	h := newHarnessOf(t, 4, worker.DefaultLimits, settings)
	c := h.open(nil)
	c.send(start(firstKey, `{"respond":"always"}`))
	created := c.await(voice.ServerSessionCreated).Session
	if created.Interruptions != voice.InterruptionsIntentional || created.Respond != voice.RespondAlways || created.AssistantName != voice.DefaultAssistantName {
		t.Fatalf("the session started with interruptions %q, respond %q and the name %q", created.Interruptions, created.Respond, created.AssistantName)
	}
	c.socket.Close(websocket.StatusNormalClosure, "")
	h.awaitRunning(0)
}

func TestCredentialOfTheRequestServesACallerWithoutOne(t *testing.T) {
	h := newHarness(t, 4)
	c := h.open(http.Header{"Authorization": {"Bearer " + firstKey}})
	c.send(start("", byHand))
	c.await(voice.ServerSessionCreated)
	c.turn()
	if used := h.services.used(); len(used) != 1 || used[0] != "Bearer "+firstKey {
		t.Fatalf("credentials used upstream: %q", used)
	}
}

func TestSessionsThatMayNotStart(t *testing.T) {
	h := newHarness(t, 4)
	for name, first := range map[string]any{
		"no credential":                     start("", ""),
		"a credential no request can carry": start("first\nline", ""),
		"another first event":               voice.ClientEvent{Type: voice.ClientResponseCreate},
		"a setting out of range":            start(firstKey, `{"audio":{"output":{"speed":9}}}`),
		"a setting it has not":              start(firstKey, `{"gate":true}`),
	} {
		c := h.open(nil)
		c.send(first)
		if refused := c.await(voice.ServerError); refused.Error.Code != voice.CodeSessionEnded {
			t.Fatalf("%s: refused with %+v", name, refused.Error)
		}
		if status := c.awaitClosed(); status != websocket.StatusNormalClosure {
			t.Fatalf("%s: the channel closed with %v", name, status)
		}
		h.awaitRunning(0)
	}
}

func TestRefusedCredentialEndsTheSession(t *testing.T) {
	h := newHarness(t, 4)
	c := h.open(nil)
	c.send(start(refusedKey, ""))
	c.await(voice.ServerSessionCreated)
	c.typed("Hello")
	for {
		closing := c.await(voice.ServerError)
		if closing.Error.Code == voice.CodeSessionEnded {
			break
		}
	}
	c.awaitClosed()
	h.awaitRunning(0)
}

func TestSessionWhoseCredentialNoServiceTakesEnds(t *testing.T) {
	limits := worker.DefaultLimits
	limits.Authorize = 200 * time.Millisecond
	h := newHarnessWithin(t, 4, limits)
	c := h.open(nil)
	c.send(start(unheardKey, ""))
	c.await(voice.ServerSessionCreated)
	if closing := c.await(voice.ServerError); closing.Error.Code != voice.CodeSessionEnded {
		t.Fatalf("the session ended with %+v", closing.Error)
	}
	c.awaitClosed()
	h.awaitRunning(0)

	// A session whose credential was taken stays, and ends when its caller
	// replaces the credential by one no request can carry.
	c = h.open(nil)
	c.send(start(firstKey, ""))
	c.await(voice.ServerSessionCreated)
	time.Sleep(2 * h.limits.Authorize)
	c.typed("Hello")
	c.await(voice.ServerResponseDone)
	c.send(start("first\nline", ""))
	if closing := c.await(voice.ServerError); closing.Error.Code != voice.CodeSessionEnded {
		t.Fatalf("the session ended with %+v", closing.Error)
	}
	c.awaitClosed()
	h.awaitRunning(0)
}

// smallBuffer has a caller's socket hold little of what the caller has not
// read, so that the rest stays with the harness.
func smallBuffer(_, _ string, raw syscall.RawConn) error {
	const bytes = 4096
	return raw.Control(func(descriptor uintptr) {
		syscall.SetsockoptInt(int(descriptor), syscall.SOL_SOCKET, syscall.SO_RCVBUF, bytes)
	})
}

func TestCallerThatDoesNotReadLosesItsPlaceWhenItsSessionEnds(t *testing.T) {
	limits := worker.DefaultLimits
	limits.Authorize, limits.Farewell = 200*time.Millisecond, 100*time.Millisecond
	h := newHarnessWithin(t, 1, limits)
	h.front.farewell = limits.Farewell
	h.client = &http.Client{Transport: &http.Transport{DialContext: (&net.Dialer{Control: smallBuffer}).DialContext}}
	// Settings that come back in megabytes with every answer, from a caller
	// whose credential no service takes and who reads none of the answers.
	settings, _ := json.Marshal(map[string]any{"instructions": strings.Repeat("a", 2<<20)})
	c := h.open(nil)
	c.send(start(unheardKey, string(settings)))
	for range 3 {
		c.send(start("", `{"assistant_name":"Ada"}`))
	}
	h.awaitRunning(0)
}

func TestSessionWithoutSpeechEventsOrRepliesEnds(t *testing.T) {
	const idle, between = 600 * time.Millisecond, 100 * time.Millisecond
	limits := worker.DefaultLimits
	limits.Idle = idle
	h := newHarnessWithin(t, 4, limits)
	c := h.open(nil)
	c.send(start(firstKey, `{"output_modalities":["text"]}`))
	c.await(voice.ServerSessionCreated)
	// Turns keep a session for longer than it may stay idle.
	for began := time.Now(); time.Since(began) < 2*idle; time.Sleep(between) {
		c.typed("Hello")
		c.await(voice.ServerResponseDone)
	}
	// Audio alone does not: a page that was forgotten keeps sending it.
	stop := c.keepSending(voice.ClientEvent{Type: voice.ClientAudioAppend, Audio: make([]byte, 640)}, between)
	defer stop()
	if closing := c.await(voice.ServerError); closing.Error.Code != voice.CodeSessionEnded || !strings.Contains(closing.Error.Message, "without speech") {
		t.Fatalf("the session ended with %+v", closing.Error)
	}
	c.awaitClosed()
	h.awaitRunning(0)
}

func TestAudioAheadOfTheClockWaitsForIt(t *testing.T) {
	const ahead = 200 * time.Millisecond
	limits := worker.DefaultLimits
	limits.Ahead = ahead
	h := newHarnessWithin(t, 4, limits)
	c := h.open(nil)
	c.send(start(firstKey, byHand))
	c.await(voice.ServerSessionCreated)
	// A second of audio at once, and an event behind it whose answer shows
	// when the worker took it up.
	began := time.Now()
	c.send(voice.ClientEvent{Type: voice.ClientAudioAppend, Audio: make([]byte, 2*voice.InputSampleRate)})
	c.send(voice.ClientEvent{Type: voice.ClientAudioCommit})
	c.await(voice.ServerAudioCommitted)
	// The allowance grows back twice as fast as the clock.
	if waited, want := time.Since(began), (time.Second-ahead)/2; waited < want {
		t.Fatalf("the event after a second of audio was taken up after %v, want %v or more", waited, want)
	}
}

func TestSessionEndsWhenItHasLastedAsLongAsItMay(t *testing.T) {
	limits := worker.DefaultLimits
	limits.Lifetime = 600 * time.Millisecond
	h := newHarnessWithin(t, 4, limits)
	c := h.open(nil)
	c.send(start(firstKey, byHand))
	c.await(voice.ServerSessionCreated)
	// A session in use ends too.
	stop := c.keepSending(voice.ClientEvent{Type: voice.ClientAudioClear}, 100*time.Millisecond)
	defer stop()
	if closing := c.await(voice.ServerError); closing.Error.Code != voice.CodeSessionEnded || !strings.Contains(closing.Error.Message, "as long as a session may") {
		t.Fatalf("the session ended with %+v", closing.Error)
	}
	c.awaitClosed()
	h.awaitRunning(0)
}

func TestCallersTheFrontTurnsAway(t *testing.T) {
	h := newHarness(t, 1)
	// A caller without the subprotocol is refused before it counts as a
	// session, so it cannot keep another caller out.
	for _, protocols := range [][]string{nil, {"another-protocol"}} {
		if _, _, err := h.dial(nil, protocols...); err == nil || len(h.front.slots) != 0 {
			t.Fatalf("a caller offering %q was accepted (%v), or took a place", protocols, err)
		}
	}

	c := h.open(nil)
	if err := c.socket.Write(c.ctx, websocket.MessageText, []byte(`{"type":"text"}`)); err != nil {
		t.Fatal(err)
	}
	c.awaitClosed()
	h.awaitRunning(0)

	h.open(nil)
	if _, _, err := h.dial(nil, channel.Subprotocol); err == nil {
		t.Fatal("a caller beyond the limit was accepted")
	}
}

func TestOnlyTheCallerChangesItsCredentialOnceItsChannelIsOpen(t *testing.T) {
	h := newHarness(t, 4)
	c := h.open(nil)
	c.send(start(firstKey, byHand))
	c.await(voice.ServerSessionCreated)
	c.turn()
	// What holds the front's end of the link cannot put another credential
	// in the session: the worker ends it.
	h.mu.Lock()
	front := h.links[0]
	h.mu.Unlock()
	if err := front.Send(link.Credential, []byte("Bearer "+secondKey)); err != nil {
		t.Fatal(err)
	}
	c.awaitClosed()
	h.awaitRunning(0)
	if used := h.services.used(); len(used) != 1 || used[0] != "Bearer "+firstKey {
		t.Fatalf("credentials used upstream: %q", used)
	}
}

func TestCallerWithoutASpareWorkerStartsItsOwn(t *testing.T) {
	h := newHarness(t, 4)
	h.awaitStarts(1)
	held := make(chan struct{})
	h.held.Store(&held)

	opened := make(chan error, 2)
	for range 2 {
		go func() {
			socket, ctx, err := h.dial(nil, channel.Subprotocol)
			if err == nil {
				_, err = channeltest.Call(ctx, channeltest.Socket{Conn: socket}, h.key.PublicKey().Bytes())
			}
			opened <- err
		}()
	}
	// One caller takes the spare worker, which is replaced; the other does
	// not wait for the replacement.
	h.awaitStarts(3)
	close(held)
	for range 2 {
		if err := <-opened; err != nil {
			t.Fatal(err)
		}
	}
}

func TestSilentCallerLosesItsWorker(t *testing.T) {
	h := newHarness(t, 4)
	h.front.startLimit = 100 * time.Millisecond
	socket, ctx, err := h.dial(nil, channel.Subprotocol)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := socket.Read(ctx); err == nil {
		t.Fatal("a caller that sent nothing received a message")
	}
	h.awaitRunning(0)
}

// TestWorkerGetsOneExchange has a worker ask the front twice for the
// enclave's part of a handshake.
func TestWorkerGetsOneExchange(t *testing.T) {
	key, _ := ecdh.X25519().GenerateKey(rand.Reader)
	peer, _ := ecdh.X25519().GenerateKey(rand.Reader)
	answers := make(chan int, 1)
	start := func() (*Worker, error) {
		near, end, err := link.Pair()
		if err != nil {
			return nil, err
		}
		far, err := link.Open(end)
		if err != nil {
			return nil, err
		}
		gone := make(chan struct{})
		go func() {
			defer close(gone)
			far.Send(link.Ready, nil)
			// Wait for the caller, then ask twice.
			if _, _, err := far.Receive(); err != nil {
				return
			}
			count := 0
			for range 2 {
				far.Send(link.Exchange, peer.PublicKey().Bytes())
				if kind, secret, err := far.Receive(); err == nil && kind == link.Exchange && len(secret) == 32 {
					count++
				}
			}
			answers <- count
		}()
		return &Worker{Link: near, Stop: func() { far.Close() }, Gone: gone}, nil
	}
	f := New(key, start, 1, 1)
	ctx, stop := context.WithTimeout(context.Background(), testWait)
	defer stop()
	go f.Run(ctx)
	listener := httptest.NewServer(f.Handler())
	defer listener.Close()
	socket, _, err := websocket.Dial(ctx, listener.URL+PathRealtime, &websocket.DialOptions{Subprotocols: []string{channel.Subprotocol}})
	if err != nil {
		t.Fatal(err)
	}
	defer socket.CloseNow()
	go socket.Read(ctx)
	socket.Write(ctx, websocket.MessageBinary, []byte("first message"))
	select {
	case count := <-answers:
		if count != 1 {
			t.Fatalf("the front answered %d exchanges", count)
		}
	case <-ctx.Done():
		t.Fatal("the worker was not answered")
	}
}
