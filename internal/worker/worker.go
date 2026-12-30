// Package worker serves one caller. The enclave runs each session in a worker
// process of its own, so a caller's speech, conversation and credential are
// in no process that serves someone else, and they are gone when the session
// ends and the process with it.
//
// A worker is the enclave's end of its caller's channel: the front process
// passes it the channel's messages without the means to read them.
package worker

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime/debug"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/net/http/httpguts"

	"github.com/tinfoilsh/voice-harness/internal/channel"
	"github.com/tinfoilsh/voice-harness/internal/confine"
	"github.com/tinfoilsh/voice-harness/internal/link"
	"github.com/tinfoilsh/voice-harness/internal/upstream"
	"github.com/tinfoilsh/voice-harness/internal/voice"
)

const (
	// maxEventBytes bounds one event. A conversation a caller supplies is
	// the largest of them.
	maxEventBytes = 8 << 20
	// maxQueuedBytes bounds the events held for a caller that is not reading.
	maxQueuedBytes = 4 << 20
	// StartLimit is how long a caller has to open its session once its
	// first message has come.
	StartLimit = 10 * time.Second
	// AuthorizeLimit is how long a session may run before a model service
	// has taken its credential.
	AuthorizeLimit = 15 * time.Second
	// IdleLimit is how long a session may go without speech, an event from
	// its client other than audio, or a reply.
	IdleLimit = 30 * time.Minute
	// LifetimeLimit is how long a session may last.
	LifetimeLimit = 12 * time.Hour
	// AheadLimit is how much audio a session may send ahead of the clock,
	// as a client does that sends a recording or what it kept while its
	// connection stalled.
	AheadLimit = 30 * time.Second
	// FarewellLimit is how long a caller has to take what a session that is
	// over still holds for it.
	FarewellLimit = 5 * time.Second
	// maxCredentialBytes bounds a credential.
	maxCredentialBytes = 4096
	// AttestLimit is how long verifying the inference router may take.
	AttestLimit = time.Minute
	// linkDescriptor is where a worker process finds its link to the front.
	linkDescriptor  = 3
	softMemoryBytes = 768 << 20

	bearer = "Bearer "
)

var (
	errSlowCaller = errors.New("the client stopped reading")
	errRefused    = errors.New("the model services refused the credential")
	errUnproven   = errors.New("no model service took the credential in time")
	errCredential = errors.New("the credential is not one a request can carry")
	errIdle       = errors.New("the session went too long without speech, an event or a reply")
	errLifetime   = errors.New("the session lasted as long as a session may")
	errPacket     = errors.New("unexpected packet from the front")
)

// Limits bound how long a session keeps its place: every session holds a
// process and its connections to the model services for as long as it lasts.
type Limits struct {
	// Authorize is how long a session may run before a model service has
	// taken its credential: until then nothing shows that its caller may
	// use the services.
	Authorize time.Duration
	// Idle is how long a session may go without speech, an event from its
	// client other than audio, or a reply.
	Idle time.Duration
	// Lifetime is how long a session may last.
	Lifetime time.Duration
	// Ahead is how much audio a session may send ahead of the clock. Past
	// it the session's events wait for the clock, so that no session has
	// more audio heard than a few microphones would send.
	Ahead time.Duration
	// Farewell is how long a caller has to take what a session that is over
	// still holds for it: a caller that reads slowly keeps its place no
	// longer than that.
	Farewell time.Duration
}

// DefaultLimits are the limits of a session in the enclave.
var DefaultLimits = Limits{Authorize: AuthorizeLimit, Idle: IdleLimit, Lifetime: LifetimeLimit, Ahead: AheadLimit, Farewell: FarewellLimit}

// Services gives the model services as one caller uses them. credential
// returns the caller's current Authorization header; accepted is called when
// a service takes it, and refused when one turns it down.
type Services func(credential func() string, accepted, refused func()) voice.Upstream

// clientEvent is a caller's event with the part that only the worker reads.
type clientEvent struct {
	voice.ClientEvent
	// Credential authorizes the caller with the model services. The first
	// event carries one unless the caller's request did, and that of a later
	// session.update replaces it.
	Credential string `json:"credential,omitempty"`
}

// Run confines the process, verifies the inference router and serves the
// caller the front sends over the inherited link. beside names the services
// of the enclave that the worker uses, and settings are what the session has
// until its caller changes them.
func Run(ctx context.Context, router string, beside Beside, public []byte, settings voice.Settings) error {
	confine.CloseExtraFiles(linkDescriptor)
	debug.SetMemoryLimit(softMemoryBytes)
	ports, err := beside.Ports()
	if err != nil {
		return err
	}
	if err := confine.Worker(ports...); err != nil {
		return fmt.Errorf("confine the worker: %w", err)
	}
	front, err := link.Open(os.NewFile(linkDescriptor, "link"))
	if err != nil {
		return err
	}
	attesting, cancel := context.WithTimeout(ctx, AttestLimit)
	service, err := upstream.Attest(attesting, router)
	cancel()
	if err != nil {
		return fmt.Errorf("verify the inference router: %w", err)
	}
	if beside.Responder != "" {
		service = service.WithResponder(beside.Responder)
	}
	if beside.Credentials != "" {
		service = service.WithAccess(beside.Credentials)
	}
	// The list of how the router's models take a reasoning effort is asked
	// for while the worker waits for its caller; a reply that comes before
	// it is sent its effort as reasoning_effort.
	go func() {
		listing, cancel := context.WithTimeout(ctx, upstream.ModelsLimit)
		defer cancel()
		service.LoadModels(listing)
	}()
	if err := front.Send(link.Ready, nil); err != nil {
		return err
	}
	return Serve(ctx, front, public, service.For, DefaultLimits, settings)
}

// caller is the link as the transport of the caller's channel.
type caller struct {
	link *link.Link
	// arrived is called once, when the caller's first packet comes.
	arrived func()
	once    sync.Once
	// credential is the caller's Authorization header.
	credential atomic.Pointer[string]
	// opened is set by the channel's first message: from then on only the
	// caller, inside its channel, changes the credential.
	opened bool
}

func (c *caller) next() (byte, []byte, error) {
	kind, payload, err := c.link.Receive()
	if err == nil {
		c.once.Do(c.arrived)
	}
	return kind, payload, err
}

func (c *caller) ReadMessage(context.Context) ([]byte, error) {
	for {
		kind, payload, err := c.next()
		if err != nil {
			return nil, err
		}
		switch {
		case kind == link.Message:
			c.opened = true
			return payload, nil
		case kind == link.Credential && !c.opened:
			header := string(payload)
			c.credential.Store(&header)
		default:
			return nil, errPacket
		}
	}
}

func (c *caller) WriteMessage(_ context.Context, message []byte) error {
	return c.link.Send(link.Message, message)
}

// exchange has the front, which holds the enclave's key, do its part of the
// handshake. The worker's own part keeps the session's keys from the front.
func (c *caller) exchange(peer []byte) ([]byte, error) {
	if err := c.link.Send(link.Exchange, peer); err != nil {
		return nil, err
	}
	kind, secret, err := c.next()
	if err != nil {
		return nil, err
	}
	if kind != link.Exchange {
		return nil, errPacket
	}
	return secret, nil
}

// Serve runs one caller's session over the link and returns when it is over.
// public is the enclave's key as the caller verified it. A session that
// passes one of limits is ended. settings are what the session has until its
// caller changes them.
func Serve(ctx context.Context, front *link.Link, public []byte, services Services, limits Limits, settings voice.Settings) error {
	defer front.Close()
	ctx, end := context.WithCancelCause(ctx)
	defer end(nil)
	// Writing to a caller that reads slowly waits for it, whatever ended the
	// session: closing the link ends that wait.
	defer context.AfterFunc(ctx, func() { time.AfterFunc(limits.Farewell, func() { front.Close() }) })()

	from := &caller{link: front}
	var start *time.Timer
	from.arrived = func() { start = time.AfterFunc(StartLimit, func() { front.Close() }) }
	conn, err := channel.Accept(ctx, from, channel.Static{Public: public, Exchange: from.exchange}, maxEventBytes)
	if err != nil {
		return err
	}
	// refuse tells the caller why its session is over.
	refuse := func(message string) error {
		closing, _ := json.Marshal(voice.ServerEvent{Type: voice.ServerError,
			Error: &voice.Error{Type: voice.ErrorInvalidRequest, Code: voice.CodeSessionEnded, Message: message}})
		return conn.Write(ctx, closing)
	}
	data, err := conn.Read(ctx)
	if err != nil {
		return err
	}
	var first clientEvent
	if json.Unmarshal(data, &first) != nil || first.Type != voice.ClientSessionUpdate {
		return refuse("the first event must be " + voice.ClientSessionUpdate)
	}
	if err := from.accept(first.Credential); err != nil {
		return refuse(err.Error())
	}
	if from.credential.Load() == nil {
		return refuse("the first event must carry a credential")
	}

	out := newQueue(maxQueuedBytes)
	idle := time.AfterFunc(limits.Idle, func() { end(errIdle) })
	defer idle.Stop()
	lifetime := time.AfterFunc(limits.Lifetime, func() { end(errLifetime) })
	defer lifetime.Stop()
	emit := func(event voice.ServerEvent) {
		if event.Type == voice.ServerSpeechStarted || event.Type == voice.ServerResponseCreated {
			idle.Reset(limits.Idle)
		}
		data, err := json.Marshal(event)
		if err != nil {
			return
		}
		if !out.put(data) {
			end(errSlowCaller)
		}
	}
	unproven := time.AfterFunc(limits.Authorize, func() { end(errUnproven) })
	defer unproven.Stop()
	model := services(func() string { return *from.credential.Load() }, func() { unproven.Stop() }, func() { end(errRefused) })
	session := voice.NewSession(ctx, model, emit, settings)
	if err := session.Start(first.Session); err != nil {
		return refuse(err.Error())
	}
	defer session.Close()
	start.Stop()

	go func() {
		heard := newPace(limits.Ahead, time.Now())
		for {
			data, err := conn.Read(ctx)
			if err != nil {
				end(nil)
				return
			}
			var event clientEvent
			if json.Unmarshal(data, &event) != nil {
				emit(voice.ServerEvent{Type: voice.ServerError,
					Error: &voice.Error{Type: voice.ErrorInvalidRequest, Code: voice.CodeInvalidEvent, Message: "an event must be a JSON object"}})
				continue
			}
			if event.Type == voice.ClientSessionUpdate {
				if err := from.accept(event.Credential); err != nil {
					end(err)
					return
				}
				if len(event.Session) == 0 {
					continue
				}
			}
			// Audio alone, which a forgotten page keeps sending, does not
			// count as use of the session.
			if event.Type != voice.ClientAudioAppend {
				idle.Reset(limits.Idle)
			}
			session.Handle(event.ClientEvent)
			if event.Type != voice.ClientAudioAppend {
				continue
			}
			if wait := heard.take(lasting(event.Audio), time.Now()); wait > 0 {
				select {
				case <-time.After(wait):
				case <-ctx.Done():
					return
				}
			}
		}
	}()
	for {
		select {
		case <-out.ready:
			for _, event := range out.take() {
				if conn.Write(ctx, event) != nil {
					return nil
				}
			}
		case <-ctx.Done():
			switch reason := context.Cause(ctx); reason {
			case errSlowCaller, errRefused, errUnproven, errCredential, errIdle, errLifetime:
				return refuse(reason.Error())
			}
			return nil
		}
	}
}

// accept takes a credential a caller sent in its channel. One that no
// request could carry as a header is refused: no service would ever answer
// for it.
func (c *caller) accept(credential string) error {
	if credential == "" {
		return nil
	}
	if len(credential) > maxCredentialBytes || !httpguts.ValidHeaderFieldValue(credential) {
		return errCredential
	}
	header := bearer + credential
	c.credential.Store(&header)
	return nil
}
