// Package front holds the callers' connections. It gives each caller a worker
// process and passes the messages of the caller's channel between the two.
// The messages are sealed between the caller and its worker: the front has
// the enclave's key, with which it does its part of each handshake, but the
// keys of a session are known to the worker alone.
package front

import (
	"context"
	"crypto/ecdh"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/coder/websocket"

	"github.com/tinfoilsh/voice-harness/internal/channel"
	"github.com/tinfoilsh/voice-harness/internal/link"
	"github.com/tinfoilsh/voice-harness/internal/worker"
)

const (
	PathRealtime = "/v1/voice/realtime"
	PathHealth   = "/healthz"

	// waitLimit is how long a caller waits for a worker started for it.
	waitLimit = 10 * time.Second
	// writeLimit is how long a caller may take to accept a message.
	writeLimit = 30 * time.Second
	// pingEvery and pingLimit find the callers that are gone.
	pingEvery = 15 * time.Second
	pingLimit = 10 * time.Second
	// readyLimit is how long a worker may take to become ready.
	readyLimit = 90 * time.Second
	// retryAfter spaces the attempts to start a worker when one fails.
	retryAfter = 2 * time.Second

	reasonBusy = "the service is running as many sessions as it can"

	protocolHeader = "Sec-WebSocket-Protocol"
	maxStderrBytes = 64 << 10
)

// Worker is a process that serves one caller.
type Worker struct {
	Link *link.Link
	// Stop ends the process.
	Stop func()
	// Gone is closed when the process has ended.
	Gone <-chan struct{}
}

// Spawn returns a function that starts a worker by running command. The
// worker inherits its end of the link and nothing of the environment.
func Spawn(command string, arguments ...string) func() (*Worker, error) {
	return func() (*Worker, error) {
		near, far, err := link.Pair()
		if err != nil {
			return nil, err
		}
		stderrR, stderrW, err := os.Pipe()
		if err != nil {
			near.Close()
			far.Close()
			return nil, err
		}
		process := exec.Command(command, arguments...)
		process.Env = []string{}
		process.Stderr = stderrW
		process.ExtraFiles = []*os.File{far}
		err = process.Start()
		far.Close()
		stderrW.Close()
		if err != nil {
			stderrR.Close()
			near.Close()
			return nil, err
		}
		go func() {
			defer stderrR.Close()
			_, _ = io.Copy(os.Stderr, io.LimitReader(stderrR, maxStderrBytes))
			_, _ = io.Copy(io.Discard, stderrR)
		}()
		gone := make(chan struct{})
		go func() {
			process.Wait()
			close(gone)
		}()
		return &Worker{Link: near, Stop: func() { process.Process.Kill() }, Gone: gone}, nil
	}
}

// Front serves callers with the workers it keeps ready.
type Front struct {
	key   *ecdh.PrivateKey
	start func() (*Worker, error)
	spare int
	// slots holds one entry per session under way.
	slots chan struct{}
	// idle hands a ready worker to a caller.
	idle chan *Worker
	// startLimit is how long a caller has to send its first message.
	startLimit time.Duration
	// farewell is how long a caller has to take what its worker left for it
	// when it ended.
	farewell time.Duration
}

// New returns a front that runs at most limit sessions at once and keeps
// spare workers ready for the next callers. key is the enclave's key for the
// callers' channels.
func New(key *ecdh.PrivateKey, start func() (*Worker, error), limit, spare int) *Front {
	return &Front{key: key, start: start, spare: spare, slots: make(chan struct{}, limit), idle: make(chan *Worker), startLimit: worker.StartLimit, farewell: worker.FarewellLimit}
}

// Run keeps the spare workers until ctx ends.
func (f *Front) Run(ctx context.Context) {
	for range f.spare {
		go f.keep(ctx)
	}
	<-ctx.Done()
}

// keep holds one ready worker at a time and replaces each one a caller takes.
func (f *Front) keep(ctx context.Context) {
	for ctx.Err() == nil {
		worker, err := f.ready(readyLimit)
		if err == nil {
			select {
			case f.idle <- worker:
				continue
			case <-worker.Gone:
				worker.Link.Close()
				err = errors.New("the worker ended before it had a caller")
			case <-ctx.Done():
				worker.Stop()
				return
			}
		}
		slog.Error("start a worker", "error", err)
		select {
		case <-time.After(retryAfter):
		case <-ctx.Done():
		}
	}
}

// take gives a caller a ready worker: a spare one, or one started for it when
// callers arrive faster than the spares are replaced.
func (f *Front) take() (*Worker, error) {
	select {
	case worker := <-f.idle:
		return worker, nil
	default:
		return f.ready(waitLimit)
	}
}

func (f *Front) ready(limit time.Duration) (*Worker, error) {
	worker, err := f.start()
	if err != nil {
		return nil, err
	}
	worker.Link.SetReadDeadline(time.Now().Add(limit))
	kind, _, err := worker.Link.Receive()
	worker.Link.SetReadDeadline(time.Time{})
	if err != nil || kind != link.Ready {
		worker.Stop()
		worker.Link.Close()
		return nil, errors.New("the worker did not become ready")
	}
	return worker, nil
}

// offers reports that a request names the channel's subprotocol.
func offers(r *http.Request) bool {
	for _, header := range r.Header.Values(protocolHeader) {
		for name := range strings.SplitSeq(header, ",") {
			if strings.TrimSpace(name) == channel.Subprotocol {
				return true
			}
		}
	}
	return false
}

func (f *Front) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET "+PathRealtime, f.realtime)
	mux.HandleFunc("GET "+PathHealth, func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusNoContent) })
	return mux
}

func (f *Front) realtime(w http.ResponseWriter, r *http.Request) {
	// A caller that cannot open the channel is turned away before it takes
	// the place of one that can.
	if !offers(r) {
		http.Error(w, "the "+channel.Subprotocol+" subprotocol is required", http.StatusBadRequest)
		return
	}
	select {
	case f.slots <- struct{}{}:
		defer func() { <-f.slots }()
	default:
		http.Error(w, reasonBusy, http.StatusServiceUnavailable)
		return
	}
	// Any site may call: nothing a browser attaches on its own authorizes a
	// caller, whose credential travels inside the channel.
	socket, err := websocket.Accept(w, r, &websocket.AcceptOptions{Subprotocols: []string{channel.Subprotocol}, OriginPatterns: []string{"*"}})
	if err != nil {
		return
	}
	defer socket.CloseNow()
	socket.SetReadLimit(channel.MaxMessage)
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()

	worker, err := f.take()
	if err != nil {
		slog.Error("start a worker", "error", err)
		socket.Close(websocket.StatusTryAgainLater, reasonBusy)
		return
	}
	defer worker.Link.Close()
	defer worker.Stop()
	defer context.AfterFunc(ctx, worker.Stop)()
	opened := time.Now()
	slog.Info("session opened", "running", len(f.slots))
	defer func() {
		slog.Info("session closed", "running", len(f.slots)-1, "seconds", int(time.Since(opened).Seconds()))
	}()

	// The request's credential goes to the worker and is kept nowhere here.
	if authorization := r.Header.Get("Authorization"); authorization != "" {
		r.Header.Del("Authorization")
		if worker.Link.Send(link.Credential, []byte(authorization)) != nil {
			return
		}
	}
	go func() {
		defer cancel()
		first, stop := context.WithTimeout(ctx, f.startLimit)
		kind, message, err := socket.Read(first)
		stop()
		for err == nil && kind == websocket.MessageBinary && worker.Link.Send(link.Message, message) == nil {
			kind, message, err = socket.Read(ctx)
		}
	}()
	// A caller that reads slowly does not keep the place of a worker that
	// is gone.
	go func() {
		select {
		case <-worker.Gone:
		case <-ctx.Done():
			return
		}
		select {
		case <-time.After(f.farewell):
			cancel()
		case <-ctx.Done():
		}
	}()
	go func() {
		pings := time.NewTicker(pingEvery)
		defer pings.Stop()
		for {
			select {
			case <-pings.C:
			case <-ctx.Done():
				return
			}
			pinging, stop := context.WithTimeout(ctx, pingLimit)
			err := socket.Ping(pinging)
			stop()
			if err != nil {
				cancel()
				return
			}
		}
	}()

	exchanged := false
	for {
		kind, payload, err := worker.Link.Receive()
		switch {
		case err != nil:
			socket.Close(websocket.StatusNormalClosure, "")
			return
		case kind == link.Message:
			writing, stop := context.WithTimeout(ctx, writeLimit)
			err := socket.Write(writing, websocket.MessageBinary, payload)
			stop()
			if err != nil {
				return
			}
		case kind == link.Exchange && !exchanged:
			// One exchange per worker: a worker cannot use the enclave's
			// key for anything but its own caller's handshake.
			exchanged = true
			secret, err := channel.Exchange(f.key, payload)
			if err != nil || worker.Link.Send(link.Exchange, secret) != nil {
				socket.Close(websocket.StatusPolicyViolation, "the Noise handshake failed")
				return
			}
		default:
			socket.Close(websocket.StatusInternalError, "")
			return
		}
	}
}
