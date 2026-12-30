// Package upstream reaches the model services a conversation uses: the
// realtime recognizer, the language model, the voice and the diarizer. Every
// request goes to the attested inference router with the caller's own
// credential.
package upstream

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	tinfoil "github.com/tinfoilsh/tinfoil-go"

	"github.com/tinfoilsh/voice-harness/internal/voice"
)

const (
	// routerRepo is the source repository the inference router is verified
	// against.
	routerRepo = "tinfoilsh/confidential-model-router"
	// errorDetailBytes bounds how much of a service's refusal is passed on.
	errorDetailBytes = 300
	// healthPath answers without a credential and without a model service.
	healthPath = "/health"
	// warmAfter is how long the connection may stay unused before a request
	// may find it closed: the client closes it after 90 s.
	warmAfter = time.Minute
	warmLimit = 5 * time.Second
	// A request's body is padded to a multiple of padBlock bytes with
	// padByte, which JSON allows after a value: its size then tells
	// whatever carries the enclave's traffic no more of a sentence's or a
	// turn's length than the block it ends in.
	padBlock = 256
	padByte  = ' '
)

// Service is the inference router, and the enclave's own services for replies
// and credentials when it has them.
type Service struct {
	base   string
	client *http.Client
	// responder is the address replies are asked of in place of the
	// router's language model, access the address a caller's credential is
	// traded at, and beside the client that reaches them.
	responder string
	access    string
	beside    *http.Client
	// models is the router's list of how its models take a reasoning
	// effort, which the services made from this one share.
	models *models
}

// Attest verifies the router enclave at host and returns a service whose
// connections are pinned to the key it attested.
func Attest(ctx context.Context, host string) (*Service, error) {
	verified, err := tinfoil.NewEnclaveHTTPClient(ctx, host, tinfoil.RepoPin{Repo: routerRepo}, &tinfoil.EnclaveOptions{Transport: tinfoil.TLS{}})
	if err != nil {
		return nil, err
	}
	return &Service{base: "https://" + host, client: unredirected(verified.Client), models: &models{}}, nil
}

// Unverified reaches a router at base without attestation, for tests and
// local development.
func Unverified(base string, client *http.Client) *Service {
	return &Service{base: strings.TrimRight(base, "/"), client: unredirected(client), models: &models{}}
}

// WithResponder returns the service with replies asked of the chat
// completions service at address. It belongs to the same enclave as the
// harness, whose measured configuration names it, and is reached without an
// attestation of its own.
func (s *Service) WithResponder(address string) *Service {
	with := *s
	with.responder, with.beside = address, unredirected(&http.Client{})
	return &with
}

// unredirected returns client as one that follows no redirect: a request
// carries its caller's credential and words, and goes nowhere but the address
// it was sent to. A redirect is then an answer like any other refusal.
func unredirected(client *http.Client) *http.Client {
	kept := *client
	kept.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return &kept
}

// For returns the model services as one caller uses them. credential gives
// the caller's current Authorization header, which is sent with every request
// and kept nowhere else. accepted is called when a service takes it, and
// refused when one turns it down.
func (s *Service) For(credential func() string, accepted, refused func()) voice.Upstream {
	return &caller{service: s, credential: credential, accepted: accepted, refused: refused}
}

type caller struct {
	service    *Service
	credential func() string
	accepted   func()
	refused    func()
	// traded is what the model services are shown for the credential, where
	// the enclave trades it; trading guards it and makes one trade at a time.
	trading sync.Mutex
	traded  *access
	// used is when the connection last carried a request, in Unix
	// nanoseconds.
	used atomic.Int64
}

// Warm opens the connection again with a request that costs the router
// nothing, when the connection was left unused for warmAfter.
func (c *caller) Warm(ctx context.Context) {
	if time.Since(time.Unix(0, c.used.Load())) < warmAfter {
		return
	}
	c.used.Store(time.Now().UnixNano())
	ctx, cancel := context.WithTimeout(ctx, warmLimit)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, c.service.base+healthPath, nil)
	if err != nil {
		return
	}
	if response, err := c.service.client.Do(request); err == nil {
		io.Copy(io.Discard, response.Body)
		response.Body.Close()
	}
}

// answered notes the status of the answer of a service that was shown the
// caller's own credential.
func (c *caller) answered(response *http.Response) {
	switch {
	case response.StatusCode == http.StatusUnauthorized:
		c.refused()
	case response.StatusCode < http.StatusMultipleChoices:
		c.accepted()
	}
}

// routed notes the status of a model service's answer. One that refuses what
// was traded a while ago has it traded again, and the credential is not
// refused for it.
func (c *caller) routed(response *http.Response) {
	if response.StatusCode == http.StatusUnauthorized && c.aged() {
		return
	}
	c.answered(response)
}

// padded returns a JSON body with the padding that brings it to a whole
// number of blocks.
func padded(body []byte) []byte {
	short := (padBlock - len(body)%padBlock) % padBlock
	return append(slices.Clip(body), bytes.Repeat([]byte{padByte}, short)...)
}

// post sends a service of the router a JSON body, padded, with what
// authorizes the caller there.
func (c *caller) post(ctx context.Context, path string, body []byte) (*http.Response, error) {
	headers, err := c.shown(ctx)
	if err != nil {
		return nil, err
	}
	c.used.Store(time.Now().UnixNano())
	response, err := c.send(ctx, c.service.client, c.service.base+path, body, headers)
	if err == nil {
		c.routed(response)
	}
	return response, err
}

// ask sends a service of the enclave a JSON body, padded, with the caller's
// own credential.
func (c *caller) ask(ctx context.Context, address string, body []byte) (*http.Response, error) {
	response, err := c.send(ctx, c.service.beside, address, body, http.Header{"Authorization": {c.credential()}})
	if err == nil {
		c.answered(response)
	}
	return response, err
}

func (c *caller) send(ctx context.Context, client *http.Client, address string, body []byte, headers http.Header) (*http.Response, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, address, bytes.NewReader(padded(body)))
	if err != nil {
		return nil, err
	}
	request.Header = headers
	request.Header.Set("Content-Type", "application/json")
	return client.Do(request)
}

// refusal describes a response that is not the stream that was asked for.
func refusal(service string, response *http.Response) error {
	detail, _ := io.ReadAll(io.LimitReader(response.Body, errorDetailBytes))
	return fmt.Errorf("%s returned HTTP %d: %s", service, response.StatusCode, strings.TrimSpace(string(detail)))
}

// idle cancels a request whose stream stays silent for too long.
type idle struct {
	timer  *time.Timer
	within time.Duration
}

func watchIdle(ctx context.Context, within time.Duration) (context.Context, *idle, context.CancelFunc) {
	ctx, cancel := context.WithCancel(ctx)
	watch := &idle{timer: time.AfterFunc(within, cancel), within: within}
	return ctx, watch, func() {
		watch.timer.Stop()
		cancel()
	}
}

func (i *idle) touch() { i.timer.Reset(i.within) }
