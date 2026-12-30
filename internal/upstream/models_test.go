package upstream

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/tinfoilsh/voice-harness/internal/voice"
)

// testModels is the router's list of models as it was, in part.
const testModels = `{"data":[
{"id":"inkling-2-small","supported_efforts":["none","minimal","low","medium","high","xhigh","max"],"reasoning_params":{"effort_map":{"high":"max","low":"low","medium":"high"},"params":{"/v1/chat/completions":{"enable":{"chat_template_kwargs":{"reasoning_effort":"$EFFORT"}}},"/v1/responses":{"enable":{"chat_template_kwargs":{"reasoning_effort":"$EFFORT"}}}}}},
{"id":"deepseek-v4-1-flash","supported_efforts":["none","low","high","xhigh","max"],"reasoning_params":{"effort_map":{"high":"xhigh","low":"low","medium":"high"},"params":{"/v1/chat/completions":{"disable":{"chat_template_kwargs":{"thinking":false}},"enable":{"chat_template_kwargs":{"reasoning_effort":"$EFFORT","thinking":true}}}}}},
{"id":"glm-5-3","supported_efforts":["low","high","max"],"reasoning_params":{"effort_map":{"high":"max","low":"low","medium":"high"},"params":{"/v1/chat/completions":{"enable":{"chat_template_kwargs":{"reasoning_effort":"$EFFORT"}}}}}},
{"id":"gemma4-31b","supported_efforts":["none","minimal","low","medium","high","xhigh","max"],"reasoning_params":{"params":{"/v1/chat/completions":{"disable":{"chat_template_kwargs":{"enable_thinking":false}},"enable":{"chat_template_kwargs":{"enable_thinking":true}}}}}},
{"id":"gpt-oss-120b","supported_efforts":["low","medium","high"],"reasoning_params":null}
]}`

// modelRouter stands in for a router whose list of models answers with
// status and list, and returns the service and the bodies of the chat
// requests it was sent.
func modelRouter(t *testing.T, status int, list string) (*Service, func() []map[string]any) {
	t.Helper()
	var mu sync.Mutex
	var sent []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case modelsPath:
			if r.Method != http.MethodGet || r.Header.Get("Authorization") != "" {
				t.Errorf("the list of models was asked for with %s and %q", r.Method, r.Header.Get("Authorization"))
			}
			w.WriteHeader(status)
			fmt.Fprint(w, list)
		case chatPath:
			if r.Header.Get("Authorization") != testCredential {
				http.Error(w, "missing credential", http.StatusUnauthorized)
				return
			}
			var body map[string]any
			json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			sent = append(sent, body)
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: %s\n\ndata: %s\n\n", `{"choices":[{"delta":{"content":"Hi."}}]}`, sseDone)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(server.Close)
	return Unverified(server.URL, server.Client()), func() []map[string]any {
		mu.Lock()
		defer mu.Unlock()
		return append([]map[string]any(nil), sent...)
	}
}

func ask(t *testing.T, up voice.Upstream, model, effort string) {
	t.Helper()
	question := "Hi"
	if _, err := up.Chat(context.Background(), voice.ChatRequest{
		Model: model, Messages: []voice.Message{{Role: "user", Content: &question}}, ReasoningEffort: effort, MaxTokens: 50,
	}, func(voice.ChatDelta) {}); err != nil {
		t.Fatal(err)
	}
}

func TestEffortIsSentTheWayTheModelTakesIt(t *testing.T) {
	service, sent := modelRouter(t, http.StatusOK, testModels)
	if err := service.LoadModels(context.Background()); err != nil {
		t.Fatal(err)
	}
	up := service.For(func() string { return testCredential }, func() {}, func() {})
	cases := []struct {
		model, effort string
		// kwargs is the chat_template_kwargs the model is sent, and
		// topLevel the reasoning_effort.
		kwargs   map[string]any
		topLevel any
	}{
		{"inkling-2-small", "max", map[string]any{"reasoning_effort": "max"}, nil},
		{"inkling-2-small", "none", map[string]any{"reasoning_effort": "none"}, nil},
		{"inkling-2-small", "", nil, nil},
		{"deepseek-v4-1-flash", "none", map[string]any{"thinking": false}, nil},
		{"deepseek-v4-1-flash", "high", map[string]any{"reasoning_effort": "high", "thinking": true}, nil},
		{"deepseek-v4-1-flash", "medium", map[string]any{"reasoning_effort": "high", "thinking": true}, nil},
		{"glm-5-3", "medium", map[string]any{"reasoning_effort": "high"}, nil},
		{"glm-5-3", "none", nil, nil},
		{"gemma4-31b", "high", map[string]any{"enable_thinking": true}, nil},
		{"gemma4-31b", "none", map[string]any{"enable_thinking": false}, nil},
		{"gpt-oss-120b", "low", nil, "low"},
		{"a-model-the-list-does-not-have", "high", nil, "high"},
	}
	for index, c := range cases {
		ask(t, up, c.model, c.effort)
		body := sent()[index]
		kwargs, _ := body["chat_template_kwargs"].(map[string]any)
		if !reflect.DeepEqual(kwargs, c.kwargs) && (len(kwargs) != 0 || len(c.kwargs) != 0) {
			t.Errorf("%s at %q was sent chat_template_kwargs %v, want %v", c.model, c.effort, kwargs, c.kwargs)
		}
		if body["reasoning_effort"] != c.topLevel {
			t.Errorf("%s at %q was sent reasoning_effort %v, want %v", c.model, c.effort, body["reasoning_effort"], c.topLevel)
		}
		if body["model"] != c.model || body["max_tokens"] != float64(50) || body["stream"] != true {
			t.Errorf("%s at %q: the rest of the request was %v", c.model, c.effort, body)
		}
	}
}

func TestEffortIsSentAsBeforeWithoutTheList(t *testing.T) {
	service, sent := modelRouter(t, http.StatusServiceUnavailable, "down")
	if err := service.LoadModels(context.Background()); err == nil {
		t.Fatal("a list that could not be had was taken")
	}
	up := service.For(func() string { return testCredential }, func() {}, func() {})
	ask(t, up, "inkling-2-small", "max")
	if body := sent()[0]; body["reasoning_effort"] != "max" || body["chat_template_kwargs"] != nil {
		t.Fatalf("request %v", body)
	}
}

func TestAListThatCouldNotBeRefreshedIsAskedForAgainSoon(t *testing.T) {
	m := &models{}
	// Never asked for: asked for at once.
	if wait := m.wait(); time.Since(m.asked) < wait {
		t.Fatalf("a list never asked for waits %v", wait)
	}
	m.asked = time.Now().Add(-time.Second)
	m.known, m.had = map[string]reasoning{}, time.Now()
	if wait := m.wait(); wait != modelsFresh {
		t.Fatalf("a list just had waits %v", wait)
	}
	// A refresh fails: the list in hand is kept, and asked for again soon.
	m.asked = time.Now()
	if wait := m.wait(); wait != modelsRetry || m.known == nil {
		t.Fatalf("a list that could not be refreshed waits %v", wait)
	}
}

func TestTheListIsAskedForWithoutHoldingAReply(t *testing.T) {
	service, sent := modelRouter(t, http.StatusOK, testModels)
	up := service.For(func() string { return testCredential }, func() {}, func() {})
	// The first reply goes before the list is had, and asks for it.
	ask(t, up, "inkling-2-small", "max")
	if body := sent()[0]; body["reasoning_effort"] != "max" {
		t.Fatalf("request %v", body)
	}
	deadline := time.Now().Add(testWait)
	for {
		service.models.mu.Lock()
		had := service.models.known != nil
		service.models.mu.Unlock()
		if had {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the list of models was not asked for")
		}
		time.Sleep(10 * time.Millisecond)
	}
	ask(t, up, "inkling-2-small", "max")
	body := sent()[1]
	if kwargs, _ := body["chat_template_kwargs"].(map[string]any); kwargs["reasoning_effort"] != "max" || body["reasoning_effort"] != nil {
		t.Fatalf("request %v", body)
	}
}
