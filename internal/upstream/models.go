package upstream

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"
)

const (
	// modelsPath lists the router's models, each with how it takes a
	// reasoning effort. It answers without a credential.
	modelsPath = "/v1/models"
	// ModelsLimit bounds a request for the list.
	ModelsLimit = 5 * time.Second
	// modelsFresh is how long a list is used before it is asked for again,
	// in the background, and modelsRetry how long after a list could not
	// be had.
	modelsFresh = 10 * time.Minute
	modelsRetry = time.Minute
	modelsBytes = 4 << 20
	// effortPlaceholder stands for the effort in the fields a model is
	// sent, and effortOff is the effort that switches thinking off.
	effortPlaceholder = "$EFFORT"
	effortOff         = "none"
)

// reasoning is how a model takes a reasoning effort on the chat completions
// endpoint, as the router's list of models has it: the efforts it names, the
// words it uses for the standard ones, and the fields of a request that turn
// its thinking on, with the effort in place of effortPlaceholder, and off.
type reasoning struct {
	efforts   []string
	effortMap map[string]string
	enable    map[string]any
	disable   map[string]any
}

// fields returns what a request for the model holds to ask for effort,
// nothing when it has no way to: a model that cannot stop thinking thinks
// anyway. An effort the model names is sent as it is, a standard one it does
// not name as its word for it, and any other as it is.
func (r reasoning) fields(effort string) map[string]any {
	if effort == effortOff {
		if r.disable != nil {
			return withEffort(r.disable, effortOff)
		}
		if r.enable != nil && slices.Contains(r.efforts, effortOff) {
			return withEffort(r.enable, effortOff)
		}
		return nil
	}
	if r.enable == nil {
		return nil
	}
	word := effort
	if mapped, found := r.effortMap[effort]; found && !slices.Contains(r.efforts, effort) {
		word = mapped
	}
	return withEffort(r.enable, word)
}

// withEffort returns a copy of the fields with the effort in place of
// effortPlaceholder.
func withEffort(fields map[string]any, effort string) map[string]any {
	copied, _ := withEffortIn(fields, effort).(map[string]any)
	return copied
}

func withEffortIn(value any, effort string) any {
	switch value := value.(type) {
	case map[string]any:
		copied := make(map[string]any, len(value))
		for key, inner := range value {
			copied[key] = withEffortIn(inner, effort)
		}
		return copied
	case []any:
		copied := make([]any, len(value))
		for index, inner := range value {
			copied[index] = withEffortIn(inner, effort)
		}
		return copied
	case string:
		return strings.ReplaceAll(value, effortPlaceholder, effort)
	default:
		return value
	}
}

// withFields returns a JSON object with the fields merged into it: an object
// in both is merged in turn, and anything else of the fields replaces what
// the object had.
func withFields(body []byte, fields map[string]any) ([]byte, error) {
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	var object map[string]any
	if err := decoder.Decode(&object); err != nil {
		return nil, err
	}
	merge(object, fields)
	return json.Marshal(object)
}

func merge(into, fields map[string]any) {
	for key, value := range fields {
		inner, isObject := value.(map[string]any)
		held, holds := into[key].(map[string]any)
		if isObject && holds {
			merge(held, inner)
			continue
		}
		into[key] = value
	}
}

// modelList is the part of the router's list of models that says how each
// takes a reasoning effort.
type modelList struct {
	Data []struct {
		ID               string   `json:"id"`
		SupportedEfforts []string `json:"supported_efforts"`
		ReasoningParams  *struct {
			EffortMap map[string]string `json:"effort_map"`
			Params    map[string]struct {
				Enable  map[string]any `json:"enable"`
				Disable map[string]any `json:"disable"`
			} `json:"params"`
		} `json:"reasoning_params"`
	} `json:"data"`
}

// models keeps the router's list of how its models take a reasoning effort.
// Until a list has been had, and for a model it says nothing of, an effort
// is sent as reasoning_effort.
type models struct {
	mu sync.Mutex
	// known is nil until a list has been had.
	known map[string]reasoning
	// had is when the list was had, asked when it was last asked for, and
	// asking is set while it is.
	had, asked time.Time
	asking     bool
}

// wait is how long after the list was last asked for it is asked for again:
// modelsFresh after it was had, modelsRetry after it could not be.
func (m *models) wait() time.Duration {
	if m.had.Before(m.asked) {
		return modelsRetry
	}
	return modelsFresh
}

// LoadModels asks the router for its list of models, unless the list is
// being asked for already.
func (s *Service) LoadModels(ctx context.Context) error {
	m := s.models
	m.mu.Lock()
	if m.asking {
		m.mu.Unlock()
		return nil
	}
	m.asking, m.asked = true, time.Now()
	m.mu.Unlock()
	known, err := s.listModels(ctx)
	m.mu.Lock()
	defer m.mu.Unlock()
	m.asking = false
	if err != nil {
		return err
	}
	m.known, m.had = known, time.Now()
	return nil
}

func (s *Service) listModels(ctx context.Context) (map[string]reasoning, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, s.base+modelsPath, nil)
	if err != nil {
		return nil, err
	}
	response, err := s.client.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("the list of models returned HTTP %d", response.StatusCode)
	}
	var list modelList
	if err := json.NewDecoder(io.LimitReader(response.Body, modelsBytes)).Decode(&list); err != nil {
		return nil, fmt.Errorf("the list of models could not be read: %w", err)
	}
	known := map[string]reasoning{}
	for _, model := range list.Data {
		if model.ReasoningParams == nil {
			continue
		}
		params, found := model.ReasoningParams.Params[chatPath]
		if !found {
			continue
		}
		known[model.ID] = reasoning{
			efforts:   model.SupportedEfforts,
			effortMap: maps.Clone(model.ReasoningParams.EffortMap),
			enable:    params.Enable,
			disable:   params.Disable,
		}
	}
	return known, nil
}

// reasoningOf returns how a model takes a reasoning effort, when the list in
// hand says. A list that is old is asked for again in the background, and
// sooner when it was last asked for in vain, the list in hand kept meanwhile:
// a reply never waits for it.
func (c *caller) reasoningOf(model string) (reasoning, bool) {
	m := c.service.models
	m.mu.Lock()
	due := !m.asking && time.Since(m.asked) >= m.wait()
	r, found := m.known[model]
	m.mu.Unlock()
	if due {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), ModelsLimit)
			defer cancel()
			c.service.LoadModels(ctx)
		}()
	}
	return r, found
}
