package upstream

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/tinfoilsh/voice-harness/internal/voice"
)

const (
	chatPath = "/v1/chat/completions"
	// chatIdle is how long a model turn may stay silent.
	chatIdle = 45 * time.Second
	// maxChatEvent bounds one event of the model's stream.
	maxChatEvent = 1 << 20
	sseData      = "data:"
	sseDone      = "[DONE]"
)

type chatBody struct {
	Model           string            `json:"model"`
	Messages        []voice.Message   `json:"messages"`
	Stream          bool              `json:"stream"`
	StreamOptions   chatStreamOptions `json:"stream_options"`
	MaxTokens       int               `json:"max_tokens"`
	ReasoningEffort string            `json:"reasoning_effort,omitempty"`
	Tools           []json.RawMessage `json:"tools,omitempty"`
	// Metadata is the session's and Audio the voice the reply is spoken
	// with, for the enclave's own service only.
	Metadata json.RawMessage `json:"metadata,omitempty"`
	Audio    *chatAudio      `json:"audio,omitempty"`
}

// chatAudio names a voice as a session's settings do.
type chatAudio struct {
	Output voice.AudioOutput `json:"output"`
}

type chatStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatChunk struct {
	Error json.RawMessage `json:"error"`
	// Audio changes the voice from this event on. Only the enclave's own
	// service is heeded.
	Audio   json.RawMessage `json:"audio"`
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		CompletionTokensDetails struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
}

// unspoken is the messages as a language model takes them: in the chat
// completions format alone, without what was heard part by part.
func unspoken(messages []voice.Message) []voice.Message {
	plain := slices.Clone(messages)
	for index := range plain {
		plain[index].Spoken = nil
	}
	return plain
}

// Chat asks for a reply: of the enclave's own service when it has one, with
// the session's metadata, the voice the reply is spoken with and what was
// heard part by part, and else of the router's language model.
func (c *caller) Chat(ctx context.Context, request voice.ChatRequest, delta func(voice.ChatDelta)) (voice.ChatResult, error) {
	body := chatBody{
		Model: request.Model, Messages: request.Messages, Stream: true, StreamOptions: chatStreamOptions{IncludeUsage: true},
		MaxTokens: request.MaxTokens, ReasoningEffort: request.ReasoningEffort, Tools: request.Tools,
	}
	own := c.service.responder != ""
	// A model of the router is sent the effort the way the router's list of
	// models says it takes one; the enclave's own service is sent it as
	// reasoning_effort, as is a model that the list says nothing of.
	var fields map[string]any
	if own {
		body.Metadata, body.Audio = request.Metadata, &chatAudio{Output: request.Voice}
	} else {
		body.Messages = unspoken(request.Messages)
		if request.ReasoningEffort != "" {
			if reasoning, found := c.reasoningOf(request.Model); found {
				body.ReasoningEffort, fields = "", reasoning.fields(request.ReasoningEffort)
			}
		}
	}
	payload, err := json.Marshal(body)
	if err == nil && len(fields) > 0 {
		payload, err = withFields(payload, fields)
	}
	if err != nil {
		return voice.ChatResult{}, err
	}
	ctx, watch, done := watchIdle(ctx, chatIdle)
	defer done()
	var response *http.Response
	if own {
		response, err = c.ask(ctx, c.service.responder, payload)
	} else {
		response, err = c.post(ctx, chatPath, payload)
	}
	if err != nil {
		return voice.ChatResult{}, fmt.Errorf("the language model could not be reached: %w", err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return voice.ChatResult{}, refusal("the language model", response)
	}
	var result voice.ChatResult
	calls := map[int]*voice.ToolCall{}
	events := bufio.NewScanner(response.Body)
	events.Buffer(nil, maxChatEvent)
	for events.Scan() {
		watch.touch()
		data, found := strings.CutPrefix(events.Text(), sseData)
		if !found {
			continue
		}
		data = strings.TrimSpace(data)
		if data == sseDone {
			break
		}
		var chunk chatChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return voice.ChatResult{}, errors.New("the language model sent an event that is not JSON")
		}
		if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
			return voice.ChatResult{}, fmt.Errorf("the language model failed: %.*s", errorDetailBytes, chunk.Error)
		}
		if chunk.Usage != nil {
			result.ReasoningTokens = chunk.Usage.CompletionTokensDetails.ReasoningTokens
		}
		if own && chunk.Audio != nil {
			var audio struct {
				Output *voice.AudioOutputUpdate `json:"output"`
			}
			if err := json.Unmarshal(chunk.Audio, &audio); err != nil {
				delta(voice.ChatDelta{InvalidVoice: true})
			} else if audio.Output != nil {
				delta(voice.ChatDelta{Voice: audio.Output})
			}
		}
		for _, choice := range chunk.Choices {
			if reasoning := choice.Delta.ReasoningContent + choice.Delta.Reasoning; reasoning != "" {
				delta(voice.ChatDelta{Reasoning: reasoning})
			}
			if choice.Delta.Content != "" {
				delta(voice.ChatDelta{Text: choice.Delta.Content})
			}
			for _, part := range choice.Delta.ToolCalls {
				call := calls[part.Index]
				if call == nil {
					call = &voice.ToolCall{Type: "function"}
					calls[part.Index] = call
				}
				if part.ID != "" {
					call.ID = part.ID
				}
				call.Function.Name += part.Function.Name
				call.Function.Arguments += part.Function.Arguments
			}
			if choice.FinishReason != "" {
				result.FinishReason = choice.FinishReason
			}
		}
	}
	if err := events.Err(); err != nil {
		return voice.ChatResult{}, fmt.Errorf("the language model's reply was cut off: %w", err)
	}
	indexes := make([]int, 0, len(calls))
	for index := range calls {
		indexes = append(indexes, index)
	}
	sort.Ints(indexes)
	for position, index := range indexes {
		call := *calls[index]
		if call.ID == "" {
			call.ID = fmt.Sprintf("call_%d", position)
		}
		if call.Function.Arguments == "" {
			call.Function.Arguments = "{}"
		}
		result.ToolCalls = append(result.ToolCalls, call)
	}
	return result, nil
}
