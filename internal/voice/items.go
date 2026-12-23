package voice

import (
	"encoding/json"
	"strconv"
	"strings"
)

const (
	toolCallFunction = "function"
	// Turns that follow each other are one message for the language model:
	// one line each when they may be different people's, and one sentence
	// when the caller went on after a reply nobody heard.
	lineSeparator = "\n"
	wordSeparator = " "
)

// text is the words of a message.
func (item *Item) text() string {
	if len(item.Content) == 0 {
		return ""
	}
	if item.Content[0].Text != "" {
		return item.Content[0].Text
	}
	return item.Content[0].Transcript
}

func spokenItem(id, role, words string, segments []Segment) Item {
	kind := ContentInputAudio
	if role == RoleAssistant {
		kind = ContentOutputAudio
	}
	return Item{ID: id, Type: ItemMessage, Role: role, Status: ItemCompleted,
		Content: []Content{{Type: kind, Transcript: words, Segments: segments}}}
}

// newItemID names the next item of the conversation. Session.mu is held.
func (s *Session) newItemID() string {
	s.itemCount++
	return "item_" + strconv.Itoa(s.itemCount)
}

// chatMessages is the conversation as the language model reads it. With
// label each spoken line starts with who said it, and a user's message also
// holds what was heard part by part. With lines turns that follow each other
// stay on lines of their own.
func chatMessages(items []Item, label, lines bool) []Message {
	separator := wordSeparator
	if lines {
		separator = lineSeparator
	}
	var messages []Message
	// calling is the assistant message that function calls are added to.
	calling := -1
	for _, item := range items {
		switch item.Type {
		case ItemMessage:
			words := item.text()
			calling = -1
			if item.Role == RoleAssistant {
				calling = len(messages)
				messages = append(messages, Message{Role: RoleAssistant, Content: &words})
				continue
			}
			var spoken []SpokenPart
			if label {
				words, spoken = spokenLines(item), spokenParts(item)
			}
			if last := len(messages) - 1; last >= 0 && messages[last].Role == RoleUser {
				joined := strings.TrimSpace(*messages[last].Content + separator + words)
				messages[last].Content = &joined
				messages[last].Spoken = append(messages[last].Spoken, spoken...)
				continue
			}
			messages = append(messages, Message{Role: RoleUser, Content: &words, Spoken: spoken})
		case ItemFunctionCall:
			if calling < 0 {
				calling = len(messages)
				messages = append(messages, Message{Role: RoleAssistant})
			}
			messages[calling].ToolCalls = append(messages[calling].ToolCalls, ToolCall{
				ID: item.CallID, Type: toolCallFunction, Function: ToolFunction{Name: item.Name, Arguments: item.Arguments},
			})
		case ItemFunctionOut:
			calling = -1
			messages = append(messages, Message{Role: "tool", ToolCallID: item.CallID, Content: item.Output})
		}
	}
	return messages
}

// chatTools gives the tools in the chat completions format.
func chatTools(tools []Tool) []json.RawMessage {
	definitions := make([]json.RawMessage, 0, len(tools))
	for _, tool := range tools {
		definition, err := json.Marshal(map[string]any{"type": toolFunction, "function": map[string]any{
			"name": tool.Name, "description": tool.Description, "parameters": tool.Parameters,
		}})
		if err == nil {
			definitions = append(definitions, definition)
		}
	}
	return definitions
}
