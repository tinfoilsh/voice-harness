package voice

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tinfoilsh/voice-harness/internal/speech"
)

const (
	SessionRealtime        = "realtime"
	DefaultModel           = "deepseek-v4-1-flash"
	DefaultReasoningEffort = "none"
	DefaultTranscriber     = "voxtral-mini-4b-realtime"
	DefaultDiarizer        = "nemotron-3-diarization"
	DefaultSpeechModel     = "qwen3-tts"
	DefaultSpeed           = 1.0
	// DefaultMaxOutputTokens bounds a reply unless the client says, and
	// maxOutputTokens is the most it may say.
	DefaultMaxOutputTokens = 1024
	maxOutputTokens        = 4096
	DefaultAssistantName   = "Tinfoil"
	DefaultInstructions    = "You are a helpful voice assistant in a spoken conversation. Your words are converted to speech, " +
		"so answer in plain spoken language without Markdown, lists, emoji, or symbols. Keep answers to one " +
		"to three short sentences unless the user asks for more. The user's words come from speech " +
		"recognition and may contain small errors; infer the intended meaning. A reply of yours that ends " +
		"with an ellipsis in the history was cut off by the user at that point. Use the provided tools " +
		"when they are needed, and never guess their results."

	// reasoningOff is the effort that switches a model's thinking off.
	reasoningOff = "none"

	toolFunction = "function"

	maxNameBytes         = 64
	maxInstructionsBytes = 2 << 20
	maxTools             = 64
	maxQuestionBytes     = 4 << 10
	maxMetadataBytes     = 16 << 10
	maxItems             = 4096
	// MaxTextRunes bounds a typed turn.
	MaxTextRunes = 32000

	// Turn detection, in the time of the caller's audio. Speech opens a
	// segment at the probability startThreshold and counts as someone
	// talking after minSpeech; segmentSilence closes the segment, so that
	// its transcript is ready early. prefixPadding is the audio kept from
	// before a segment, so that its first sounds are not lost.
	startThreshold = 0.5
	// A window inside a segment is silence below stopRatio of the threshold.
	stopRatio      = 0.7
	minSpeech      = 160 * time.Millisecond
	segmentSilence = 320 * time.Millisecond
	prefixPadding  = 320 * time.Millisecond
	// endSilence is the silence that ends a turn.
	endSilence    = 640 * time.Millisecond
	maxEndSilence = 5 * time.Second
	// maxWait is the most silence a turn judged from its words is given.
	maxWait    = 30 * time.Second
	maxPadding = 2 * time.Second
)

// eagerness is, for a turn whose end is judged from its words, the silence
// that ends it, the silence a turn is given to go on when its speaker is not
// waiting for a reply (pause), and the silence it is given when it does not
// sound finished (hold). Only the low eagerness, for someone who thinks
// aloud, has a pause longer than the turn's end.
var eagerness = map[string]struct{ end, pause, hold time.Duration }{
	EagernessHigh:   {480 * time.Millisecond, 480 * time.Millisecond, 1000 * time.Millisecond},
	EagernessMedium: {endSilence, endSilence, 1500 * time.Millisecond},
	EagernessAuto:   {endSilence, endSilence, 1500 * time.Millisecond},
	EagernessLow:    {960 * time.Millisecond, 3 * time.Second, 6 * time.Second},
}

// defaultVoices is the voice a speech model uses when its client names none.
var defaultVoices = map[string]string{
	"qwen3-tts":   "serena",
	"voxtral-tts": "neutral_female",
}

func DefaultSettings() Settings {
	return Settings{
		Type:             SessionRealtime,
		Instructions:     DefaultInstructions,
		Model:            DefaultModel,
		Reasoning:        Reasoning{Effort: DefaultReasoningEffort},
		Tools:            []Tool{},
		OutputModalities: []string{ModalityAudio},
		MaxOutputTokens:  DefaultMaxOutputTokens,
		Include:          []string{},
		Audio: Audio{
			Input: AudioInput{
				Format:        Format{Type: FormatPCM, Rate: InputSampleRate},
				Transcription: Transcription{Model: DefaultTranscriber},
				TurnDetection: &TurnDetection{Type: TurnSemantic, Eagerness: EagernessAuto},
			},
			Output: AudioOutput{
				Format: Format{Type: FormatPCM, Rate: OutputSampleRate},
				Model:  DefaultSpeechModel,
				Voice:  defaultVoices[DefaultSpeechModel],
				Speed:  DefaultSpeed,
			},
		},
		AssistantName: DefaultAssistantName,
		Respond:       RespondAlways,
		Interruptions: InterruptionsAnySpeech,
	}
}

// SettingsFrom is the settings a deployment's sessions start with: the
// defaults, with those the deployment names laid over them as the session
// object of a session.update does, or the defaults alone when it names none.
func SettingsFrom(deployment string) (Settings, error) {
	if named := bytes.TrimSpace([]byte(deployment)); len(named) > 0 && (named[0] != '{' || !json.Valid(named)) {
		return Settings{}, errors.New("the deployment's settings are not one JSON object")
	}
	update, err := parseUpdate(json.RawMessage(deployment))
	if err != nil {
		return Settings{}, err
	}
	return DefaultSettings().with(update)
}

// parseUpdate reads a session.update's settings. A setting this service does
// not have is refused, so that a client learns of it.
func parseUpdate(raw json.RawMessage) (*SettingsUpdate, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	var update SettingsUpdate
	if err := decodeSettings(raw, &update, "the session"); err != nil {
		return nil, err
	}
	return &update, nil
}

// parseResponse reads what a response.create changes for its reply alone.
func parseResponse(raw json.RawMessage) (*SettingsUpdate, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	var update ResponseUpdate
	if err := decodeSettings(raw, &update, "a response"); err != nil {
		return nil, err
	}
	settings := &SettingsUpdate{Instructions: update.Instructions, Model: update.Model, Reasoning: update.Reasoning,
		Tools: update.Tools, OutputModalities: update.OutputModalities, MaxOutputTokens: update.MaxOutputTokens, Metadata: update.Metadata}
	if update.Audio != nil {
		settings.Audio = &AudioUpdate{Output: update.Audio.Output}
	}
	return settings, nil
}

// decodeSettings reads the settings a client names for owner into update.
func decodeSettings(raw json.RawMessage, update any, owner string) error {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(update); err != nil {
		if name, unknown := strings.CutPrefix(err.Error(), "json: unknown field "); unknown {
			return fmt.Errorf("%s has no setting %s", owner, name)
		}
		return fmt.Errorf("%s's settings could not be read", owner)
	}
	return nil
}

// textOnly reports that replies are text, with no audio.
func (c Settings) textOnly() bool {
	return slices.Contains(c.OutputModalities, ModalityText)
}

// with returns the settings an update makes, or why it is refused.
func (c Settings) with(u *SettingsUpdate) (Settings, error) {
	if u == nil {
		return c, nil
	}
	if u.Type != nil && *u.Type != SessionRealtime {
		return c, fmt.Errorf("type must be %s", SessionRealtime)
	}
	if u.Instructions != nil {
		if len(*u.Instructions) > maxInstructionsBytes {
			return c, fmt.Errorf("instructions are longer than %d bytes", maxInstructionsBytes)
		}
		c.Instructions = *u.Instructions
	}
	if len(u.Metadata) > 0 && string(u.Metadata) != "null" {
		var metadata bytes.Buffer
		if u.Metadata[0] != '{' || json.Compact(&metadata, u.Metadata) != nil || metadata.Len() > maxMetadataBytes {
			return c, fmt.Errorf("metadata must be an object of at most %d bytes", maxMetadataBytes)
		}
		// An empty object is no metadata.
		if c.Metadata = nil; metadata.Len() > len("{}") {
			c.Metadata = metadata.Bytes()
		}
	}
	type name struct {
		field string
		value *string
		into  *string
		empty bool
	}
	names := []name{
		{"model", u.Model, &c.Model, false},
		{"assistant_name", u.AssistantName, &c.AssistantName, false},
	}
	if u.Reasoning != nil {
		names = append(names, name{"reasoning.effort", u.Reasoning.Effort, &c.Reasoning.Effort, true})
	}
	var input AudioInputUpdate
	var output AudioOutputUpdate
	if u.Audio != nil && u.Audio.Input != nil {
		input = *u.Audio.Input
	}
	if u.Audio != nil && u.Audio.Output != nil {
		output = *u.Audio.Output
	}
	if input.Transcription != nil {
		names = append(names, name{"audio.input.transcription.model", input.Transcription.Model, &c.Audio.Input.Transcription.Model, false})
	}
	names = append(names,
		name{"audio.output.model", output.Model, &c.Audio.Output.Model, false},
		name{"audio.output.voice", output.Voice, &c.Audio.Output.Voice, false})
	for _, name := range names {
		if name.value == nil {
			continue
		}
		if len(*name.value) > maxNameBytes || !utf8.ValidString(*name.value) || (*name.value == "" && !name.empty) {
			return c, fmt.Errorf("%s must be a name of at most %d bytes", name.field, maxNameBytes)
		}
		*name.into = *name.value
	}
	if output.Model != nil && output.Voice == nil {
		if voice, known := defaultVoices[c.Audio.Output.Model]; known {
			c.Audio.Output.Voice = voice
		}
	}
	if output.Speed != nil {
		if !speech.ValidSpeed(*output.Speed) {
			return c, fmt.Errorf("audio.output.speed must be from %v to %v", speech.MinSpeed, speech.MaxSpeed)
		}
		c.Audio.Output.Speed = *output.Speed
	}
	for _, format := range []struct {
		field string
		value *Format
		rate  int
	}{{"audio.input.format", input.Format, InputSampleRate}, {"audio.output.format", output.Format, OutputSampleRate}} {
		if format.value != nil && (format.value.Type != FormatPCM || format.value.Rate != format.rate) {
			return c, fmt.Errorf("%s must be %s at %d Hz", format.field, FormatPCM, format.rate)
		}
	}
	if len(input.TurnDetection) > 0 {
		detection, err := turnDetection(input.TurnDetection)
		if err != nil {
			return c, err
		}
		c.Audio.Input.TurnDetection = detection
	}
	if len(input.GainControl) > 0 {
		control, err := gainControl(input.GainControl)
		if err != nil {
			return c, err
		}
		c.Audio.Input.GainControl = control
	}
	if len(input.Diarization) > 0 {
		diarization, err := diarization(input.Diarization)
		if err != nil {
			return c, err
		}
		c.Audio.Input.Diarization = diarization
	}
	if u.OutputModalities != nil {
		modalities := *u.OutputModalities
		if len(modalities) != 1 || (modalities[0] != ModalityAudio && modalities[0] != ModalityText) {
			return c, fmt.Errorf(`output_modalities must be ["%s"] or ["%s"]`, ModalityAudio, ModalityText)
		}
		c.OutputModalities = slices.Clone(modalities)
	}
	if u.Include != nil {
		include := slices.Clone(*u.Include)
		slices.Sort(include)
		include = slices.Compact(include)
		for _, name := range include {
			if name != IncludeJudgment && name != IncludeMetrics {
				return c, fmt.Errorf("include takes %s", among([]string{IncludeJudgment, IncludeMetrics}))
			}
		}
		c.Include = include
	}
	if u.MaxOutputTokens != nil {
		if *u.MaxOutputTokens < 1 || *u.MaxOutputTokens > maxOutputTokens {
			return c, fmt.Errorf("max_output_tokens must be from 1 to %d", maxOutputTokens)
		}
		c.MaxOutputTokens = *u.MaxOutputTokens
	}
	for _, choice := range []struct {
		field string
		value *string
		into  *string
		among []string
	}{
		{"respond", u.Respond, &c.Respond, []string{RespondAlways, RespondWhenAddressed, RespondOnRequest, RespondAuto}},
		{"interruptions", u.Interruptions, &c.Interruptions, []string{InterruptionsAnySound, InterruptionsAnySpeech, InterruptionsIntentional, InterruptionsOff}},
	} {
		if choice.value == nil {
			continue
		}
		if !slices.Contains(choice.among, *choice.value) {
			return c, fmt.Errorf("%s must be %s", choice.field, among(choice.among))
		}
		*choice.into = *choice.value
	}
	if u.Tools != nil {
		if len(*u.Tools) > maxTools {
			return c, fmt.Errorf("at most %d tools", maxTools)
		}
		for _, tool := range *u.Tools {
			if tool.Type != toolFunction || tool.Name == "" {
				return c, errors.New(`each tool must have the type "function" and a name`)
			}
			var schema map[string]json.RawMessage
			if len(tool.Parameters) > 0 && json.Unmarshal(tool.Parameters, &schema) != nil {
				return c, errors.New("a tool's parameters must be a JSON Schema object")
			}
		}
		c.Tools = append([]Tool{}, *u.Tools...)
	}
	return c, nil
}

// gainControl reads a gain_control setting: null, or the one type there is.
func gainControl(raw json.RawMessage) (*GainControl, error) {
	if string(bytes.TrimSpace(raw)) == "null" {
		return nil, nil
	}
	var control GainControl
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if decoder.Decode(&control) != nil || control.Type != GainAuto {
		return nil, fmt.Errorf("audio.input.gain_control must be null or an object of the type %s", GainAuto)
	}
	return &control, nil
}

// diarization reads a diarization setting: null, or an object that may name
// the model.
func diarization(raw json.RawMessage) (*Diarization, error) {
	if string(bytes.TrimSpace(raw)) == "null" {
		return nil, nil
	}
	chosen := Diarization{Model: DefaultDiarizer}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if decoder.Decode(&chosen) != nil || chosen.Model == "" || len(chosen.Model) > maxNameBytes || !utf8.ValidString(chosen.Model) {
		return nil, fmt.Errorf("audio.input.diarization must be null or an object with a model's name of at most %d bytes", maxNameBytes)
	}
	return &chosen, nil
}

// turnDetection reads a turn_detection setting: null, or one of the two
// types with what that type takes.
func turnDetection(raw json.RawMessage) (*TurnDetection, error) {
	if string(bytes.TrimSpace(raw)) == "null" {
		return nil, nil
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil {
		return nil, errors.New("audio.input.turn_detection must be an object or null")
	}
	// The Realtime API's two switches are settings of their own here.
	for field, setting := range map[string]string{"create_response": "respond", "interrupt_response": "interruptions"} {
		if _, set := fields[field]; set {
			return nil, fmt.Errorf("audio.input.turn_detection has no %s: use the setting %s", field, setting)
		}
	}
	var detection TurnDetection
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&detection); err != nil {
		if name, unknown := strings.CutPrefix(err.Error(), "json: unknown field "); unknown {
			return nil, fmt.Errorf("audio.input.turn_detection has no setting %s", name)
		}
		return nil, errors.New("audio.input.turn_detection could not be read")
	}
	switch detection.Type {
	case TurnSemantic:
		if detection.Threshold != 0 || detection.PrefixPaddingMS != 0 || detection.SilenceDurationMS != 0 {
			return nil, fmt.Errorf("audio.input.turn_detection of the type %s takes eagerness, question, max_hold_ms and max_pause_ms only", TurnSemantic)
		}
		if detection.Eagerness == "" {
			detection.Eagerness = EagernessAuto
		}
		if _, known := eagerness[detection.Eagerness]; !known {
			return nil, fmt.Errorf("audio.input.turn_detection.eagerness must be %s",
				among([]string{EagernessLow, EagernessMedium, EagernessHigh, EagernessAuto}))
		}
		// Only the low eagerness asks whether the speaker is waiting for a reply.
		if detection.Question != "" && detection.Eagerness != EagernessLow {
			return nil, fmt.Errorf("audio.input.turn_detection.question needs the eagerness %s", EagernessLow)
		}
		if len(detection.Question) > maxQuestionBytes || !utf8.ValidString(detection.Question) {
			return nil, fmt.Errorf("audio.input.turn_detection.question must be text of at most %d bytes", maxQuestionBytes)
		}
		if detection.MaxHoldMS != 0 || detection.MaxPauseMS != 0 {
			if detection.Eagerness != EagernessLow {
				return nil, fmt.Errorf("audio.input.turn_detection.max_hold_ms and max_pause_ms need the eagerness %s", EagernessLow)
			}
			low := eagerness[EagernessLow]
			hold := low.hold
			if detection.MaxHoldMS != 0 {
				hold = time.Duration(detection.MaxHoldMS) * time.Millisecond
				if hold < low.hold || hold > maxWait {
					return nil, fmt.Errorf("audio.input.turn_detection.max_hold_ms must be from %d to %d",
						low.hold.Milliseconds(), maxWait.Milliseconds())
				}
			}
			if pause := time.Duration(detection.MaxPauseMS) * time.Millisecond; detection.MaxPauseMS != 0 && (pause < low.pause || pause > hold) {
				return nil, fmt.Errorf("audio.input.turn_detection.max_pause_ms must be from %d to %d",
					low.pause.Milliseconds(), hold.Milliseconds())
			}
		}
	case TurnSilence:
		if detection.Eagerness != "" || detection.Question != "" || detection.MaxHoldMS != 0 || detection.MaxPauseMS != 0 {
			return nil, fmt.Errorf("audio.input.turn_detection of the type %s takes no eagerness, no question, no max_hold_ms and no max_pause_ms", TurnSilence)
		}
		if detection.Threshold == 0 {
			detection.Threshold = startThreshold
		}
		if detection.PrefixPaddingMS == 0 {
			detection.PrefixPaddingMS = int(prefixPadding.Milliseconds())
		}
		if detection.SilenceDurationMS == 0 {
			detection.SilenceDurationMS = int(endSilence.Milliseconds())
		}
		if !(detection.Threshold > 0 && detection.Threshold < 1) {
			return nil, errors.New("audio.input.turn_detection.threshold must be between 0 and 1")
		}
		if detection.PrefixPaddingMS < 0 || detection.PrefixPaddingMS > int(maxPadding.Milliseconds()) {
			return nil, fmt.Errorf("audio.input.turn_detection.prefix_padding_ms must be at most %d", maxPadding.Milliseconds())
		}
		if detection.SilenceDurationMS < int(minSpeech.Milliseconds()) || detection.SilenceDurationMS > int(maxEndSilence.Milliseconds()) {
			return nil, fmt.Errorf("audio.input.turn_detection.silence_duration_ms must be from %d to %d",
				minSpeech.Milliseconds(), maxEndSilence.Milliseconds())
		}
	default:
		return nil, fmt.Errorf("audio.input.turn_detection.type must be %s", among([]string{TurnSemantic, TurnSilence}))
	}
	return &detection, nil
}

// among lists choices as "a, b or c".
func among(values []string) string {
	last := len(values) - 1
	return strings.Join(values[:last], ", ") + " or " + values[last]
}

// validSegments reports why the parts by speaker that a client gives with a
// message are refused: they label the words of its transcript and add none.
func validSegments(content Content) error {
	if len(content.Segments) == 0 {
		return nil
	}
	var said []string
	for _, part := range content.Segments {
		if len(part.Speaker) > maxNameBytes || !utf8.ValidString(part.Speaker) || strings.ContainsAny(part.Speaker, "\r\n") {
			return fmt.Errorf("a segment's speaker must be a label of at most %d bytes on one line", maxNameBytes)
		}
		said = append(said, strings.Fields(part.Text)...)
	}
	if content.Type != ContentInputAudio || !slices.Equal(said, strings.Fields(content.Transcript)) {
		return errors.New("segments must hold the words of a spoken turn's transcript, in order")
	}
	return nil
}

// validItem reports why an item a client supplies is refused.
func validItem(item *Item) error {
	if item == nil {
		return errors.New("conversation.item.create needs an item")
	}
	switch item.Type {
	case ItemMessage:
		if item.Role != RoleUser && item.Role != RoleAssistant {
			return errors.New("a message's role must be user or assistant")
		}
		if len(item.Content) != 1 || item.text() == "" {
			return errors.New("a message must have one content part with its words")
		}
		if err := validSegments(item.Content[0]); err != nil {
			return err
		}
	case ItemFunctionCall:
		if item.CallID == "" || item.Name == "" {
			return errors.New("a function call must have a call_id and a name")
		}
	case ItemFunctionOut:
		if item.CallID == "" || item.Output == nil {
			return errors.New("a function call's output must have a call_id and an output")
		}
	default:
		return errors.New("an item's type must be message, function_call or function_call_output")
	}
	return nil
}
