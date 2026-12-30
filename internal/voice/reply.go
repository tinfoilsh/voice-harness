package voice

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/tinfoilsh/voice-harness/internal/speech"
)

const (
	// A reply's tokens are bounded by its settings, and thinking counts
	// against the bound, so thinking gets its own allowance on top. At a
	// high effort a model thinks well past a few thousand tokens, and a
	// reply whose thinking reaches the bound is cut short or says nothing.
	maxReasoningTokens = 16384
	maxToolRounds      = 4
	// sentencePause is the silence between two sentences of a reply. A voice
	// that is asked for one sentence at a time returns each without the
	// pause it leaves between the sentences of one request, about half a
	// second with what its audio already holds at both ends.
	sentencePause = 400 * time.Millisecond
	// speechLead is how far synthesis runs ahead of playback, so little is
	// wasted when a reply is interrupted.
	speechLead    = 12 * time.Second
	playbackPoll  = 100 * time.Millisecond
	playbackStall = 20 * time.Second
	// drainGrace is how long past a reply's remaining audio the session
	// waits to hear that playback finished.
	drainGrace = 4 * time.Second
	// stopWait is how long an interrupted reply waits for the client to say
	// where playback stopped.
	stopWait = 800 * time.Millisecond
	toolWait = 30 * time.Second
	// audibleLevel is the sample magnitude above which audio is not silence.
	audibleLevel  = 300
	sentenceQueue = 256

	statusRunning  = "running"
	statusStopping = "stopping"
	statusPassed   = "passed"

	toolInterrupted = `{"error":"the reply was interrupted before the tool returned"}`
	toolTimedOut    = `{"error":"the tool did not return in time"}`

	finishLength = "length"

	// notPlayed is where a text reply's playback is said to have stopped.
	notPlayed = "a text reply is not played"

	responseObject = "realtime.response"
	samplesPerMS   = OutputSampleRate / 1000
)

var errReplyRunning = errors.New("the conversation cannot be changed while a reply is running")

// reply is the assistant's answer to a turn. Session.mu guards its fields
// below the channels.
type reply struct {
	id       string
	settings Settings
	// item is the spoken turn the reply answers, and turns how many items at
	// the end of the conversation that turn is: more than one when the
	// caller went on after a reply nobody heard. latest is their words.
	item   string
	turns  int
	latest string
	// room has the reply written for several people, of whom not everyone
	// speaks to the assistant: Session.room at the reply's start.
	room bool
	// The decision model is asked whether the turn was meant for the
	// assistant and whether it was finished. A turn that is not is given
	// hold to go on.
	askAddressed bool
	askComplete  bool
	askInvited   bool
	// invited is the question that tells whether the speaker is waiting for
	// a reply: the application's, or the harness's own.
	invited string
	// hold is how much longer a turn that does not sound finished is given
	// to go on, and pause how much longer one whose speaker is not waiting
	// for a reply. maxHold and maxPause are what they grow to when the
	// decision model is sure; without the settings they are the same.
	hold     time.Duration
	pause    time.Duration
	maxHold  time.Duration
	maxPause time.Duration
	began    time.Time
	ctx      context.Context
	cancel   context.CancelFunc
	// finished closes once nothing works on the reply any more.
	finished  chan struct{}
	drained   chan struct{}
	drainOnce sync.Once
	stopped   chan int
	// decided closes with the verdict on the turn; speak is set before it.
	// A reply whose turn is not judged starts decided.
	decided chan struct{}
	speak   bool

	status   string
	judgment *Judgment
	rounds   []*round
	chunks   []*speech.Chunk
	// voice is what the reply's next sentence is spoken with: the settings'
	// voice, until the enclave's own service changes it.
	voice          AudioOutput
	clientSetVoice bool
	// The client reports when playback starts and where it ends. In between
	// the reply is audible, and its position follows the clock.
	audioSamples int
	played       int
	audible      bool
	audibleSince time.Time
	// quiet is when the reply was last heard to stop being played.
	quiet           time.Time
	onset           int
	playbackStarted bool
	// asked is set once the reply is to be stopped.
	asked bool
	// ducked is set while the client plays the reply lower.
	ducked bool
	// cut is set when the model reached its token limit, with what to say
	// of it.
	cut             string
	waits           map[string]chan string
	reasoningTokens int
	timings         map[string]float64
	speech          []SpeechTiming
}

// heardLocked is how much of the reply's audio the client has played, as far
// as the session knows.
func (r *reply) heardLocked() int {
	if !r.audible {
		return r.played
	}
	return min(r.audioSamples, r.played+int(time.Since(r.audibleSince).Seconds()*OutputSampleRate))
}

// round is one model turn of a reply: its text, and the tools it called.
// item names the text in the conversation, and callItems each call.
type round struct {
	item      string
	text      string
	calls     []ToolCall
	callItems []string
	results   map[string]string
	finished  bool
}

// sentence is a sentence of a reply, and the voice that speaks it.
type sentence struct {
	round int
	text  string
	voice AudioOutput
}

func (r *reply) markLocked(name string) {
	if _, marked := r.timings[name]; !marked {
		r.timings[name] = r.sinceBegan()
	}
}

func (r *reply) sinceBegan() float64 {
	return float64(time.Since(r.began).Microseconds()) / 1000
}

func (s *Session) mark(r *reply, name string) {
	s.mu.Lock()
	r.markLocked(name)
	s.mu.Unlock()
}

// startReply answers the conversation, after adding item to it as the
// caller's turn when there is one. A spoken turn's reply is produced at once
// and held until the decision model has judged the turn, where the settings
// ask for that; a reply the client asks for is always given, with the
// settings of its own when the client named some.
func (s *Session) startReply(item *Item, spoken bool, own *Settings) {
	if !s.lockFlow(s.ctx) {
		return
	}
	defer s.unlockFlow()
	s.mu.Lock()
	current := s.reply
	s.mu.Unlock()
	if current != nil {
		reason := ReasonClientCancelled
		if spoken {
			reason = ReasonTurnDetected
		}
		s.interruptLocked(current, reason)
	}
	s.mu.Lock()
	settings := s.settings
	if own != nil {
		settings = *own
	}
	turns := 0
	if spoken {
		turns = s.continued
		if item != nil {
			turns++
		}
	}
	s.continued = 0
	if item != nil {
		s.items = append(s.items, *item)
	}
	s.replies++
	ctx, cancel := context.WithCancel(s.ctx)
	r := &reply{
		id: "resp_" + strconv.Itoa(s.replies), settings: settings, turns: turns, began: time.Now(),
		ctx: ctx, cancel: cancel, finished: make(chan struct{}), drained: make(chan struct{}), stopped: make(chan int, 1),
		decided: make(chan struct{}),
		status:  statusRunning, onset: -1, waits: map[string]chan string{}, timings: map[string]float64{},
		voice: settings.Audio.Output,
	}
	if item != nil {
		r.item = item.ID
	} else if spoken && len(s.items) > 0 {
		r.item = s.items[len(s.items)-1].ID
	}
	detection := settings.Audio.Input.TurnDetection
	r.room = s.room(settings, item)
	r.askAddressed = spoken && r.room
	if spoken && detection != nil && detection.Type == TurnSemantic {
		silence := eagerness[detection.Eagerness]
		r.askComplete = true
		r.hold = silence.hold - silence.end
		r.pause = silence.pause - silence.end
		r.maxHold, r.maxPause = r.hold, r.pause
		if detection.MaxHoldMS != 0 {
			r.maxHold = time.Duration(detection.MaxHoldMS)*time.Millisecond - silence.end
		}
		if detection.MaxPauseMS != 0 {
			r.maxPause = time.Duration(detection.MaxPauseMS)*time.Millisecond - silence.end
		}
		r.askInvited = r.pause > 0
		r.invited = detection.Question
		if r.invited == "" {
			r.invited = fmt.Sprintf(invitedQuestion, settings.AssistantName)
		}
	}
	judged := r.askAddressed || r.askComplete
	var input string
	if judged {
		// The turn to judge is the caller's last words, with what they said
		// before a reply nobody heard.
		from := len(s.items)
		for from > 0 && len(s.items)-from < turns && s.items[from-1].Type == ItemMessage && s.items[from-1].Role == RoleUser {
			from--
		}
		var said []string
		for _, part := range s.items[from:] {
			said = append(said, part.text())
		}
		r.latest = strings.Join(said, wordSeparator)
		header := talkHeader
		if r.askAddressed {
			header = roomHeader
		}
		input = transcript(header, settings.AssistantName, s.items[:from], "", r.latest)
	}
	r.speak = !judged
	s.reply = r
	s.mu.Unlock()
	if item != nil {
		s.emit(ServerEvent{Type: ServerItemDone, Item: item})
	}
	if judged {
		s.tasks.Go(func() { s.judge(r, input) })
	} else {
		close(r.decided)
		s.announce(r)
	}
	s.tasks.Go(func() { s.run(r) })
}

// announce tells the client that a reply is on its way.
func (s *Session) announce(r *reply) {
	s.mu.Lock()
	judgment := r.judgment
	s.mu.Unlock()
	s.emit(ServerEvent{Type: ServerResponseCreated, Response: &Response{
		ID: r.id, Object: responseObject, Status: StatusInProgress, Output: []Item{}, OutputModalities: r.settings.OutputModalities,
		Judgment: judgment,
	}})
}

// run produces a reply and, unless it is interrupted, finishes it once the
// client has played it.
func (s *Session) run(r *reply) {
	defer close(r.finished)
	defer r.cancel()
	sentences := make(chan sentence, sentenceQueue)
	spoken := make(chan error, 1)
	go func() { spoken <- s.speak(r, sentences) }()
	failure := s.converse(r, sentences)
	close(sentences)
	if err := <-spoken; failure == nil {
		failure = err
	}
	if r.ctx.Err() != nil {
		return
	}
	written := r.settings.textOnly()
	s.mu.Lock()
	if !written {
		r.markLocked("audio_end")
	}
	samples := r.audioSamples
	remaining := time.Duration(r.audioSamples-r.heardLocked()) * time.Second / OutputSampleRate
	s.mu.Unlock()
	if !written {
		s.emit(ServerEvent{Type: ServerAudioDone, ResponseID: r.id})
	}
	confirmed := true
	if samples > 0 {
		timeout := time.NewTimer(remaining + drainGrace)
		defer timeout.Stop()
		select {
		case <-r.drained:
		case <-timeout.C:
			confirmed = false
		case <-r.ctx.Done():
			return
		}
	}
	if !s.lockFlow(r.ctx) {
		return
	}
	defer s.unlockFlow()
	s.mu.Lock()
	running := r.status == statusRunning
	played := r.heardLocked()
	r.played = played
	r.hushLocked()
	s.mu.Unlock()
	if !running {
		return
	}
	status, reason := StatusCompleted, "played to the end"
	if failure != nil {
		status, reason = StatusFailed, failure.Error()
	}
	if written {
		s.finish(r, status, reason, 0, notPlayed)
	} else if confirmed {
		s.finish(r, status, reason, samples, "the client finished playback")
	} else {
		s.finish(r, status, reason, played, "estimated from the playback clock (the end of playback was not confirmed)")
	}
}

// converse runs model turns until one calls no tool, passing each finished
// sentence on to be spoken. Nothing of a reply is shown, spoken or run as a
// tool before the reply is admitted.
func (s *Session) converse(r *reply, sentences chan<- sentence) error {
	instructions := r.settings.Instructions
	room, label := r.room, r.settings.Audio.Input.Diarization != nil
	if room {
		unlabeled := roomUnlabeled
		if label {
			unlabeled = ""
		}
		instructions += "\n\n" + fmt.Sprintf(roomInstructions, r.settings.AssistantName, unlabeled)
	}
	if label {
		instructions += "\n\n" + speakerInstructions
	}
	s.mu.Lock()
	messages := append([]Message{{Role: "system", Content: &instructions}}, chatMessages(s.items, label, room || label)...)
	s.mu.Unlock()
	tools := chatTools(r.settings.Tools)
	written := r.settings.textOnly()
	limit := r.settings.MaxOutputTokens
	if r.settings.Reasoning.Effort != reasoningOff {
		limit += maxReasoningTokens
	}
	for index := range maxToolRounds {
		current := &round{results: map[string]string{}}
		s.mu.Lock()
		r.rounds = append(r.rounds, current)
		r.markLocked(numbered("llm_request", index))
		voice := r.voice
		s.mu.Unlock()
		var chunker speech.Chunker
		pass := func(chunks []string) error {
			for _, chunk := range chunks {
				s.mu.Lock()
				r.markLocked("first_sentence")
				voice := r.voice
				s.mu.Unlock()
				select {
				case sentences <- sentence{round: index, text: chunk, voice: voice}:
				case <-r.ctx.Done():
					return r.ctx.Err()
				}
			}
			return nil
		}
		var passErr error
		result, err := s.up.Chat(r.ctx, ChatRequest{
			Model: r.settings.Model, Messages: messages, Tools: tools,
			ReasoningEffort: r.settings.Reasoning.Effort, MaxTokens: limit, Metadata: r.settings.Metadata, Voice: voice,
		}, func(delta ChatDelta) {
			if delta.Reasoning != "" {
				s.mark(r, "llm_first_reasoning")
			}
			if delta.Text != "" {
				s.mark(r, "llm_first_text")
			}
			if !r.admitted() {
				return
			}
			if delta.Reasoning != "" {
				s.emit(ServerEvent{Type: ServerReasoningDelta, ResponseID: r.id, Delta: delta.Reasoning})
			}
			if delta.InvalidVoice {
				s.fail(CodeResponse, "the reply specified an invalid audio.output", "")
			} else if delta.Voice != nil {
				s.revoice(r, *delta.Voice)
			}
			if delta.Text == "" || passErr != nil {
				return
			}
			s.mu.Lock()
			first := current.item == ""
			if first {
				current.item = s.newItemID()
			}
			current.text += delta.Text
			s.mu.Unlock()
			if first {
				s.emit(ServerEvent{Type: ServerOutputItemAdded, ResponseID: r.id,
					Item: &Item{ID: current.item, Type: ItemMessage, Role: RoleAssistant, Status: StatusInProgress}})
			}
			if written {
				s.emit(ServerEvent{Type: ServerWrittenDelta, ResponseID: r.id, ItemID: current.item, Delta: delta.Text})
				return
			}
			s.emit(ServerEvent{Type: ServerTextDelta, ResponseID: r.id, ItemID: current.item, Delta: delta.Text})
			passErr = pass(chunker.Feed(delta.Text))
		})
		if !r.admitted() {
			return r.ctx.Err()
		}
		if err == nil {
			err = passErr
		}
		if err != nil {
			return err
		}
		if err := pass(chunker.Flush()); err != nil {
			return err
		}
		s.mu.Lock()
		current.finished = true
		r.reasoningTokens += result.ReasoningTokens
		r.markLocked(numbered("llm_done", index))
		text := strings.TrimSpace(current.text)
		s.mu.Unlock()
		if written && text != "" {
			s.emit(ServerEvent{Type: ServerWrittenDone, ResponseID: r.id, ItemID: current.item, Text: text})
		}
		if len(result.ToolCalls) == 0 {
			if result.FinishReason == finishLength {
				cut := fmt.Sprintf("the reply reached its limit of %d tokens and ends there", limit)
				if text == "" {
					cut = fmt.Sprintf("the model used all %d tokens thinking and gave no reply; lower the reasoning effort", limit)
				}
				s.mu.Lock()
				r.cut = cut
				s.mu.Unlock()
			}
			return nil
		}
		results, err := s.callTools(r, current, result.ToolCalls)
		if err != nil {
			return err
		}
		s.mark(r, "first_tool_done")
		assistant := Message{Role: "assistant", ToolCalls: result.ToolCalls}
		if text != "" {
			assistant.Content = &text
		}
		messages = append(append(messages, assistant), results...)
	}
	return errors.New("the model kept calling tools; the reply ends here")
}

// revoice changes a reply's voice on the word of the enclave's own service,
// which wrote the change into the reply: the sentences the reply has yet to
// finish are spoken with it. The replies after it are too once the reply is
// finished, see finish. A voice the settings do not take is left as it was.
func (s *Session) revoice(r *reply, change AudioOutputUpdate) {
	change.Format = nil
	s.mu.Lock()
	settings := r.settings
	settings.Audio.Output = r.voice
	settings, err := settings.with(&SettingsUpdate{Audio: &AudioUpdate{Output: &change}})
	if err == nil {
		r.voice = settings.Audio.Output
	}
	s.mu.Unlock()
	if err != nil {
		s.emit(ServerEvent{Type: ServerError, Error: &Error{Type: ErrorServer, Code: CodeResponse, Message: "the reply asked for a voice the session cannot take: " + err.Error()}})
	}
}

func numbered(name string, index int) string {
	if index == 0 {
		return name
	}
	return name + "_" + strconv.Itoa(index)
}

// callTools asks the client to run a round's tools and waits for each
// result, toolWait for all of them. Once asked, the calls stay in the
// conversation: the client may have run them even if the reply is
// interrupted. A call is among the reply's waits only while its result is
// awaited.
func (s *Session) callTools(r *reply, current *round, calls []ToolCall) ([]Message, error) {
	waits := make([]chan string, len(calls))
	s.mu.Lock()
	current.calls = calls
	for i, call := range calls {
		waits[i] = make(chan string, 1)
		r.waits[call.ID] = waits[i]
		current.callItems = append(current.callItems, s.newItemID())
	}
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		for _, call := range calls {
			delete(r.waits, call.ID)
		}
		s.mu.Unlock()
	}()
	for i, call := range calls {
		s.emit(ServerEvent{Type: ServerFunctionCall, ResponseID: r.id, ItemID: current.callItems[i],
			CallID: call.ID, Name: call.Function.Name, Arguments: call.Function.Arguments})
	}
	late := make(chan struct{})
	defer time.AfterFunc(toolWait, func() { close(late) }).Stop()
	results := make([]Message, 0, len(calls))
	for i, call := range calls {
		output := toolTimedOut
		select {
		case output = <-waits[i]:
		case <-late:
		case <-r.ctx.Done():
			return nil, r.ctx.Err()
		}
		s.mu.Lock()
		// An output that came as the wait ended is the call's result still.
		select {
		case output = <-waits[i]:
		default:
		}
		delete(r.waits, call.ID)
		current.results[call.ID] = output
		s.mu.Unlock()
		results = append(results, Message{Role: "tool", ToolCallID: call.ID, Content: &output})
	}
	return results, nil
}

// speak synthesizes each sentence in turn and sends its audio on.
func (s *Session) speak(r *reply, sentences <-chan sentence) error {
	for next := range sentences {
		if err := s.speakSentence(r, next); err != nil {
			for range sentences {
			}
			return err
		}
	}
	return nil
}

func (s *Session) speakSentence(r *reply, next sentence) error {
	chunk := &speech.Chunk{Round: next.round, Text: next.text}
	s.mu.Lock()
	r.chunks = append(r.chunks, chunk)
	s.mu.Unlock()
	text := speech.Speakable(next.text)
	if !speech.HasSpeech(text) {
		s.mu.Lock()
		chunk.Complete = true
		s.mu.Unlock()
		return nil
	}
	if err := s.waitForPlayback(r); err != nil {
		return err
	}
	voice := next.voice
	s.mu.Lock()
	follows := r.audioSamples > 0
	s.mu.Unlock()
	if follows {
		// Shorter at a higher speed, as the speech is.
		pause := int(sentencePause.Seconds() * OutputSampleRate / voice.Speed)
		s.mu.Lock()
		chunk.Lead = pause
		s.mu.Unlock()
		s.sendAudio(r, chunk, make([]byte, 2*pause))
	}
	// The reply's first sentence is not held back for its level: it starts
	// from the gain the voice's last sentence ended with.
	voiceName := voice.Model + "/" + voice.Voice
	s.mu.Lock()
	r.markLocked("speech_first_request")
	gainDB := 0.0
	if s.leveled == voiceName {
		gainDB = s.levelDB
	}
	leveler := speech.NewLeveler(OutputSampleRate, len(r.speech) > 0, gainDB)
	start := r.audioSamples
	s.mu.Unlock()
	timing := SpeechTiming{Characters: utf8.RuneCountInString(text), RequestMS: r.sinceBegan()}
	requested := time.Now()
	// At a speed other than 1 the audio is stretched here, so every count
	// kept for the reply is of the audio the client plays.
	var stretcher *speech.Stretcher
	if voice.Speed != DefaultSpeed {
		stretcher = speech.NewStretcher(voice.Speed, OutputSampleRate)
	}
	send := func(pcm []byte) {
		if stretcher != nil {
			pcm = stretcher.Feed(pcm)
		}
		s.sendAudio(r, chunk, pcm)
	}
	err := s.up.Speak(r.ctx, SpeechRequest{Model: voice.Model, Voice: voice.Voice, Text: text}, func(pcm []byte) {
		if timing.SourceSamples == 0 {
			timing.FirstPacketMS = msSince(requested)
			s.mark(r, "speech_first_packet")
		}
		timing.SourceSamples += len(pcm) / 2
		send(leveler.Feed(pcm))
	})
	if err == nil {
		send(leveler.Flush())
		if stretcher != nil {
			s.sendAudio(r, chunk, stretcher.Flush())
		}
	}
	s.mu.Lock()
	s.leveled, s.levelDB = voiceName, leveler.GainDB()
	s.mu.Unlock()
	s.mu.Lock()
	chunk.Complete = err == nil
	timing.DoneMS, timing.Samples = msSince(requested), chunk.Samples
	r.speech = append(r.speech, timing)
	item := r.rounds[chunk.Round].item
	end := r.audioSamples
	s.mu.Unlock()
	if err == nil && end > start {
		from, to := start/samplesPerMS, end/samplesPerMS
		s.emit(ServerEvent{Type: ServerSentenceDone, ResponseID: r.id, ItemID: item, Text: next.text,
			AudioStartMS: &from, AudioEndMS: &to})
	}
	return err
}

func msSince(start time.Time) float64 {
	return float64(time.Since(start).Microseconds()) / 1000
}

func (s *Session) sendAudio(r *reply, chunk *speech.Chunk, pcm []byte) {
	count := len(pcm) / 2
	if count == 0 {
		return
	}
	s.mu.Lock()
	if r.onset < 0 {
		for i := range count {
			if sample := int(int16(binary.LittleEndian.Uint16(pcm[2*i:]))); sample > audibleLevel || sample < -audibleLevel {
				r.onset = r.audioSamples + i
				r.markLocked("speech_first_audible")
				break
			}
		}
	}
	chunk.Samples += count
	r.audioSamples += count
	item := r.rounds[chunk.Round].item
	s.mu.Unlock()
	s.emit(ServerEvent{Type: ServerAudioDelta, ResponseID: r.id, ItemID: item, Delta: base64.StdEncoding.EncodeToString(pcm[:2*count])})
}

// waitForPlayback holds synthesis back while it is speechLead ahead of what
// the client has played.
func (s *Session) waitForPlayback(r *reply) error {
	lead := int(speechLead.Seconds() * OutputSampleRate)
	stalled := time.Now()
	last := -1
	for {
		s.mu.Lock()
		played := r.heardLocked()
		ahead := r.audioSamples - played
		s.mu.Unlock()
		if ahead <= lead {
			return nil
		}
		if played != last {
			stalled, last = time.Now(), played
		} else if time.Since(stalled) > playbackStall {
			return errors.New("the client is not playing the audio it was sent")
		}
		select {
		case <-time.After(playbackPoll):
		case <-r.ctx.Done():
			return r.ctx.Err()
		}
	}
}

// interrupt stops a reply and asks the client where its playback stopped.
func (s *Session) interrupt(r *reply, reason string) {
	if !s.lockFlow(s.ctx) {
		return
	}
	defer s.unlockFlow()
	s.interruptLocked(r, reason)
}

func (s *Session) interruptLocked(r *reply, reason string) {
	s.mu.Lock()
	if r.status != statusRunning {
		s.mu.Unlock()
		return
	}
	select {
	case <-r.decided:
	default:
		s.mu.Unlock()
		s.passLocked(r, SkippedTurnContinued)
		return
	}
	r.status = statusStopping
	estimate := r.heardLocked()
	// Stop the playback clock while waiting for the player's exact position.
	r.played = estimate
	r.hushLocked()
	s.mu.Unlock()
	r.cancel()
	if r.settings.textOnly() {
		<-r.finished
		s.finish(r, StatusCancelled, reason, 0, notPlayed)
		return
	}
	s.emit(ServerEvent{Type: ServerPlaybackClear, ResponseID: r.id})
	position, source := 0, "the client reported where it stopped"
	timeout := time.NewTimer(stopWait)
	defer timeout.Stop()
	select {
	case position = <-r.stopped:
	case <-timeout.C:
		position, source = estimate, "estimated from the playback clock (the stop was not acknowledged)"
	case <-s.ctx.Done():
		return
	}
	<-r.finished
	s.finish(r, StatusCancelled, reason, position, source)
}

// samplesPerRune is how much audio a rune took in the sentences synthesized
// whole, for estimating the length of one that was cut short.
func samplesPerRune(chunks []*speech.Chunk) float64 {
	samples, runes := 0, 0
	for _, chunk := range chunks {
		if chunk.Complete && chunk.Samples > 0 {
			samples += chunk.Samples
			runes += utf8.RuneCountInString(chunk.Text)
		}
	}
	if runes == 0 {
		return speech.DefaultSamplesPerRune
	}
	return float64(samples) / float64(runes)
}

// finish records a reply in the conversation as the caller heard it: whole
// sentences that were played, the played part of a sentence that was cut,
// and every tool the client was asked to run. Of a text reply the caller got
// all that was sent.
func (s *Session) finish(r *reply, status, reason string, played int, source string) {
	s.mu.Lock()
	r.status = status
	r.hushLocked()
	played = max(0, min(played, r.audioSamples))
	r.played = played
	perRune := samplesPerRune(r.chunks)
	written := r.settings.textOnly()
	var items []Item
	var generated, heardParts []string
	tools := []string{}
	metrics := &Metrics{Reason: reason, HeardAll: status == StatusCompleted, PositionSource: source,
		PlayedMS: played / samplesPerMS, AudioMS: r.audioSamples / samplesPerMS, ReasoningTokens: r.reasoningTokens}
	offset := 0
	for index, current := range r.rounds {
		var chunks []speech.Chunk
		samples := 0
		for _, chunk := range r.chunks {
			if chunk.Round == index {
				chunks = append(chunks, *chunk)
				samples += chunk.Samples
			}
		}
		heard := speech.HeardText(chunks, played, offset, perRune)
		offset += samples
		text := strings.TrimSpace(current.text)
		if written {
			heard = speech.Heard{Text: text, Complete: current.finished}
		}
		if text != "" {
			generated = append(generated, text)
		}
		content, whole := text, ItemCompleted
		if !current.finished || (!heard.Complete && text != "") {
			metrics.HeardAll = false
			metrics.HeardTextIsEstimate = metrics.HeardTextIsEstimate || heard.Estimated
			content, whole = "", ItemIncomplete
			if heard.Text != "" {
				content = heard.Text + "..."
			}
		}
		if content != "" {
			heardParts = append(heardParts, content)
			said := spokenItem(current.item, RoleAssistant, content, nil)
			if written {
				said.Content = []Content{{Type: ContentOutputText, Text: content}}
			}
			said.Status = whole
			items = append(items, said)
		}
		for at, call := range current.calls {
			items = append(items, Item{ID: current.callItems[at], Type: ItemFunctionCall, Status: ItemCompleted,
				CallID: call.ID, Name: call.Function.Name, Arguments: call.Function.Arguments})
			tools = append(tools, call.Function.Name)
		}
		for _, call := range current.calls {
			output, returned := current.results[call.ID]
			if !returned {
				output = toolInterrupted
			}
			items = append(items, Item{ID: s.newItemID(), Type: ItemFunctionOut, Status: ItemCompleted, CallID: call.ID, Output: &output})
		}
	}
	s.items = append(s.items, items...)
	if len(items) == 0 && status == StatusCancelled {
		// Nobody heard anything of the reply: what the caller says next goes
		// on from the turn it answered.
		s.continued = r.turns
	}
	// A voice the reply changed its own to is the session's from here on,
	// unless nobody heard anything of the reply, which is then asked for
	// again, or the client set a voice meanwhile.
	revoiced := len(heardParts) > 0 && r.voice != r.settings.Audio.Output
	r.markLocked("finalized")
	metrics.TextGenerated, metrics.TextHeard, metrics.ToolCalls = strings.Join(generated, " "), strings.Join(heardParts, " "), tools
	if r.onset >= 0 {
		onset := r.onset / samplesPerMS
		metrics.OnsetMS = &onset
	}
	metrics.TimingsMS, metrics.Speech = maps.Clone(r.timings), slices.Clone(r.speech)
	response := &Response{ID: r.id, Object: responseObject, Status: status, Output: items, OutputModalities: r.settings.OutputModalities,
		Judgment: r.judgment, Metrics: metrics}
	switch {
	case status == StatusCancelled:
		response.StatusDetails = &StatusDetails{Type: status, Reason: reason}
	case status == StatusFailed:
		response.StatusDetails = &StatusDetails{Type: status, Error: &Error{Type: ErrorServer, Code: CodeResponse, Message: reason}}
	case r.cut != "":
		response.Status, metrics.Reason = StatusIncomplete, r.cut
		response.StatusDetails = &StatusDetails{Type: StatusIncomplete, Reason: ReasonMaxOutputTokens}
	}
	if response.Output == nil {
		response.Output = []Item{}
	}
	s.mu.Unlock()
	for _, item := range items {
		s.emit(ServerEvent{Type: ServerItemDone, Item: &item})
	}
	if revoiced {
		s.keepVoice(r)
	}
	s.emit(ServerEvent{Type: ServerResponseDone, Response: response})
}

// Session.update holds hearing through notification. Use the same ordering
// here so an earlier snapshot cannot arrive after a manual choice.
func (s *Session) keepVoice(r *reply) {
	s.hearing.Lock()
	defer s.hearing.Unlock()
	s.mu.Lock()
	if r.clientSetVoice || s.settings.Audio.Output != r.settings.Audio.Output {
		s.mu.Unlock()
		return
	}
	s.settings.Audio.Output = r.voice
	settings := s.settings
	s.mu.Unlock()
	s.emit(ServerEvent{Type: ServerSessionUpdated, Session: &settings})
}
