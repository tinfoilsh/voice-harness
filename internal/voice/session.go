package voice

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	// transcriptWait is how long a turn waits for a segment's transcript.
	transcriptWait = 8 * time.Second

	reasonNewTurn = "new_turn"
)

// Session is one caller's conversation.
type Session struct {
	up   Upstream
	emit func(ServerEvent)
	// shows holds what the settings include, for emit to read.
	shows atomic.Uint32
	ctx   context.Context
	stop  context.CancelFunc
	// flow is held while a reply starts, is interrupted or is finished, so
	// those happen one at a time.
	flow  chan struct{}
	tasks sync.WaitGroup

	// hearing is held while the caller's audio is taken in. It is taken
	// before mu, never after.
	hearing sync.Mutex
	ear     ear
	// finishing closes once the last turn that ended is dealt with.
	finishing chan struct{}

	mu       sync.Mutex
	settings Settings
	// items is the conversation as the caller heard it.
	items      []Item
	itemCount  int
	recognizer Transcriber
	// diarizer is set while the settings ask for speakers.
	diarizer Diarizer
	turn     *turn
	// owners holds each segment whose transcript is pending, oldest first:
	// the recognizer answers in order.
	owners  []*segment
	reply   *reply
	replies int
	// company is set once a session that answers with RespondAuto has heard
	// two people: from then on it answers what is meant for the assistant.
	company bool
	// continued counts the spoken turns at the end of the conversation that
	// a reply nobody heard has answered: the next turn goes on from them.
	continued int
	// returned is set by a function's output, which lets its reply go on: a
	// response.create that follows it asks for nothing more.
	returned bool
	// leveled is the voice whose last sentence ended at the gain levelDB.
	leveled string
	levelDB float64
}

// turn is what a caller says before the assistant answers.
type turn struct {
	// item names the turn in the conversation.
	item string
	// open is the segment under way, if any.
	open     *segment
	segments []*segment
	texts    []string
	partial  string
	// over is the reply that was being played when the turn's speech began,
	// while the turn's words are to decide whether it stops the reply.
	// judging is set while they are being judged, and judgedWords is how
	// many of them the last verdict read.
	over        *reply
	judging     bool
	judgedWords int
	// echoes is the reply that was being played when the turn's speech
	// began, or shortly before, and echoFrom where its audio was then: the
	// microphone may have picked up the reply's words from there on. shown
	// is what was passed on of the turn's words so far, and echoing is set
	// while every word of it is such an echo or may become one.
	echoes   *reply
	echoFrom int
	shown    string
	echoing  bool
}

// segment is a stretch of speech whose transcript is pending.
type segment struct {
	turn *turn
	done chan struct{}
	text string
	err  error
	// voices receives who spoke in the stretch; nil without a diarizer.
	voices <-chan Voices
	// from is where the stretch starts in the audio the client sent, in
	// samples. samples counts the audio in the stretch, and ended is set
	// once all of it is in.
	from    int
	samples int
	ended   bool
	// spoke is who spoke in the stretch, once the diarizer has said.
	spoke *Voices
	// arrivals notes, as the recognizer sends the stretch's words, how much
	// of its audio the recognizer had been given by then.
	arrivals []arrival
}

// arrival is how far the words of a segment had come, in bytes of its
// partial transcript without the space around it, when samples of its audio
// had been sent. late is set for words that came after all of it had.
type arrival struct {
	bytes   int
	samples int
	late    bool
}

// NewSession starts a conversation with the settings it has until its client
// changes them. emit receives every event for the client and must not block.
func NewSession(ctx context.Context, up Upstream, emit func(ServerEvent), settings Settings) *Session {
	ctx, stop := context.WithCancel(ctx)
	s := &Session{up: up, ctx: ctx, stop: stop, flow: make(chan struct{}, 1), settings: settings}
	s.emit = func(event ServerEvent) { emit(s.shown(event)) }
	return s
}

// What a session's settings include, as bits of Session.shows.
const (
	showJudgment = 1 << iota
	showMetrics
)

// show notes what the settings include. Session.mu is held, or the session
// has not started.
func (s *Session) show(settings Settings) {
	var shows uint32
	if slices.Contains(settings.Include, IncludeJudgment) {
		shows |= showJudgment
	}
	if slices.Contains(settings.Include, IncludeMetrics) {
		shows |= showMetrics
	}
	s.shows.Store(shows)
}

// shown is an event as the client is to see it: without what the decision
// model found and without a reply's metrics, unless the settings include
// them.
func (s *Session) shown(event ServerEvent) ServerEvent {
	shows := s.shows.Load()
	if shows&showJudgment == 0 {
		event.Judgment = nil
	}
	if reply := event.Response; reply != nil && (shows&showJudgment == 0 && reply.Judgment != nil || shows&showMetrics == 0 && reply.Metrics != nil) {
		bare := *reply
		if shows&showJudgment == 0 {
			bare.Judgment = nil
		}
		if shows&showMetrics == 0 {
			bare.Metrics = nil
		}
		event.Response = &bare
	}
	return event
}

// Start applies the settings the session opens with, as a session.update
// gives them, and connects the recognizer.
func (s *Session) Start(initial []byte) error {
	update, err := parseUpdate(initial)
	if err != nil {
		return err
	}
	settings, err := s.settings.with(update)
	if err != nil {
		return err
	}
	s.settings = settings
	s.show(settings)
	s.listen(settings.Audio.Input.TurnDetection)
	s.emit(ServerEvent{Type: ServerSessionCreated, ProtocolRevision: ProtocolRevision, Session: &settings})
	// A session that says nothing for a while is a session still.
	s.tasks.Go(func() { s.up.Keep(s.ctx) })
	// The services are started once the session is announced: each reports
	// its state to the client, which expects session.created first.
	if told := settings.Audio.Input.Diarization; told != nil {
		s.diarizer = s.up.Diarize(s.ctx, told.Model, s.diarizerState)
	}
	s.recognizer = s.up.Transcribe(s.ctx, settings.Audio.Input.Transcription.Model, s.partial, s.recognizerState)
	return nil
}

// Close ends the conversation and drops everything it held.
func (s *Session) Close() {
	s.stop()
	s.hearing.Lock()
	if s.ear.idle != nil {
		s.ear.idle.Stop()
	}
	s.hearing.Unlock()
	s.mu.Lock()
	recognizer, diarizer := s.recognizer, s.diarizer
	s.mu.Unlock()
	if recognizer != nil {
		recognizer.Close()
	}
	if diarizer != nil {
		diarizer.Close()
	}
	s.tasks.Wait()
	s.mu.Lock()
	s.items, s.turn, s.owners, s.reply = nil, nil, nil, nil
	s.mu.Unlock()
}

// Handle acts on one event from the client. Events are handled in the order
// the client sent them.
func (s *Session) Handle(event ClientEvent) {
	s.mu.Lock()
	returned := s.returned
	if event.Type != ClientAudioAppend {
		s.returned = false
	}
	s.mu.Unlock()
	switch event.Type {
	case ClientSessionUpdate:
		s.update(event)
	case ClientAudioAppend:
		s.append(event)
	case ClientAudioCommit:
		s.commit(event)
	case ClientAudioClear:
		s.hearing.Lock()
		s.dropSpeech()
		s.hearing.Unlock()
	case ClientItemCreate:
		s.createItem(event)
	case ClientItemDelete:
		s.deleteItem(event)
	case ClientResponseCreate:
		s.respond(event, returned)
	case ClientResponseCancel:
		s.cancel(event)
	case ClientPlaybackStarted, ClientPlaybackStopped, ClientPlaybackCleared:
		s.playback(event)
	default:
		s.fail(CodeInvalidEvent, "unknown event type", event.EventID)
	}
}

// respond gives the reply a client asks for, with the settings its event
// changes for that reply alone. returned: the event follows a function's
// output, whose reply goes on by itself.
func (s *Session) respond(event ClientEvent, returned bool) {
	update, err := parseResponse(event.Response)
	var own *Settings
	if err == nil && update != nil {
		s.mu.Lock()
		settings, refusal := s.settings.with(update)
		s.mu.Unlock()
		own, err = &settings, refusal
	}
	if err != nil {
		s.fail(CodeInvalidSettings, err.Error(), event.EventID)
		return
	}
	if !returned {
		s.tasks.Go(func() { s.startReply(nil, false, own) })
	}
}

// fail tells the client of something that went wrong. event names the
// client's event that caused it, when it has a name.
func (s *Session) fail(code, message, event string) {
	kind := ErrorServer
	if code == CodeInvalidEvent || code == CodeInvalidSettings {
		kind = ErrorInvalidRequest
	}
	s.emit(ServerEvent{Type: ServerError, Error: &Error{Type: kind, Code: code, Message: message, EventID: event}})
}

func (s *Session) update(event ClientEvent) {
	update, err := parseUpdate(event.Session)
	if err == nil && update == nil {
		err = errors.New("session.update needs a session object")
	}
	if err != nil {
		s.fail(CodeInvalidSettings, err.Error(), event.EventID)
		return
	}
	s.hearing.Lock()
	defer s.hearing.Unlock()
	s.mu.Lock()
	settings, err := s.settings.with(update)
	var diarizer, closing Diarizer
	told, earlier := settings.Audio.Input.Diarization, s.settings.Audio.Input.Diarization
	rehear := err == nil && ((told == nil) != (earlier == nil) || (told != nil && *told != *earlier))
	if rehear {
		if closing = s.diarizer; told != nil {
			diarizer = s.up.Diarize(s.ctx, told.Model, s.diarizerState)
		}
	}
	if err != nil {
		s.mu.Unlock()
		s.fail(CodeInvalidSettings, err.Error(), event.EventID)
		return
	}
	if rehear {
		s.diarizer = diarizer
	}
	reconnect := settings.Audio.Input.Transcription.Model != s.settings.Audio.Input.Transcription.Model
	detection, before := settings.Audio.Input.TurnDetection, s.settings.Audio.Input.TurnDetection
	relisten := (detection == nil) != (before == nil) || (detection != nil && *detection != *before)
	if (settings.Audio.Input.GainControl == nil) != (s.settings.Audio.Input.GainControl == nil) {
		// A gain control that is switched on starts from the audio as it is.
		s.ear.level = leveler{}
	}
	if r := s.reply; r != nil && update.Audio != nil && update.Audio.Output != nil {
		// Choosing the original voice again is still an explicit choice.
		out := update.Audio.Output
		if out.Model != nil || out.Voice != nil || out.Speed != nil {
			r.clientSetVoice = true
		}
	}
	s.settings = settings
	s.show(settings)
	var previous Transcriber
	if reconnect {
		previous = s.recognizer
		s.recognizer = s.up.Transcribe(s.ctx, settings.Audio.Input.Transcription.Model, s.partial, s.recognizerState)
	}
	s.mu.Unlock()
	if relisten {
		s.listen(detection)
	}
	if previous != nil {
		previous.Close()
	}
	if closing != nil {
		closing.Close()
	}
	s.emit(ServerEvent{Type: ServerSessionUpdated, Session: &settings})
}

// audio adds speech to the segment under way, opening a turn and a segment
// as needed. Session.hearing is held.
func (s *Session) audio(pcm []byte) {
	s.mu.Lock()
	if s.turn == nil {
		s.turn = &turn{item: s.newItemID()}
	}
	if s.turn.open == nil {
		s.turn.open = &segment{turn: s.turn, done: make(chan struct{}), from: s.ear.from}
		s.owners = append(s.owners, s.turn.open)
	}
	s.turn.open.samples += len(pcm) / 2
	recognizer, diarizer := s.recognizer, s.diarizer
	s.mu.Unlock()
	recognizer.Append(pcm)
	if diarizer != nil {
		diarizer.Append(pcm)
	}
}

// endSegment sends the segment under way to be transcribed. A segment that is
// not kept is still committed, so the recognizer starts the next one empty.
func (s *Session) endSegment(keep bool) {
	s.mu.Lock()
	t := s.turn
	if t == nil || t.open == nil {
		s.mu.Unlock()
		return
	}
	pending := t.open
	t.open, pending.ended = nil, true
	if keep {
		t.segments = append(t.segments, pending)
	} else if len(t.segments) == 0 {
		s.turn = nil
	}
	recognizer, diarizer := s.recognizer, s.diarizer
	s.mu.Unlock()
	final := recognizer.Commit()
	if diarizer != nil {
		pending.voices = diarizer.Commit()
	}
	s.tasks.Go(func() {
		select {
		case transcript := <-final:
			pending.text, pending.err = strings.TrimSpace(transcript.Text), transcript.Err
		case <-s.ctx.Done():
			pending.err = s.ctx.Err()
		}
		s.mu.Lock()
		if len(s.owners) > 0 {
			owner := s.owners[0].turn
			s.owners = s.owners[1:]
			owner.partial = ""
			if keep && pending.err == nil && pending.text != "" {
				owner.texts = append(owner.texts, pending.text)
			}
		}
		s.mu.Unlock()
		close(pending.done)
	})
}

// commit ends the caller's turn where the client says, with turn detection
// off.
func (s *Session) commit(event ClientEvent) {
	s.hearing.Lock()
	defer s.hearing.Unlock()
	s.mu.Lock()
	detecting := s.settings.Audio.Input.TurnDetection != nil
	s.mu.Unlock()
	if detecting {
		s.fail(CodeInvalidEvent, "the session ends turns itself: a commit takes turn detection set to null", event.EventID)
		return
	}
	s.endTurn()
}

// endTurn answers what the caller said since the last reply began.
// Session.hearing is held.
func (s *Session) endTurn() {
	s.endSegment(true)
	s.mu.Lock()
	t := s.turn
	s.turn = nil
	s.mu.Unlock()
	if t == nil || len(t.segments) == 0 {
		return
	}
	s.emit(ServerEvent{Type: ServerAudioCommitted, ItemID: t.item})
	// Turns are finished in the order they were said.
	before, done := s.finishing, make(chan struct{})
	s.finishing = done
	s.tasks.Go(func() {
		defer close(done)
		if before != nil {
			select {
			case <-before:
			case <-s.ctx.Done():
				return
			}
		}
		s.finishTurn(t)
	})
}

func (s *Session) finishTurn(t *turn) {
	var texts []string
	for _, pending := range t.segments {
		timeout := time.NewTimer(transcriptWait)
		var failure string
		select {
		case <-pending.done:
			timeout.Stop()
			if pending.err != nil {
				failure = pending.err.Error()
			}
		case <-timeout.C:
			failure = "no transcript in time"
		case <-s.ctx.Done():
			timeout.Stop()
			return
		}
		if failure != "" {
			s.emit(ServerEvent{Type: ServerTranscriptFailed, ItemID: t.item,
				Error: &Error{Type: ErrorServer, Code: CodeTranscription, Message: failure + "; the turn was dropped"}})
			s.restore(s.talkedOver(t))
			s.answerOpenTurn()
			return
		}
		if pending.text != "" {
			texts = append(texts, pending.text)
		}
	}
	text := strings.Join(texts, " ")
	s.mu.Lock()
	echo, _ := t.echoed(text)
	s.mu.Unlock()
	// The reply's own words, which the microphone picked up, are not the
	// caller's.
	text = unechoed(text, echo, 0)
	if text == "" {
		// Nothing was said: the turn is no part of the conversation.
		s.emit(ServerEvent{Type: ServerTranscriptCompleted, ItemID: t.item})
		s.restore(s.talkedOver(t))
		s.answerOpenTurn()
		return
	}
	s.awaitVoices(t)
	segments := spokenSegments(t, echo)
	for index, part := range segments {
		s.emit(ServerEvent{Type: ServerTranscriptSegment, ItemID: t.item, ID: t.item + "_" + strconv.Itoa(index+1), ContentIndex: new(int),
			Text: part.Text, Speaker: part.Speaker, Start: &part.Start, End: &part.End})
	}
	s.emit(ServerEvent{Type: ServerTranscriptCompleted, ItemID: t.item, Transcript: text})
	item := spokenItem(t.item, RoleUser, text, segments)
	s.mu.Lock()
	respond := s.settings.Respond
	s.mu.Unlock()
	over := s.talkedOver(t)
	if judgment := s.aside(t, text); judgment != nil {
		s.addItem(item)
		s.restore(over)
		s.emit(ServerEvent{Type: ServerResponseSkipped, ItemID: t.item, Reason: SkippedNotInterruption, Judgment: judgment})
		return
	}
	if over != nil {
		s.askInterrupt(over, ReasonTurnDetected)
	}
	if respond == RespondOnRequest {
		s.addItem(item)
		return
	}
	s.startReply(&item, true, nil)
}

// answerOpenTurn answers the caller's last turn again when a sound without
// words ended its reply before anyone heard it: nothing else would.
func (s *Session) answerOpenTurn() {
	s.mu.Lock()
	open := s.continued > 0 && (s.reply == nil || s.reply.status != statusRunning) && s.settings.Respond != RespondOnRequest
	s.mu.Unlock()
	if open {
		s.startReply(nil, true, nil)
	}
}

// talkedOver returns the reply a turn's words are still to decide on.
func (s *Session) talkedOver(t *turn) *reply {
	s.mu.Lock()
	defer s.mu.Unlock()
	return t.over
}

// addItem makes an item part of the conversation.
func (s *Session) addItem(item Item) {
	s.mu.Lock()
	s.items = append(s.items, item)
	s.mu.Unlock()
	s.emit(ServerEvent{Type: ServerItemDone, Item: &item})
}

// awaitVoices takes in who spoke in each stretch of a turn, as far as the
// diarizer says within speakerWait.
func (s *Session) awaitVoices(t *turn) {
	timeout := time.NewTimer(speakerWait)
	defer timeout.Stop()
	for _, pending := range t.segments {
		if pending.voices == nil {
			continue
		}
		select {
		case voices := <-pending.voices:
			if voices.Err == nil {
				pending.spoke = &voices
			}
		case <-timeout.C:
			return
		case <-s.ctx.Done():
			return
		}
	}
}

// createItem adds an entry to the conversation: a typed turn, or an entry of
// an earlier conversation. The output of a function a reply waits for goes
// to that reply.
func (s *Session) createItem(event ClientEvent) {
	item := event.Item
	if err := validItem(item); err != nil {
		s.fail(CodeInvalidEvent, err.Error(), event.EventID)
		return
	}
	s.mu.Lock()
	if item.Type == ItemFunctionOut {
		// Only a reply that is still running waits for an output.
		var wait chan string
		if s.reply != nil && s.reply.ctx.Err() == nil {
			wait = s.reply.waits[item.CallID]
		}
		// An output is part of the conversation only after its call.
		called := slices.ContainsFunc(s.items, func(other Item) bool { return other.Type == ItemFunctionCall && other.CallID == item.CallID })
		answered := slices.ContainsFunc(s.items, func(other Item) bool { return other.Type == ItemFunctionOut && other.CallID == item.CallID })
		if wait != nil || !called || answered {
			s.returned = wait != nil
			if wait != nil {
				select {
				case wait <- *item.Output:
				default:
				}
			}
			s.mu.Unlock()
			return
		}
	}
	var refusal string
	switch {
	case len(s.items) >= maxItems:
		refusal = "the conversation is full"
	case item.Type == ItemMessage && utf8.RuneCountInString(item.text()) > MaxTextRunes && item.Role == RoleUser && item.Content[0].Type == ContentInputText:
		refusal = fmt.Sprintf("a typed turn holds at most %d characters", MaxTextRunes)
	}
	if refusal != "" {
		s.mu.Unlock()
		s.fail(CodeInvalidEvent, refusal, event.EventID)
		return
	}
	added := *item
	added.ID, added.Content = s.newItemID(), slices.Clone(item.Content)
	for index := range added.Content {
		added.Content[index].Segments = slices.Clone(added.Content[index].Segments)
	}
	// A reply that was cut off stays one in a conversation that is restored.
	if added.Status != ItemIncomplete {
		added.Status = ItemCompleted
	}
	s.items = append(s.items, added)
	s.continued = 0
	s.mu.Unlock()
	s.emit(ServerEvent{Type: ServerItemDone, Item: &added})
}

func (s *Session) deleteItem(event ClientEvent) {
	s.mu.Lock()
	at := slices.IndexFunc(s.items, func(item Item) bool { return item.ID == event.ItemID })
	running := s.reply != nil && s.reply.status == statusRunning
	if at >= 0 && !running {
		s.items = slices.Delete(s.items, at, at+1)
		s.continued = 0
	}
	s.mu.Unlock()
	switch {
	case at < 0:
		s.fail(CodeInvalidEvent, "the conversation has no such item", event.EventID)
	case running:
		s.fail(CodeInvalidEvent, errReplyRunning.Error(), event.EventID)
	default:
		s.emit(ServerEvent{Type: ServerItemDeleted, ItemID: event.ItemID})
	}
}

// partial passes on the words of the oldest segment still being transcribed.
// Words said over a reply are judged, as they come, for whether they are
// meant to stop it.
func (s *Session) partial(delta string) {
	s.mu.Lock()
	if len(s.owners) == 0 {
		s.mu.Unlock()
		return
	}
	heard := s.owners[0]
	t := heard.turn
	t.partial += delta
	heard.arrivals = append(heard.arrivals, arrival{bytes: len(strings.TrimSpace(t.partial)), samples: heard.samples, late: heard.ended})
	said := strings.TrimSpace(strings.Join(append(slices.Clone(t.texts), strings.TrimSpace(t.partial)), " "))
	// The reply's own words, which the microphone picked up, are not the
	// caller's, and words that may yet become its echo are held back:
	// neither is passed on, stops the reply or needs a verdict.
	came := said != ""
	echo, held := t.echoed(said)
	said = unechoed(said, echo, held)
	// Words that turn out to be an echo are no longer counted as judged.
	words := len(strings.Fields(said))
	t.judgedWords = min(t.judgedWords, words)
	t.echoing = came && words == 0
	tell := true
	if t.echoes != nil {
		// The caller's words so far are passed on from where they went on.
		delta, tell = strings.CutPrefix(said, t.shown)
		tell = tell && delta != ""
	}
	if tell {
		t.shown = said
	}
	over := t.over
	running := over != nil && over.status == statusRunning
	// Any word stops the reply unless only words meant for the assistant do.
	stop := running && words > 0 && s.settings.Interruptions != InterruptionsIntentional
	judge := running && !stop && !t.judging && words >= t.judgedWords+judgeEveryWords
	if stop {
		t.over = nil
	}
	// Words that the reply had itself said by now may be its echo.
	own := judge && t.repeats(said)
	if judge {
		t.judging = true
		t.judgedWords = words
	}
	item := t.item
	s.mu.Unlock()
	if tell {
		s.emit(ServerEvent{Type: ServerTranscriptDelta, ItemID: item, Delta: delta})
	}
	if stop {
		s.askInterrupt(over, ReasonTurnDetected)
	}
	if judge {
		s.tasks.Go(func() { s.judgeInterruption(t, over, said, own) })
	}
}

func (s *Session) recognizerState(state, detail string) {
	s.emit(ServerEvent{Type: ServerServiceStatus, Service: ServiceTranscription, State: state, Message: detail})
}

func (s *Session) diarizerState(state, detail string) {
	s.emit(ServerEvent{Type: ServerServiceStatus, Service: ServiceDiarization, State: state, Message: detail})
}

// cancel stops the reply under way because the client asks.
func (s *Session) cancel(event ClientEvent) {
	s.mu.Lock()
	r := s.reply
	s.mu.Unlock()
	if r == nil || (event.ResponseID != "" && r.id != event.ResponseID) {
		return
	}
	s.askInterrupt(r, ReasonClientCancelled)
}

// playback takes in where the client's player is with a reply's audio.
func (s *Session) playback(event ClientEvent) {
	s.mu.Lock()
	r := s.reply
	clearing := r != nil && r.status == statusStopping && event.Type == ClientPlaybackCleared
	if r == nil || r.id != event.ResponseID || (r.status != statusRunning && !clearing) {
		s.mu.Unlock()
		return
	}
	if event.Type == ClientPlaybackStopped {
		r.played = r.audioSamples
	} else if event.Type == ClientPlaybackCleared && event.AudioEndMS != nil {
		r.played = max(0, min(*event.AudioEndMS*samplesPerMS, r.audioSamples))
	} else if event.AudioEndMS != nil {
		r.played = max(r.played, min(*event.AudioEndMS*samplesPerMS, r.audioSamples))
	}
	played := r.played
	switch event.Type {
	case ClientPlaybackStarted:
		if !r.playbackStarted {
			r.playbackStarted, r.audible, r.audibleSince = true, true, time.Now()
			r.markLocked("playback_started")
		}
	default:
		r.hushLocked()
	}
	s.mu.Unlock()
	switch event.Type {
	case ClientPlaybackStopped:
		r.drainOnce.Do(func() { close(r.drained) })
	case ClientPlaybackCleared:
		select {
		case r.stopped <- played:
		default:
		}
	}
}

// lockFlow takes the flow lock unless ctx ends first.
func (s *Session) lockFlow(ctx context.Context) bool {
	select {
	case s.flow <- struct{}{}:
		return true
	case <-ctx.Done():
		return false
	}
}

func (s *Session) unlockFlow() { <-s.flow }
