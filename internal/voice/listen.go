package voice

import (
	"encoding/binary"
	"slices"
	"time"

	"github.com/tinfoilsh/voice-harness/internal/vad"
)

const (
	// bargeInSpeech is the speech that counts against a reply that is being
	// played; an echo of the reply is often shorter.
	bargeInSpeech = 280 * time.Millisecond
	// unjudgedSpeech is the speech that stops a reply when words are to
	// decide and none has come. The recognizer gives a word about a second
	// after it was said.
	unjudgedSpeech = 3 * time.Second
	// A client that stops sending audio is heard as silence from idleAfter
	// on, so that the turn under way ends.
	idleAfter = 400 * time.Millisecond
	idleStep  = 3 * windowDuration
)

// ear finds the caller's speech in the audio a client streams. Session.hearing
// guards it.
type ear struct {
	detector vad.Detector
	points   endpointer
	// level raises quiet audio when the settings ask for it.
	level leveler
	// rest holds audio short of a window, fill bytes of it.
	rest [windowBytes]byte
	fill int
	// padding holds the windows before now that a new segment starts with,
	// so that its first sounds are not lost.
	padding [][]byte
	padded  int
	// position counts the windows of audio the client sent. segmentAt is
	// where the segment under way starts with its padding, and spoken where
	// its speech ends so far.
	position  int
	segmentAt int
	spoken    int
	// taken counts the samples the client sent with turn detection off, and
	// from is where the segment that begins next starts in all the client
	// sent, in samples.
	taken int
	from  int
	// sending: the segment under way goes to the recognizer.
	sending bool
	// played is the reply that was being played when audio last came with
	// one, and playedLast when that was.
	played     *reply
	playedLast time.Time
	// last is when the latest window was heard, and idle fires when no audio
	// has come for a while.
	last time.Time
	idle *time.Timer
}

// listen sets the ear for the turn detection in place. Session.hearing is held.
func (s *Session) listen(detection *TurnDetection) {
	s.dropSpeech()
	if detection == nil {
		return
	}
	s.ear.points = newEndpointer(detection)
	padding := prefixPadding
	if detection.Type == TurnSilence {
		padding = time.Duration(detection.PrefixPaddingMS) * time.Millisecond
	}
	s.ear.padded = int(padding / windowDuration)
	s.ear.padding = nil
}

// append takes in audio of the microphone. With turn detection off all of it
// is speech of the turn under way.
func (s *Session) append(event ClientEvent) {
	pcm := event.Audio
	if len(pcm) == 0 || len(pcm)%2 != 0 {
		s.fail(CodeInvalidEvent, "audio must be whole 16-bit samples", event.EventID)
		return
	}
	s.hearing.Lock()
	defer s.hearing.Unlock()
	s.mu.Lock()
	detection, raise := s.settings.Audio.Input.TurnDetection, s.settings.Audio.Input.GainControl != nil
	s.mu.Unlock()
	hear := &s.ear
	if raise {
		hear.level.apply(pcm)
	}
	if detection == nil {
		hear.from = hear.position*windowBytes/2 + hear.taken
		hear.taken += len(pcm) / 2
		s.audio(pcm)
		return
	}
	for len(pcm) > 0 {
		taken := copy(hear.rest[hear.fill:], pcm)
		hear.fill += taken
		pcm = pcm[taken:]
		if hear.fill < windowBytes {
			break
		}
		hear.fill = 0
		window := slices.Clone(hear.rest[:])
		var samples [vad.Window]int16
		for index := range samples {
			samples[index] = int16(binary.LittleEndian.Uint16(window[2*index:]))
		}
		s.heard(hear.detector.Probability(samples[:]), window)
	}
	hear.last = time.Now()
	switch {
	case hear.points.idle():
		if hear.idle != nil {
			hear.idle.Stop()
		}
	case hear.idle == nil:
		hear.idle = time.AfterFunc(idleAfter, s.quiet)
	default:
		hear.idle.Reset(idleAfter)
	}
}

// quiet passes the time since the client's last audio as silence, until the
// turn under way has ended.
func (s *Session) quiet() {
	s.hearing.Lock()
	defer s.hearing.Unlock()
	hear := &s.ear
	if hear.points.idle() || s.ctx.Err() != nil {
		return
	}
	missed := int(time.Since(hear.last) / windowDuration)
	hear.last = hear.last.Add(time.Duration(missed) * windowDuration)
	for range missed {
		s.heard(0, nil)
	}
	hear.detector.Reset()
	hear.fill = 0
	if !hear.points.idle() {
		hear.idle.Reset(idleStep)
	}
}

// heard acts on one window's speech probability. window is its audio, or nil
// for silence that stands in for audio that did not come. Session.hearing is
// held.
func (s *Session) heard(probability float32, window []byte) {
	hear := &s.ear
	if window != nil {
		hear.position++
	}
	s.mu.Lock()
	r := s.reply
	running := r != nil && r.status == statusRunning
	audible := running && r.audible
	interruptions := s.settings.Interruptions
	s.mu.Unlock()
	if audible {
		hear.played, hear.playedLast = r, time.Now()
	}
	if interruptions == InterruptionsOff && audible {
		// Half-duplex: the microphone is ignored while a reply is played,
		// for speakers without echo cancellation.
		s.dropSpeech()
		return
	}
	events := hear.points.feed(probability)
	if hear.points.inSegment && hear.points.silent == 0 {
		hear.spoken = hear.position
	}
	if slices.Contains(events, segmentStart) {
		hear.sending = true
		hear.segmentAt = hear.position - 1 - len(hear.padding)
		hear.from = max(0, hear.segmentAt)*windowBytes/2 + hear.taken
		for _, earlier := range hear.padding {
			s.audio(earlier)
		}
	}
	if hear.sending && window != nil {
		s.audio(window)
	}
	hear.remember(window)
	for _, event := range events {
		switch event {
		case speechConfirmed:
			s.overhears(audible)
			s.speechStarted(hear.segmentAt, audible && (interruptions == InterruptionsAnySpeech || interruptions == InterruptionsIntentional), r)
		case segmentKept:
			hear.sending = false
			s.speechStopped(hear.spoken)
			s.endSegment(true)
		case segmentDropped:
			hear.sending = false
			s.endSegment(false)
		case turnEnd:
			s.endTurn()
		}
	}
	if !running || !hear.points.inSegment || !hear.points.confirmed {
		return
	}
	// Speech stops a reply that is not heard yet at once.
	voiced := hear.points.voicedFor()
	if !audible || interruptions == InterruptionsAnySound && voiced >= bargeInSpeech {
		s.askInterrupt(r, ReasonTurnDetected)
		return
	}
	if interruptions == InterruptionsAnySound || voiced < bargeInSpeech {
		return
	}
	// Words decide: the reply is played lower until they come.
	s.duck(r)
	if voiced >= unjudgedSpeech && !s.judged() {
		s.askInterrupt(r, ReasonTurnDetected)
	}
}

// remember keeps a window as padding for a segment that may start next.
func (hear *ear) remember(window []byte) {
	if window == nil {
		hear.padding = nil
		return
	}
	hear.padding = append(hear.padding, window)
	if len(hear.padding) > hear.padded {
		hear.padding = hear.padding[len(hear.padding)-hear.padded:]
	}
}

// dropSpeech abandons the speech under way, as a sound that was not speech,
// with the audio kept from before it. Session.hearing is held.
func (s *Session) dropSpeech() {
	hear := &s.ear
	hear.sending = false
	// With turn detection off a segment is open without the ear sending it.
	s.endSegment(false)
	hear.padding = nil
	s.mu.Lock()
	var over *reply
	if s.turn != nil {
		over = s.turn.over
	}
	s.turn = nil
	s.mu.Unlock()
	s.restore(over)
	hear.points.reset()
	hear.detector.Reset()
	hear.fill = 0
}

func milliseconds(windows int) *int {
	at := max(0, windows) * int(windowDuration/time.Millisecond)
	return &at
}

// speechStarted tells the client that someone is talking. over is the reply
// the speech talks over, when its words are to decide whether it stops the
// reply.
func (s *Session) speechStarted(at int, judge bool, over *reply) {
	s.mu.Lock()
	t := s.turn
	if t == nil {
		s.mu.Unlock()
		return
	}
	if judge && t.over == nil {
		t.over = over
	}
	item := t.item
	s.mu.Unlock()
	s.emit(ServerEvent{Type: ServerSpeechStarted, ItemID: item, AudioStartMS: milliseconds(at)})
	// The turn's requests come when the speech ends, well after this.
	s.tasks.Go(func() { s.up.Warm(s.ctx) })
}

func (s *Session) speechStopped(at int) {
	s.mu.Lock()
	t := s.turn
	s.mu.Unlock()
	if t != nil {
		s.emit(ServerEvent{Type: ServerSpeechStopped, ItemID: t.item, AudioEndMS: milliseconds(at)})
	}
}

// duck has the client play a reply lower while the words said over it are
// awaited.
func (s *Session) duck(r *reply) {
	s.mu.Lock()
	lower := !r.ducked && !r.asked && r.status == statusRunning
	r.ducked = r.ducked || lower
	s.mu.Unlock()
	if lower {
		s.emit(ServerEvent{Type: ServerPlaybackDuck, ResponseID: r.id})
	}
}

// restore brings a reply back to its volume once what was said over it
// turned out not to stop it. r may be nil.
func (s *Session) restore(r *reply) {
	if r == nil {
		return
	}
	s.mu.Lock()
	raise := r.ducked && !r.asked && r.status == statusRunning
	r.ducked = r.ducked && !raise
	s.mu.Unlock()
	if raise {
		s.emit(ServerEvent{Type: ServerPlaybackRestore, ResponseID: r.id})
	}
}

// judged reports that the words of the turn under way were judged, or are
// being judged, for whether they interrupt the reply they talk over.
func (s *Session) judged() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.turn != nil && (s.turn.judging || s.turn.judgedWords > 0 || s.turn.held != "")
}

// askInterrupt stops a reply, once.
func (s *Session) askInterrupt(r *reply, reason string) {
	s.mu.Lock()
	asked := r.asked
	r.asked = true
	s.mu.Unlock()
	if !asked {
		s.tasks.Go(func() { s.interrupt(r, reason) })
	}
}
