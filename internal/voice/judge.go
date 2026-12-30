package voice

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
)

const (
	// decisionModel answers the questions about a turn's words.
	decisionModel = "decision-medium"
	// judgeWait is how long a reply is held for the verdict on its turn.
	judgeWait = 500 * time.Millisecond
	// A verdict reads the turn and the contextLines said before it.
	contextLines = 8
	// The probability from which a turn counts as meant for the assistant,
	// as finished, as waiting for a reply, or as meant to stop the reply.
	addressedThreshold    = 0.5
	completeThreshold     = 0.5
	invitedThreshold      = 0.5
	interruptionThreshold = 0.5
	// A turn whose speaker is waiting for a reply counts as unfinished only
	// below brokenOffThreshold: speech recognition often ends a whole
	// question with a comma, which makes it look less finished than it is
	// (0.3 to 0.6 where it was seen), while a question that breaks off is
	// far below (at most 0.13).
	brokenOffThreshold = 0.2
	// Speech over a reply is judged again every judgeEveryWords words.
	judgeEveryWords = 1

	questionAddressed    = "addressed"
	questionComplete     = "complete"
	questionInterruption = "interruption"
	questionInvited      = "invited"

	roomHeader    = "A voice assistant named %s is listening to people in a room. Transcript, oldest first:"
	talkHeader    = "Someone is talking with a voice assistant named %s. Transcript, oldest first:"
	overHeader    = "A voice assistant named %s is speaking to someone; other people may be in the room. Transcript, oldest first:"
	assistantLine = "%s (assistant): %s"
	speakingLine  = "%s (assistant, speaking now): %s"
	latestLine    = ">>> "

	addressedQuestion = "Should the voice assistant %[1]s speak now, in reply to the latest lines (marked >>>)? " +
		"%[1]s speaks only when the latest line is addressed to it: by name, as a follow-up to its own previous " +
		"answer, or as a question or request that is meant for an assistant rather than for a person in the room. " +
		"%[1]s stays silent when people talk to each other (also when they ask each other questions), when a line " +
		"is addressed to another person, and when they talk about %[1]s rather than to it. " +
		"The lines come from speech recognition: words can be wrong, a sentence can be split over several " +
		"lines, and the name %[1]s is often misspelled."
	completeQuestion = "Has the speaker of the latest line (marked >>>) finished what they wanted to say, so that " +
		"a reply should start now? Answer no when the line breaks off in the middle of a sentence or a thought: it " +
		"ends with a word such as and, but, or, so, because, to, the, a, my or with, with a filler such as um or uh, " +
		"or with a clause that announces more to come. Answer yes when it is a whole question, request, statement " +
		"or short answer, also a brief one such as yes, no, thanks or stop. The line comes from speech recognition: " +
		"words can be wrong, and its punctuation does not show whether the speaker had finished."
	invitedQuestion = "Is the speaker of the latest line (marked >>>) waiting for the voice assistant %[1]s to speak now? " +
		"Answer yes when the line asks %[1]s a question or asks it for something, asks for its view, hands over in " +
		"words such as what do you think, does that make sense, that is all or go ahead, or greets it; and when it " +
		"is a short answer to a question %[1]s just asked that leaves nothing to add, such as yes, no, a name or a " +
		"number. Answer no when the speaker tells something about themselves, their day, their thoughts or their " +
		"feelings and may go on after a pause, even though the sentence is a whole one; when they wonder aloud " +
		"with a question they put to themselves, such as why do I always do that; and when they say they are " +
		"thinking, such as let me think, hmm or I don't know. The line comes from speech recognition: words can be " +
		"wrong, and its punctuation does not show whether the speaker had finished."
	interruptionQuestion = "While the voice assistant %[1]s was speaking, someone said the latest line (marked >>>). " +
		"Is that line said to %[1]s, so that %[1]s should stop talking and listen? Answer yes when it tells " +
		"%[1]s to stop or wait, objects to or corrects what it says, gives it an instruction, or asks a question " +
		"or announces one that an assistant would answer. Answer no when the line is said to another person in " +
		"the room: it calls them by name, or it is about their own doings; when it only shows that the speaker " +
		"is listening, such as uh-huh, right, okay, I see, a short comment or a laugh; and when it repeats words " +
		"%[1]s is saying at that moment, which is the microphone picking up %[1]s's own voice. The line comes " +
		"from speech recognition and may hold only the first words of what is being said."

	// roomInstructions follow a session's instructions while it answers only
	// what is meant for the assistant. Without a diarizer they say so with
	// roomUnlabeled.
	roomInstructions = "Your name is %s. Several people are talking near you. The user messages hold everything they " +
		"said, one line for each turn%s, and many lines were said to each other " +
		"and not to you. The latest line is meant for you: answer it, and use the earlier lines as context only."
	roomUnlabeled = ", without telling the speakers apart"

	noteNamed     = "the assistant was named; "
	noteNoVerdict = "no verdict: "
	noteLate      = "no verdict in time"
)

// transcript is the conversation as the decision model reads it: the last
// context lines that were said, without their speakers, then the words to
// judge. speaking, when not empty, is what the assistant is saying meanwhile.
func transcript(header, name string, items []Item, speaking, latest string) string {
	var lines []string
	for _, item := range items {
		words := item.text()
		switch {
		case item.Type != ItemMessage || words == "":
		case item.Role == RoleUser:
			lines = append(lines, words)
		default:
			lines = append(lines, fmt.Sprintf(assistantLine, name, words))
		}
	}
	lines = lines[max(0, len(lines)-contextLines):]
	if speaking != "" {
		lines = append(lines, fmt.Sprintf(speakingLine, name, speaking))
	}
	return strings.Join(append(append([]string{fmt.Sprintf(header, name)}, lines...), latestLine+latest), "\n")
}

// admitted waits for the verdict on a reply's turn and reports whether the
// reply may be heard.
func (r *reply) admitted() bool {
	select {
	case <-r.decided:
		return r.speak
	case <-r.ctx.Done():
		return false
	}
}

// judge asks about the turn a reply answers, and then lets the reply be
// heard or ends it unseen. A turn that does not sound finished is given
// r.hold to go on, and one whose speaker is not waiting for a reply r.pause:
// speech in that time ends the reply. The surer the decision model is, the
// closer each wait grows to r.maxHold and r.maxPause. Without a verdict a turn counts as
// finished and its speaker as not waiting, and it counts as meant for the
// assistant only if it names it.
func (s *Session) judge(r *reply, input string) {
	var questions []Question
	if r.askComplete {
		questions = append(questions, Question{Name: questionComplete, Instructions: completeQuestion})
	}
	if r.askInvited {
		questions = append(questions, Question{Name: questionInvited, Instructions: r.invited})
	}
	if r.askAddressed {
		questions = append(questions, Question{Name: questionAddressed, Instructions: fmt.Sprintf(addressedQuestion, r.settings.AssistantName)})
	}
	ctx, cancel := context.WithTimeout(r.ctx, judgeWait)
	answers, err := s.up.Decide(ctx, DecisionRequest{Model: decisionModel, Input: input, Questions: questions})
	cancel()
	judgment := &Judgment{}
	wait := r.pause
	overheard := false
	if err != nil {
		judgment.Note = noteNoVerdict + err.Error()
		if errors.Is(err, context.DeadlineExceeded) {
			judgment.Note = noteLate
		}
	} else {
		complete, asked := answers[questionComplete]
		if asked {
			judgment.Complete = &complete
		}
		unfinished := completeThreshold
		if invited, asked := answers[questionInvited]; asked {
			judgment.Invited = &invited
			if invited >= invitedThreshold {
				wait = 0
				unfinished = brokenOffThreshold
			} else {
				wait = stretch(r.pause, r.maxPause, 1-invited/invitedThreshold)
			}
		}
		brokenOff := asked && complete < unfinished
		if brokenOff {
			wait = stretch(r.hold, r.maxHold, 1-complete/unfinished)
		}
		if addressed, asked := answers[questionAddressed]; asked {
			judgment.Addressed = &addressed
			// A turn that breaks off may still turn to the assistant: it
			// is overheard only once its time to go on has passed.
			overheard = addressed < addressedThreshold && !brokenOff
		}
	}
	judgment.Held = wait > 0
	judgment.WaitMS = int(wait.Milliseconds())
	s.mu.Lock()
	r.judgment = judgment
	r.markLocked("judged")
	overheard = overheard && r.status == statusRunning
	s.mu.Unlock()
	if overheard {
		s.overhear(r)
	}
	if judgment.Held {
		hold := time.NewTimer(wait)
		defer hold.Stop()
		select {
		case <-hold.C:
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
	r.markLocked("admitted")
	s.mu.Unlock()
	if !running {
		return
	}
	if r.askAddressed {
		switch {
		case judgment.Addressed == nil && strings.Contains(strings.ToLower(r.latest), strings.ToLower(r.settings.AssistantName)):
			judgment.Note = noteNamed + judgment.Note
		case judgment.Addressed == nil || *judgment.Addressed < addressedThreshold:
			s.passLocked(r, SkippedNotAddressed)
			return
		}
	}
	r.speak = true
	s.announce(r)
	close(r.decided)
}

// stretch is the wait from least to most for how sure, from 0 to 1, the
// decision model is that the speaker is not done.
func stretch(least, most time.Duration, sure float64) time.Duration {
	sure = min(max(sure, 0), 1)
	return least + time.Duration(sure*float64(most-least))
}

// passLocked ends a reply nothing of which was shown. Its turn stays in the
// conversation, as speech the assistant heard and did not answer.
func (s *Session) passLocked(r *reply, reason string) {
	s.mu.Lock()
	r.status = statusPassed
	judgment := r.judgment
	if reason == SkippedTurnContinued {
		s.continued = r.turns
	}
	s.mu.Unlock()
	r.cancel()
	close(r.decided)
	<-r.finished
	// A turn left unanswered for want of a verdict is taken as not said to
	// the assistant too: nothing else tells its speaker why no reply came.
	if reason == SkippedNotAddressed {
		s.overhear(r)
	}
	s.emit(ServerEvent{Type: ServerResponseSkipped, ItemID: r.item, Reason: reason, Judgment: judgment})
}

// overhear marks the turns a reply was to answer as not said to the
// assistant, and tells the client of each that was not marked before.
func (s *Session) overhear(r *reply) {
	var marked []string
	s.mu.Lock()
	for index := range s.items {
		if item := &s.items[index]; !item.overheard && slices.Contains(r.heard, item.ID) {
			item.overheard = true
			marked = append(marked, item.ID)
		}
	}
	s.mu.Unlock()
	for _, id := range marked {
		s.emit(ServerEvent{Type: ServerItemOverheard, ItemID: id})
	}
}

// interruption asks whether words said over a reply are meant to stop it.
// Without a verdict they are.
func (s *Session) interruption(r *reply, said string) *Judgment {
	s.mu.Lock()
	items := append([]Item{}, s.items...)
	var speaking []string
	for _, current := range r.rounds {
		speaking = append(speaking, strings.TrimSpace(current.text))
	}
	s.mu.Unlock()
	name := r.settings.AssistantName
	ctx, cancel := context.WithTimeout(r.ctx, judgeWait)
	defer cancel()
	answers, err := s.up.Decide(ctx, DecisionRequest{
		Model: decisionModel, Input: transcript(overHeader, name, items, strings.Join(speaking, " "), said),
		Questions: []Question{{Name: questionInterruption, Instructions: fmt.Sprintf(interruptionQuestion, name)}},
	})
	if err != nil {
		return &Judgment{Note: noteNoVerdict + err.Error()}
	}
	probability := answers[questionInterruption]
	return &Judgment{Interruption: &probability}
}

func (j *Judgment) interrupts() bool {
	return j.Interruption == nil || *j.Interruption >= interruptionThreshold
}

// stops reports that the verdict on words said over a reply stops the reply.
// Words without a verdict stop it too, unless own says that each was a word
// the reply had itself said when they came: those may be its echo, and a
// verdict that is late or missing ends no reply for them.
func (j *Judgment) stops(own bool) bool {
	return j.interrupts() && (j.Interruption != nil || !own)
}

// judgeInterruption stops the reply a turn talks over if its words so far
// are meant to. own says that the reply had itself said each of them.
func (s *Session) judgeInterruption(t *turn, r *reply, said string, own bool) {
	stops := s.interruption(r, said).stops(own)
	s.mu.Lock()
	t.judging = false
	if stops {
		t.over = nil
	}
	s.mu.Unlock()
	if stops && r.ctx.Err() == nil {
		s.askInterrupt(r, ReasonTurnDetected)
	}
}

// aside reports, with the verdict, that a finished turn was said over a
// reply that is still being played and was not meant to stop it: the reply
// goes on, and the turn gets none of its own.
func (s *Session) aside(t *turn, said string) *Judgment {
	s.mu.Lock()
	over := t.over
	playing := over != nil && over.status == statusRunning && !over.asked
	judged := s.settings.Interruptions == InterruptionsIntentional
	own := t.repeats(said)
	s.mu.Unlock()
	if !playing || !judged {
		return nil
	}
	if judgment := s.interruption(over, said); !judgment.stops(own) {
		return judgment
	}
	return nil
}
