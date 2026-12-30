package voice

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tinfoilsh/voice-harness/internal/speech"
)

// The clip is synthetic speech: "I would like to know" from 320 to 1856 ms,
// then "the capital of Australia" from 3008 to 4512 ms.
const (
	clipFile        = "../vad/testdata/speech.s16le"
	firstSpeechAt   = 320
	firstSpeechEnd  = 1856
	secondSpeechAt  = 3008
	secondSpeechEnd = 4512
	// A place in the audio is as exact as a window.
	windowMS = int(windowDuration / time.Millisecond)
)

// clip returns the clip's audio from one millisecond to another.
func clip(t *testing.T, from, to int) []byte {
	t.Helper()
	audio, err := os.ReadFile(clipFile)
	if err != nil {
		t.Fatal(err)
	}
	return audio[from*InputSampleRate/1000*2 : min(len(audio), to*InputSampleRate/1000*2)]
}

const wholeClip = 1 << 30

// stream sends audio as a client does, in pieces that are not whole windows.
func (c *client) stream(audio []byte) {
	for piece := range slices.Chunk(audio, 700) {
		c.send(ClientAudioAppend, ClientEvent{Audio: piece})
	}
}

func near(got *int, want int) bool {
	return got != nil && *got >= want-windowMS && *got <= want+windowMS
}

func TestSpeechInTheAudioBecomesTurns(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"I would like to know", "the capital of Australia"}}
		c := newClient(t, up, `{"respond":"on_request","audio":{"input":{"turn_detection":{"type":"server_vad"}}}}`)
		c.stream(clip(t, 0, wholeClip))
		// The client sends nothing more: the turn ends all the same.
		time.Sleep(2 * time.Second)

		first, second := c.next(ServerSpeechStarted, 1), c.next(ServerSpeechStarted, 2)
		// The connection to the services is got ready while the caller talks.
		if up.warmed != 2 {
			t.Fatalf("the connection was got ready %d times for two stretches of speech", up.warmed)
		}
		// A turn's audio starts with what came just before its speech.
		if !near(first.AudioStartMS, 0) || !near(second.AudioStartMS, secondSpeechAt-int(prefixPadding.Milliseconds())) || first.ItemID == second.ItemID {
			t.Fatalf("speech started at %d ms in %q and at %d ms in %q", *first.AudioStartMS, first.ItemID, *second.AudioStartMS, second.ItemID)
		}
		if stopped, later := c.next(ServerSpeechStopped, 1), c.next(ServerSpeechStopped, 2); !near(stopped.AudioEndMS, firstSpeechEnd) ||
			!near(later.AudioEndMS, secondSpeechEnd) || stopped.ItemID != first.ItemID {
			t.Fatalf("speech stopped at %d and %d ms", *stopped.AudioEndMS, *later.AudioEndMS)
		}
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "the capital of Australia" || said.ItemID != second.ItemID ||
			c.next(ServerAudioCommitted, 2).ItemID != second.ItemID {
			t.Fatalf("second turn %+v", said)
		}
		if got := c.history(); !slices.Equal(got, []string{"user:I would like to know the capital of Australia"}) || c.count(ServerSpeechStarted) != 2 {
			t.Fatalf("history %q after %v", got, c.types())
		}
		// The recognizer gets the speech and its edges, not the silence.
		up.mu.Lock()
		heard := up.transcriber.appended / 2 * 1000 / InputSampleRate
		up.mu.Unlock()
		if speech := firstSpeechEnd + secondSpeechEnd - secondSpeechAt; heard < speech || heard > speech+1500 {
			t.Fatalf("the recognizer got %d ms of audio for %d ms of speech", heard, speech)
		}
	})
}

func TestTurnEndsWhenTheClientStopsSendingAudio(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"I would like to know"}, turns: []stubTurn{{text: "What?"}}}
		c := newClient(t, up, "")
		began := time.Now()
		c.stream(clip(t, 0, firstSpeechEnd))
		synctest.Wait()
		if c.count(ServerSpeechStarted) != 1 || c.count(ServerSpeechStopped)+c.count(ServerAudioCommitted) != 0 {
			t.Fatalf("while the caller speaks: %v", c.types())
		}
		c.next(ServerAudioCommitted, 1)
		// The time without audio counts as silence, from when it began.
		if waited, want := time.Since(began), eagerness[EagernessAuto].end; waited < want || waited > want+idleAfter {
			t.Fatalf("the turn ended %v after the audio did", waited)
		}
		if done := c.playAll(1); done.Status != StatusCompleted {
			t.Fatalf("reply %+v", done)
		}
		// The time without audio is no part of the audio the client sent.
		c.stream(clip(t, firstSpeechEnd, wholeClip))
		if started, stopped := c.next(ServerSpeechStarted, 2), c.next(ServerSpeechStopped, 2); !near(started.AudioStartMS, secondSpeechAt-int(prefixPadding.Milliseconds())) ||
			!near(stopped.AudioEndMS, secondSpeechEnd) {
			t.Fatalf("after a pause, speech from %d to %d ms", *started.AudioStartMS, *stopped.AudioEndMS)
		}
	})
}

// talking opens a session whose first reply is being played.
func talking(t *testing.T, up *stubUpstream, settings string) (*client, string) {
	return telling(t, up, settings, "Once upon a time there was a lighthouse keeper.")
}

// telling opens a session whose first reply, a story, is being played.
func telling(t *testing.T, up *stubUpstream, settings, story string) (*client, string) {
	up.turns = append([]stubTurn{{text: story}}, up.turns...)
	later := up.transcripts
	up.transcripts = nil
	c := newClient(t, up, settings)
	c.say(up, "Tell me a story")
	c.next(ServerTranscriptCompleted, 1)
	up.mu.Lock()
	up.transcripts = later
	up.mu.Unlock()
	response := c.next(ServerResponseCreated, 1).Response.ID
	c.wait(ServerAudioDone, 1, response)
	c.send(ClientPlaybackStarted, ClientEvent{ResponseID: response})
	return c, response
}

func TestWithAnySoundSpeechStopsAReplyThatIsBeingPlayed(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"I would like to know"}, turns: []stubTurn{{text: "Know what?"}}}
		c, response := talking(t, up, `{"interruptions":"any_sound"}`)
		// The speech starts at 320 ms: a quarter of a second of it is not
		// enough, an echo is often that long.
		c.stream(clip(t, 0, 544))
		synctest.Wait()
		if c.count(ServerSpeechStarted) != 1 || c.count(ServerPlaybackClear) != 0 {
			t.Fatalf("after 224 ms of speech: %v", c.types())
		}
		c.stream(clip(t, 544, firstSpeechEnd))
		if clear := c.next(ServerPlaybackClear, 1); clear.ResponseID != response {
			t.Fatalf("clear %+v", clear)
		}
		played := 100
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		done := c.wait(ServerResponseDone, 1, response).Response
		if done.Status != StatusCancelled || done.StatusDetails.Reason != ReasonTurnDetected || done.Metrics.PlayedMS != played || done.Metrics.TextHeard != "Once upon a time..." {
			t.Fatalf("reply %+v with %+v", done, done.Metrics)
		}
		c.playAll(2)
		want := []string{"user:Tell me a story", "assistant:Once upon a time...", "user:I would like to know", "assistant:Know what?"}
		if got := c.history(); !slices.Equal(got, want) {
			t.Fatalf("history %q", got)
		}
		if c.count(ServerPlaybackDuck) != 0 {
			t.Fatalf("the reply was played lower first: %v", c.types())
		}
	})
}

func TestAWordStopsAReplyThatIsBeingPlayed(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"I would like to know"}, turns: []stubTurn{{text: "Know what?"}}}
		c, response := talking(t, up, "")
		// The speech starts at 320 ms: a quarter of a second of it does
		// nothing, and more lowers the reply until a word comes.
		c.stream(clip(t, 0, 544))
		synctest.Wait()
		if c.count(ServerSpeechStarted) != 1 || c.count(ServerPlaybackDuck) != 0 {
			t.Fatalf("after 224 ms of speech: %v", c.types())
		}
		c.stream(clip(t, 544, 1200))
		if duck := c.next(ServerPlaybackDuck, 1); duck.ResponseID != response {
			t.Fatalf("duck %+v", duck)
		}
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 0 {
			t.Fatalf("speech stopped the reply before any word: %v", c.types())
		}
		up.transcriber.partial(" I")
		c.wait(ServerPlaybackClear, 1, response)
		played := 100
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		if done := c.wait(ServerResponseDone, 1, response).Response; done.Status != StatusCancelled || done.StatusDetails.Reason != ReasonTurnDetected {
			t.Fatalf("reply %+v", done)
		}
		c.stream(clip(t, 1200, firstSpeechEnd))
		c.playAll(2)
		asked := slices.ContainsFunc(up.judged(), func(request DecisionRequest) bool {
			return request.Questions[0].Name == questionInterruption
		})
		if c.count(ServerPlaybackRestore) != 0 || asked {
			t.Fatalf("the reply was restored, or its words judged (%v): %v", asked, c.types())
		}
	})
}

func TestASoundWithoutWordsOnlyLowersTheReply(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{""}}
		c, response := talking(t, up, "")
		c.stream(clip(t, 0, firstSpeechEnd))
		c.next(ServerPlaybackDuck, 1)
		time.Sleep(2 * time.Second)
		if restore := c.next(ServerPlaybackRestore, 1); restore.ResponseID != response {
			t.Fatalf("restore %+v", restore)
		}
		if c.count(ServerPlaybackClear) != 0 || c.count(ServerResponseCreated) != 1 {
			t.Fatalf("a sound without words stopped the reply, or was answered: %v", c.types())
		}
		c.send(ClientPlaybackStopped, ClientEvent{ResponseID: response})
		if done := c.wait(ServerResponseDone, 1, response).Response; done.Status != StatusCompleted {
			t.Fatalf("reply %+v", done)
		}
	})
}

func TestWithInterruptionsOffTheMicrophoneIsIgnoredDuringAReply(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"I would like to know"}, turns: []stubTurn{{text: "Know what?"}}}
		c, response := talking(t, up, `{"interruptions":"off"}`)
		heard := up.transcriber.appended
		c.stream(clip(t, 0, firstSpeechEnd))
		time.Sleep(time.Second)
		if c.count(ServerSpeechStarted)+c.count(ServerPlaybackClear) != 0 || up.transcriber.appended != heard {
			t.Fatalf("speech during the reply was heard: %v", c.types())
		}
		c.send(ClientPlaybackStopped, ClientEvent{ResponseID: response})
		c.wait(ServerResponseDone, 1, response)

		// Speech that starts as the reply ends is heard, without any of the
		// audio from during the reply before it.
		said := clip(t, firstSpeechAt, firstSpeechEnd)
		c.stream(said)
		c.playAll(2)
		if c.count(ServerSpeechStarted) != 1 || up.transcriber.appended-heard > len(said) {
			t.Fatalf("speech after the reply: %d bytes heard of %d sent, %v", up.transcriber.appended-heard, len(said), c.types())
		}
	})
}

// meant is a decision model that finds words said over a reply meant to stop
// it once they hold the word it is given, and never without one.
func meant(word string) func(context.Context, DecisionRequest) (map[string]float64, error) {
	return func(_ context.Context, request DecisionRequest) (map[string]float64, error) {
		answers := map[string]float64{}
		for _, question := range request.Questions {
			answers[question.Name] = testYes
			if question.Name == questionInterruption && (word == "" || !strings.HasSuffix(request.Input, word)) {
				answers[question.Name] = testNo
			}
		}
		return answers, nil
	}
}

const onlyMeant = `{"interruptions":"intentional"}`

func TestWordsThatAreNotMeantToInterruptLeaveTheReplyPlaying(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{decide: meant(""), transcripts: []string{"uh huh yeah"}}
		c, response := talking(t, up, onlyMeant)
		c.stream(clip(t, 0, 1200))
		synctest.Wait()
		if c.count(ServerSpeechStarted) != 1 || c.count(ServerPlaybackClear) != 0 || len(up.judged()) != 1 {
			t.Fatalf("before any word: %v, %d verdicts", c.types(), len(up.judged()))
		}
		// The words are judged as they come.
		up.transcriber.partial(" uh")
		synctest.Wait()
		up.transcriber.partial(" huh")
		synctest.Wait()
		judged := up.judged()
		want := "(assistant, speaking now): Once upon a time there was a lighthouse keeper.\n" + latestLine + "uh"
		if len(judged) != 3 || judged[1].Questions[0].Name != questionInterruption || !strings.HasSuffix(judged[1].Input, want) ||
			!strings.HasSuffix(judged[2].Input, want+" huh") {
			t.Fatalf("the decision model read %+v", judged)
		}
		c.stream(clip(t, 1200, firstSpeechEnd))
		time.Sleep(2 * time.Second)

		skipped := c.next(ServerResponseSkipped, 1)
		if skipped.Reason != SkippedNotInterruption || *skipped.Judgment.Interruption != testNo || skipped.ItemID != c.next(ServerSpeechStarted, 1).ItemID {
			t.Fatalf("skipped %+v with %+v", skipped, skipped.Judgment)
		}
		if c.count(ServerPlaybackClear) != 0 || c.count(ServerResponseCreated) != 1 {
			t.Fatalf("the reply was stopped, or the words answered: %v", c.types())
		}
		if c.count(ServerPlaybackDuck) != 1 || c.next(ServerPlaybackRestore, 1).ResponseID != response {
			t.Fatalf("the reply was not lowered and restored once: %v", c.types())
		}
		c.send(ClientPlaybackStopped, ClientEvent{ResponseID: response})
		if done := c.wait(ServerResponseDone, 1, response).Response; done.Status != StatusCompleted {
			t.Fatalf("reply %+v", done)
		}
		// The words are in the conversation where they were said.
		want2 := []string{"user:Tell me a story uh huh yeah", "assistant:Once upon a time there was a lighthouse keeper."}
		if got := c.history(); !slices.Equal(got, want2) {
			t.Fatalf("history %q", got)
		}
	})
}

func TestWordsMeantToInterruptStopTheReply(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{decide: meant("stop"), transcripts: []string{"well stop"}, turns: []stubTurn{{text: "Stopping."}}}
		c, response := talking(t, up, onlyMeant)
		c.stream(clip(t, 0, 1200))
		up.transcriber.partial(" well")
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 0 {
			t.Fatalf("a word that was not meant to stop the reply did: %v", c.types())
		}
		up.transcriber.partial(" stop")
		c.wait(ServerPlaybackClear, 1, response)
		played := 50
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		if done := c.wait(ServerResponseDone, 1, response).Response; done.Status != StatusCancelled || done.StatusDetails.Reason != ReasonTurnDetected {
			t.Fatalf("reply %+v", done)
		}
		c.stream(clip(t, 1200, firstSpeechEnd))
		c.playAll(2)
		if c.count(ServerResponseSkipped) != 0 {
			t.Fatalf("the interruption was not answered: %v", c.types())
		}
		if c.count(ServerPlaybackDuck) != 1 || c.count(ServerPlaybackRestore) != 0 {
			t.Fatalf("the reply was not lowered once and then stopped: %v", c.types())
		}
	})
}

func TestSpeechWithoutAVerdictOnItsWordsStopsTheReply(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{decide: meant("")}
		c, response := talking(t, up, onlyMeant)
		// Someone talks on and on, and no word comes from the recognizer.
		talk := clip(t, 400, 1800)
		c.stream(clip(t, 0, 400))
		c.stream(talk)
		c.stream(talk)
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 0 {
			t.Fatalf("after 2.8 s of speech: %v", c.types())
		}
		c.stream(talk)
		c.wait(ServerPlaybackClear, 1, response)
	})
}

// heardLater is how long after a reply began to be played the microphone
// picks it up in these tests: by then the reply has said all its words.
const heardLater = time.Second

// recognizes has the recognizer send words of the speech under way.
func (c *client) recognizes(up *stubUpstream, words string) {
	up.mu.Lock()
	up.transcriber.sent += words
	up.mu.Unlock()
	up.transcriber.partial(words)
}

func TestAReplysEchoIsNotTheCallersWords(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// The microphone picks the reply up from its second word on, and the
		// caller then asks about it.
		up := &stubUpstream{
			transcripts: []string{"upon a time there was a lighthouse keeper. Which lighthouse?"},
			turns:       []stubTurn{{text: "The old one."}},
			voices:      []Voices{voiceOf(0), voiceOf(0)},
		}
		c, response := talking(t, up, `{"audio":{"input":{"diarization":{}}}}`)
		time.Sleep(heardLater)
		told := c.count(ServerTranscriptDelta)
		c.stream(clip(t, 0, 1200))
		c.next(ServerPlaybackDuck, 1)
		for _, word := range []string{"up", "on", " a", " time", " th", "ere"} {
			c.recognizes(up, word)
		}
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 0 || c.count(ServerTranscriptDelta) != told {
			t.Fatalf("the reply's own words stopped it, or were passed on: %v", c.types())
		}
		// The caller's first word stops the reply, as any word of theirs does.
		c.recognizes(up, " was a lighthouse keeper. Which")
		c.wait(ServerPlaybackClear, 1, response)
		if heard := c.next(ServerTranscriptDelta, told+1); heard.Delta != "Which" {
			t.Fatalf("the caller's first word came as %q", heard.Delta)
		}
		played := int(heardLater.Milliseconds())
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		c.stream(clip(t, 1200, firstSpeechEnd))
		c.playAll(2)
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "Which lighthouse?" {
			t.Fatalf("the turn: %+v", said)
		}
		if parts := c.items()[2].Content[0].Segments; len(parts) != 1 || parts[0].Text != "Which lighthouse?" || parts[0].Speaker != "Speaker 1" {
			t.Fatalf("the turn's parts by speaker: %+v", parts)
		}
		want := []string{"user:Speaker 1: Tell me a story", "assistant:Once upon a time there was a lighthouse keeper.", "user:Speaker 1: Which lighthouse?", "assistant:The old one."}
		if got := c.history(); !slices.Equal(got, want) {
			t.Fatalf("history %q", got)
		}
	})
}

func TestATurnThatIsOnlyAReplysEchoIsNoTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{decide: meant(""), transcripts: []string{"Once upon a time there was a lighthouse keeper."}, turns: []stubTurn{{text: "Unasked."}}}
		c, response := talking(t, up, onlyMeant)
		time.Sleep(heardLater)
		told, judged := c.count(ServerTranscriptDelta), len(up.judged())
		c.stream(clip(t, 0, 1200))
		for _, delta := range []string{"Once", " up", "on", " a", " time"} {
			c.recognizes(up, delta)
		}
		// The reply ends while the microphone still hears it.
		c.send(ClientPlaybackStopped, ClientEvent{ResponseID: response})
		if done := c.wait(ServerResponseDone, 1, response).Response; done.Status != StatusCompleted {
			t.Fatalf("reply %+v", done)
		}
		c.stream(clip(t, 1200, firstSpeechEnd))
		time.Sleep(2 * time.Second)
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "" {
			t.Fatalf("the reply's own words came as a turn: %+v", said)
		}
		if c.count(ServerTranscriptDelta) != told || len(up.judged()) != judged {
			t.Fatalf("the reply's own words were passed on, or judged (%d verdicts): %v", len(up.judged()), c.types())
		}
		if c.count(ServerResponseCreated) != 1 || c.count(ServerResponseSkipped) != 0 {
			t.Fatalf("the reply's own words were answered, or kept as said to someone else: %v", c.types())
		}
		want := []string{"user:Tell me a story", "assistant:Once upon a time there was a lighthouse keeper."}
		if got := c.history(); !slices.Equal(got, want) {
			t.Fatalf("history %q", got)
		}
	})
}

func TestStretchesOfAReplyInATurnAreItsEcho(t *testing.T) {
	const story = "Once upon a time there was a lighthouse keeper."
	// A turn that overheard the whole story.
	heard := &turn{echoes: &reply{chunks: []*speech.Chunk{{Text: story, Samples: OutputSampleRate, Complete: true}}, played: OutputSampleRate}}
	for said, own := range map[string]string{
		// The reply's echo, as a recognizer may give it back: from a word
		// of it on, short of the first word's beginning, a letter off.
		story: "",
		"upon a time there was a lighthouse keeper. Which lighthouse?": "Which lighthouse?",
		"pon a time there was. Which lighthouse?":                      "Which lighthouse?",
		"upon a time there was a lighthouses keeper":                   "",
		"Once upon a time - there was, a lighthouse keeper ... Why?":   "Why?",
		// A word that is not the reply's stays the caller's, and the echo
		// around it is gone.
		"Once upon a time their was a lighthouse keeper":   "their",
		"Wants upon a time there was a lighthouse keeper":  "Wants",
		"Stop! upon a time there was a lighthouse keeper":  "Stop!",
		"Once upon a time no wait was a lighthouse keeper": "no wait",
		// The caller's own words, though the reply holds them: too few in a
		// row, in another order, or after more words than an echo is
		// misheard by.
		"Lighthouse keeper?":                     "Lighthouse keeper?",
		"Was there a keeper?":                    "Was there a keeper?",
		"A time? Once?":                          "A time? Once?",
		"Tell me again upon a time there was":    "Tell me again upon a time there was",
		"Upon a time, you said. A time of what?": "you said. A time of what?",
		"The lighthouse keepers of old":          "The lighthouse keepers of old",
	} {
		echo, _ := heard.echoed(said)
		if got := unechoed(said, echo, 0); got != own {
			t.Errorf("of %q the caller's words are %q, not %q", said, got, own)
		}
	}
	// While a turn is heard, the words at its end that may still become an
	// echo are held back, after a word of the caller's too, and no others.
	for said, told := range map[string]string{
		"Once": "", "Once up": "", "pon a": "", "Once upon a time there": "",
		"Stop": "Stop", "Stop upon a": "Stop", "Stop upon a time": "Stop", "Stop upon a chair": "Stop upon a chair",
		"Once more": "Once more", "Once upon a time their": "their", "Once upon a time their was": "their", "": "",
	} {
		echo, held := heard.echoed(said)
		if got := unechoed(said, echo, held); got != told {
			t.Errorf("of %q so far %q is passed on, not %q", said, got, told)
		}
	}
	// Words that are all the reply's, in whatever order, may be its echo.
	for said, own := range map[string]bool{
		"lighthouse time": true, "pon lighthouse": true, "lighthouse pon": false, "lighthouse stop": false, "": false,
	} {
		if got := heard.repeats(said); got != own {
			t.Errorf("%q all the reply's own words: %v, not %v", said, got, own)
		}
	}
}

func TestAnEchoThatBeginsInsideAWordIsNotTheCallersWords(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// The microphone picks the reply up inside its second word, and the
		// caller then asks about it.
		up := &stubUpstream{
			transcripts: []string{"pon a time there was a lighthouse keeper. Which lighthouse?"},
			turns:       []stubTurn{{text: "The old one."}},
		}
		c, response := talking(t, up, "")
		time.Sleep(heardLater)
		told := c.count(ServerTranscriptDelta)
		c.stream(clip(t, 0, 1200))
		c.next(ServerPlaybackDuck, 1)
		for _, word := range []string{"pon", " a", " time", " th", "ere"} {
			c.recognizes(up, word)
		}
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 0 || c.count(ServerTranscriptDelta) != told {
			t.Fatalf("the reply's own words stopped it, or were passed on: %v", c.types())
		}
		c.recognizes(up, " was a lighthouse keeper. Which")
		c.wait(ServerPlaybackClear, 1, response)
		if heard := c.next(ServerTranscriptDelta, told+1); heard.Delta != "Which" {
			t.Fatalf("the caller's first word came as %q", heard.Delta)
		}
		played := int(heardLater.Milliseconds())
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		c.stream(clip(t, 1200, firstSpeechEnd))
		c.playAll(2)
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "Which lighthouse?" {
			t.Fatalf("the turn: %+v", said)
		}
	})
}

func TestACallersWordBeforeAnEchoIsHeardAtOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"Stop! upon a time there was a lighthouse keeper."}, turns: []stubTurn{{text: "Stopping."}}}
		c, response := talking(t, up, "")
		time.Sleep(heardLater)
		told := c.count(ServerTranscriptDelta)
		c.stream(clip(t, 0, 1200))
		c.recognizes(up, "Stop!")
		c.wait(ServerPlaybackClear, 1, response)
		if heard := c.next(ServerTranscriptDelta, told+1); heard.Delta != "Stop!" {
			t.Fatalf("the caller's word came as %q", heard.Delta)
		}
		played := int(heardLater.Milliseconds())
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		// The microphone goes on hearing the reply until it is cleared:
		// none of that is passed on as the caller's.
		for _, word := range []string{" upon", " a", " time", " there", " was"} {
			c.recognizes(up, word)
		}
		synctest.Wait()
		if c.count(ServerTranscriptDelta) != told+1 {
			t.Fatalf("the reply's echo was passed on after the caller's word: %v", c.types())
		}
		c.stream(clip(t, 1200, firstSpeechEnd))
		c.playAll(2)
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "Stop!" {
			t.Fatalf("the turn: %+v", said)
		}
		if got := c.history(); len(got) != 4 || got[2] != "user:Stop!" || got[3] != "assistant:Stopping." {
			t.Fatalf("history %q", got)
		}
	})
}

func TestAReplysLastWordsHeardOnceItEndedAreNoTurn(t *testing.T) {
	for name, tc := range map[string]struct {
		after time.Duration
		said  string
	}{
		"soon after the reply ended they are its echo": {echoTail / 4, ""},
		"later they are the caller's":                  {4 * echoTail, "A lighthouse keeper."},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				up := &stubUpstream{transcripts: []string{"A lighthouse keeper."}, turns: []stubTurn{{text: "Yes, a keeper."}}}
				c, response := talking(t, up, "")
				time.Sleep(heardLater)
				// A client need not send the microphone while it plays.
				c.send(ClientPlaybackStopped, ClientEvent{ResponseID: response})
				if done := c.wait(ServerResponseDone, 1, response).Response; done.Status != StatusCompleted {
					t.Fatalf("reply %+v", done)
				}
				time.Sleep(tc.after)
				c.stream(clip(t, 0, firstSpeechEnd))
				time.Sleep(2 * time.Second)
				if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != tc.said {
					t.Fatalf("the turn: %+v", said)
				}
				if answered := c.count(ServerResponseCreated) == 2; answered != (tc.said != "") {
					t.Fatalf("a second reply: %v, for %q: %v", answered, tc.said, c.types())
				}
			})
		})
	}
}

func TestWordsAReplySaidBeforeATurnBeganAreTheCallersOwnThoughItEndsMeanwhile(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"The sea was calm?"}, turns: []stubTurn{{text: "Like a mirror."}}}
		c, response := telling(t, up, "", longStory)
		// The caller speaks as the reply's last sentence ends, and the
		// reply's end is reported before their speech is sure: its third
		// sentence, a second before, cannot be what the microphone hears.
		time.Sleep(3 * time.Second)
		c.stream(clip(t, 0, firstSpeechAt+windowMS))
		if c.count(ServerSpeechStarted) != 0 {
			t.Fatalf("the speech was sure before the reply ended: %v", c.types())
		}
		c.send(ClientPlaybackStopped, ClientEvent{ResponseID: response})
		c.stream(clip(t, firstSpeechAt+windowMS, firstSpeechEnd))
		c.playAll(2)
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "The sea was calm?" {
			t.Fatalf("the turn: %+v", said)
		}
	})
}

func TestAWordSaidAfterAnEchoInsideATurnIsJudged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{decide: meant("stop"), transcripts: []string{"their was a lighthouse keeper stop"}, turns: []stubTurn{{text: "Stopping."}}}
		c, response := talking(t, up, onlyMeant)
		time.Sleep(heardLater)
		c.stream(clip(t, 0, 1200))
		// A word of the reply's echo that was misheard, then more of the
		// echo: its words are judged as the caller's until they are told.
		for _, word := range []string{"their", " was", " a", " lighthouse", " keeper"} {
			c.recognizes(up, word)
			synctest.Wait()
		}
		if c.count(ServerPlaybackClear) != 0 {
			t.Fatalf("the reply's echo stopped it: %v", c.types())
		}
		// The caller's word is judged as it comes, not at the turn's end.
		c.recognizes(up, " stop")
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 1 || c.next(ServerPlaybackClear, 1).ResponseID != response {
			t.Fatalf("the caller's word did not stop the reply: %v", c.types())
		}
	})
}

func TestWithoutAVerdictAReplysOwnWordsDoNotStopIt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"lighthouse time stop"}}
		c, response := talking(t, up, onlyMeant)
		up.mu.Lock()
		up.decide = func(context.Context, DecisionRequest) (map[string]float64, error) {
			return nil, errors.New("the decision model is away")
		}
		up.mu.Unlock()
		time.Sleep(heardLater)
		c.stream(clip(t, 0, 1200))
		// Words of the reply, in no order of its own: the second shows that
		// they are no echo word for word, and nothing says that they were
		// meant to stop the reply.
		before := len(up.judged())
		c.recognizes(up, "lighthouse")
		synctest.Wait()
		c.recognizes(up, " time")
		synctest.Wait()
		if len(up.judged()) != before+1 || c.count(ServerPlaybackClear) != 0 {
			t.Fatalf("after %d verdicts asked for, the reply's own words stopped it: %v", len(up.judged())-before, c.types())
		}
		// A word the reply did not say stops it, as before.
		c.recognizes(up, " stop")
		c.wait(ServerPlaybackClear, 1, response)
	})
}

func TestAWordTheReplySaysOnlyLaterStopsItWithoutAVerdict(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{}
		c, response := telling(t, up, onlyMeant, longStory)
		// The verdict takes its time and never comes.
		wait := judgeWait - 50*time.Millisecond
		up.mu.Lock()
		up.decide = func(context.Context, DecisionRequest) (map[string]float64, error) {
			time.Sleep(wait)
			return nil, errors.New("the decision model is away")
		}
		up.mu.Unlock()
		// The reply is in its second sentence. The caller says a word of
		// its third, which the reply reaches while the verdict is awaited:
		// the word was the caller's when it came.
		time.Sleep(900 * time.Millisecond)
		c.stream(clip(t, 0, 1200))
		c.recognizes(up, "Sea?")
		time.Sleep(wait + 10*time.Millisecond)
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 1 || c.next(ServerPlaybackClear, 1).ResponseID != response {
			t.Fatalf("a word the reply had not said yet did not stop it without a verdict: %v", c.types())
		}
	})
}

func TestAFewWordsOfAReplyAreTheCallersOwn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"Lighthouse keeper?"}, turns: []stubTurn{{text: "Yes, a keeper."}}}
		c, response := talking(t, up, "")
		time.Sleep(heardLater)
		c.stream(clip(t, 0, firstSpeechEnd))
		c.wait(ServerPlaybackClear, 1, response)
		played := 100
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		c.playAll(2)
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "Lighthouse keeper?" {
			t.Fatalf("the turn: %+v", said)
		}
	})
}

// longStory is a reply of five sentences, about half a second of audio each
// with the pause before it.
const longStory = "The keeper climbed the stairs at dusk. He lit the great lamp for the ships. The sea was calm and silver " +
	"that night. A small boat came out of the fog. Its sailor waved and went on north."

func TestWordsAReplySaidBeforeATurnBeganAreTheCallersOwn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"The keeper climbed the stairs?"}, turns: []stubTurn{{text: "Every evening."}}}
		c, response := telling(t, up, "", longStory)
		// The caller speaks once the reply is two seconds in, before its
		// last sentence: its first sentence cannot be what the microphone
		// hears.
		time.Sleep(2 * time.Second)
		c.stream(clip(t, 0, 1200))
		c.recognizes(up, "The keeper")
		c.wait(ServerPlaybackClear, 1, response)
		played := 2000
		c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
		c.stream(clip(t, 1200, firstSpeechEnd))
		c.playAll(2)
		if said := c.next(ServerTranscriptCompleted, 2); said.Transcript != "The keeper climbed the stairs?" {
			t.Fatalf("the turn: %+v", said)
		}
	})
}

func TestAWordAReplyHasYetToSayStopsIt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{}
		c, _ := telling(t, up, "", longStory)
		// The reply is in its second sentence, and the fog in its fourth.
		time.Sleep(300 * time.Millisecond)
		c.stream(clip(t, 0, 1200))
		c.recognizes(up, "Fog?")
		synctest.Wait()
		if c.count(ServerPlaybackClear) != 1 {
			t.Fatalf("a word the reply had not said yet did not stop it: %v", c.types())
		}
	})
}

func TestUnplayedWordsSurviveAnInterruption(t *testing.T) {
	const (
		caller   = "A small boat"
		position = 300 * time.Millisecond
	)
	for _, ack := range []bool{true, false} {
		synctest.Test(t, func(t *testing.T) {
			up := &stubUpstream{decide: meant("boat"), transcripts: []string{caller}, turns: []stubTurn{{text: "Right."}}}
			c, response := telling(t, up, onlyMeant, longStory)
			time.Sleep(position)
			c.stream(clip(t, 0, 1200))
			c.recognizes(up, caller)
			c.wait(ServerPlaybackClear, 1, response)
			played := int(position.Milliseconds())
			if ack {
				c.send(ClientPlaybackCleared, ClientEvent{ResponseID: response, AudioEndMS: &played})
			} else {
				// A drain notification may race the request to clear playback.
				c.send(ClientPlaybackStopped, ClientEvent{ResponseID: response})
			}
			c.stream(clip(t, 1200, secondSpeechAt))
			if got := c.next(ServerTranscriptCompleted, 2).Transcript; got != caller {
				t.Fatalf("acknowledged=%v: caller said %q, got %q", ack, caller, got)
			}
			done := c.wait(ServerResponseDone, 1, response).Response
			if done.Metrics.PlayedMS != played || strings.Contains(done.Metrics.TextHeard, caller) {
				t.Fatalf("unexpected playback position: %+v", done.Metrics)
			}
		})
	}
}

func TestEchoDoesNotVoteForTheCallersSpeaker(t *testing.T) {
	const wordDuration = time.Second
	const framesPerWord = int(wordDuration / VoiceFrame)
	frames := slices.Concat(slices.Repeat([]int8{0}, echoWords*framesPerWord), slices.Repeat([]int8{1}, framesPerWord))
	heard := &segment{
		text:    "Once upon a stop!",
		samples: samplesIn((echoWords+1)*wordDuration + segmentSilence),
		spoke:   &Voices{Frames: frames},
	}
	parts := spokenSegments(&turn{segments: []*segment{heard}}, []bool{true, true, true, false})
	want := []Segment{{Speaker: "Speaker 2", Text: "stop!", Start: 3, End: 4}}
	if !slices.Equal(parts, want) {
		t.Fatalf("caller after echo: %+v", parts)
	}
}

func TestClientEndsTurnsWithTurnDetectionOff(t *testing.T) {
	up := &stubUpstream{transcripts: []string{"Push to talk"}, turns: []stubTurn{{text: "Heard."}}}
	c := newClient(t, up, `{"audio":{"input":{"turn_detection":null}}}`)
	c.stream(clip(t, 0, 500))
	c.send(ClientAudioCommit, ClientEvent{})
	c.playAll(1)
	up.mu.Lock()
	heard := up.transcriber.appended
	up.mu.Unlock()
	if heard != len(clip(t, 0, 500)) || c.count(ServerSpeechStarted) != 0 || len(up.judged()) != 0 {
		t.Fatalf("the recognizer got %d bytes; events %v", heard, c.types())
	}
	if got := c.history(); !slices.Equal(got, []string{"user:Push to talk", "assistant:Heard."}) {
		t.Fatalf("history %q", got)
	}

	c.update(`{"audio":{"input":{"turn_detection":{"type":"server_vad"}}}}`)
	c.send(ClientAudioCommit, ClientEvent{EventID: "late"})
	if refused := c.next(ServerError, 1).Error; refused.Code != CodeInvalidEvent || refused.EventID != "late" {
		t.Fatalf("error %+v", refused)
	}
}

func TestClearDropsTheSpeechUnderWay(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		up := &stubUpstream{transcripts: []string{"I would"}}
		c := newClient(t, up, "")
		c.stream(clip(t, 0, 1000))
		c.send(ClientAudioClear, ClientEvent{})
		time.Sleep(2 * time.Second)
		if c.count(ServerSpeechStarted) != 1 || c.count(ServerAudioCommitted)+c.count(ServerResponseCreated)+c.count(ServerItemDone) != 0 {
			t.Fatalf("dropped speech left a trace: %v", c.types())
		}
	})
}
