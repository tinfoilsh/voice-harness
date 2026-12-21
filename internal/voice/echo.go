package voice

import (
	"strings"
	"time"
	"unicode"

	"github.com/tinfoilsh/voice-harness/internal/speech"
)

const (
	// echoWords is how many words of a reply, one after the other, a turn
	// begins with for them to be the reply's echo. Fewer may be the caller's
	// own: a word of the reply said back to it.
	echoWords = 3
	// echoLag is how far before a turn's speech began, with its padding, the
	// reply's words may be in it: a microphone hears the reply later than the
	// client reports playing it, and where a word lies in a sentence's audio
	// is an estimate. Words the reply said earlier are the caller's when the
	// caller says them: an answer that repeats the end of a question.
	echoLag = 300 * time.Millisecond
)

// plainWords returns the words of a text as they are compared with those of
// another: their letters and digits, in lower case.
func plainWords(text string) []string {
	var words []string
	for _, field := range strings.Fields(text) {
		if word := plain(field); word != "" {
			words = append(words, word)
		}
	}
	return words
}

func plain(word string) string {
	return strings.Map(func(char rune) rune {
		if unicode.IsLetter(char) || unicode.IsDigit(char) {
			return unicode.ToLower(char)
		}
		return -1
	}, word)
}

// overhears notes the reply that is being played as a turn's speech begins,
// and where the reply's audio was then: from there on the microphone may
// pick up the reply's own words. Session.hearing is held.
func (s *Session) overhears(r *reply) {
	since := time.Duration(s.ear.position-s.ear.segmentAt)*windowDuration + echoLag
	s.mu.Lock()
	if t := s.turn; t != nil && t.echoes == nil {
		t.echoes, t.echoFrom = r, r.heardLocked()-int(since*OutputSampleRate/time.Second)
	}
	s.mu.Unlock()
}

// echoed returns how many of a turn's words, from the first, are the echo of
// the reply that was being played when its speech began: they repeat, one
// after the other, what the reply has said since, and are echoWords at least.
// whole reports that every word so far repeats the reply, however few they
// are: the words that follow will tell whose they are. Session.mu is held.
func (t *turn) echoed(said string) (count int, whole bool) {
	r := t.echoes
	if r == nil {
		return 0, false
	}
	chunks := make([]speech.Chunk, len(r.chunks))
	var text strings.Builder
	for index, chunk := range r.chunks {
		chunks[index] = *chunk
		text.WriteString(chunk.Text + wordSeparator)
	}
	// A reply that is no longer played has said all it was going to.
	until := r.heardLocked()
	perRune := samplesPerRune(r.chunks)
	spoken := plainWords(text.String())
	saidBy := func(played int) int {
		return min(len(spoken), len(plainWords(speech.HeardText(chunks, played, 0, perRune).Text)))
	}
	from := saidBy(t.echoFrom)
	spoken = spoken[from:max(from, saidBy(until))]
	// at is where each word that is compared stands among those said.
	var words []string
	var at []int
	fields := strings.Fields(said)
	for index, field := range fields {
		if word := plain(field); word != "" {
			words, at = append(words, word), append(at, index)
		}
	}
	run := 0
	for start := range spoken {
		length := 0
		for length < len(words) && start+length < len(spoken) && words[length] == spoken[start+length] {
			length++
		}
		// A delta may end inside a word. Hold that prefix, but never
		// count the incomplete word as a match in a final transcript.
		if length == len(words)-1 && start+length < len(spoken) && strings.HasPrefix(spoken[start+length], words[length]) {
			whole = true
		}
		run = max(run, length)
	}
	switch {
	case run < echoWords:
		return 0, whole || run > 0 && run == len(words)
	case run == len(words):
		return len(fields), true
	}
	return at[run], whole
}
