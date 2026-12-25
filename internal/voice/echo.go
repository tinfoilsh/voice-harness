package voice

import (
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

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
	// echoTail is how long after a reply stopped being played a turn's
	// speech may begin and still hold the reply's last words: a loudspeaker,
	// a wireless one above all, plays later than its client reports.
	echoTail = time.Second
	// echoStrays is how many words that are not the reply's may stand before
	// a stretch of its echo, at a turn's start or after an earlier stretch.
	// The recognizer mishears a word of an echo now and then, and a caller
	// may say a word over one: such words stay the caller's.
	echoStrays = 2
	// clippedLetters is how many letters are left, at least, of a word whose
	// beginning a turn's audio cut off. nearLetters is how long a word is,
	// at least, for one that differs from it by a letter to be the same word
	// as the recognizer heard it.
	clippedLetters = 3
	nearLetters    = 5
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

// alike reports that a word a turn holds is the word a reply said, as a
// recognizer may give it back: the same, a letter apart when it is long, or
// short of its beginning when it is the turn's first, whose audio starts
// where the speech was found.
func alike(heard, said string, first bool) bool {
	if heard == said {
		return true
	}
	if first && utf8.RuneCountInString(heard) >= clippedLetters && strings.HasSuffix(said, heard) {
		return true
	}
	return max(utf8.RuneCountInString(heard), utf8.RuneCountInString(said)) >= nearLetters && letterApart(heard, said)
}

// letterApart reports that two words differ by one letter that is another,
// left out or added.
func letterApart(a, b string) bool {
	long, short := []rune(a), []rune(b)
	if len(long) < len(short) {
		long, short = short, long
	}
	if len(long)-len(short) > 1 {
		return false
	}
	at := 0
	for at < len(short) && long[at] == short[at] {
		at++
	}
	if len(long) == len(short) {
		return slices.Equal(long[at+1:], short[at+1:])
	}
	return slices.Equal(long[at+1:], short[at:])
}

// echoRun returns the longest stretch of a reply's words that a turn's words
// repeat from their first on, one after the other, and where in the reply's
// words it begins: the earliest of the longest.
func echoRun(words, spoken []string, first bool) (start, length int) {
	for from := range spoken {
		run := 0
		for run < len(words) && from+run < len(spoken) && alike(words[run], spoken[from+run], first && run == 0) {
			run++
		}
		if run > length {
			start, length = from, run
		}
	}
	return start, length
}

// mayBecomeEcho reports that a turn's words so far all repeat a reply's, one
// after the other, where the last may be a word a delta ended inside of: the
// words that follow will tell whose they are.
func mayBecomeEcho(words, spoken []string, first bool) bool {
	last := len(words) - 1
	for from := range spoken {
		run := 0
		for run < len(words) && from+run < len(spoken) && alike(words[run], spoken[from+run], first && run == 0) {
			run++
		}
		if run == len(words) || run == last && from+run < len(spoken) && strings.HasPrefix(spoken[from+run], words[last]) {
			return true
		}
	}
	return false
}

// echoRuns tells which of a turn's words are the echo of a reply that said
// the words spoken while the turn was heard: stretches of echoWords words at
// least that repeat the reply's, each later in the reply than the one
// before, with at most echoStrays other words before each. Those other
// words are the caller's, and so is everything from the first stretch of
// more of them on. held is how many words at the end may still become such
// a stretch, however few they are: the words that follow will tell.
func echoRuns(words, spoken []string) (echo []bool, held int) {
	echo = make([]bool, len(words))
	for at, own := 0, 0; at < len(words) && own <= echoStrays; {
		start, length := echoRun(words[at:], spoken, at == 0)
		if length < echoWords {
			if mayBecomeEcho(words[at:], spoken, at == 0) {
				return echo, len(words) - at
			}
			at, own = at+1, own+1
			continue
		}
		for index := at; index < at+length; index++ {
			echo[index] = true
		}
		at, own, spoken = at+length, 0, spoken[start+length:]
	}
	return echo, 0
}

// hushLocked notes that a reply is no longer being played, and since when.
// Session.mu is held.
func (r *reply) hushLocked() {
	if r.audible {
		r.audible, r.quiet = false, time.Now()
	}
}

// overhears notes, as a turn's speech begins, the reply it may hold the echo
// of and where that reply's audio was then: from there on the microphone
// may pick up the reply's own words. The reply is the session's latest, r,
// while it is being played or when it stopped being played at most echoTail
// before the speech began: of one that had stopped by then the microphone
// may still hear what was played from echoTail before the speech on.
// Session.hearing is held.
func (s *Session) overhears(r *reply) {
	if r == nil {
		return
	}
	// The turn's speech began this long ago, with its padding.
	began := time.Duration(s.ear.position-s.ear.segmentAt) * windowDuration
	since := began + echoLag
	s.mu.Lock()
	defer s.mu.Unlock()
	if !r.audible {
		// The reply had then been quiet for this long, or went quiet that
		// long after.
		quiet := time.Since(r.quiet) - began
		if r.quiet.IsZero() || quiet > echoTail {
			return
		}
		since = echoLag - quiet
		if quiet > 0 {
			since += echoTail
		}
	}
	if t := s.turn; t != nil && t.echoes == nil {
		t.echoes, t.echoFrom = r, r.heardLocked()-int(since*OutputSampleRate/time.Second)
	}
}

// replied returns the words the reply a turn may hold the echo of has said
// since the turn's speech began, as they are compared. Session.mu is held.
func (t *turn) replied() []string {
	r := t.echoes
	if r == nil {
		return nil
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
	return spoken[from:max(from, saidBy(until))]
}

// echoed tells which of the words a turn holds, as strings.Fields cuts them,
// are the echo of the reply it may have overheard, see echoRuns. It is nil
// when none is. held is how many of them at the end may still become that
// reply's echo. Session.mu is held.
func (t *turn) echoed(said string) (echo []bool, held int) {
	spoken := t.replied()
	if len(spoken) == 0 {
		return nil, 0
	}
	// at is where each word that is compared stands among those said.
	var words []string
	var at []int
	fields := strings.Fields(said)
	for index, field := range fields {
		if word := plain(field); word != "" {
			words, at = append(words, word), append(at, index)
		}
	}
	runs, open := echoRuns(words, spoken)
	if open > 0 {
		held = len(fields) - at[len(words)-open]
	}
	if !slices.Contains(runs, true) {
		return nil, held
	}
	// A mark that is no word goes with the word before it, or with the
	// first word when it stands before every word.
	echo = make([]bool, len(fields))
	for word, field := 0, 0; field < len(fields); field++ {
		if word+1 < len(at) && at[word+1] <= field {
			word++
		}
		echo[field] = runs[word]
	}
	return echo, held
}

// unechoed returns what a turn holds without the words that are a reply's
// echo, and without the held words at its end that may become it.
func unechoed(said string, echo []bool, held int) string {
	if echo == nil && held == 0 {
		return said
	}
	fields := strings.Fields(said)
	var own []string
	for index, field := range fields[:len(fields)-held] {
		if echo == nil || !echo[index] {
			own = append(own, field)
		}
	}
	return strings.Join(own, wordSeparator)
}

// repeats reports that a turn's words are all words the reply it may have
// overheard has said since the turn's speech began: they may be its echo
// though they do not follow it word for word. Session.mu is held.
func (t *turn) repeats(said string) bool {
	words, spoken := plainWords(said), t.replied()
	if len(words) == 0 {
		return false
	}
	for index, word := range words {
		if !slices.ContainsFunc(spoken, func(replied string) bool { return alike(word, replied, index == 0) }) {
			return false
		}
	}
	return true
}
