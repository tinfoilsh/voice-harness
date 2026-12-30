package voice

import (
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
)

const (
	// VoiceFrame is the audio one entry of Voices.Frames covers, and
	// NoSpeaker its value when nobody is heard.
	VoiceFrame = 10 * time.Millisecond
	NoSpeaker  = -1

	// speakerWait is how long a turn whose words are known waits for its
	// speakers.
	speakerWait = 400 * time.Millisecond

	// The recognizer gives no times. It sends the first piece of a word
	// wordStartLag after the word began, and the last wordEndLag after it
	// ended, in the audio it had been given by then: a word is placed that
	// much earlier.
	wordStartLag = 1000 * time.Millisecond
	wordEndLag   = 770 * time.Millisecond
	// A word's speaker is looked for in its audio, and in at least
	// minWordSpan up to its end. voiceReach is how far from there someone may
	// be heard to count as its speaker when nobody is heard in it.
	minWordSpan = 200 * time.Millisecond
	voiceReach  = time.Second
	// A change of speaker is likelier between sentences than inside one: a
	// sentence of at most longestSentence words goes whole to a speaker who
	// has sentenceShare of them.
	sentenceShare   = 0.7
	longestSentence = 40
	sentenceEnds    = ".?!"

	speakerInstructions = "The people near you are told apart by their voices. A line of a user message starts with who " +
		"said it, such as \"Speaker 1:\": people whose names are not known are numbered in the order they first " +
		"spoke. A label can be wrong, and a line without one could not be attributed. Never read these labels aloud."
)

// companyWords is how many words in a row a speaker has to say to count as
// one of the people in the room: the diarizer tells voices apart word by
// word, and a word or two can go to a voice nobody has.
const companyWords = 4

// severalSpeakers reports whether the spoken turns hold the words of two
// people: two speakers who each said companyWords words in a row.
func severalSpeakers(items []Item) bool {
	heard := map[string]bool{}
	for _, item := range items {
		if item.Type != ItemMessage || item.Role != RoleUser || len(item.Content) == 0 {
			continue
		}
		for _, part := range item.Content[0].Segments {
			if part.Speaker != "" && len(strings.Fields(part.Text)) >= companyWords {
				heard[part.Speaker] = true
			}
		}
	}
	return len(heard) > 1
}

// room reports whether only turns meant for the assistant are answered: as
// settings.Respond says, and with RespondAuto from the turn on, item or one
// before it, with which a session that tells speakers apart has heard two
// people. The turns a client supplied with their speakers count as heard.
// Session.mu is held.
func (s *Session) room(settings Settings, item *Item) bool {
	if settings.Respond != RespondAuto {
		return settings.Respond == RespondWhenAddressed
	}
	if !s.company && settings.Audio.Input.Diarization != nil {
		turns := s.items
		if item != nil {
			turns = append(slices.Clip(turns), *item)
		}
		s.company = severalSpeakers(turns)
	}
	return s.company
}

// sentenceClosers may follow the mark that ends a sentence, as a quotation
// or a bracket closes after it.
const sentenceClosers = "\"')]”’»"

// speakerPrefix starts the label of a speaker the diarizer tells apart.
const speakerPrefix = "Speaker "

// speakerName is the label of a speaker the diarizer tells apart, counted
// from 1 in the order they were first heard.
func speakerName(speaker int) string {
	return speakerPrefix + strconv.Itoa(speaker)
}

// speakerNumber is the number in a label that speakerName wrote, and 0 for
// any other label: a name a client gave, or none. A client that gives a
// speaker such a label names that numbered speaker, as the label reads to
// the language model.
func speakerNumber(label string) int {
	digits, numbered := strings.CutPrefix(label, speakerPrefix)
	number, err := strconv.Atoi(digits)
	if !numbered || err != nil || number < 1 || speakerName(number) != label {
		return 0
	}
	return number
}

// spokenWord is a word of a segment, where it is in the segment's audio in
// samples, and who said it, counted from 1: 0 when that is not known.
type spokenWord struct {
	text       string
	start, end int
	speaker    int
}

// samplesIn is how many samples of the client's audio a duration holds.
func samplesIn(duration time.Duration) int {
	return int(duration * InputSampleRate / time.Second)
}

// words returns a segment's words with where each is in its audio, from when
// the recognizer sent its first piece and its last. The words that came once
// the segment had ended are spread over the speech that was left of it.
func (g *segment) words() []spokenWord {
	fields := strings.Fields(g.text)
	words := make([]spokenWord, len(fields))
	at, began, came, placed, start, end := 0, 0, 0, 0, 0, 0
	for index, field := range fields {
		words[index].text = field
		begins := at + strings.Index(g.text[at:], field)
		at = begins + len(field)
		if placed < index {
			continue
		}
		for began < len(g.arrivals) && g.arrivals[began].bytes <= begins {
			began++
		}
		for came < len(g.arrivals) && g.arrivals[came].bytes < at {
			came++
		}
		if came < len(g.arrivals) && !g.arrivals[came].late {
			end = min(g.samples, max(end, g.arrivals[came].samples-samplesIn(wordEndLag)))
			start = min(end, max(start, g.arrivals[began].samples-samplesIn(wordStartLag)))
			words[index].start, words[index].end, placed = start, end, index+1
		}
	}
	// A segment ends with the silence that closed it.
	rest := max(end, g.samples-samplesIn(segmentSilence)) - end
	for index := placed; index < len(words); index++ {
		words[index].start = end
		if index > placed {
			words[index].start = words[index-1].end
		}
		words[index].end = end + rest*(index-placed+1)/(len(words)-placed)
	}
	return words
}

// attribute names who said each word of a segment: the speaker heard most in
// the word's audio, else the one heard nearest to it within voiceReach, else
// the one heard most in the segment.
func attribute(words []spokenWord, voices Voices) {
	frame := samplesIn(VoiceFrame)
	most := 0
	for speaker, spoken := range voices.Seconds {
		if spoken > 0 && (most == 0 || spoken > voices.Seconds[most-1]) {
			most = speaker + 1
		}
	}
	for index := range words {
		begins := min(words[index].start, words[index].end-samplesIn(minWordSpan))
		from, to := max(0, begins/frame), min(len(voices.Frames), words[index].end/frame)
		words[index].speaker = most
		if heard := heardIn(voices.Frames, from, to); heard != 0 {
			words[index].speaker = heard
		}
	}
}

// bySentence gives each sentence of a segment's words to the speaker who has
// most of it, when that is at least sentenceShare of a sentence that is not
// longer than longestSentence. A sentence ends with a word that ends in one
// of sentenceEnds, and with the segment.
func bySentence(words []spokenWord) {
	begins := 0
	for index, word := range words {
		if index < len(words)-1 && !strings.ContainsAny(word.text[len(word.text)-1:], sentenceEnds) {
			continue
		}
		sentence := words[begins : index+1]
		begins = index + 1
		if len(sentence) > longestSentence {
			continue
		}
		counts := map[int]int{}
		most := 0
		for _, said := range sentence {
			counts[said.speaker]++
			if said.speaker != 0 && counts[said.speaker] > counts[most] {
				most = said.speaker
			}
		}
		if most == 0 || float64(counts[most]) < sentenceShare*float64(len(sentence)) {
			continue
		}
		for at := range sentence {
			sentence[at].speaker = most
		}
	}
}

// heardIn returns who is heard in most of the frames from one to another,
// counted from 1, else who is heard nearest to them within voiceReach, else 0.
func heardIn(frames []int8, from, to int) int {
	var counts []int
	best := NoSpeaker
	for at := from; at < to; at++ {
		speaker := int(frames[at])
		if speaker == NoSpeaker {
			continue
		}
		if speaker >= len(counts) {
			counts = append(counts, make([]int, speaker+1-len(counts))...)
		}
		counts[speaker]++
		if best == NoSpeaker || counts[speaker] > counts[best] {
			best = speaker
		}
	}
	if best != NoSpeaker {
		return best + 1
	}
	for reach := 1; reach <= int(voiceReach/VoiceFrame); reach++ {
		for _, at := range [2]int{from - reach, to - 1 + reach} {
			if at >= 0 && at < len(frames) && frames[at] != NoSpeaker {
				return int(frames[at]) + 1
			}
		}
	}
	return 0
}

// spokenSegments returns a turn's words as the parts that one speaker said
// each, in order, or nil when the diarizer told nothing about any of them.
// The words of the turn that echo marks are a reply's own, and are in no
// part; a nil echo marks none.
func spokenSegments(t *turn, echo []bool) []Segment {
	var parts []Segment
	told := false
	at := 0
	for _, heard := range t.segments {
		if heard.err != nil || heard.text == "" {
			continue
		}
		var words []spokenWord
		for _, word := range heard.words() {
			if at >= len(echo) || !echo[at] {
				words = append(words, word)
			}
			at++
		}
		if len(words) == 0 {
			continue
		}
		if heard.spoke != nil && len(heard.spoke.Frames) > 0 {
			attribute(words, *heard.spoke)
			bySentence(words)
			told = true
		}
		for _, word := range words {
			speaker := ""
			if word.speaker != 0 {
				speaker = speakerName(word.speaker)
			}
			start, end := seconds(heard.from+word.start), seconds(heard.from+word.end)
			if last := len(parts) - 1; last >= 0 && parts[last].Speaker == speaker {
				parts[last].Text += wordSeparator + word.text
				parts[last].End = end
				continue
			}
			parts = append(parts, Segment{Speaker: speaker, Text: word.text, Start: start, End: end})
		}
	}
	if !told {
		return nil
	}
	return parts
}

// seconds is where a sample of the client's audio is, to the millisecond.
func seconds(sample int) float64 {
	return math.Round(float64(sample)*1000/InputSampleRate) / 1000
}

// spokenParts is a spoken turn as an enclave's own service takes it when
// speakers are told apart: the words of each part with its speaker's number,
// or name when the label is not a number's, or the turn's words as one part
// of no known speaker when it has no parts. A sentence that the turn's parts
// split between speakers goes whole to the one who said most of its words,
// and on a tie to the speaker of the sentence before it when that is one of
// them: a service that shows who said what shows no sentence in two pieces.
// The parts of a turn the session took as not said to the assistant say so.
func spokenParts(item Item) []SpokenPart {
	if len(item.Content) == 0 || len(item.Content[0].Segments) == 0 {
		return []SpokenPart{{Text: item.text(), Overheard: item.overheard}}
	}
	var parts []SpokenPart
	var sentence []string
	said := map[string]int{}
	var order []string
	before := ""
	end := func() {
		if len(sentence) == 0 {
			return
		}
		speaker := order[0]
		for _, other := range order[1:] {
			if said[other] > said[speaker] || said[other] == said[speaker] && other == before && len(parts) > 0 {
				speaker = other
			}
		}
		words := strings.Join(sentence, wordSeparator)
		if last := len(parts) - 1; last >= 0 && before == speaker {
			parts[last].Text += wordSeparator + words
		} else {
			part := SpokenPart{Speaker: speakerNumber(speaker), Text: words, Overheard: item.overheard}
			if part.Speaker == 0 {
				part.Name = speaker
			}
			parts = append(parts, part)
		}
		before, sentence, order = speaker, nil, nil
		clear(said)
	}
	for _, segment := range item.Content[0].Segments {
		for _, word := range strings.Fields(segment.Text) {
			if said[segment.Speaker] == 0 {
				order = append(order, segment.Speaker)
			}
			said[segment.Speaker]++
			sentence = append(sentence, word)
			if closed := strings.TrimRight(word, sentenceClosers); closed != "" && strings.ContainsAny(closed[len(closed)-1:], sentenceEnds) {
				end()
			}
		}
	}
	end()
	return parts
}

// spokenLines is a spoken turn as the language model reads it when speakers
// are told apart: a line for each part that one speaker said, which starts
// with the speaker's label, or the turn's words alone when it has no parts.
func spokenLines(item Item) string {
	if len(item.Content) == 0 || len(item.Content[0].Segments) == 0 {
		return item.text()
	}
	lines := make([]string, len(item.Content[0].Segments))
	for index, part := range item.Content[0].Segments {
		lines[index] = part.Text
		if part.Speaker != "" {
			lines[index] = part.Speaker + ": " + part.Text
		}
	}
	return strings.Join(lines, lineSeparator)
}
