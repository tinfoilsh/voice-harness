package spawn

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/tinfoilsh/voice-harness/internal/front"
	"github.com/tinfoilsh/voice-harness/internal/link"
)

const (
	// workerArgument makes the test program a worker: it reports who it is
	// over its link and then does what the link's messages ask.
	workerArgument = "spawn-test-worker"
	askExit        = "exit"
	askSignal      = "signal "
	wait           = 10 * time.Second
)

// report is what a test worker says about itself.
type report struct {
	Pid       int
	User      int
	Group     int
	Groups    []int
	Effective uint32
	Hello     string
}

func TestMain(m *testing.M) {
	if len(os.Args) == 3 && os.Args[1] == workerArgument {
		os.Exit(testWorker(os.Args[2]))
	}
	os.Exit(m.Run())
}

func testWorker(hello string) int {
	front, err := link.Open(os.NewFile(3, "link"))
	if err != nil {
		return 2
	}
	groups, _ := os.Getgroups()
	header := unix.CapUserHeader{Version: unix.LINUX_CAPABILITY_VERSION_3}
	var sets [2]unix.CapUserData
	unix.Capget(&header, &sets[0])
	said, _ := json.Marshal(report{Pid: os.Getpid(), User: os.Getuid(), Group: os.Getgid(), Groups: groups, Effective: sets[0].Effective, Hello: hello})
	if front.Send(link.Ready, said) != nil {
		return 2
	}
	for {
		_, payload, err := front.Receive()
		if err != nil {
			// The front is gone; a worker that was not stopped would stay.
			select {}
		}
		switch asked := string(payload); {
		case asked == askExit:
			return 0
		case strings.HasPrefix(asked, askSignal):
			pid, _ := strconv.Atoi(strings.TrimPrefix(asked, askSignal))
			result := "delivered"
			if err := syscall.Kill(pid, 0); err != nil {
				result = err.Error()
			}
			front.Send(link.Message, []byte(result))
		}
	}
}

// serve runs a spawner of test workers and returns the front's client for it.
func serve(t *testing.T, identities bool) *Client {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	if identities {
		exeBytes, err := os.ReadFile(self)
		if err != nil {
			t.Fatal(err)
		}
		sharedExe, err := os.CreateTemp("/tmp", "voice-spawn-test-*")
		if err != nil {
			t.Fatal(err)
		}
		self = sharedExe.Name()
		t.Cleanup(func() { _ = os.Remove(self) })
		if _, err := sharedExe.Write(exeBytes); err != nil {
			sharedExe.Close()
			t.Fatal(err)
		}
		if err := sharedExe.Chmod(0o755); err != nil {
			sharedExe.Close()
			t.Fatal(err)
		}
		if err := sharedExe.Close(); err != nil {
			t.Fatal(err)
		}
	}
	requests, asker, err := Pair()
	if err != nil {
		t.Fatal(err)
	}
	served := make(chan error, 1)
	go func() {
		served <- Serve(requests, func(hello []byte) ([]string, error) {
			return []string{self, workerArgument, hex.EncodeToString(hello)}, nil
		}, identities)
	}()
	client, err := Connect(asker, []byte("hello"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		client.requests.Close()
		select {
		case err := <-served:
			if err != nil {
				t.Errorf("the spawner ended with %v after the front closed its socket", err)
			}
		case <-time.After(wait):
			t.Error("the spawner did not end after the front closed its socket")
		}
	})
	return client
}

func started(t *testing.T, client *Client) (*front.Worker, report) {
	t.Helper()
	worker, err := client.Start()
	if err != nil {
		t.Fatal(err)
	}
	// A test waits for its workers to be gone: one that outlived the test
	// program would keep the program's output open.
	t.Cleanup(func() {
		worker.Stop()
		awaitGone(t, worker, "when its test ended")
	})
	worker.Link.SetReadDeadline(time.Now().Add(wait))
	kind, payload, err := worker.Link.Receive()
	if err != nil || kind != link.Ready {
		t.Fatalf("the worker did not report: kind %d, %v", kind, err)
	}
	var said report
	if err := json.Unmarshal(payload, &said); err != nil {
		t.Fatal(err)
	}
	return worker, said
}

func awaitGone(t *testing.T, worker *front.Worker, when string) {
	t.Helper()
	select {
	case <-worker.Gone:
	case <-time.After(wait):
		t.Fatalf("the worker was not reported gone %s", when)
	}
}

func alive(pid int) bool {
	return syscall.Kill(pid, 0) == nil || errors.Is(syscall.Kill(pid, 0), syscall.EPERM)
}

func TestSpawnerStartsAWorkerOnTheFrontsLinkAndEndsItWhenAsked(t *testing.T) {
	client := serve(t, false)
	worker, said := started(t, client)
	if said.Hello != hex.EncodeToString([]byte("hello")) {
		t.Errorf("the worker's command line carries %q, want the front's first packet", said.Hello)
	}
	select {
	case <-worker.Gone:
		t.Fatal("a running worker was reported gone")
	case <-time.After(50 * time.Millisecond):
	}

	worker.Stop()
	awaitGone(t, worker, "after it was stopped")
	if alive(said.Pid) {
		t.Errorf("process %d is still there after its worker was reported gone", said.Pid)
	}
}

func TestWorkerThatEndsByItselfIsReportedGone(t *testing.T) {
	client := serve(t, false)
	worker, _ := started(t, client)
	if err := worker.Link.Send(link.Message, []byte(askExit)); err != nil {
		t.Fatal(err)
	}
	awaitGone(t, worker, "after it ended")
}

func TestSpawnerOutlivesARequestItCannotServe(t *testing.T) {
	client := serve(t, false)
	if _, err := client.requests.Write([]byte{request}); err != nil {
		t.Fatal(err)
	}
	if _, said := started(t, client); said.Pid == 0 {
		t.Fatal("no worker after a request that carried no descriptors")
	}
}

func TestIdsAreNotSharedAndAnIdRestsBeforeItIsUsedAgain(t *testing.T) {
	pool := &ids{taken: map[uint32]bool{}}
	first, _ := pool.take()
	second, _ := pool.take()
	if first != FirstID || second == first {
		t.Fatalf("ids %d and %d, want two different ones from %d on", first, second, FirstID)
	}
	pool.free(first)
	if third, _ := pool.take(); third == first || third == second {
		t.Fatalf("id %d was given out again at once, or twice", third)
	}
}

// Needs what a spawner needs: root with the capabilities KILL, SETGID and
// SETUID and no other, as in the container the harness runs in.
func TestWorkersRunUnderIdsOfTheirOwnAndCannotReachEachOther(t *testing.T) {
	if err := Check(); err != nil {
		t.Skipf("not a spawner: %v", err)
	}
	client := serve(t, true)
	one, first := started(t, client)
	two, second := started(t, client)
	for _, said := range []report{first, second} {
		if said.User < FirstID || said.User != said.Group || len(said.Groups) != 0 || said.Effective != 0 {
			t.Errorf("a worker runs as user %d, group %d, groups %v with capabilities %#x", said.User, said.Group, said.Groups, said.Effective)
		}
	}
	if first.User == second.User {
		t.Fatalf("two workers share the id %d", first.User)
	}

	if err := one.Link.Send(link.Message, []byte(askSignal+strconv.Itoa(second.Pid))); err != nil {
		t.Fatal(err)
	}
	one.Link.SetReadDeadline(time.Now().Add(wait))
	_, result, err := one.Link.Receive()
	if err != nil || string(result) != syscall.EPERM.Error() {
		t.Errorf("a worker that signals another got %q (%v), want %q", result, err, syscall.EPERM.Error())
	}

	two.Stop()
	awaitGone(t, two, "after it was stopped, which takes the capability KILL")
	if alive(second.Pid) {
		t.Errorf("process %d is still there", second.Pid)
	}
}
