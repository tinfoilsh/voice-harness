// Package spawn starts each worker under a user id of its own. The kernel
// then keeps a worker from signaling another worker or the front, from
// reading their memory and environment, and from changing their limits and
// scheduling, whatever a worker's own confinement lets through.
//
// Changing user ids takes root with the capabilities SETUID and SETGID, and
// ending a worker of another user takes KILL. The front holds the callers'
// connections and the enclave's key, so it gets none of that: a spawner
// process keeps it and does nothing but start and end workers. The front
// asks over a socket and passes each worker's end of its link.
package spawn

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"os/exec"
	"sync"
	"syscall"

	"golang.org/x/sys/unix"

	"github.com/tinfoilsh/voice-harness/internal/front"
	"github.com/tinfoilsh/voice-harness/internal/link"
)

const (
	// FirstID and IDs name the ids workers run under, each one its worker's
	// group as well. They lie far above the ids of an image's user database
	// and of subordinate id ranges, and below 2^31.
	FirstID = 0x60000000
	IDs     = 0x0FFF0000

	// maxHello bounds the front's first packet.
	maxHello = 64
	// request is the one byte of a packet that asks for a worker.
	request = 1
	// passed is how many descriptors come with a request: the worker's end of
	// its link, and the spawner's end of the worker's lease.
	passed = 2

	// needed are the capabilities of a spawner and no other: KILL, SETGID and
	// SETUID, as bits of the kernel's capability sets.
	needed         = 1<<unix.CAP_KILL | 1<<unix.CAP_SETGID | 1<<unix.CAP_SETUID
	maxStderrBytes = 64 << 10
)

// Check reports why the calling process cannot be a spawner.
func Check() error {
	header := unix.CapUserHeader{Version: unix.LINUX_CAPABILITY_VERSION_3}
	var sets [2]unix.CapUserData
	if err := unix.Capget(&header, &sets[0]); err != nil {
		return fmt.Errorf("read the capabilities: %w", err)
	}
	if os.Geteuid() != 0 || sets[0].Effective != needed || sets[1].Effective != 0 || sets[0].Permitted != needed || sets[1].Permitted != 0 {
		return fmt.Errorf("a user id per worker takes root with the capabilities KILL, SETGID and SETUID and no other; this is user %d with %#x (permitted %#x)", os.Geteuid(), sets[0].Effective, sets[0].Permitted)
	}
	return nil
}

// Pair returns the two ends of the socket a front asks its spawner over.
func Pair() (spawner, asker *os.File, err error) {
	ends, err := syscall.Socketpair(syscall.AF_UNIX, syscall.SOCK_SEQPACKET|syscall.SOCK_CLOEXEC, 0)
	if err != nil {
		return nil, nil, err
	}
	return os.NewFile(uintptr(ends[0]), "spawner"), os.NewFile(uintptr(ends[1]), "spawner"), nil
}

func open(end *os.File) (*net.UnixConn, error) {
	defer end.Close()
	conn, err := net.FileConn(end)
	if err != nil {
		return nil, err
	}
	socket, isUnix := conn.(*net.UnixConn)
	if !isUnix {
		conn.Close()
		return nil, errors.New("the spawner's socket is not a Unix socket")
	}
	return socket, nil
}

// ids hands out the ids of workers.
type ids struct {
	mu    sync.Mutex
	next  uint32
	taken map[uint32]bool
}

// take returns an id that no living worker has, the one longest out of use.
func (i *ids) take() (uint32, error) {
	i.mu.Lock()
	defer i.mu.Unlock()
	if len(i.taken) == IDs {
		return 0, errors.New("every worker id is in use")
	}
	for i.taken[FirstID+i.next] {
		i.next = (i.next + 1) % IDs
	}
	id := FirstID + i.next
	i.next = (i.next + 1) % IDs
	i.taken[id] = true
	return id, nil
}

func (i *ids) free(id uint32) {
	i.mu.Lock()
	defer i.mu.Unlock()
	delete(i.taken, id)
}

// Serve starts a worker for every request of the front on requests, and
// returns when the front has closed its end. command gives a worker's
// command line from the front's first packet. With identities, each worker
// runs as a user and group of its own, in no other group; without, as the
// spawner does, which is how the exchange with the front is tested where
// there is no root.
func Serve(requests *os.File, command func(hello []byte) ([]string, error), identities bool) error {
	conn, err := open(requests)
	if err != nil {
		return err
	}
	defer conn.Close()
	packet, rights := make([]byte, maxHello+1), make([]byte, syscall.CmsgSpace(passed*4))
	size, _, _, _, err := conn.ReadMsgUnix(packet, nil)
	if err != nil {
		return fmt.Errorf("read the front's first packet: %w", err)
	}
	argv, err := command(packet[:size])
	if err != nil {
		return err
	}
	pool := &ids{taken: map[uint32]bool{}}
	for {
		size, rightsSize, _, _, err := conn.ReadMsgUnix(packet, rights)
		if errors.Is(err, io.EOF) || (err == nil && size == 0 && rightsSize == 0) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("read a request: %w", err)
		}
		files, err := received(rights[:rightsSize])
		if err == nil && (size != 1 || packet[0] != request || len(files) != passed) {
			err = errors.New("malformed request")
		}
		if err == nil {
			err = start(argv, files[0], files[1], pool, identities)
		}
		if err != nil {
			// The front learns of it when the worker's link closes.
			slog.Error("start a worker", "error", err)
		}
		for _, file := range files {
			file.Close()
		}
	}
}

func received(rights []byte) ([]*os.File, error) {
	messages, err := syscall.ParseSocketControlMessage(rights)
	if err != nil {
		return nil, err
	}
	var files []*os.File
	for _, message := range messages {
		descriptors, err := syscall.ParseUnixRights(&message)
		if err != nil {
			return files, err
		}
		for _, descriptor := range descriptors {
			syscall.CloseOnExec(descriptor)
			files = append(files, os.NewFile(uintptr(descriptor), "passed"))
		}
	}
	return files, nil
}

func drainBoundedStderr(r *os.File) {
	defer r.Close()
	_, _ = io.Copy(os.Stderr, io.LimitReader(r, maxStderrBytes))
	_, _ = io.Copy(io.Discard, r)
}

// start runs one worker with link as its end of the link to the front. The
// worker ends when the front closes its end of the lease, and the lease
// closes when the worker has ended. The caller closes both files.
func start(argv []string, link, leased *os.File, pool *ids, identities bool) error {
	lease, err := net.FileConn(leased)
	if err != nil {
		return err
	}
	stderrR, stderrW, err := os.Pipe()
	if err != nil {
		lease.Close()
		return err
	}
	defer stderrW.Close()
	process := exec.Command(argv[0], argv[1:]...)
	process.Env = []string{}
	process.Stderr = stderrW
	process.ExtraFiles = []*os.File{link}
	var id uint32
	if identities {
		if id, err = pool.take(); err != nil {
			stderrR.Close()
			lease.Close()
			return err
		}
		process.SysProcAttr = &syscall.SysProcAttr{Credential: &syscall.Credential{Uid: id, Gid: id, Groups: []uint32{}}}
	}
	if err := process.Start(); err != nil {
		stderrR.Close()
		lease.Close()
		if identities {
			pool.free(id)
		}
		return err
	}
	go drainBoundedStderr(stderrR)
	go func() {
		// The front closed its end, or the worker ended and the lease is closed.
		io.Copy(io.Discard, lease)
		process.Process.Kill()
	}()
	go func() {
		process.Wait()
		lease.Close()
		if identities {
			pool.free(id)
		}
	}()
	return nil
}

// Client asks a spawner for workers.
type Client struct {
	mu       sync.Mutex
	requests *net.UnixConn
}

// Connect takes the front's end of the spawner's socket and sends hello, from
// which the spawner makes its workers' command line.
func Connect(requests *os.File, hello []byte) (*Client, error) {
	if len(hello) == 0 || len(hello) > maxHello {
		return nil, errors.New("the first packet for the spawner has no valid length")
	}
	conn, err := open(requests)
	if err != nil {
		return nil, err
	}
	if _, err := conn.Write(hello); err != nil {
		conn.Close()
		return nil, err
	}
	return &Client{requests: conn}, nil
}

// Start has the spawner start a worker.
func (c *Client) Start() (*front.Worker, error) {
	near, far, err := link.Pair()
	if err != nil {
		return nil, err
	}
	defer far.Close()
	ends, err := syscall.Socketpair(syscall.AF_UNIX, syscall.SOCK_STREAM|syscall.SOCK_CLOEXEC, 0)
	if err != nil {
		near.Close()
		return nil, err
	}
	theirs := os.NewFile(uintptr(ends[1]), "lease")
	defer theirs.Close()
	lease, err := open(os.NewFile(uintptr(ends[0]), "lease"))
	if err == nil {
		c.mu.Lock()
		_, _, err = c.requests.WriteMsgUnix([]byte{request}, syscall.UnixRights(int(far.Fd()), int(theirs.Fd())), nil)
		c.mu.Unlock()
	}
	if err != nil {
		near.Close()
		if lease != nil {
			lease.Close()
		}
		return nil, err
	}
	gone := make(chan struct{})
	go func() {
		io.Copy(io.Discard, lease)
		lease.Close()
		close(gone)
	}()
	return &front.Worker{Link: near, Stop: func() { lease.CloseWrite() }, Gone: gone}, nil
}
