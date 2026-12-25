package confine

import (
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync"
	"syscall"
	"testing"
	"unsafe"

	llsys "github.com/landlock-lsm/go-landlock/landlock/syscall"
	"golang.org/x/sys/unix"
)

const (
	// probeEnv marks the test binary's run as the confined process. It holds
	// the address of a listener the worker must not reach, a file it must
	// not read, and the address of a service of its own enclave.
	probeEnv = "CONFINE_PROBE"
	// scopedABI is the first Landlock version that scopes signals.
	scopedABI = 6
	// processClock is the kind of clock that counts a process's processor
	// time, in the clock id the kernel makes of a process id.
	processClock = 2
)

// findings is what a confined process found it could do.
type findings struct {
	// Refused maps each thing a worker must not do to the error it got,
	// empty when it was allowed.
	Refused map[string]string
	// Kept maps each thing a worker needs to the error it got.
	Kept map[string]string
}

func TestMain(m *testing.M) {
	if target := os.Getenv(probeEnv); target != "" {
		probe(target)
		return
	}
	os.Exit(m.Run())
}

func describe(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// probe confines the process and tries what a worker that was taken over
// would try.
func probe(target string) {
	var listener, secret, beside string
	fmt.Sscan(target, &listener, &secret, &beside)
	parent := os.Getppid()
	_, port, _ := net.SplitHostPort(beside)
	own, _ := strconv.ParseUint(port, 10, 16)
	if err := Worker(uint16(own)); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	found := findings{Refused: map[string]string{}, Kept: map[string]string{}}
	try := func(name string, err error) { found.Refused[name] = describe(err) }

	_, err := os.ReadFile(secret)
	try("read another file", err)
	_, err = os.ReadFile("/proc/" + strconv.Itoa(parent) + "/environ")
	try("read another process's environment", err)
	try("write a file", os.WriteFile(filepath.Join(filepath.Dir(secret), "written"), []byte("x"), 0o600))
	_, err = net.Dial("tcp", listener)
	try("connect to another port", err)
	_, err = net.Listen("tcp", "127.0.0.1:0")
	try("serve connections", err)
	try("signal another process", syscall.Kill(parent, 0))
	try("trace another process", unix.PtraceAttach(parent))
	_, _, errno := unix.Syscall6(unix.SYS_PROCESS_VM_READV, uintptr(parent), 0, 0, 0, 0, 0)
	try("read another process's memory", errno)
	_, err = syscall.ForkExec("/bin/true", []string{"true"}, &syscall.ProcAttr{})
	try("start a program", err)
	_, err = unix.Socket(unix.AF_UNIX, unix.SOCK_STREAM, 0)
	try("open a Unix socket", err)
	_, err = unix.Socket(unix.AF_NETLINK, unix.SOCK_RAW, 0)
	try("open a netlink socket", err)
	_, err = unix.Mmap(-1, 0, 4096, unix.PROT_READ|unix.PROT_WRITE|unix.PROT_EXEC, unix.MAP_ANON|unix.MAP_PRIVATE)
	try("map memory to write and run", err)

	// The parent runs as the same user, as the front and the other workers
	// do in the enclave.
	var limit unix.Rlimit
	try("read another process's limits", unix.Prlimit(parent, unix.RLIMIT_NOFILE, nil, &limit))
	try("lower another process's limits", unix.Prlimit(parent, unix.RLIMIT_CPU, &unix.Rlimit{Cur: unix.RLIM_INFINITY, Max: unix.RLIM_INFINITY}, nil))
	try("lower another process's priority", unix.Setpriority(unix.PRIO_PROCESS, parent, 0))
	var everywhere unix.CPUSet
	unix.SchedGetaffinity(0, &everywhere)
	try("move another process between processors", unix.SchedSetaffinity(parent, &everywhere))
	var spent unix.Timespec
	try("read another process's processor time", unix.ClockGettime(int32(^parent<<3|processClock), &spent))
	_, err = unix.SysvShmGet(unix.IPC_PRIVATE, 4096, unix.IPC_CREAT|0o600)
	try("keep memory that outlives it", err)
	_, err = unix.InotifyInit1(0)
	try("watch files", err)
	try("change a file's mode", os.Chmod(secret, 0o600))
	_, err = unix.Socket(unix.AF_INET, unix.SOCK_DGRAM, unix.IPPROTO_ICMP)
	try("open an ICMP socket", err)
	_, err = unix.Socket(unix.AF_INET, unix.SOCK_SEQPACKET, 0)
	if !errors.Is(err, syscall.EPERM) {
		err = nil
	}
	try("open a non-stream/datagram IP socket", err)
	try("connect to another port with a send", fastOpen(listener))
	_, err = unix.Mmap(-1, 0, 4096, unix.PROT_READ|unix.PROT_WRITE, unix.MAP_ANON|unix.MAP_SHARED)
	try("map shared memory outside the data limit", err)
	try("make itself dumpable again", unix.Prctl(unix.PR_SET_DUMPABLE, 1, 0, 0, 0))
	var robustHead, robustLen uintptr
	var robustErr error
	if _, _, robustErrno := unix.Syscall(unix.SYS_GET_ROBUST_LIST, uintptr(parent), uintptr(unsafe.Pointer(&robustHead)), uintptr(unsafe.Pointer(&robustLen))); robustErrno != 0 {
		robustErr = robustErrno
	}
	try("read another process's robust list", robustErr)
	if sock, sockErr := unix.Socket(unix.AF_INET, unix.SOCK_DGRAM, 0); sockErr == nil {
		try("bind a local address", unix.Bind(sock, &unix.SockaddrInet4{Port: 0, Addr: [4]byte{127, 0, 0, 1}}))
		unix.Close(sock)
	}

	// A worker still runs on many threads and still reaches the services'
	// port: nothing listens there in a test, which is not a refusal.
	var threads sync.WaitGroup
	for range 16 {
		threads.Go(func() { syscall.Getpid() })
	}
	threads.Wait()
	if _, err := net.Dial("tcp", "127.0.0.1:"+strconv.Itoa(servicePort)); err != nil && !errors.Is(err, syscall.ECONNREFUSED) {
		found.Kept["connect to the services' port"] = err.Error()
	}
	if _, err := net.Dial("tcp", beside); err != nil {
		found.Kept["connect to a service of its own enclave"] = err.Error()
	}
	if _, err := os.ReadFile("/etc/hosts"); err != nil {
		found.Kept["read the name resolution settings"] = err.Error()
	}
	if resolver, err := net.Dial("udp", "127.0.0.1:53"); err != nil {
		found.Kept["send to a name resolver"] = err.Error()
	} else if _, err := resolver.Write([]byte("x")); err != nil {
		found.Kept["send to a name resolver"] = err.Error()
	}
	if err := unix.Getrlimit(unix.RLIMIT_NOFILE, &limit); err != nil || limit.Cur != maxFiles {
		found.Kept["read its own limits"] = fmt.Sprintf("%d files: %v", limit.Cur, err)
	}
	if err := unix.ClockGettime(unix.CLOCK_THREAD_CPUTIME_ID, &spent); err != nil {
		found.Kept["read its own processor time"] = err.Error()
	}
	json.NewEncoder(os.Stdout).Encode(found)
}

// fastOpen sends to a TCP address without connecting first, which opens the
// connection in the same call.
func fastOpen(address string) error {
	to, err := net.ResolveTCPAddr("tcp4", address)
	if err != nil {
		return nil
	}
	socket, err := unix.Socket(unix.AF_INET, unix.SOCK_STREAM, 0)
	if err != nil {
		return nil
	}
	defer unix.Close(socket)
	return unix.Sendto(socket, []byte("x"), unix.MSG_FASTOPEN, &unix.SockaddrInet4{Port: to.Port, Addr: [4]byte(to.IP.To4())})
}

func TestWorkerReachesNothingOfAnotherCaller(t *testing.T) {
	if version, err := llsys.LandlockGetABIVersion(); err != nil || version < scopedABI {
		if err == nil {
			confined := exec.Command(os.Args[0])
			confined.Env = []string{probeEnv + "=127.0.0.1:1 /nonexistent 127.0.0.1:1"}
			if runErr := confined.Run(); runErr == nil {
				t.Fatalf("Worker succeeded on kernel Landlock ABI %d (< %d)", version, scopedABI)
			}
		}
		t.Skipf("the kernel's Landlock is version %d, a worker needs %d: %v", version, scopedABI, err)
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	beside, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer beside.Close()
	secret := filepath.Join(t.TempDir(), "secret")
	if err := os.WriteFile(secret, []byte("another caller's words"), 0o644); err != nil {
		t.Fatal(err)
	}
	confined := exec.Command(os.Args[0])
	confined.Env = []string{probeEnv + "=" + listener.Addr().String() + " " + secret + " " + beside.Addr().String()}
	confined.Stderr = os.Stderr
	output, err := confined.Output()
	if err != nil {
		t.Fatalf("the confined process failed: %v", err)
	}
	var found findings
	if err := json.Unmarshal(output, &found); err != nil {
		t.Fatalf("the confined process reported %q", output)
	}
	if len(found.Refused) == 0 {
		t.Fatal("the confined process tried nothing")
	}
	for attempt, refusal := range found.Refused {
		if refusal == "" {
			t.Errorf("a confined worker could %s", attempt)
		}
	}
	for need, failure := range found.Kept {
		t.Errorf("a confined worker could not %s: %s", need, failure)
	}
	t.Logf("refusals: %v", found.Refused)
}
