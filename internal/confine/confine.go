// Package confine takes from a process what its work does not need, so that
// a worker that was taken over through its caller's input reaches nothing of
// another caller: no other process, no file, and no network but the model
// services.
package confine

import (
	"fmt"
	"os"
	"strconv"

	"github.com/landlock-lsm/go-landlock/landlock"
	llsys "github.com/landlock-lsm/go-landlock/landlock/syscall"
	"golang.org/x/sys/unix"
)

const (
	// maxFiles bounds a worker's open connections and files.
	maxFiles = 128
	// maxDataBytes bounds a worker's memory.
	maxDataBytes = 1 << 30
	// servicePort is the only TCP port a worker may connect to.
	servicePort = 443
	// oomScore makes a worker the first process to go when memory runs out.
	oomScore = "1000"

	maxThreads         = 64
	firstWorkerUID     = 0x60000000
	enclaveDir         = "/tinfoil"
	enclaveLandlockABI = 6
	minimumLandlockABI = 4
)

// refused are the system calls that reach other processes, start programs,
// change what the process may see, or serve connections. The front and the
// other workers run as the same user, so the calls that act on another
// process of one's own user are among them, as are the kinds of memory that
// outlive a process or are counted against none.

// lastClock is the highest of the clocks that are not another process's or
// thread's processor time.
const lastClock = unix.CLOCK_TAI

// refusedWhen are system calls refused for some arguments: clone unless it
// starts a thread; socket unless it is an Internet socket for TCP or UDP;
// the limits of a process other than this one; a send that opens a TCP
// connection, which the rule for connections does not see; and the clock of
// another process's processor time.

// unsupported answers clone3 as a kernel without it would: its arguments are
// out of a filter's reach, and a thread library then falls back to clone.

// CloseExtraFiles closes every open descriptor except standard input, standard
// output, standard error, Go's runtime poller descriptors and keep.
func CloseExtraFiles(keep ...int) {
	kept := map[int]bool{0: true, 1: true, 2: true}
	for _, fd := range keep {
		kept[fd] = true
	}
	entries, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		return
	}
	for _, entry := range entries {
		fd, err := strconv.Atoi(entry.Name())
		if err != nil || kept[fd] {
			continue
		}
		target, err := os.Readlink("/proc/self/fd/" + entry.Name())
		if err != nil || target == "anon_inode:[eventpoll]" || target == "anon_inode:[eventfd]" {
			continue
		}
		_ = unix.Close(fd)
	}
}

// DieWithParent asks the kernel to end this process if parent dies, restoring
// the parent-death signal the kernel clears across setuid.
func DieWithParent(parent int) error {
	if err := unix.Prctl(unix.PR_SET_PDEATHSIG, uintptr(unix.SIGKILL), 0, 0, 0); err != nil {
		return fmt.Errorf("set parent-death signal: %w", err)
	}
	if parent > 0 && os.Getppid() != parent {
		_ = unix.Kill(os.Getpid(), unix.SIGKILL)
	}
	return nil
}

func setLimit(resource int, limit uint64) error {
	var current unix.Rlimit
	if err := unix.Getrlimit(resource, &current); err != nil {
		return fmt.Errorf("read resource limit %d: %w", resource, err)
	}
	if current.Max != unix.RLIM_INFINITY && limit > current.Max {
		limit = current.Max
	}
	if err := unix.Setrlimit(resource, &unix.Rlimit{Cur: limit, Max: limit}); err != nil {
		return fmt.Errorf("set resource limit %d: %w", resource, err)
	}
	return nil
}

func requiredLandlockABI() int {
	if _, err := os.Stat(enclaveDir); err == nil {
		return enclaveLandlockABI
	}
	return minimumLandlockABI
}

// Undumpable keeps other processes of the same user from reading this
// process's memory and environment.
func Undumpable() error {
	return unix.Prctl(unix.PR_SET_DUMPABLE, 0, 0, 0, 0)
}

// Worker confines the calling process for good. It may then read the name
// resolution settings and the certificate authorities, connect to the model
// services and use the descriptors it already holds. beside are the TCP
// ports of the enclave's own services that a worker reaches too.
func Worker(beside ...uint16) error {
	parent := os.Getppid()
	for resource, limit := range map[int]uint64{unix.RLIMIT_CORE: 0, unix.RLIMIT_NOFILE: maxFiles, unix.RLIMIT_DATA: maxDataBytes} {
		if err := setLimit(resource, limit); err != nil {
			return err
		}
	}
	if os.Getuid() >= firstWorkerUID {
		if err := setLimit(unix.RLIMIT_NPROC, maxThreads); err != nil {
			return err
		}
	}
	if err := os.WriteFile("/proc/self/oom_score_adj", []byte(oomScore), 0); err != nil {
		return err
	}
	if err := DieWithParent(parent); err != nil {
		return err
	}
	if err := Undumpable(); err != nil {
		return fmt.Errorf("make the process undumpable: %w", err)
	}
	for _, feature := range []uintptr{unix.PR_SPEC_STORE_BYPASS, unix.PR_SPEC_INDIRECT_BRANCH} {
		_ = unix.Prctl(unix.PR_SET_SPECULATION_CTRL, feature, unix.PR_SPEC_FORCE_DISABLE, 0, 0)
	}
	if err := unix.Prctl(unix.PR_SET_MDWE, unix.PR_MDWE_REFUSE_EXEC_GAIN, 0, 0, 0); err != nil {
		return fmt.Errorf("refuse executable memory: %w", err)
	}
	rules := []landlock.Rule{
		landlock.ROFiles("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf").IgnoreIfMissing(),
		landlock.RODirs("/etc/ssl/certs").IgnoreIfMissing(),
		landlock.ConnectTCP(servicePort),
	}
	for _, port := range beside {
		rules = append(rules, landlock.ConnectTCP(port))
	}
	abi, err := llsys.LandlockGetABIVersion()
	if err != nil {
		return fmt.Errorf("apply Landlock: get kernel ABI: %w", err)
	}
	if required := requiredLandlockABI(); abi < required {
		return fmt.Errorf("apply Landlock: kernel ABI is %d, need at least %d", abi, required)
	}
	// Signals and abstract Unix sockets are scoped to this process as well.
	err = landlock.V6.BestEffort().Restrict(rules...)
	if err != nil {
		return fmt.Errorf("apply Landlock: %w", err)
	}
	err = applyWorkerSeccomp()
	if err != nil {
		return fmt.Errorf("apply seccomp: %w", err)
	}
	return nil
}
