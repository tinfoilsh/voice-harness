// Command voice-harness serves spoken conversations from inside
// an enclave: it turns a caller's speech into a reply that is spoken back,
// using model services it reaches through the attested inference router.
//
// The command runs as the front, which holds the callers' connections, and
// starts itself again as a worker for each caller. Where every worker gets a
// user id of its own, the command starts as a spawner with the privileges
// for that, and runs the front without them.
package main

import (
	"cmp"
	"context"
	"encoding/hex"
	"errors"
	"flag"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/tinfoilsh/voice-harness/internal/channel"
	"github.com/tinfoilsh/voice-harness/internal/confine"
	"github.com/tinfoilsh/voice-harness/internal/front"
	"github.com/tinfoilsh/voice-harness/internal/spawn"
	"github.com/tinfoilsh/voice-harness/internal/voice"
	"github.com/tinfoilsh/voice-harness/internal/worker"
)

const (
	defaultAddr     = ":8443"
	defaultRouter   = "inference.tinfoil.sh"
	defaultKey      = "/run/tinfoil/keys/voice-session/private_key.pem"
	defaultSessions = 384
	defaultSpare    = 2
	headerLimit     = 10 * time.Second
	// workerCommand is the first argument of a worker process, followed by
	// the router's host, the enclave's public key, the addresses of the
	// enclave's own services for replies and for credentials, and the
	// settings the deployment's sessions start with, each empty without one.
	workerCommand   = "worker"
	workerArguments = 7
	// frontCommand is the first argument of a front that asks a spawner for
	// its workers, over the descriptor it inherits after the standard ones.
	frontCommand      = "front"
	spawnerDescriptor = 3
	// workerIDsVariable set to uniqueIDs runs every worker under a user id of
	// its own. The container then starts as root with the capabilities KILL,
	// SETGID and SETUID and no other, and the front runs as the owner of the
	// session key.
	workerIDsVariable = "VOICE_WORKER_IDS"
	uniqueIDs         = "unique"
	// publicKeyBytes is the length of an X25519 public key.
	publicKeyBytes = 32
)

func main() {
	if len(os.Args) == workerArguments && os.Args[1] == workerCommand {
		public, err := hex.DecodeString(os.Args[3])
		var settings voice.Settings
		if err == nil {
			settings, err = voice.SettingsFrom(os.Args[6])
		}
		if err == nil {
			err = worker.Run(context.Background(), os.Args[2], worker.Beside{Responder: os.Args[4], Credentials: os.Args[5]}, public, settings)
		}
		if err != nil {
			slog.Error("worker", "error", err)
			os.Exit(1)
		}
		return
	}

	sessions, _ := strconv.Atoi(os.Getenv("VOICE_MAX_SESSIONS"))
	spares, _ := strconv.Atoi(os.Getenv("VOICE_SPARE_WORKERS"))
	addr := flag.String("addr", cmp.Or(os.Getenv("VOICE_ADDR"), defaultAddr), "listen address; the enclave's shim terminates TLS in front of it")
	router := flag.String("router", cmp.Or(os.Getenv("TINFOIL_ROUTER_ENCLAVE"), defaultRouter), "host of the inference router enclave")
	keyFile := flag.String("key", cmp.Or(os.Getenv("VOICE_KEY_FILE"), defaultKey), "X25519 private key of the callers' channels, endorsed by the enclave's attestation")
	limit := flag.Int("max-sessions", cmp.Or(sessions, defaultSessions), "sessions served at once, each in a process of its own")
	spare := flag.Int("spare-workers", cmp.Or(spares, defaultSpare), "workers kept ready for the next callers")
	responder := flag.String("responder", os.Getenv("VOICE_RESPONDER_URL"), "address of a chat completions service of this enclave that writes the replies, in place of the router's language model")
	credentials := flag.String("credentials", os.Getenv("VOICE_CREDENTIAL_URL"), "address of a service of this enclave that trades a caller's credential for what the model services are shown")
	settings := flag.String("session-defaults", os.Getenv("VOICE_SESSION_DEFAULTS"), "settings every session starts with in place of the defaults they name, as the session object of a session.update")
	arguments := os.Args[1:]
	asksSpawner := len(arguments) > 0 && arguments[0] == frontCommand
	if asksSpawner {
		arguments = arguments[1:]
	}
	flag.CommandLine.Parse(arguments)
	beside := worker.Beside{Responder: *responder, Credentials: *credentials}
	if _, err := beside.Ports(); err != nil {
		slog.Error("unusable setting", "responder", beside.Responder, "credentials", beside.Credentials, "error", err)
		os.Exit(1)
	}
	if _, err := voice.SettingsFrom(*settings); err != nil {
		slog.Error("unusable setting", "session_defaults", *settings, "error", err)
		os.Exit(1)
	}

	self, err := os.Executable()
	if err != nil {
		slog.Error("find the program", "error", err)
		os.Exit(1)
	}
	if ids := os.Getenv(workerIDsVariable); !asksSpawner && ids != "" {
		if ids != uniqueIDs {
			slog.Error("unknown setting", "variable", workerIDsVariable, "value", ids, "want", uniqueIDs)
			os.Exit(1)
		}
		os.Exit(superviseFront(self, arguments, *keyFile, *router, beside, *settings))
	}

	key, err := channel.LoadKey(*keyFile)
	if err != nil {
		slog.Error("load the session key", "file", *keyFile, "error", err)
		os.Exit(1)
	}
	if err := confine.Undumpable(); err != nil {
		slog.Error("make the process undumpable", "error", err)
		os.Exit(1)
	}
	start := front.Spawn(self, workerCommand, *router, hex.EncodeToString(key.PublicKey().Bytes()), beside.Responder, beside.Credentials, *settings)
	if asksSpawner {
		spawner, err := spawn.Connect(os.NewFile(spawnerDescriptor, "spawner"), key.PublicKey().Bytes())
		if err != nil {
			slog.Error("reach the spawner", "error", err)
			os.Exit(1)
		}
		start = spawner.Start
	}
	signalled, _ := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	callers := front.New(key, start, *limit, *spare)
	go callers.Run(signalled)

	// Sessions end with the base context, so shutdown does not wait for them.
	server := &http.Server{
		Addr:              *addr,
		Handler:           callers.Handler(),
		ReadHeaderTimeout: headerLimit,
		BaseContext:       func(net.Listener) context.Context { return signalled },
	}
	context.AfterFunc(signalled, func() { server.Shutdown(context.Background()) })

	slog.Info("listening", "addr", *addr, "router", *router, "responder", beside.Responder, "credentials", beside.Credentials, "max_sessions", *limit, "spare_workers", *spare, "worker_ids", asksSpawner)
	if err := server.ListenAndServe(); err != http.ErrServerClosed {
		slog.Error("serve", "error", err)
		os.Exit(1)
	}
}

// superviseFront runs the front as the owner of the session key, without the
// privileges of this process, and starts the front's workers, each under a
// user id of its own and with the deployment's session settings. It returns
// the front's exit status.
func superviseFront(self string, arguments []string, keyFile, router string, beside worker.Beside, settings string) int {
	if err := spawn.Check(); err != nil {
		slog.Error("start the spawner", "error", err)
		return 1
	}
	// Root without the capability that passes over file permissions sees who
	// owns the key and cannot read it.
	info, err := os.Stat(keyFile)
	if err != nil {
		slog.Error("find the owner of the session key", "file", keyFile, "error", err)
		return 1
	}
	owner, known := info.Sys().(*syscall.Stat_t)
	if !known || owner.Uid == 0 || owner.Gid == 0 {
		slog.Error("the session key must belong to a user and group other than root, as whom the front runs", "file", keyFile)
		return 1
	}
	requests, asker, err := spawn.Pair()
	if err != nil {
		slog.Error("open the spawner's socket", "error", err)
		return 1
	}
	process := exec.Command(self, append([]string{frontCommand}, arguments...)...)
	process.Stdout, process.Stderr = os.Stdout, os.Stderr
	process.ExtraFiles = []*os.File{asker}
	process.SysProcAttr = &syscall.SysProcAttr{Credential: &syscall.Credential{Uid: owner.Uid, Gid: owner.Gid, Groups: []uint32{}}}
	if err := process.Start(); err != nil {
		slog.Error("start the front", "error", err)
		return 1
	}
	asker.Close()
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	go func() {
		for received := range signals {
			process.Process.Signal(received)
		}
	}()
	slog.Info("workers get user ids of their own", "first", spawn.FirstID, "front_user", owner.Uid, "front_group", owner.Gid)
	err = spawn.Serve(requests, func(public []byte) ([]string, error) {
		if len(public) != publicKeyBytes {
			return nil, errors.New("the front did not name the enclave's public key")
		}
		return []string{self, workerCommand, router, hex.EncodeToString(public), beside.Responder, beside.Credentials, settings}, nil
	}, true)
	if err != nil {
		slog.Error("spawner", "error", err)
		process.Process.Kill()
	}
	if err := process.Wait(); err != nil {
		slog.Error("the front ended", "error", err)
	}
	if status := process.ProcessState.ExitCode(); status >= 0 {
		return status
	}
	return 1
}
