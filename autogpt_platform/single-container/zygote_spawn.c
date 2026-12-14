/*
 * Lightweight Linux client for AutoGPT's single-container Python prefork zygote.
 *
 * Connects to the zygote Unix domain socket, sends argv/cwd/environ plus
 * stdin/stdout/stderr via SCM_RIGHTS, relays termination signals to the forked
 * child's process group, and exits with the child's exact status.
 *
 * If the zygote is unavailable or refuses the request before forking, falls
 * back transparently to execvp() so the service still starts normally.
 */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

extern char **environ;

static volatile sig_atomic_t g_child_pid = 0;

static void forward_signal(int sig) {
    pid_t pid = (pid_t)g_child_pid;
    if (pid > 0) {
        if (kill(-pid, sig) < 0 && errno == ESRCH) {
            (void)kill(pid, sig);
        }
    }
}

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static int buf_reserve(StrBuf *b, size_t extra) {
    if (extra > SIZE_MAX - b->len) {
        return -1;
    }
    size_t needed = b->len + extra;
    if (needed <= b->cap) {
        return 0;
    }
    size_t next = b->cap ? b->cap : 4096;
    while (next < needed) {
        if (next > SIZE_MAX / 2) {
            next = needed;
            break;
        }
        next *= 2;
    }
    char *p = realloc(b->data, next);
    if (!p) {
        return -1;
    }
    b->data = p;
    b->cap = next;
    return 0;
}

static int buf_append_bytes(StrBuf *b, const char *s, size_t n) {
    if (buf_reserve(b, n) < 0) {
        return -1;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    return 0;
}

static int buf_append_str(StrBuf *b, const char *s) {
    return buf_append_bytes(b, s, strlen(s));
}

static int buf_append_json_str(StrBuf *b, const char *s, size_t n) {
    if (buf_append_bytes(b, "\"", 1) < 0) {
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':
                if (buf_append_bytes(b, "\\\"", 2) < 0) return -1;
                break;
            case '\\':
                if (buf_append_bytes(b, "\\\\", 2) < 0) return -1;
                break;
            case '\b':
                if (buf_append_bytes(b, "\\b", 2) < 0) return -1;
                break;
            case '\f':
                if (buf_append_bytes(b, "\\f", 2) < 0) return -1;
                break;
            case '\n':
                if (buf_append_bytes(b, "\\n", 2) < 0) return -1;
                break;
            case '\r':
                if (buf_append_bytes(b, "\\r", 2) < 0) return -1;
                break;
            case '\t':
                if (buf_append_bytes(b, "\\t", 2) < 0) return -1;
                break;
            default:
                if (c < 0x20) {
                    char esc[7];
                    snprintf(esc, sizeof(esc), "\\u%04x", (unsigned int)c);
                    if (buf_append_bytes(b, esc, 6) < 0) return -1;
                } else {
                    if (buf_append_bytes(b, (const char *)&c, 1) < 0) return -1;
                }
                break;
        }
    }
    return buf_append_bytes(b, "\"", 1);
}

static int build_request_json(StrBuf *b, int argc, char **argv) {
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof(cwd))) {
        cwd[0] = '\0';
    }

    if (buf_append_str(b, "{\"argv\":[") < 0) return -1;
    for (int i = 0; i < argc; i++) {
        if (i > 0 && buf_append_bytes(b, ",", 1) < 0) return -1;
        if (buf_append_json_str(b, argv[i], strlen(argv[i])) < 0) return -1;
    }
    if (buf_append_str(b, "],\"cwd\":") < 0) return -1;
    if (buf_append_json_str(b, cwd, strlen(cwd)) < 0) return -1;
    if (buf_append_str(b, ",\"env\":{") < 0) return -1;

    int first = 1;
    for (char **ep = environ; ep && *ep; ep++) {
        const char *eq = strchr(*ep, '=');
        if (!eq || eq == *ep) {
            continue;
        }
        if (!first && buf_append_bytes(b, ",", 1) < 0) return -1;
        first = 0;
        if (buf_append_json_str(b, *ep, (size_t)(eq - *ep)) < 0) return -1;
        if (buf_append_bytes(b, ":", 1) < 0) return -1;
        if (buf_append_json_str(b, eq + 1, strlen(eq + 1)) < 0) return -1;
    }
    return buf_append_str(b, "}}");
}

static int send_request_with_fds(int sock, const char *payload, size_t payload_len) {
    if (payload_len == 0 || payload_len > UINT32_MAX) {
        return -1;
    }
    uint32_t net_len = htonl((uint32_t)payload_len);
    size_t total = sizeof(net_len) + payload_len;
    char *frame = malloc(total);
    if (!frame) {
        return -1;
    }
    memcpy(frame, &net_len, sizeof(net_len));
    memcpy(frame + sizeof(net_len), payload, payload_len);

    int fds[3] = {STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO};
    union {
        char buf[CMSG_SPACE(sizeof(fds))];
        struct cmsghdr align;
    } cmsg_buf;
    memset(&cmsg_buf, 0, sizeof(cmsg_buf));

    size_t first_chunk = total < 16384 ? total : 16384;
    struct iovec iov = {.iov_base = frame, .iov_len = first_chunk};
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.buf;
    msg.msg_controllen = sizeof(cmsg_buf.buf);

    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(fds));
    memcpy(CMSG_DATA(cmsg), fds, sizeof(fds));

    ssize_t sent;
    do {
        sent = sendmsg(sock, &msg, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    if (sent <= 0) {
        free(frame);
        return -1;
    }

    size_t offset = (size_t)sent;
    while (offset < total) {
        ssize_t n = send(sock, frame + offset, total - offset, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(frame);
            return -1;
        }
        if (n == 0) {
            free(frame);
            return -1;
        }
        offset += (size_t)n;
    }

    free(frame);
    return 0;
}

static int read_line(int sock, char *out, size_t out_cap) {
    size_t len = 0;
    while (len + 1 < out_cap) {
        char c = 0;
        ssize_t n = recv(sock, &c, 1, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) {
            return len > 0 ? 0 : -1;
        }
        if (c == '\n') {
            out[len] = '\0';
            return 0;
        }
        out[len++] = c;
    }
    out[out_cap - 1] = '\0';
    return -1;
}

static int parse_int_field(const char *json, const char *key, long *out_val) {
    char pattern[64];
    int plen = snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pattern)) {
        return -1;
    }
    const char *p = strstr(json, pattern);
    if (!p) {
        return -1;
    }
    p += plen;
    while (*p == ' ' || *p == '\t') p++;
    char *end = NULL;
    errno = 0;
    long v = strtol(p, &end, 10);
    if (errno != 0 || end == p) {
        return -1;
    }
    *out_val = v;
    return 0;
}

static void fallback_exec(const char *reason, char **cmd_argv) {
    fprintf(stderr, "[zygote-spawn] fallback to direct exec (%s): %s\n", reason, cmd_argv[0]);
    execvp(cmd_argv[0], cmd_argv);
    perror("[zygote-spawn] execvp failed");
    _exit(127);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <socket_path> <command> [args...]\n", argv[0]);
        return 2;
    }

    const char *socket_path = argv[1];
    char **cmd_argv = &argv[2];
    int cmd_argc = argc - 2;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(socket_path) >= sizeof(addr.sun_path)) {
        fallback_exec("socket path too long", cmd_argv);
    }
    strncpy(addr.sun_path, socket_path, sizeof(addr.sun_path) - 1);

    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sock < 0) {
        fallback_exec("socket creation failed", cmd_argv);
    }

    if (connect(sock, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(sock);
        fallback_exec("zygote socket unavailable", cmd_argv);
    }

    StrBuf payload = {0};
    if (build_request_json(&payload, cmd_argc, cmd_argv) < 0) {
        free(payload.data);
        close(sock);
        fallback_exec("request serialization failed", cmd_argv);
    }

    if (send_request_with_fds(sock, payload.data, payload.len) < 0) {
        free(payload.data);
        close(sock);
        fallback_exec("failed to send spawn request", cmd_argv);
    }
    free(payload.data);

    char line[1024];
    if (read_line(sock, line, sizeof(line)) < 0) {
        close(sock);
        fallback_exec("no response from zygote", cmd_argv);
    }

    long pid_val = 0;
    if (parse_int_field(line, "pid", &pid_val) < 0 || pid_val <= 0) {
        close(sock);
        fallback_exec("zygote rejected request", cmd_argv);
    }
    g_child_pid = (sig_atomic_t)pid_val;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = forward_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    const int forwarded_sigs[] = {SIGTERM, SIGINT, SIGHUP, SIGUSR1, SIGUSR2};
    for (size_t i = 0; i < sizeof(forwarded_sigs) / sizeof(forwarded_sigs[0]); i++) {
        (void)sigaction(forwarded_sigs[i], &sa, NULL);
    }

    if (read_line(sock, line, sizeof(line)) < 0) {
        close(sock);
        forward_signal(SIGTERM);
        return 1;
    }
    close(sock);

    long term_sig = 0;
    long exit_code = 1;
    (void)parse_int_field(line, "signal", &term_sig);
    (void)parse_int_field(line, "exit_code", &exit_code);

#ifndef NSIG
#define NSIG 65
#endif
    if (term_sig > 0 && term_sig < NSIG) {
        signal((int)term_sig, SIG_DFL);
        raise((int)term_sig);
        return 128 + (int)term_sig;
    }
    return (int)(exit_code & 0xff);
}
