// Other programs, temporary files, and pages shared out to threads.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char **environ;

namespace fs = std::filesystem;

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

template <class... T> std::string format(const char *text, T... values) {
  std::string out(size_t(std::snprintf(nullptr, 0, text, values...)), '\0');
  std::snprintf(out.data(), out.size() + 1, text, values...);
  return out;
}

inline std::atomic<bool> stopped{false}; // by a signal, so that temporary files are removed

inline void listen_for_stop() {
  struct sigaction action {};
  action.sa_handler = [](int) { stopped = true; };
  for (const int signal : {SIGINT, SIGTERM, SIGHUP}) {
    struct sigaction before {};
    sigaction(signal, nullptr, &before);
    if (before.sa_handler != SIG_IGN) // as under nohup
      sigaction(signal, &action, nullptr);
  }
  std::signal(SIGPIPE, SIG_IGN); // nobody reads what the command says: no reason to leave files behind
}

inline void check_stopped() {
  if (stopped)
    throw Failure("stopped");
}

struct Done {
  int code; // of the program, or 128 and the signal that ended it
  std::string out, err;
};

inline Done start(const std::vector<std::string> &command, const std::vector<std::string> &more = {}, size_t most = SIZE_MAX) { // <most> bytes that it may say
  std::vector<char *> arguments, environment;
  for (const std::string &word : command)
    arguments.push_back(const_cast<char *>(word.c_str()));
  for (char **e = environ; *e; ++e)
    environment.push_back(*e);
  for (const std::string &word : more) // the last of a name is not always the one that counts, so there must be one only
    std::erase_if(environment, [&](const char *e) { return !std::strncmp(e, word.c_str(), word.find('=') + 1); });
  for (const std::string &word : more)
    environment.push_back(const_cast<char *>(word.c_str()));
  arguments.push_back(nullptr), environment.push_back(nullptr);
  int ends[2][2];
  if (pipe2(ends[0], O_CLOEXEC))
    throw Failure("cannot make a pipe");
  if (pipe2(ends[1], O_CLOEXEC)) {
    close(ends[0][0]), close(ends[0][1]);
    throw Failure("cannot make a pipe");
  }
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&actions, ends[0][1], 1);
  posix_spawn_file_actions_adddup2(&actions, ends[1][1], 2);
  posix_spawnattr_t attributes; // the child is to end when nobody reads from it
  sigset_t usual;
  sigemptyset(&usual), sigaddset(&usual, SIGPIPE);
  posix_spawnattr_init(&attributes);
  posix_spawnattr_setsigdefault(&attributes, &usual);
  posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETSIGDEF);
  pid_t child = 0;
  const int failed = posix_spawnp(&child, arguments[0], &actions, &attributes, arguments.data(), environment.data());
  posix_spawnattr_destroy(&attributes);
  posix_spawn_file_actions_destroy(&actions);
  close(ends[0][1]), close(ends[1][1]);
  Done done{0, {}, {}};
  pollfd wait[2] = {{ends[0][0], POLLIN, 0}, {ends[1][0], POLLIN, 0}};
  for (int open = failed ? 0 : 2; open;) {
    if (stopped || done.out.size() > most || done.err.size() > most)
      kill(child, SIGTERM);
    if (poll(wait, 2, 200) <= 0)
      continue;
    for (int i = 0; i < 2; ++i)
      if (wait[i].fd >= 0 && wait[i].revents) {
        char buffer[1 << 16];
        const ssize_t got = read(wait[i].fd, buffer, sizeof buffer);
        if (got > 0) {
          std::string &said = i ? done.err : done.out;
          if (said.size() <= most)
            said.append(buffer, size_t(got));
        }
        else if (!got || errno != EINTR)
          wait[i].fd = -1, --open;
      }
  }
  close(ends[0][0]), close(ends[1][0]);
  if (failed)
    throw Failure("cannot run " + command[0] + ": " + std::strerror(failed));
  int status = 0;
  while (waitpid(child, &status, 0) < 0 && errno == EINTR)
    ;
  check_stopped();
  if (done.out.size() > most || done.err.size() > most)
    throw Failure(command[0] + " got too long an answer");
  done.code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
  return done;
}

inline std::string run(const std::vector<std::string> &command) {
  Done done = start(command);
  if (done.code)
    throw Failure(command[0] + " exited " + std::to_string(done.code) + ": " + done.err.substr(done.err.size() - std::min<size_t>(done.err.size(), 500)));
  return std::move(done.out);
}

// A directory that is gone with everything in it when this is.
struct Workplace {
  fs::path path;
  Workplace() {
    std::string name = (fs::temp_directory_path() / "shannoff-XXXXXX").string();
    if (!mkdtemp(name.data()))
      throw Failure("cannot make a directory for temporary files: " + name);
    path = name;
  }
  ~Workplace() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
  Workplace(const Workplace &) = delete;
};

inline std::string slurp(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  std::string out((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (!in.is_open() || in.bad())
    throw Failure("cannot read " + path.string());
  return out;
}

inline void spill(const fs::path &path, const std::string &data) {
  std::ofstream out(path, std::ios::binary);
  if (!out.write(data.data(), std::streamsize(data.size())).flush())
    throw Failure("cannot write " + path.string());
}

// A file that appears as a whole or not at all. Until then it has a name that nothing else had.
class Whole {
public:
  std::ofstream out;
  explicit Whole(fs::path target) : target_(std::move(target)) {
    int made = -1;
    for (int i = 0; made < 0 && i < 1000; ++i) {
      part_ = target_.string() + ".part" + (i ? std::to_string(i) : "");
      made = open(part_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
      if (made < 0 && errno != EEXIST)
        break;
    }
    if (made < 0)
      throw Failure("cannot write " + part_.string());
    close(made);
    out.open(part_, std::ios::binary);
    if (!out)
      throw Failure("cannot write " + part_.string());
  }
  ~Whole() {
    std::error_code ignored;
    if (!done_)
      out.close(), fs::remove(part_, ignored);
  }
  void finish() {
    out.close();
    if (!out)
      throw Failure("cannot write " + part_.string());
    fs::rename(part_, target_);
    done_ = true;
  }

private:
  fs::path target_, part_;
  bool done_ = false;
};

// fn(i) for i in [0, n) on some threads, begun in order. Of several errors that of the first i counts.
template <class Fn> void each(int threads, int n, const Fn &fn) {
  std::atomic<int> next{0};
  std::mutex lock;
  std::exception_ptr error;
  int where = INT_MAX;
  const auto work = [&] {
    for (int i; (i = next++) < n;)
      try {
        check_stopped();
        fn(i);
      } catch (...) {
        const std::lock_guard<std::mutex> guard(lock);
        if (i < where)
          where = i, error = std::current_exception();
        next = n;
      }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < std::min(threads, n); ++t)
    pool.emplace_back(work);
  work();
  for (std::thread &t : pool)
    t.join();
  if (error)
    std::rethrow_exception(error);
}

// UTF-8 in one line, without signs that steer a terminal, and with single spaces.
inline std::string tidy(const std::string &text) {
  std::string out;
  bool gap = false;
  for (size_t i = 0; i < text.size();) {
    const uint8_t c = uint8_t(text[i]);
    const size_t n = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
    uint32_t sign = n == 1 ? c : n ? c & (0x7fu >> n) : 0;
    bool good = n && i + n <= text.size();
    for (size_t k = 1; good && k < n; ++k)
      good = (uint8_t(text[i + k]) & 0xc0) == 0x80, sign = sign << 6 | (uint8_t(text[i + k]) & 0x3f);
    good = good && !(n == 3 && (sign < 0x800 || (sign >= 0xd800 && sign < 0xe000))) && !(n == 4 && (sign < 0x10000 || sign > 0x10ffff));
    // Also the marks that turn the direction of writing, and those without a width at the start of a file.
    const bool blank = !good || sign <= 0x20 || (sign >= 0x7f && sign <= 0xa0) || sign == 0x61c || sign == 0x200e || sign == 0x200f || (sign >= 0x2028 && sign <= 0x202e) || (sign >= 0x2066 && sign <= 0x2069) || sign == 0xfeff;
    if (blank)
      gap = !out.empty();
    else
      out += (gap ? " " : "") + text.substr(i, n), gap = false;
    i += good ? n : 1;
  }
  return out;
}
