#include "gemv_report_io.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
const std::string old_json = "{\"complete\":false,\"cases\":[]}\n";
const std::string new_json = "{\"complete\":true,\"cases\":[{\"passed\":true}]}\n";
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
std::string read(const std::string& path) {
    std::ifstream input(path);
    require(bool(input), "cannot read fixture");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
enum class Fault { none, write, sync_file, replace, sync_directory, close_file, close_directory, cleanup };
struct Inject : gemv_report_io::Posix {
    Fault fault;
    std::string path;
    int writes = 0, syncs = 0, closes = 0;
    Inject(Fault f, std::string p) : fault(f), path(std::move(p)) {}
    ssize_t write(int fd, const void* data, size_t size) {
        require(read(path) == old_json, "partial JSON published during write");
        ++writes;
        if (writes == 1) { errno = EINTR; return -1; }
        if ((fault == Fault::write || fault == Fault::cleanup) && writes == 3) {
            errno = ENOSPC; return -1;
        }
        return Posix::write(fd, data, std::min(size, size_t(7)));
    }
    int sync(int fd) {
        ++syncs;
        if ((fault == Fault::sync_file && syncs == 1) ||
            (fault == Fault::sync_directory && syncs == 2)) { errno = EIO; return -1; }
        return Posix::sync(fd);
    }
    int replace(const char* from, const char* to) {
        require(read(path) == old_json, "old report changed before replace");
        require(read(from) == new_json, "replacement is not complete JSON");
        if (fault == Fault::replace) { errno = EACCES; return -1; }
        return Posix::replace(from, to);
    }
    int close(int fd) {
        ++closes;
        const int result = Posix::close(fd);
        if ((fault == Fault::close_file && closes == 1) ||
            (fault == Fault::close_directory && closes == 2)) { errno = EIO; return -1; }
        return result;
    }
    int remove(const char* path_to_remove) {
        if (fault == Fault::cleanup) { errno = EACCES; return -1; }
        return Posix::remove(path_to_remove);
    }
};
void run(const std::filesystem::path& root, Fault fault, const char* phase, int code) {
    const auto directory = root / std::to_string(static_cast<int>(fault));
    std::filesystem::create_directory(directory);
    const std::string path = (directory / "numerical.json").string();
    gemv_report_io::atomic_save(path, old_json);
    require(read(path) == old_json, "initial JSON differs");
    Inject io(fault, path);
    bool failed = false;
    try { gemv_report_io::atomic_save(path, new_json, io); }
    catch (const gemv_report_io::Error& error) {
        failed = true;
        require(std::string(error.phase) == phase, "wrong error phase");
        require(error.code == code, "wrong errno");
        require(error.cleanup_code == (fault == Fault::cleanup ? EACCES : 0), "wrong cleanup errno");
        require(std::string(error.what()) == "numerical report I/O failed", "unsafe error message");
    }
    require(failed == (fault != Fault::none), "I/O failure counted as success");
    const bool published = fault == Fault::none || fault == Fault::sync_directory || fault == Fault::close_directory;
    // Exact equality with known-valid JSON also rejects any partial published payload.
    require(read(path) == (published ? new_json : old_json), "published JSON differs");
    size_t entries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) { (void)entry; ++entries; }
    require(entries == (fault == Fault::cleanup ? 2u : 1u), "unexpected temporary file leak");
}
} // namespace
int main() {
    std::filesystem::path root;
    try {
        const char* tmp = std::getenv("TMPDIR");
        require(tmp && *tmp, "TMPDIR must name the authorized local build directory");
        std::string pattern = std::string(tmp) + "/gemv-report-test-XXXXXX";
        std::vector<char> name(pattern.begin(), pattern.end()); name.push_back('\0');
        require(::mkdtemp(name.data()) != nullptr, "cannot create test directory");
        root = name.data();
        run(root, Fault::none, "", 0);
        run(root, Fault::write, "write", ENOSPC);
        run(root, Fault::sync_file, "sync_file", EIO);
        run(root, Fault::replace, "replace", EACCES);
        run(root, Fault::sync_directory, "sync_directory", EIO);
        run(root, Fault::close_file, "close_file", EIO);
        run(root, Fault::close_directory, "close_directory", EIO);
        run(root, Fault::cleanup, "write", ENOSPC);
        std::filesystem::remove_all(root);
        std::cout << "8 CPU-only atomic report I/O scenarios passed; NOT GPU qualification\n";
        return 0;
    } catch (const std::exception& error) {
        if (!root.empty()) std::filesystem::remove_all(root);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
