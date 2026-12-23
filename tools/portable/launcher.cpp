// EyeTrack.exe: runs runtime/tools/eyetrack.pyw with the Python that ships beside it.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <filesystem>
#include <string>
#include <string_view>

namespace fs = std::filesystem;

namespace {

constexpr int kCouldNotStart = 1;  // Python also returns 1 after an uncaught error.
constexpr int kUnknownArguments = 2;
constexpr std::size_t kLongestPath = 32768;

enum class Mode { App, SelfTest, Unknown };

fs::path this_program() {
    std::wstring path(kLongestPath, L'\0');
    const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    path.resize(length < path.size() ? length : 0);
    return path;
}

// Start with Windows runs EyeTrack.exe with the script as its only argument,
// the same way it runs pythonw.exe in a source checkout.
Mode requested_mode(const fs::path& script) {
    if (__argc == 1) return Mode::App;
    if (__argc != 2) return Mode::Unknown;
    const std::wstring_view argument = __wargv[1];
    if (argument == L"--self-test") return Mode::SelfTest;
    return argument == script.wstring() ? Mode::App : Mode::Unknown;
}

// Only this folder and Windows itself may supply DLLs, never PATH or the current folder.
HMODULE load_python(const fs::path& runtime) {
    if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) || !AddDllDirectory(runtime.c_str())) {
        return nullptr;
    }
    return LoadLibraryExW((runtime / L"python313.dll").c_str(), nullptr,
                          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}

int run_script(const fs::path& program, const fs::path& runtime, const fs::path& script, bool self_test) {
    // Without these two, Python would search the PC for another installation.
    if (!fs::is_regular_file(script) || !fs::is_regular_file(runtime / L"python313.zip") ||
        !fs::is_regular_file(runtime / L"python313._pth")) {
        return kCouldNotStart;
    }
    const auto python = load_python(runtime);
    if (!python) return kCouldNotStart;
    using PyMain = int (*)(int, wchar_t**);
    const auto py_main = reinterpret_cast<PyMain>(GetProcAddress(python, "Py_Main"));
    if (!py_main) return kCouldNotStart;

    auto name = program.wstring();
    std::wstring options = L"-IBS";  // Isolated, writes no .pyc files, no site-packages.
    auto script_name = script.wstring();
    std::wstring test = L"--self-test";
    wchar_t* arguments[] = {name.data(), options.data(), script_name.data(), self_test ? test.data() : nullptr, nullptr};
    return py_main(self_test ? 4 : 3, arguments);
}

void explain_failure() {
    MessageBoxW(nullptr,
                L"EyeTrack couldn't open.\n\n"
                L"Right-click the EyeTrack ZIP and choose Extract All. Open EyeTrack "
                L"in the new folder, next to the runtime folder.\n\n"
                L"Still stuck? See Read Me in that folder. Your saved setup is separate.",
                L"EyeTrack", MB_OK | MB_ICONWARNING);
}

}  // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    auto mode = Mode::App;
    int result = kCouldNotStart;
    try {
        const auto program = this_program();
        const auto runtime = program.parent_path() / L"runtime";
        const auto script = runtime / L"tools" / L"eyetrack.pyw";
        mode = requested_mode(script);
        if (mode == Mode::Unknown) return kUnknownArguments;
        result = run_script(program, runtime, script, mode == Mode::SelfTest);
    } catch (const fs::filesystem_error&) {
        result = kCouldNotStart;  // A path that cannot be read; the message below covers it.
    }
    if (result == kCouldNotStart && mode != Mode::SelfTest) explain_failure();
    return result;
}
