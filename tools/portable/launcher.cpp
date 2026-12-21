#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <filesystem>
#include <string>
#include <string_view>

namespace fs = std::filesystem;

int launch(bool check) {
    std::wstring path(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) return 1;
    path.resize(length);
    const auto runtime = fs::path(path).parent_path() / L"runtime";
    auto script = (runtime / L"tools" / L"eyetrack.pyw").wstring();
    if (!check && __argc != 1 && (__argc != 2 || script != __wargv[1])) return 2;
    if (!fs::is_regular_file(script) || !fs::is_regular_file(runtime / L"python313.zip") ||
        !fs::is_regular_file(runtime / L"python313._pth") ||
        !SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) || !AddDllDirectory(runtime.c_str())) {
        return 1;
    }

    auto python = LoadLibraryExW((runtime / L"python313.dll").c_str(), nullptr,
                                 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!python) return 1;
    using Main = int (*)(int, wchar_t**);
    auto run = reinterpret_cast<Main>(GetProcAddress(python, "Py_Main"));
    if (!run) return 1;
    wchar_t options[] = L"-IBS";
    wchar_t test[] = L"--self-test";
    wchar_t* args[] = {path.data(), options, script.data(), check ? test : nullptr, nullptr};
    return run(check ? 4 : 3, args);
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    const bool check = __argc == 2 && std::wstring_view(__wargv[1]) == L"--self-test";
    int result = 1;
    try {
        result = launch(check);
    } catch (const fs::filesystem_error&) {
        result = 1;
    }
    if (result == 1 && !check) {
        MessageBoxW(nullptr,
                    L"EyeTrack couldn't open.\n\n"
                    L"Right-click the EyeTrack ZIP and choose Extract All. Open EyeTrack "
                    L"in the new folder, next to the runtime folder.\n\n"
                    L"Still stuck? See Read Me in that folder. Your saved setup is separate.",
                    L"EyeTrack", MB_OK | MB_ICONWARNING);
    }
    return result;
}
