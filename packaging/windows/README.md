# Pyre Windows packaging (quick reference)

Build scripts for the frozen Windows installer. Full maintainer documentation:
https://nornir.github.io/development/pyre_development.html (packaging section).

## Prerequisites

- Windows 10/11 x64
- Python 3.13+
- Monorepo checkout at a release tag
- [Inno Setup 6](https://jrsoftware.org/isinfo.php) (for the Setup.exe)

  Install once (per machine):

  ```powershell
  winget install --id JRSoftware.InnoSetup --accept-package-agreements --accept-source-agreements
  ```

  `build-installer.ps1` auto-detects `ISCC.exe` (PATH, Program Files, or `%LOCALAPPDATA%\Programs\Inno Setup 6\`).
  Override with the `INNO_SETUP_ISCC` environment variable if needed.

## Local build

From this directory:

```powershell
.\build-freeze.ps1
.\validate-frozen.ps1
```

Compile the installer (version comes from `nornir-pyre/pyproject.toml`):

```powershell
.\build-installer.ps1
```

Optional override: `.\build-installer.ps1 -Version 1.7.5`

Output: `dist/installer/Pyre-<version>-Setup.exe`

Publish to GitHub (from monorepo root; also VS Code **pyre: publish Windows release**):

```powershell
..\..\..\release\publish_pyre_windows_release.ps1
```

Add user-facing notes under `nornir-pyre/pyre/CHANGELOG.user.md` (`## <version> — <date or not yet released>`) before publishing; bold skim lead then detail per the **user-changelog** rule.

## Files

| File | Purpose |
|------|---------|
| `build-freeze.ps1` | Venv, local monorepo install, PyInstaller freeze |
| `pyre.spec` | PyInstaller spec (one-folder bundle) |
| `hook-pyre.py` | Collect Pyre resources and submodules |
| `pyre-installer.iss` | Inno Setup installer script |
| `validate-frozen.ps1` | Pre-installer smoke checks |

## File association and `pyre:` links

The installer (admin, so under `HKLM\Software\Classes`) registers:

- `.stos` → ProgID `Nornir.Pyre.stos`, command `"<app>\pyre.exe" "%1"`. Pyre is added to
  `.stos\OpenWithProgids`; the `.stos` default is set only when it was empty, and uninstall removes it
  only while it still names `Nornir.Pyre.stos`.
- URL scheme `pyre` (`URL Protocol`), command `"<app>\pyre.exe" --url "%1"`.

Link format (for the review kit and other pages):

```
pyre://open?stos=<percent-encoded path>
```

- `<path>` is an absolute drive path (`Y:\Volumes\RC3\...\1025-1024.stos`) or UNC path
  (`\\192.168.0.199\Data\...\x.stos`) to an existing file ending in `.stos` (any case).
- Encode the whole path as one query value: JavaScript `encodeURIComponent(path)`, Python
  `urllib.parse.quote(path, safe='')`. `+` is a literal plus. Example:
  `pyre://open?stos=Y%3A%5CVolumes%5CRC3%5C1025-1024.stos`.
- `stos` must appear exactly once and be the only parameter. `pyre://open/?stos=...` (trailing slash
  added by some browsers) is accepted.
- Rejected, with a message box and a log line, and Pyre restores the previous session instead:
  other schemes or actions, http(s)/file addresses (a downloaded `.stos` could not find its images,
  which are named relative to its folder), relative or device paths (`\\?\`, `\\.\`), `:` streams,
  other extensions, missing files, and a `--url` command line with any other argument on it.

Parsing lives in `pyre/open_request.py` (tests: `tests/test_open_request.py`). Each link or
double-click starts a new Pyre process; there is no single-instance hand-off.

## End-user install

See https://nornir.github.io/packages/pyre_install.html
