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

Review links (the review site's "Open in Pyre" on a question with `pyre`):

```
pyre://review?stos=<percent-encoded http(s) URL>&submit=<percent-encoded http(s) URL>
```

- Each parameter exactly once, nothing else; both must be http(s) URLs with a host.
- Pyre downloads the `.stos` and every image and mask it names, by URL or by a path relative to the `.stos` URL
  (drive and UNC paths are refused), into
  `%LOCALAPPDATA%\Nornir\Pyre\review\<hash of the .stos URL>\`, named after each URL's last path part,
  writes a local copy naming the downloads and opens it. Files already there are reused.
- **File > Submit to Review** (shown only in a Pyre started from such a link) asks, saves the current
  registration as `submitted.stos` in that folder, puts the URLs back and POSTs it
  (`Content-Type: application/x-stos`) to the submit URL. An image that is not one of the downloads is refused.
- Sign-in: put Pyre's review client in `%APPDATA%\Nornir\Pyre\review-client.json` (next to `settings.json`) as
  `{"client_id": "pyre-review", "client_secret": "<secret>"}`. Pyre then signs in to Identity and sends the token
  only to the review site (`https://review.codepharm.net`, `http://192.168.0.6:8097`), not to other image hosts.
  Without the file it goes without sign-in and logs where the file goes.
- Code: `pyre/review_session.py` (download, URL restore, submit), `pyre/ui/review_mode.py` (dialogs);
  tests: `tests/test_review_session.py`.

## End-user install

See https://nornir.github.io/packages/pyre_install.html
