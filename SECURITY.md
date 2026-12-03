# Security Policy

## Supported Versions

Only the latest tagged release on `main` receives security fixes and signed builds.

| Version | Supported | Release Signing |
|---|---|---|
| `0.9.1+` | Yes | ECDSA P-256 v2 canonical manifest (`tag` + `asset` + `sha256`) |
| `0.9.0` | Upgrade recommended | ECDSA P-256 v1 (`sha256` only) |
| `< 0.9.0` | No | Unsigned |

## Release Verification Model

- **Offline maintainer key:** Tagged stable releases are signed offline with an ECDSA P-256 key (`7a2a44041b25ded2`) that never touches CI. The matching public key is compiled into [`src/release_key.h`](src/release_key.h) and verified through Windows CNG (`BCryptVerifySignature`).
- **Anti-rollback v2 manifest:** From `0.9.1` onward, signatures bind the release tag, asset filename, and archive SHA-256 digest so an older signed archive cannot be replayed under a newer tag.
- **Pre-extraction ZIP validation:** Before unpacking any update, the updater validates the ZIP EOCD, Central Directory, and Local File Headers in-process to reject Zip Slip (`..`), absolute/colon paths, Unix symlinks, Windows reserved device names, zip bombs, and unexpected executables/DLLs/scripts.
- **Nightly builds:** Rolling `latest` builds are compiled by GitHub Actions and are **unsigned by design** (checked by SHA-256 transit digest only). Settings displays an explicit amber warning for Nightly downloads.
- **Independent verification:** You can verify any published release locally without the private key:
  ```powershell
  .\scripts\Sign-Release.ps1 -Tag v0.9.1 -VerifyOnly
  ```
  or offline against a downloaded zip and `.sig`:
  ```powershell
  .\build\simd_showcase.exe --updatetest --sigfile=simd-showcase-0.9.1-win64.zip.sig --zipfile=simd-showcase-0.9.1-win64.zip --tag=v0.9.1
  ```
  To run the built-in offline cryptographic, JSON, and ZIP security unit tests:
  ```powershell
  .\build\simd_showcase.exe --updatetest --offline
  ```

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (especially anything affecting the self-updater, signature verification, ZIP extraction, or memory safety).

Instead, report it privately via [GitHub Security Advisories](https://github.com/3nz0fred/simd-showcase/security/advisories/new) with:
- A clear description of the issue and affected version/commit.
- Reproduction steps or proof of concept.
- Your system details from **Settings → About → Copy system info** (if hardware- or OS-specific).

You can expect an acknowledgement within a few days and a coordinated fix/release once confirmed.
