<#
.SYNOPSIS
  Signs (or verifies) every download of a SIMD Showcase release (win64 zip, setup.exe, portable.exe) using canonical v2 signatures.
.DESCRIPTION
  Signs a local release zip (-ZipPath, preferred) or downloads the exact expected win64 zip with gh,
  computes SHA-256(zip), signs the canonical v2 manifest binding tag, asset name, and sha256 with the
  DPAPI-protected ECDSA P-256 key made by New-ReleaseKey.ps1, writes "<zip>.sig" (header line + strict
  base64 of the raw 64-byte r||s signature) and uploads it to the release (gh release upload --clobber).
  -VerifyOnly reads the trusted public keys directly from src/release_key.h (without touching the private
  key) and verifies both v1 and v2 signatures.
  -NoUpload signs locally without uploading to GitHub.
  Each asset gets its own "<asset>.sig". -Asset zip|setup|portable limits the run to one of them; the
  self-updater only consumes the zip and its .sig. With -ZipPath, the other two files must sit next to the zip.
.EXAMPLE
  .\scripts\Sign-Release.ps1 -Tag v0.9.1 -ZipPath .\build\simd-showcase-0.9.1-win64.zip
.EXAMPLE
  .\scripts\Sign-Release.ps1 -Tag v0.9.1 -VerifyOnly
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Tag,
    [string]$KeyPath = (Join-Path $env:USERPROFILE '.simd-showcase\release-signing.key'),
    [string]$Repo = '3nz0fred/simd-showcase',
    [string]$WorkDir,
    [string]$ZipPath,
    [string]$ExpectedSha256,
    # Which release asset to handle. 'all' (default) runs this script once for each of the three downloads.
    [ValidateSet('all', 'zip', 'setup', 'portable')][string]$Asset = 'all',
    [switch]$VerifyOnly,
    [switch]$NoUpload,
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
Add-Type -AssemblyName System.Core
Add-Type -AssemblyName System.IO.Compression.FileSystem

if ($Tag -notmatch '^v\d+\.\d+\.\d+$') { throw 'Tag must look like v1.2.3 (nightly builds are not signed)' }
$version = $Tag.Substring(1)
$assetSuffix = @{ zip = 'win64.zip'; setup = 'setup.exe'; portable = 'portable.exe' }

if ($Asset -eq 'all') {
    # One .sig per release asset. With -ZipPath, the setup/portable files are expected next to the zip
    # under their release names; -ExpectedSha256 only describes one file, so it cannot be used here.
    if ($ExpectedSha256) { throw '-ExpectedSha256 needs -Asset zip|setup|portable (it describes a single file).' }
    $failed = @()
    foreach ($k in 'zip', 'setup', 'portable') {
        $args2 = @{ Tag = $Tag; KeyPath = $KeyPath; Repo = $Repo; Asset = $k }
        if ($WorkDir) { $args2.WorkDir = $WorkDir }
        if ($ZipPath) { $args2.ZipPath = Join-Path (Split-Path -Parent (Resolve-Path -LiteralPath $ZipPath)) "simd-showcase-$version-$($assetSuffix[$k])" }
        if ($VerifyOnly) { $args2.VerifyOnly = $true }
        if ($NoUpload) { $args2.NoUpload = $true }
        if ($Force) { $args2.Force = $true }
        Write-Host "=== $k ==="
        & $PSCommandPath @args2
        if ($LASTEXITCODE) { $failed += $k }
    }
    if ($failed.Count) { Write-Host "FAILED: $($failed -join ', ')"; exit 1 }
    Write-Host 'All assets OK.'
    exit 0
}
$expectedZipName = "simd-showcase-$version-$($assetSuffix[$Asset])"

if ($ExpectedSha256) {
    $ExpectedSha256 = $ExpectedSha256.Trim().ToLowerInvariant()
    if ($ExpectedSha256.StartsWith('sha256:')) { $ExpectedSha256 = $ExpectedSha256.Substring(7) }
    if ($ExpectedSha256 -notmatch '^[0-9a-f]{64}$') { throw 'ExpectedSha256 must be a 64-character hex SHA-256 digest' }
}

$needGh = (-not $ZipPath) -or (-not $VerifyOnly -and -not $NoUpload)
if ($needGh -and -not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'The GitHub CLI (gh) is required' }

function ConvertFrom-Hex([string]$s) {
    $b = New-Object byte[] ($s.Length / 2)
    for ($i = 0; $i -lt $b.Length; $i++) { $b[$i] = [Convert]::ToByte($s.Substring(2 * $i, 2), 16) }
    return ,$b
}
function Get-KeyId([byte[]]$pub, [System.Security.Cryptography.SHA256]$shaObj) {
    $h = $shaObj.ComputeHash($pub)
    return (($h[0..7] | ForEach-Object { $_.ToString('x2') }) -join '')
}
function Get-V2PayloadHash([string]$tagName, [string]$assetName, [string]$zipSha256Lower, [System.Security.Cryptography.SHA256]$shaObj) {
    $payload = "simd-showcase-release-v2`ntag=$tagName`nasset=$assetName`nsha256=$zipSha256Lower`n"
    return ,($shaObj.ComputeHash([Text.Encoding]::UTF8.GetBytes($payload)))
}
function Read-TrustedKeys([string]$headerPath) {
    if (-not (Test-Path -LiteralPath $headerPath)) { throw "Trusted key header not found: $headerPath" }
    $raw = Get-Content -LiteralPath $headerPath -Raw
    $clean = [regex]::Replace($raw, '//[^\r\n]*', '')
    $keyMatches = [regex]::Matches($clean, '\{\s*"([0-9a-fA-F]{16})"\s*,\s*\{([^}]+)\}\s*\}')
    $keys = @{}
    foreach ($m in $keyMatches) {
        $id = $m.Groups[1].Value.ToLowerInvariant()
        $byteMatches = [regex]::Matches($m.Groups[2].Value, '0x([0-9a-fA-F]{2})')
        $bytes = New-Object byte[] $byteMatches.Count
        for ($i = 0; $i -lt $byteMatches.Count; $i++) {
            $bytes[$i] = [Convert]::ToByte($byteMatches[$i].Groups[1].Value, 16)
        }
        if ($bytes.Length -ne 72) { throw "Trusted key $id in $headerPath has $($bytes.Length) bytes, expected 72" }
        $keys[$id] = $bytes
    }
    if ($keys.Count -eq 0) { throw "No trusted public keys found in $headerPath" }
    return $keys
}

$autoWorkDir = [string]::IsNullOrWhiteSpace($WorkDir)
if ($autoWorkDir) {
    $WorkDir = Join-Path ([IO.Path]::GetTempPath()) ('simd-sign-' + [guid]::NewGuid().ToString('N'))
}
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

$priv = $null; $cng = $null; $ecdsa = $null; $sha = $null
try {
    $sha = [System.Security.Cryptography.SHA256]::Create()

    $downloadedFromGitHub = $false
    if ($ZipPath) {
        if (-not (Test-Path -LiteralPath $ZipPath)) { throw "Local zip not found: $ZipPath" }
        $zip = Get-Item -LiteralPath $ZipPath
        if ($zip.Name -ne $expectedZipName) {
            Write-Warning "Local zip name '$($zip.Name)' differs from expected release asset name '$expectedZipName'."
        }
    } else {
        $otherZips = @(Get-ChildItem -LiteralPath $WorkDir -Filter '*.zip' -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne $expectedZipName })
        if ($otherZips.Count -gt 0) {
            throw "WorkDir '$WorkDir' already contains other zip files: $(($otherZips | ForEach-Object { $_.Name }) -join ', '). Use an empty WorkDir."
        }
        Write-Host "Downloading $expectedZipName for $Tag from $Repo ..."
        gh release download $Tag --repo $Repo --pattern $expectedZipName --dir $WorkDir --clobber
        if ($LASTEXITCODE) { throw 'gh release download failed' }
        $zipFull = Join-Path $WorkDir $expectedZipName
        if (-not (Test-Path -LiteralPath $zipFull)) { throw "Expected asset '$expectedZipName' not found on release $Tag" }
        $zip = Get-Item -LiteralPath $zipFull
        $downloadedFromGitHub = $true
    }

    $actual = (Get-FileHash -LiteralPath $zip.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ExpectedSha256 -and $actual -ne $ExpectedSha256) {
        throw "SHA-256 mismatch against -ExpectedSha256: expected $ExpectedSha256, got $actual. Refusing to continue."
    }

    if ($downloadedFromGitHub -or (-not $VerifyOnly -and -not $NoUpload)) {
        $json = (gh release view $Tag --repo $Repo --json assets) -join "`n"
        if ($LASTEXITCODE) { throw 'gh release view failed' }
        $assetObj = (($json | ConvertFrom-Json).assets | Where-Object { $_.name -eq $zip.Name } | Select-Object -First 1)
        if (-not $assetObj) { throw "Release $Tag on $Repo does not contain asset '$($zip.Name)'" }
        $digest = "$($assetObj.digest)".Trim()
        if ($digest -ne "sha256:$actual") {
            throw "SHA-256 mismatch: GitHub release says '$digest', file is sha256:$actual. NOT signing."
        }
        Write-Host "SHA-256 matches GitHub release digest: $actual"
    } else {
        Write-Host "Local zip SHA-256: $actual"
    }

    if ($VerifyOnly) {
        $sigPath = if ($ZipPath -and (Test-Path -LiteralPath ($zip.FullName + '.sig'))) {
            $zip.FullName + '.sig'
        } else {
            if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'The GitHub CLI (gh) is required to download the .sig file' }
            $p = Join-Path $WorkDir ($zip.Name + '.sig')
            gh release download $Tag --repo $Repo --pattern ($zip.Name + '.sig') --dir $WorkDir --clobber
            if ($LASTEXITCODE -or -not (Test-Path -LiteralPath $p)) { throw "Release $Tag has no signature asset ($($zip.Name).sig)" }
            $p
        }

        $trustedKeys = Read-TrustedKeys (Join-Path $PSScriptRoot '..\src\release_key.h')
        $rawSig = Get-Content -LiteralPath $sigPath -Raw
        $text = @($rawSig -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        if ($text.Count -ne 2) { throw "Malformed signature file: expected 2 non-empty lines, got $($text.Count)" }
        if ($text[0] -notmatch '^simd-showcase-signature v([12]) key=([0-9a-f]{16})$') {
            throw "Bad signature header: $($text[0])"
        }
        $sigVer = [int]$Matches[1]
        $fileKey = $Matches[2]
        if ($text[1].Length -ne 88 -or $text[1] -notmatch '^[A-Za-z0-9+/]{86}==$') {
            throw 'Malformed base64 signature data'
        }
        $sig = [Convert]::FromBase64String($text[1])
        if ($sig.Length -ne 64) { throw "Signature is $($sig.Length) bytes, expected 64" }

        if (-not $trustedKeys.ContainsKey($fileKey)) {
            Write-Host "INVALID signature (key $fileKey is not in src/release_key.h)"
            exit 1
        }
        $pubBlob = [byte[]]$trustedKeys[$fileKey]
        $cng = [System.Security.Cryptography.CngKey]::Import($pubBlob, [System.Security.Cryptography.CngKeyBlobFormat]::EccPublicBlob)
        $ecdsa = New-Object System.Security.Cryptography.ECDsaCng($cng)
        $verifyHash = if ($sigVer -eq 2) {
            Get-V2PayloadHash $Tag $zip.Name $actual $sha
        } else {
            ConvertFrom-Hex $actual
        }
        if ($ecdsa.VerifyHash($verifyHash, $sig)) {
            Write-Host "VALID v$sigVer signature (key $fileKey, trusted by src/release_key.h)"
            exit 0
        }
        Write-Host "INVALID v$sigVer signature (key $fileKey)"
        exit 1
    }

    if ($downloadedFromGitHub -and -not $ExpectedSha256) {
        Write-Warning 'Signing a file downloaded from GitHub without -ExpectedSha256 trusts GitHub/CI contents. Prefer -ZipPath or -ExpectedSha256.'
        if ($zip.Extension -eq '.zip') {
            Write-Host "Archive contents ($($zip.Name)):"
            $za = [IO.Compression.ZipFile]::OpenRead($zip.FullName)
            try {
                foreach ($e in $za.Entries) {
                    Write-Host ("  {0,10}  {1}" -f $e.Length, $e.FullName)
                }
            } finally {
                $za.Dispose()
            }
        }
        if (-not $Force) {
            $confirm = Read-Host "Type 'yes' to confirm signing $Tag / $($zip.Name) (sha256=$actual)"
            if ($confirm -ne 'yes') { throw 'Signing aborted by user.' }
        }
    }

    if (-not (Test-Path -LiteralPath $KeyPath)) { throw "Private key not found: $KeyPath (run scripts\New-ReleaseKey.ps1)" }
    $prot = [IO.File]::ReadAllBytes($KeyPath)
    $priv = [System.Security.Cryptography.ProtectedData]::Unprotect($prot, [Text.Encoding]::UTF8.GetBytes('simd-showcase-release-key'), 'CurrentUser')
    $cng = [System.Security.Cryptography.CngKey]::Import($priv, [System.Security.Cryptography.CngKeyBlobFormat]::EccPrivateBlob)
    [Array]::Clear($priv, 0, $priv.Length)
    $ecdsa = New-Object System.Security.Cryptography.ECDsaCng($cng)
    $pub = $cng.Export([System.Security.Cryptography.CngKeyBlobFormat]::EccPublicBlob)
    $kid = Get-KeyId $pub $sha

    $v2Hash = Get-V2PayloadHash $Tag $zip.Name $actual $sha
    # SignHash over the SHA-256 digest returns the raw IEEE P1363 r||s (64 bytes for P-256), which is what CNG expects.
    $sig = $ecdsa.SignHash($v2Hash)
    if ($sig.Length -ne 64) { throw "Unexpected signature length $($sig.Length)" }
    if (-not $ecdsa.VerifyHash($v2Hash, $sig)) { throw 'Self-check of the new signature failed' }
    $body = "simd-showcase-signature v2 key=$kid`n" + [Convert]::ToBase64String($sig) + "`n"

    $sigOutDir = if ($NoUpload -and $autoWorkDir) {
        if ($ZipPath) { $zip.DirectoryName } else { (Get-Location).Path }
    } else {
        $WorkDir
    }
    $sigPath = Join-Path $sigOutDir ($zip.Name + '.sig')
    [IO.File]::WriteAllText($sigPath, $body, (New-Object Text.UTF8Encoding($false)))
    Write-Host "Wrote $sigPath (v2, key $kid)"

    if ($NoUpload) { Write-Host 'Skipping upload (-NoUpload).'; exit 0 }
    gh release upload $Tag $sigPath --repo $Repo --clobber
    if ($LASTEXITCODE) { throw 'gh release upload failed' }
    Write-Host "Uploaded $($zip.Name).sig to $Tag. Run again with -VerifyOnly to double-check."
} finally {
    if ($priv)  { [Array]::Clear($priv, 0, $priv.Length) }
    if ($ecdsa) { $ecdsa.Dispose() }
    if ($cng)   { $cng.Dispose() }
    if ($sha)   { $sha.Dispose() }
    if ($autoWorkDir -and (Test-Path -LiteralPath $WorkDir)) {
        Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
