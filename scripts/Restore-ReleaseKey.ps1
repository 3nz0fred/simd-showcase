#Requires -Version 7
<#
.SYNOPSIS
  Restores the release-signing key from a passphrase backup made by Backup-ReleaseKey.ps1.
.DESCRIPTION
  Decrypts the backup with your passphrase, checks that the key matches one of the public keys built into the app
  (src/release_key.h), and saves it DPAPI-protected for the current Windows user, ready for Sign-Release.ps1.
.PARAMETER Backup
  The backup file.
.PARAMETER KeyPath
  Where to write the DPAPI-protected key. Default: $env:USERPROFILE\.simd-showcase\release-signing.key
.PARAMETER CheckOnly
  Only check that the backup decrypts and matches; don't write anything.
.PARAMETER Force
  Overwrite an existing key file.
.PARAMETER AllowUntrusted
  Allow restoring or verifying a key whose id is not listed in src/release_key.h.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Backup,
    [string]$KeyPath = (Join-Path $env:USERPROFILE '.simd-showcase\release-signing.key'),
    [switch]$CheckOnly,
    [switch]$Force,
    [switch]$AllowUntrusted,
    [securestring]$Passphrase   # for scripted tests; normally omitted so you're prompted
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
$data = [IO.File]::ReadAllBytes($Backup)
# Exact format: "SSRK1"(5) | salt(16) | nonce(12) | tag(16) | BCRYPT_ECCPRIVATE_BLOB P-256(104) = 153 bytes
if ($data.Length -ne 153 -or [Text.Encoding]::ASCII.GetString($data, 0, 5) -ne 'SSRK1') {
    throw 'Not a valid SIMD Showcase key backup (bad header or length).'
}
$salt = [byte[]]$data[5..20]; $nonce = [byte[]]$data[21..32]; $tag = [byte[]]$data[33..48]; $ct = [byte[]]$data[49..152]

$pass = $null; $aesKey = $null; $priv = $null
try {
    $s = if ($Passphrase) { $Passphrase } else { Read-Host -Prompt 'Backup passphrase' -AsSecureString }
    $charLen = $s.Length
    $b = [Runtime.InteropServices.Marshal]::SecureStringToGlobalAllocUnicode($s)
    $chars = New-Object char[] $charLen
    try {
        if ($charLen -gt 0) {
            [Runtime.InteropServices.Marshal]::Copy($b, $chars, 0, $charLen)
        }
        $pass = [Text.Encoding]::UTF8.GetBytes($chars)
    } finally {
        [Array]::Clear($chars, 0, $chars.Length)
        [Runtime.InteropServices.Marshal]::ZeroFreeGlobalAllocUnicode($b)
    }

    $aesKey = [Security.Cryptography.Rfc2898DeriveBytes]::Pbkdf2($pass, $salt, 600000,
                  [Security.Cryptography.HashAlgorithmName]::SHA256, 32)
    $priv = New-Object byte[] $ct.Length
    $gcm = [Security.Cryptography.AesGcm]::new($aesKey, 16)
    try { $gcm.Decrypt($nonce, $ct, $tag, $priv, [Text.Encoding]::ASCII.GetBytes('SSRK1')) }
    catch { throw 'Wrong passphrase, or the backup is damaged.' }
    finally { $gcm.Dispose() }

    # Validate decrypted BCRYPT_ECCPRIVATE_BLOB structure: 104 bytes, magic "ECS2", cbKey == 32, and valid CNG P-256 key.
    if ($priv.Length -ne 104 -or [Text.Encoding]::ASCII.GetString($priv, 0, 4) -ne 'ECS2' -or [BitConverter]::ToInt32($priv, 4) -ne 32) {
        throw 'Decrypted backup is not a valid ECDSA P-256 private key blob.'
    }
    $cng = [System.Security.Cryptography.CngKey]::Import($priv, [System.Security.Cryptography.CngKeyBlobFormat]::EccPrivateBlob)
    try {
        $pub = $cng.Export([System.Security.Cryptography.CngKeyBlobFormat]::EccPublicBlob)
    } finally {
        $cng.Dispose()
    }
    $h = [Security.Cryptography.SHA256]::HashData($pub)
    $kid = (($h[0..7] | ForEach-Object { $_.ToString('x2') }) -join '')
    $hdr = Join-Path $PSScriptRoot '..\src\release_key.h'
    $known = (Test-Path -LiteralPath $hdr) -and (Select-String -LiteralPath $hdr -SimpleMatch "`"$kid`"" -Quiet)
    Write-Host "Backup decrypts OK. Key id: $kid $(if ($known) { '(trusted by src/release_key.h)' } else { '(NOT in src/release_key.h!)' })"
    if (-not $known -and -not $AllowUntrusted) {
        throw "Key id $kid is NOT in src/release_key.h; refusing to accept untrusted key (use -AllowUntrusted to override)."
    }
    if ($CheckOnly) { return }
    if ((Test-Path -LiteralPath $KeyPath) -and -not $Force) { throw "Key file already exists: $KeyPath (use -Force)" }
    $dir = Split-Path -Parent $KeyPath
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
    $prot = [Security.Cryptography.ProtectedData]::Protect($priv, [Text.Encoding]::UTF8.GetBytes('simd-showcase-release-key'), 'CurrentUser')
    [IO.File]::WriteAllBytes($KeyPath, $prot)
    Write-Host "Restored to $KeyPath (DPAPI, this Windows user)."
} finally {
    if ($pass)   { [Array]::Clear($pass, 0, $pass.Length) }
    if ($aesKey) { [Array]::Clear($aesKey, 0, $aesKey.Length) }
    if ($priv)   { [Array]::Clear($priv, 0, $priv.Length) }
}
