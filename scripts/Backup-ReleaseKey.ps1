#Requires -Version 7
<#
.SYNOPSIS
  Writes an offline backup of the release-signing private key, encrypted with a passphrase you choose.
.DESCRIPTION
  The everyday key file (made by New-ReleaseKey.ps1) is protected with DPAPI, which ties it to this Windows user
  on this PC: after a reinstall or on another machine it can no longer be decrypted. This script decrypts it and
  re-encrypts it with AES-256-GCM under a key derived from your passphrase (PBKDF2-SHA256, 600,000 rounds), so the
  backup can be restored anywhere with Restore-ReleaseKey.ps1.
  Store the backup offline (USB stick in a drawer, password manager attachment) and the passphrase separately.
  Nothing is printed except file paths; the passphrase is read without echo.
.PARAMETER KeyPath
  The DPAPI-protected key. Default: $env:USERPROFILE\.simd-showcase\release-signing.key
.PARAMETER OutFile
  Where to write the backup. Default: release-signing.key.backup next to the key.
.PARAMETER Force
  Overwrite an existing backup file.
#>
[CmdletBinding()]
param(
    [string]$KeyPath = (Join-Path $env:USERPROFILE '.simd-showcase\release-signing.key'),
    [string]$OutFile,
    [switch]$Force,
    [securestring]$Passphrase   # for scripted tests; normally omitted so you're prompted
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
if (-not (Test-Path -LiteralPath $KeyPath)) { throw "No key at $KeyPath (run New-ReleaseKey.ps1 first)" }
if (-not $OutFile) { $OutFile = "$KeyPath.backup" }
if ((Test-Path -LiteralPath $OutFile) -and -not $Force) { throw "Backup file already exists: $OutFile (use -Force to overwrite)" }

function Read-Passphrase([string]$prompt) {
    $s = if ($Passphrase) { $Passphrase } else { Read-Host -Prompt $prompt -AsSecureString }
    $charLen = $s.Length
    $b = [Runtime.InteropServices.Marshal]::SecureStringToGlobalAllocUnicode($s)
    $chars = New-Object char[] $charLen
    try {
        if ($charLen -gt 0) {
            [Runtime.InteropServices.Marshal]::Copy($b, $chars, 0, $charLen)
        }
        $bytes = [Text.Encoding]::UTF8.GetBytes($chars)
        return @{ Bytes = $bytes; CharLen = $charLen }
    } finally {
        [Array]::Clear($chars, 0, $chars.Length)
        [Runtime.InteropServices.Marshal]::ZeroFreeGlobalAllocUnicode($b)
    }
}

$p1 = $null; $p2 = $null; $priv = $null; $aesKey = $null
try {
    $r1 = Read-Passphrase 'Backup passphrase (12+ characters)'
    $p1 = [byte[]]$r1.Bytes
    $r2 = Read-Passphrase 'Repeat passphrase'
    $p2 = [byte[]]$r2.Bytes
    if ($r1.CharLen -lt 12) { throw 'Passphrase too short: use at least 12 characters.' }
    if (-not [Linq.Enumerable]::SequenceEqual($p1, $p2)) { throw 'Passphrases do not match.' }

    $priv = [Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($KeyPath),
                [Text.Encoding]::UTF8.GetBytes('simd-showcase-release-key'), 'CurrentUser')
    $salt  = [Security.Cryptography.RandomNumberGenerator]::GetBytes(16)
    $nonce = [Security.Cryptography.RandomNumberGenerator]::GetBytes(12)
    $aesKey = [Security.Cryptography.Rfc2898DeriveBytes]::Pbkdf2($p1, $salt, 600000,
                  [Security.Cryptography.HashAlgorithmName]::SHA256, 32)
    $ct  = New-Object byte[] $priv.Length
    $tag = New-Object byte[] 16
    $gcm = [Security.Cryptography.AesGcm]::new($aesKey, 16)
    try { $gcm.Encrypt($nonce, $priv, $ct, $tag, [Text.Encoding]::ASCII.GetBytes('SSRK1')) } finally { $gcm.Dispose() }
    # File: "SSRK1" | salt(16) | nonce(12) | tag(16) | ciphertext
    $out = [byte[]]([Text.Encoding]::ASCII.GetBytes('SSRK1') + $salt + $nonce + $tag + $ct)
    [IO.File]::WriteAllBytes($OutFile, $out)
} finally {
    if ($priv)   { [Array]::Clear($priv, 0, $priv.Length) }
    if ($p1)     { [Array]::Clear($p1, 0, $p1.Length) }
    if ($p2)     { [Array]::Clear($p2, 0, $p2.Length) }
    if ($aesKey) { [Array]::Clear($aesKey, 0, $aesKey.Length) }
}
Write-Host "Backup written: $OutFile"
Write-Host 'Copy it somewhere offline, keep the passphrase separately, then you can delete this copy.'
Write-Host 'Test it any time with: .\scripts\Restore-ReleaseKey.ps1 -Backup <file> -CheckOnly'
