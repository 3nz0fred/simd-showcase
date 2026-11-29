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
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Backup,
    [string]$KeyPath = (Join-Path $env:USERPROFILE '.simd-showcase\release-signing.key'),
    [switch]$CheckOnly,
    [switch]$Force,
    [securestring]$Passphrase   # for scripted tests; normally omitted so you're prompted
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
$data = [IO.File]::ReadAllBytes($Backup)
if ($data.Length -lt 49 -or [Text.Encoding]::ASCII.GetString($data, 0, 5) -ne 'SSRK1') { throw 'Not a SIMD Showcase key backup (bad header).' }
$salt = $data[5..20]; $nonce = $data[21..32]; $tag = $data[33..48]; $ct = $data[49..($data.Length - 1)]

$s = if ($Passphrase) { $Passphrase } else { Read-Host -Prompt 'Backup passphrase' -AsSecureString }
$b = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)
try { $pass = [Text.Encoding]::UTF8.GetBytes([Runtime.InteropServices.Marshal]::PtrToStringBSTR($b)) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b) }

$aesKey = [Security.Cryptography.Rfc2898DeriveBytes]::Pbkdf2([byte[]]$pass, [byte[]]$salt, 600000,
              [Security.Cryptography.HashAlgorithmName]::SHA256, 32)
$priv = New-Object byte[] $ct.Length
$gcm = [Security.Cryptography.AesGcm]::new($aesKey, 16)
try { $gcm.Decrypt([byte[]]$nonce, [byte[]]$ct, [byte[]]$tag, $priv, [Text.Encoding]::ASCII.GetBytes('SSRK1')) }
catch { throw 'Wrong passphrase, or the backup is damaged.' }
finally { $gcm.Dispose(); [Array]::Clear($aesKey, 0, $aesKey.Length); [Array]::Clear($pass, 0, $pass.Length) }

try {
    # Derive the public blob (ECCPRIVATE blob = ECCPUBLIC blob + D) and its key id, and check the app trusts it.
    $pub = [byte[]]($priv[0..71])
    $magic = [Text.Encoding]::ASCII.GetBytes('ECS1')   # private blob magic "ECS2" -> public "ECS1"
    for ($i = 0; $i -lt 4; $i++) { $pub[$i] = $magic[$i] }
    $h = [Security.Cryptography.SHA256]::HashData($pub)
    $kid = (($h[0..7] | ForEach-Object { $_.ToString('x2') }) -join '')
    $hdr = Join-Path $PSScriptRoot '..\src\release_key.h'
    $known = (Test-Path $hdr) -and (Select-String -Path $hdr -SimpleMatch "`"$kid`"" -Quiet)
    Write-Host "Backup decrypts OK. Key id: $kid $(if ($known) { '(trusted by src/release_key.h)' } else { '(NOT in src/release_key.h!)' })"
    if ($CheckOnly) { return }
    if ((Test-Path -LiteralPath $KeyPath) -and -not $Force) { throw "Key file already exists: $KeyPath (use -Force)" }
    $dir = Split-Path -Parent $KeyPath
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
    $prot = [Security.Cryptography.ProtectedData]::Protect($priv, [Text.Encoding]::UTF8.GetBytes('simd-showcase-release-key'), 'CurrentUser')
    [IO.File]::WriteAllBytes($KeyPath, $prot)
    Write-Host "Restored to $KeyPath (DPAPI, this Windows user)."
} finally { [Array]::Clear($priv, 0, $priv.Length) }
