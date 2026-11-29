<#
.SYNOPSIS
  Signs (or verifies) the win64 zip of a published SIMD Showcase release.
.DESCRIPTION
  Downloads the release zip with gh, checks it against GitHub's SHA-256 digest, signs SHA-256(zip) with the
  DPAPI-protected ECDSA P-256 key made by New-ReleaseKey.ps1, writes "<zip>.sig" (header line + base64 of the raw
  64-byte r||s signature) and uploads it to the release (gh release upload --clobber).
  -VerifyOnly downloads the zip and its .sig and checks the signature with the public half of your key; nothing is
  uploaded. -NoUpload signs but keeps the .sig local (in -WorkDir).
.EXAMPLE
  .\scripts\Sign-Release.ps1 -Tag v0.9.0
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Tag,
    [string]$KeyPath = (Join-Path $env:USERPROFILE '.simd-showcase\release-signing.key'),
    [string]$Repo = '3nz0fred/simd-showcase',
    [string]$WorkDir,
    [switch]$VerifyOnly,
    [switch]$NoUpload
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
Add-Type -AssemblyName System.Core
if ($Tag -notmatch '^v\d+\.\d+\.\d+$') { throw 'Tag must look like v1.2.3 (nightly builds are not signed)' }
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'The GitHub CLI (gh) is required' }
if (-not $WorkDir) { $WorkDir = Join-Path ([IO.Path]::GetTempPath()) ('simd-sign-' + [guid]::NewGuid().ToString('N')) }
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

function ConvertFrom-Hex([string]$s) {
    $b = New-Object byte[] ($s.Length / 2)
    for ($i = 0; $i -lt $b.Length; $i++) { $b[$i] = [Convert]::ToByte($s.Substring(2 * $i, 2), 16) }
    return ,$b
}
function Get-KeyId([byte[]]$pub) {
    $h = [System.Security.Cryptography.SHA256]::Create().ComputeHash($pub)
    return (($h[0..7] | ForEach-Object { $_.ToString('x2') }) -join '')
}

if (-not (Test-Path -LiteralPath $KeyPath)) { throw "Private key not found: $KeyPath (run scripts\New-ReleaseKey.ps1)" }
$prot = [IO.File]::ReadAllBytes($KeyPath)
$priv = [System.Security.Cryptography.ProtectedData]::Unprotect($prot, [Text.Encoding]::UTF8.GetBytes('simd-showcase-release-key'), 'CurrentUser')
$cng = [System.Security.Cryptography.CngKey]::Import($priv, [System.Security.Cryptography.CngKeyBlobFormat]::EccPrivateBlob)
[Array]::Clear($priv, 0, $priv.Length)
$ecdsa = New-Object System.Security.Cryptography.ECDsaCng($cng)
$pub = $cng.Export([System.Security.Cryptography.CngKeyBlobFormat]::EccPublicBlob)
$kid = Get-KeyId $pub

Write-Host "Downloading $Tag from $Repo ..."
gh release download $Tag --repo $Repo --pattern '*-win64.zip' --dir $WorkDir --clobber
if ($LASTEXITCODE) { throw 'gh release download failed' }
$zip = Get-ChildItem -LiteralPath $WorkDir -Filter '*-win64.zip' | Select-Object -First 1
if (-not $zip) { throw 'No win64 zip found on the release' }

$json = (gh release view $Tag --repo $Repo --json assets) -join "`n"
if ($LASTEXITCODE) { throw 'gh release view failed' }
$digest = (($json | ConvertFrom-Json).assets | Where-Object { $_.name -eq $zip.Name } | Select-Object -First 1).digest
$actual = (Get-FileHash -LiteralPath $zip.FullName -Algorithm SHA256).Hash.ToLower()
if ("$digest".Trim() -ne "sha256:$actual") { throw "SHA-256 mismatch: release says '$digest', download is sha256:$actual. NOT signing." }
Write-Host "SHA-256 matches the release digest: $actual"
$hash = ConvertFrom-Hex $actual
$sigPath = Join-Path $WorkDir ($zip.Name + '.sig')

if ($VerifyOnly) {
    gh release download $Tag --repo $Repo --pattern ($zip.Name + '.sig') --dir $WorkDir --clobber
    if ($LASTEXITCODE -or -not (Test-Path -LiteralPath $sigPath)) { throw "Release $Tag has no signature asset" }
    $text = @((Get-Content -LiteralPath $sigPath -Raw) -split "`r?`n" | Where-Object { $_.Trim() })
    if ($text[0] -notmatch '^simd-showcase-signature v1 key=([0-9a-f]{16})$') { throw "Bad signature header: $($text[0])" }
    $fileKey = $Matches[1]
    $sig = [Convert]::FromBase64String($text[1].Trim())
    if ($sig.Length -ne 64) { throw "Signature is $($sig.Length) bytes, expected 64" }
    if ($fileKey -eq $kid -and $ecdsa.VerifyHash($hash, $sig)) { Write-Host "VALID signature (key $kid)"; exit 0 }
    Write-Host "INVALID signature (file key $fileKey, local key $kid)"; exit 1
}

# SignHash over the SHA-256 digest returns the raw IEEE P1363 r||s (64 bytes for P-256), which is what CNG expects.
$sig = $ecdsa.SignHash($hash)
if ($sig.Length -ne 64) { throw "Unexpected signature length $($sig.Length)" }
if (-not $ecdsa.VerifyHash($hash, $sig)) { throw 'Self-check of the new signature failed' }
$body = "simd-showcase-signature v1 key=$kid`n" + [Convert]::ToBase64String($sig) + "`n"
[IO.File]::WriteAllText($sigPath, $body, (New-Object Text.UTF8Encoding($false)))
Write-Host "Wrote $sigPath (key $kid)"

if ($NoUpload) { Write-Host 'Skipping upload (-NoUpload).'; exit 0 }
gh release upload $Tag $sigPath --repo $Repo --clobber
if ($LASTEXITCODE) { throw 'gh release upload failed' }
Write-Host "Uploaded $($zip.Name).sig to $Tag. Run again with -VerifyOnly to double-check."
