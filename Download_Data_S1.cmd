@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "S1_LAUNCHER=%~f0"
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$text = [IO.File]::ReadAllText($env:S1_LAUNCHER); $body = ($text -split '(?m)^# BEGIN POWERSHELL\r?$',2)[1]; if (!$body) {exit 1}; & ([scriptblock]::Create($body))"
set "result=%errorlevel%"
if /i not "%~1"=="--no-pause" pause
exit /b %result%

# BEGIN POWERSHELL
# Data S1 v1.0.2. The code below runs locally. Downloaded files are never executed.
$ErrorActionPreference = 'Stop'
$url = 'https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/download/v1.0.2/SData1_Review_Data_and_Code.zip'
$size = 297918477L
$zipHash = '1ec6604ec1ae53e500335f2a176d1f9d631a2b9304ef2899b2dab20cd475b2b8'
$listHash = '710e37baecc35122056829140db92be388fcde42f994aad0b69773926f1a0a2f'
$dir = Join-Path ([IO.Path]::GetDirectoryName($env:S1_LAUNCHER)) 'Data_S1_v1.0.2'
$zip = Join-Path $dir 'SData1_Review_Data_and_Code.zip'
$part = "$zip.part"
$dest = Join-Path $dir 'B-RF-LCF'
$curl = Join-Path $env:SystemRoot 'System32\curl.exe'

function Get-LocalSize([string]$File) {
    if ([IO.File]::Exists($File)) { return (Get-Item -LiteralPath $File -Force).Length }
    return 0L
}

function Get-DataArchive {
    if ([IO.File]::Exists($zip)) { return }
    if (!(Test-Path -LiteralPath $curl -PathType Leaf)) { throw 'Windows curl.exe is required. Use the direct ZIP link on the project page.' }
    # Use the current user's proxy when no command-line proxy was supplied.
    if (!$env:HTTPS_PROXY -and !$env:ALL_PROXY) {
        $systemProxy = [Net.WebRequest]::GetSystemWebProxy()
        if ($systemProxy -and !$systemProxy.IsBypassed([uri]$url)) {
            $env:HTTPS_PROXY = $systemProxy.GetProxy([uri]$url).AbsoluteUri
        }
    }
    for ($pass = 1; $pass -le 2; $pass++) {
        $stalls = 0
        $attempt = 0
        while (($offset = Get-LocalSize $part) -lt $size) {
            $attempt++
            Write-Host "[1/3] Attempt $attempt - starting at byte $offset of $size."
            $code = & $curl -q --fail --location --max-redirs 5 --proto '=https' --proto-redir '=https' --connect-timeout 25 --speed-time 60 --speed-limit 1024 --max-time 1800 --continue-at - --output $part --write-out '%{http_code}' --progress-bar $url
            $rc = $LASTEXITCODE
            $now = Get-LocalSize $part
            Write-Host "HTTP $code - curl exit $rc - $now bytes saved."
            if ($offset -gt 0 -and $now -gt $offset -and $code -ne '206') { throw 'The server did not confirm a partial response. Keep the ZIP and try the direct download.' }
            if ($now -ge $size) { break }
            if ($rc -eq 23) { throw 'Cannot write the file. Check disk space and folder permissions.' }
            if ($now -gt $offset) { $stalls = 0 } else { $stalls++ }
            if ($stalls -ge 12 -or $attempt -ge 80) {
                throw 'The connection is still unavailable. The partial download is saved. Run this file again later to resume.'
            }
            $wait = [int][Math]::Min(30.0, 2.0 * [Math]::Pow(2.0, [Math]::Min(4,$stalls)))
            Write-Host "Automatic retry in $wait seconds. Resuming from byte $now."
            Start-Sleep -Seconds $wait
        }
        if ((Get-LocalSize $part) -eq $size -and (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -eq $zipHash) {
            [IO.File]::Move($part, $zip)
            return
        }
        $bad = "$part.invalid-$([guid]::NewGuid().ToString('N'))"
        [IO.File]::Move($part,$bad)
        Write-Host "Incomplete or corrupt data saved separately at $bad"
        if ($pass -eq 2) { throw 'ZIP verification failed twice. Nothing was extracted.' }
        Write-Host 'Retrying the download from the beginning.'
    }
}

function Test-DataFiles([string]$Folder) {
    $manifest = Join-Path $Folder 'checksums.csv'
    if ((Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash -ne $listHash) { throw 'The file manifest does not match Data S1 v1.0.2.' }
    $rows = @(Import-Csv -LiteralPath $manifest -Encoding UTF8)
    if ($rows.Count -ne 624) { throw 'Unexpected file count in the manifest.' }
    foreach ($row in $rows) {
        $path = Join-Path $Folder $row.path
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $row.sha256) { throw "File verification failed: $($row.path)" }
    }
    Write-Host 'PASS - checksums.csv and all 624 listed files verified.'
}

function Start-DataDownload {
    Write-Host 'B-RF-LCF | Data S1 v1.0.2 | Windows download and verification'
    Write-Host "Destination: $dir"
    if ($dir.Length -gt 118) { throw 'Move this launcher to a shorter writable path and try again.' }
    [void][IO.Directory]::CreateDirectory($dir)
    $lockPath = Join-Path $dir 'download.lock'
    foreach ($item in @($dir,$zip,$part,$dest,$lockPath)) {
        if ((Test-Path -LiteralPath $item) -and ((Get-Item -LiteralPath $item -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw "Unsupported redirected path: $item" }
    }
    $lock = [IO.File]::Open($lockPath,'OpenOrCreate','ReadWrite','None')
    try {
        if ([IO.Directory]::Exists($dest)) {
            Write-Host 'Checking the existing folder. No files will be overwritten.'
            Test-DataFiles $dest
        } else {
            Get-DataArchive
            Write-Host '[2/3] Checking ZIP size and SHA-256...'
            $handle = [IO.File]::Open($zip,'Open','Read','Read')
            try {
                if ($handle.Length -ne $size -or (Get-FileHash -InputStream $handle -Algorithm SHA256).Hash -ne $zipHash) {
                    throw 'Existing ZIP failed verification. Move it aside and retry. Nothing was extracted.'
                }
                Write-Host "PASS - ZIP SHA-256: $zipHash"
                Write-Host '[3/3] Extracting Data S1 and verifying its contents...'
                Add-Type -AssemblyName System.IO.Compression.FileSystem
                $stage = Join-Path $dir ('unpack-' + [guid]::NewGuid().ToString('N').Substring(0,8))
                [IO.Compression.ZipFile]::ExtractToDirectory($zip,$stage)
                Test-DataFiles $stage
                [IO.Directory]::Move($stage,$dest)
            } finally { $handle.Dispose() }
        }
        Write-Host "Ready: $dest"
        Write-Host 'Open START_HERE.md in this folder. No software was installed and no models were run.'
    } finally { $lock.Dispose() }
}

try { Start-DataDownload; exit 0 } catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
