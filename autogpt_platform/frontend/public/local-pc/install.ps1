# Installs the AutoGPT Local PC executor (`autogpt-shim`) on Windows:
#
#     irm -MaximumRedirection 0 '<your AutoGPT address>/local-pc/install.ps1' | iex
#
# Nothing has to be installed first, not even a Python. The script downloads
# one release of the executor for this computer: a folder that holds the
# program, a Python of its own and cua-driver for computer use. It checks
# the download against the SHA-256 below and runs it once before it changes
# anything. The executor goes into one folder,
# %LOCALAPPDATA%\autogpt-local-executor\autogpt-shim\, which is put on your
# PATH. Run the command again to update: the new build is unpacked beside
# that folder and takes its place in one step. Windows refuses that step
# while the executor is running, so stop it first.
#
# $env:AUTOGPT_SHIM_INSTALL_ARCHIVE installs a build that is not released,
# in place of the pinned download: the path of an archive that
# local_executor/scripts/build_standalone.py made for this computer.
#
# install.sh beside this file does the same on macOS and Linux. The two pin
# the same release, which local_executor/tests/test_install_scripts.py
# checks.
#
# This runs inside the PowerShell window it was pasted into, which shapes it:
# - It never calls `exit`, which would close that window. A failure is thrown.
# - Everything is inside one script block, so no variable or function of its
#   own is left behind. What it does leave is the PATH of this window, so
#   that `autogpt-shim` works at once.
# - It unpacks the archive with .NET. Expand-Archive is a script module, and
#   under the Restricted execution policy (the default on Windows 10 and 11)
#   PowerShell 7 refuses to load it; Windows PowerShell 5.1 loads it.
# - It checks each program's exit code itself, and stops at a cmdlet's failure
#   with -ErrorAction Stop where one can happen.

& {
    # Set here, so that the preferences of the window this runs in don't apply.
    $ErrorActionPreference = 'Continue'
    $ProgressPreference = 'SilentlyContinue'

    # The release this deployment installs: its version, where its downloads
    # are, and its SHA256SUMS. local_executor/scripts/pin_install_release.py
    # writes these lines, the same in install.sh. While no version is named
    # here there is nothing to install.
    $ShimVersion = ''
    $ShimReleases = 'https://github.com/Significant-Gravitas/AutoGPT/releases/download'
    $ShimSha256Sums = @(
    )

    $Companion = 'autogpt-local-executor'
    $ManualInstall = 'https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#with-pipx'
    $Failed = 'AutoGPT Local PC install failed:'
    # Where a build keeps computer use's driver (DRIVER_FOLDER in
    # local_executor/scripts/build_standalone.py). An install without it is
    # damaged, and is put in place again.
    $Driver = '_internal\cua_driver\bin\cua-driver.exe'
    # A file this script adds to the install's folder: the line of SHA256SUMS
    # for the archive the folder was unpacked from.
    $InstalledFrom = 'installed-from.txt'

    function Invoke-Quietly {
        # Runs a program and returns the lines it wrote, error output included,
        # without showing them. $LASTEXITCODE is the program's afterwards.
        param([string]$Program, [string[]]$Arguments)
        $lines = & $Program @Arguments 2>&1 | ForEach-Object { "$_" }
        return , @($lines)
    }

    function Get-Answer {
        # What `autogpt-shim --version` says when $Program is asked, and
        # whether it started at all.
        param([string]$Program)
        $said = ''
        $started = $false
        try {
            $said = "$(Invoke-Quietly $Program @('--version'))".Trim()
            $started = ($LASTEXITCODE -eq 0) -and [bool]$said
        }
        catch {
            $said = $_.Exception.Message
        }
        return @{ Said = $said; Started = $started }
    }

    function Get-PinnedSha256 {
        param([string]$Archive)
        foreach ($line in $ShimSha256Sums) {
            $sum, $name = $line -split '\s+', 2
            if ($name -eq $Archive) {
                return $sum
            }
        }
        return ''
    }

    function Test-InUse {
        # Whether a run may still be at work in the working folder $Folder.
        # Each run's folder names the process that made it. A folder whose
        # process is still there is in use, however old it is, and one whose
        # process has gone is not. One that names no process, from a run
        # killed before it could, counts as in use for an hour.
        param([IO.DirectoryInfo]$Folder)
        $owner = 0
        $record = "$(Get-Content -LiteralPath (Join-Path $Folder.FullName 'pid') -TotalCount 1 -ErrorAction SilentlyContinue)"
        if ($record -match '^[1-9][0-9]{0,9}$' -and [int]::TryParse($record, [ref]$owner)) {
            return [bool](Get-Process -Id $owner -ErrorAction SilentlyContinue)
        }
        return $Folder.LastWriteTimeUtc -ge [DateTime]::UtcNow.AddHours(-1)
    }

    function Move-Folder {
        # Renames a folder, which Windows does in one step or not at all, and
        # returns nothing, or why it could not. A virus scanner that has a
        # file open for a moment is waited out. A program running from the
        # folder is not: Windows refuses for as long as it runs.
        param([string]$From, [string]$To)
        $reason = ''
        foreach ($wait in 0, 300, 700, 1500) {
            Start-Sleep -Milliseconds $wait
            try {
                [IO.Directory]::Move($From, $To)
                return ''
            }
            catch {
                $problem = $_.Exception
                if ($problem.InnerException) {
                    $problem = $problem.InnerException
                }
                $reason = $problem.Message
            }
        }
        return $reason
    }

    function Add-ToAccountPath {
        # Puts $Folder first in the account's Path in the registry, which new
        # windows read. Returns 'listed' when it was there already, 'added',
        # or why it could not be added. The value keeps its kind
        # (REG_EXPAND_SZ or REG_SZ) and its text as the registry holds it,
        # with each %NAME% in it: [Environment]::SetEnvironmentVariable would
        # write the expanded text back, as REG_SZ.
        param([string]$Folder)
        try {
            $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
            try {
                $kind = [Microsoft.Win32.RegistryValueKind]::ExpandString
                $text = ''
                if ($key.GetValueNames() -contains 'Path') {
                    $kind = $key.GetValueKind('Path')
                    $text = "$($key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames))"
                }
                if ($kind -ne [Microsoft.Win32.RegistryValueKind]::ExpandString -and $kind -ne [Microsoft.Win32.RegistryValueKind]::String) {
                    return "the account's Path in the registry is a value of kind $kind, which is not text"
                }
                foreach ($entry in ($text -split ';')) {
                    if ($entry -and [Environment]::ExpandEnvironmentVariables($entry).TrimEnd('\') -eq $Folder.TrimEnd('\')) {
                        return 'listed'
                    }
                }
                # Ahead of what is there, which stays character for character.
                $with = $Folder
                if ($text) {
                    $with = "$Folder;$text"
                }
                $key.SetValue('Path', $with, $kind)
            }
            finally {
                $key.Close()
            }
            # Windows tells running programs that the environment changed
            # whenever a variable of the account is set this way, also one
            # that is not there to remove. Explorer then starts new windows
            # with the new Path.
            [Environment]::SetEnvironmentVariable('AUTOGPT_SHIM_INSTALL_PATH_CHANGED', $null, 'User')
            return 'added'
        }
        catch {
            return $_.Exception.Message
        }
    }

    if ($PSVersionTable.PSVersion.Major -ge 6 -and -not $IsWindows) {
        throw "$Failed this is the installer for Windows. On macOS or Linux, run the curl command from AutoGPT's Local PC setup instead."
    }

    $cpu = $env:PROCESSOR_ARCHITEW6432
    if (-not $cpu) {
        $cpu = $env:PROCESSOR_ARCHITECTURE
    }
    if ($cpu -ne 'AMD64') {
        throw "$Failed this installer has no build for Windows on $cpu. Install the Local PC executor with pipx instead: $ManualInstall"
    }
    $target = 'windows-x86_64'

    # What to install: its archive's name, its version and its SHA-256.
    $localArchive = ''
    if ($env:AUTOGPT_SHIM_INSTALL_ARCHIVE) {
        try {
            # As a path from the folder this window is in, which .NET's own
            # idea of the current folder is not.
            $localArchive = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:AUTOGPT_SHIM_INSTALL_ARCHIVE)
        }
        catch {
            $localArchive = ''
        }
        if (-not $localArchive -or -not [IO.File]::Exists($localArchive)) {
            throw "$Failed AUTOGPT_SHIM_INSTALL_ARCHIVE is `"$env:AUTOGPT_SHIM_INSTALL_ARCHIVE`", which is not a file on this computer. Set it to the path of an archive that build_standalone.py made, or remove it, and run the command again."
        }
        $archive = [IO.Path]::GetFileName($localArchive)
        if (-not ($archive -cmatch ('^autogpt-shim-(?<version>[A-Za-z0-9.+]+)-' + [regex]::Escape($target) + '\.zip$'))) {
            throw "$Failed AUTOGPT_SHIM_INSTALL_ARCHIVE names `"$archive`", but a build for this computer is named autogpt-shim-<version>-$target.zip. Give it that build, or remove it, and run the command again."
        }
        $version = $Matches['version']
        try {
            $sha = (Get-FileHash -LiteralPath $localArchive -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        }
        catch {
            throw "$Failed could not read $localArchive ($($_.Exception.Message)). Check the file and run the command again."
        }
    }
    else {
        if (-not $ShimVersion) {
            throw "$Failed this AutoGPT has no release of the Local PC executor to install yet. Tell whoever runs your AutoGPT."
        }
        $version = $ShimVersion
        $archive = "autogpt-shim-$version-$target.zip"
        $sha = Get-PinnedSha256 $archive
        if (-not $sha) {
            throw "$Failed this AutoGPT's install script pins no checksum for $archive, so nothing was installed. Tell whoever runs your AutoGPT."
        }
    }
    $from = "$sha  $archive"

    $localAppData = $env:LOCALAPPDATA
    if (-not $localAppData) {
        $localAppData = [Environment]::GetFolderPath('LocalApplicationData')
    }
    if (-not $localAppData) {
        throw "$Failed LOCALAPPDATA is not set, so there is no folder to install into. Open a new PowerShell window and run the command again."
    }
    $base = Join-Path $localAppData $Companion
    # One folder, whatever the build: the scheduled task and the account's
    # Path name the program in it.
    $installed = Join-Path $base 'autogpt-shim'
    $shim = Join-Path $installed 'autogpt-shim.exe'
    $work = Join-Path $base ('.install.' + [IO.Path]::GetRandomFileName())

    try {
        New-Item -ItemType Directory -Force -Path $base -ErrorAction Stop | Out-Null
        # What runs that were killed left behind.
        Get-ChildItem -LiteralPath $base -Force -Directory -Filter '.install.*' |
            Where-Object { -not (Test-InUse $_) } |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
        # Whose folder this is, for the runs that come after. $PID is the
        # PowerShell window this runs in, which outlives the install. This run
        # removes its own folder when it ends, so that only matters to a folder
        # it could not remove: that one stays until the window is closed.
        Set-Content -LiteralPath (Join-Path $work 'pid') -Value $PID -ErrorAction Stop
    }
    catch {
        throw "$Failed could not create a working folder in $base ($($_.Exception.Message)). Check its permissions and that the disk is not full, then run the command again."
    }

    try {
        $hadInstall = Test-Path -LiteralPath $installed
        # In place already: unpacked from this same archive, with its driver
        # still there, and it starts. $now is what the install says of
        # itself, from its place.
        $inPlace = $false
        $now = $null
        if ($hadInstall -and (Test-Path -LiteralPath (Join-Path $installed $Driver) -PathType Leaf)) {
            $recorded = "$(Get-Content -LiteralPath (Join-Path $installed $InstalledFrom) -TotalCount 1 -ErrorAction SilentlyContinue)"
            if ($recorded -ceq $from) {
                $now = Get-Answer $shim
                $inPlace = $now.Started
            }
        }

        if (-not $inPlace) {
            if ($localArchive) {
                $packed = $localArchive
                Write-Host "Installing the build in $localArchive..."
            }
            else {
                $packed = Join-Path $work $archive
                $url = "$ShimReleases/local-executor-v$version/$archive"
                Write-Host "Downloading the Local PC executor $version ($target)..."
                try {
                    if ($PSVersionTable.PSVersion.Major -lt 6) {
                        # Windows PowerShell can default to a TLS that GitHub refuses.
                        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
                    }
                    Invoke-WebRequest -Uri $url -OutFile $packed -UseBasicParsing -ErrorAction Stop
                }
                catch {
                    throw "$Failed could not download $url ($($_.Exception.Message)). Check that this computer can reach github.com, then run the command again."
                }
                $actual = ''
                try {
                    $actual = (Get-FileHash -LiteralPath $packed -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
                }
                catch {
                    throw "$Failed could not read the download to check it ($($_.Exception.Message)). Run the command again."
                }
                if ($actual -ne $sha) {
                    throw "$Failed the download does not match its pinned checksum (expected $sha, got $actual), so it was removed and nothing was installed. Run the command again, and if it fails the same way, tell whoever runs your AutoGPT."
                }
            }

            # Unpacked beside the install, and so on the same disk.
            $unpacked = Join-Path $work 'new'
            try {
                Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction Stop
                [IO.Compression.ZipFile]::ExtractToDirectory($packed, $unpacked)
            }
            catch {
                throw "$Failed could not unpack $archive in $work ($($_.Exception.Message)). Check that the disk is not full, then run the command again."
            }
            $fresh = Join-Path $unpacked 'autogpt-shim'
            foreach ($part in 'autogpt-shim.exe', $Driver) {
                if (-not (Test-Path -LiteralPath (Join-Path $fresh $part) -PathType Leaf)) {
                    throw "$Failed $archive does not hold the Local PC executor as this installer knows it (no autogpt-shim\$part inside), so nothing was installed. Tell whoever runs your AutoGPT."
                }
            }
            # Before anything already installed is touched.
            $tried = Get-Answer (Join-Path $fresh 'autogpt-shim.exe')
            if (-not $tried.Started) {
                throw "$Failed the Local PC executor in $archive does not start on this computer (`"autogpt-shim --version`" said `"$($tried.Said)`"), so nothing was installed and nothing that was here has changed. Install it with pipx instead: $ManualInstall"
            }
            try {
                Set-Content -LiteralPath (Join-Path $fresh $InstalledFrom) -Value $from -Encoding Ascii -ErrorAction Stop
            }
            catch {
                throw "$Failed could not write to $work ($($_.Exception.Message)). Check that the disk is not full, then run the command again."
            }

            # The install that is there goes out in one step and the new one
            # comes in in one step: no folder ever holds files of two builds.
            $old = Join-Path $work 'old'
            if ($hadInstall) {
                $reason = Move-Folder $installed $old
                if ($reason) {
                    throw "$Failed the install in $installed could not be replaced, and nothing has changed ($reason). Windows refuses this while a program is running from that folder: stop the executor (Ctrl+C in the window it runs in, and if a scheduled task starts it, schtasks /End /TN `"\AutoGPT\Shim`"), then run the command again."
                }
            }
            $problem = ''
            $advice = "Check the folder's permissions and that the disk is not full, then run the command again."
            $reason = Move-Folder $fresh $installed
            if ($reason) {
                $problem = "could not put the Local PC executor into $installed ($reason)"
            }
            else {
                # A build that is in place and does not start from there is
                # one that could not be put in place. It comes out again, so
                # that the install that was there can go back.
                $now = Get-Answer $shim
                if (-not $now.Started) {
                    $problem = "the Local PC executor was put into $installed and does not start from there (`"autogpt-shim --version`" said `"$($now.Said)`"), so it was taken out again"
                    $advice = "Run the command again, or install with pipx instead: $ManualInstall"
                    $reason = Move-Folder $installed (Join-Path $work 'rejected')
                    if ($reason) {
                        $state = 'That build is what is in place now'
                        if ($hadInstall) {
                            $state = 'That build is what is in place now, and the install that was there is not'
                        }
                        throw "$Failed the Local PC executor was put into $installed and does not start from there (`"autogpt-shim --version`" said `"$($now.Said)`"), and it could not be taken out again ($reason). $state. $advice"
                    }
                }
            }
            if ($problem) {
                $state = 'Nothing was installed'
                if ($hadInstall) {
                    $state = 'The install that was there is back in place'
                    if (Move-Folder $old $installed) {
                        $state = 'The install that was there could not be put back either, so none is in place now'
                    }
                }
                throw "$Failed $problem. $state. $advice"
            }
        }

        # For this window, and in the registry for new ones.
        $onPathBefore = ($env:Path -split ';' | ForEach-Object { $_.TrimEnd('\') }) -contains $installed.TrimEnd('\')
        if (-not $onPathBefore) {
            $env:Path = "$installed;$env:Path"
        }
        $registered = Add-ToAccountPath $installed

        Write-Host ''
        if ($inPlace) {
            Write-Host "$($now.Said) is already installed:"
        }
        else {
            Write-Host "Installed $($now.Said):"
        }
        Write-Host "  $shim"
        if ($localArchive) {
            Write-Host "It is the build in $localArchive (SHA-256 $sha)."
        }
        if ($hadInstall -and -not $inPlace) {
            Write-Host 'If the executor is running, restart it to use this install.'
        }
        Write-Host ''
        $found = Get-Command autogpt-shim -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found -and (Split-Path -Parent $found.Source).TrimEnd('\') -ne $installed.TrimEnd('\')) {
            Write-Host "Another autogpt-shim comes first on your PATH: $($found.Source). Remove that one, or the commands AutoGPT shows will run it and not this install."
        }
        elseif (@('listed', 'added') -notcontains $registered) {
            Write-Host "autogpt-shim works in this window, but $installed could not be added to your PATH for new ones ($registered). Add it under 'Edit environment variables for your account' in Windows Settings."
        }
        elseif ($onPathBefore) {
            Write-Host 'autogpt-shim is on your PATH, so no new window is needed.'
        }
        else {
            Write-Host "autogpt-shim works in this window now: $installed was added to your PATH. Other terminal windows that are already open have to be reopened to find it."
        }
        Write-Host 'Next, go back to AutoGPT and run the sign-in command it shows.'
    }
    finally {
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}
