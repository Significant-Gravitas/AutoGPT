# Installs the AutoGPT Local PC executor (`autogpt-shim`) on Windows:
#
#     irm '<your AutoGPT address>/local-pc/install.ps1' | iex
#
# Nothing has to be installed first. The script keeps a pinned copy of uv
# (https://docs.astral.sh/uv/) in a folder of its own, checks the download
# against the SHA-256 below, and has it install the executor on a Python
# that uv downloads. A uv or a Python you already have is left alone. Run
# the command again to update.
#
# Computer use needs more packages. This includes them:
#
#     $env:AUTOGPT_SHIM_INSTALL_COMPUTER_USE = '1'; irm '<address>/local-pc/install.ps1' | iex
#
# An update keeps them. The variable set to 0 leaves them out again.
# $env:AUTOGPT_SHIM_INSTALL_SPEC installs another build of the executor: the
# package's name, then " @ " and where the build comes from.
#
# install.sh beside this file does the same on macOS and Linux. The two pin
# the same uv, the same checksums and the same executor, which
# local_executor/tests/test_install_scripts.py checks.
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

    # What this deployment installs. A release changes this line, and the
    # moment under it: the packages the executor needs are taken as the package
    # index had them then, so that what is installed is what was tried with
    # this pin.
    $CompanionSpec = 'autogpt-local-executor @ https://github.com/Significant-Gravitas/AutoGPT/archive/bc661985c58cbadf785fd07fb0936550d0f0942d.zip#subdirectory=local_executor'
    $CompanionPackagesAsOf = '2026-11-29T00:00:00Z'
    $CompanionPython = '3.12'

    $UvVersion = '0.13.10'
    # Each archive of that release, from its sha256.sum.
    $UvSha256Sums = @(
        'e419bf07533bdbf48795fc793601c834dd79db57a8c49ce8e25cfe3a8639958d  uv-aarch64-apple-darwin.tar.gz'
        '153e03197588204c04fc4c81cc4bafbfa4280222a385e4ee36a87aeec0ae63b4  uv-x86_64-apple-darwin.tar.gz'
        '14590f644805a6234ffe071154340669e38137f38e60aa9629690119704107d2  uv-aarch64-unknown-linux-gnu.tar.gz'
        'bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c  uv-x86_64-unknown-linux-gnu.tar.gz'
        '68174084fe40b6300361c5b2038066120dc62c92920c22a0f31f6fc74b066b57  uv-aarch64-unknown-linux-musl.tar.gz'
        '5597970380083a340b7983af05a84824b4db1c62b7059c796935b7fd6dc95fd2  uv-x86_64-unknown-linux-musl.tar.gz'
        'f223bcd3fa010174ffeeb885cc1d5334bb81388640c65baa5b8b42b47017337e  uv-aarch64-pc-windows-msvc.zip'
        '297b3881fe1adfb922becc2c1613202abb41dc83ea5ff43d472aa087ca1f8683  uv-x86_64-pc-windows-msvc.zip'
    )
    $UvReleases = 'https://github.com/astral-sh/uv/releases/download'

    $Companion = 'autogpt-local-executor'
    $ManualInstall = 'https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#install-alpha'
    $Failed = 'AutoGPT Local PC install failed:'

    function Invoke-Quietly {
        # Runs a program and returns the lines it wrote, error output included,
        # without showing them. $LASTEXITCODE is the program's afterwards.
        param([string]$Program, [string[]]$Arguments)
        $lines = & $Program @Arguments 2>&1 | ForEach-Object { "$_" }
        return , @($lines)
    }

    function Test-Uv {
        if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) {
            return $false
        }
        try {
            $reported = Invoke-Quietly $uv @('--version')
        }
        catch {
            return $false
        }
        return ($LASTEXITCODE -eq 0) -and ("$reported" -split ' ')[1] -eq $UvVersion
    }

    function Get-PinnedSha256 {
        param([string]$Archive)
        foreach ($line in $UvSha256Sums) {
            $sum, $name = $line -split '\s+', 2
            if ($name -eq $Archive) {
                return $sum
            }
        }
        return ''
    }

    function Get-Uv {
        $archive = "uv-$target.zip"
        $url = "$UvReleases/$UvVersion/$archive"
        $download = Join-Path $work $archive
        $expected = Get-PinnedSha256 $archive
        Write-Host "Downloading uv $UvVersion ($target)..."
        try {
            if ($PSVersionTable.PSVersion.Major -lt 6) {
                # Windows PowerShell can default to a TLS that GitHub refuses.
                [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            }
            Invoke-WebRequest -Uri $url -OutFile $download -UseBasicParsing -ErrorAction Stop
        }
        catch {
            throw "$Failed could not download $url ($($_.Exception.Message)). Check that this computer can reach github.com, then run the command again."
        }
        $actual = ''
        try {
            $actual = (Get-FileHash -LiteralPath $download -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        }
        catch {
            throw "$Failed could not read the download to check it ($($_.Exception.Message)). Run the command again."
        }
        if (-not $expected -or $actual -ne $expected) {
            throw "$Failed the uv download does not match its pinned checksum (expected $expected, got $actual), so nothing was installed. Run the command again, and if it fails the same way, tell whoever runs your AutoGPT."
        }
        $unpacked = Join-Path $work 'uv'
        try {
            Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction Stop
            [IO.Compression.ZipFile]::ExtractToDirectory($download, $unpacked)
        }
        catch {
            throw "$Failed could not unpack uv in $work ($($_.Exception.Message)). Check that the disk is not full, then run the command again."
        }
        if (Test-Uv) {
            # Another run put its copy in place while this one was downloading:
            # that one is used, and this one goes with the working folder.
            return
        }
        try {
            # File by file, over what is there. A uv another run is executing
            # is never removed: Windows refuses to replace it, and then that
            # one is used.
            New-Item -ItemType Directory -Force -Path $uvDir -ErrorAction Stop | Out-Null
            Get-ChildItem -LiteralPath $unpacked -Force |
                Move-Item -Destination $uvDir -Force -ErrorAction Stop
        }
        catch {
            if (-not (Test-Uv)) {
                throw "$Failed could not put uv into $uvRoot ($($_.Exception.Message)). Check its permissions and that the disk is not full, then run the command again."
            }
        }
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

    if ($PSVersionTable.PSVersion.Major -ge 6 -and -not $IsWindows) {
        throw "$Failed this is the installer for Windows. On macOS or Linux, run the curl command from AutoGPT's Local PC setup instead."
    }

    $computerUse = 'keep'
    $setting = "$env:AUTOGPT_SHIM_INSTALL_COMPUTER_USE".Trim().ToLowerInvariant()
    if (@('1', 'true', 'yes', 'on') -contains $setting) {
        $computerUse = 'yes'
    }
    elseif (@('0', 'false', 'no', 'off') -contains $setting) {
        $computerUse = 'no'
    }
    elseif ($setting) {
        throw "$Failed AUTOGPT_SHIM_INSTALL_COMPUTER_USE is `"$env:AUTOGPT_SHIM_INSTALL_COMPUTER_USE`", which says neither yes nor no. Set it to 1 or 0 and run the command again."
    }

    $spec = $CompanionSpec
    if ($env:AUTOGPT_SHIM_INSTALL_SPEC) {
        $spec = $env:AUTOGPT_SHIM_INSTALL_SPEC
    }
    $named = '^' + [regex]::Escape($Companion)
    # No release is on PyPI yet, so a bare name there could be anyone's package: relax this when one is.
    if (-not ($spec -cmatch ($named + '(?:\[(?<extras>[A-Za-z0-9._,-]+)\])? @ .'))) {
        throw "$Failed AUTOGPT_SHIM_INSTALL_SPEC is `"$spec`", but it has to be the package's name, then `" @ `" and where the package comes from, as in `"$Companion @ <address or folder>`". Correct it and run the command again."
    }
    $specExtras = "$($Matches['extras'])"

    $cpu = $env:PROCESSOR_ARCHITEW6432
    if (-not $cpu) {
        $cpu = $env:PROCESSOR_ARCHITECTURE
    }
    if ($cpu -eq 'AMD64') {
        $target = 'x86_64-pc-windows-msvc'
    }
    elseif ($cpu -eq 'ARM64') {
        $target = 'aarch64-pc-windows-msvc'
    }
    else {
        throw "$Failed this installer has no build for Windows on $cpu. Install the Local PC executor with pipx instead: $ManualInstall"
    }

    $localAppData = $env:LOCALAPPDATA
    if (-not $localAppData) {
        $localAppData = [Environment]::GetFolderPath('LocalApplicationData')
    }
    if (-not $localAppData) {
        throw "$Failed LOCALAPPDATA is not set, so there is no folder to install into. Open a new PowerShell window and run the command again."
    }
    $base = Join-Path $localAppData $Companion
    $uvRoot = Join-Path $base 'uv'
    $uvDir = Join-Path $uvRoot $UvVersion
    $uv = Join-Path $uvDir 'uv.exe'
    $work = Join-Path $base ('.install.' + [IO.Path]::GetRandomFileName())

    try {
        New-Item -ItemType Directory -Force -Path $uvRoot -ErrorAction Stop | Out-Null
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

    # A cache of this run's own, removed with the working folder: uv's shared
    # one would keep everything downloaded here. And without a setting of the
    # person's own uv, beside which uv refuses --managed-python. The variables
    # are this window's, so they get their earlier values back.
    $cacheBefore = $env:UV_CACHE_DIR
    $preferenceBefore = $env:UV_PYTHON_PREFERENCE
    $env:UV_CACHE_DIR = Join-Path $work 'cache'
    $env:UV_PYTHON_PREFERENCE = $null
    try {
        if (-not (Test-Uv)) {
            Get-Uv
            if (-not (Test-Uv)) {
                Remove-Item -LiteralPath $uvDir -Recurse -Force -ErrorAction SilentlyContinue
                throw "$Failed the uv that was downloaded does not run on this computer. Install the Local PC executor with pipx instead: $ManualInstall"
            }
        }
        Get-ChildItem -LiteralPath $uvRoot -Force |
            Where-Object { $_.FullName -ne $uvDir } |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

        $listed = Invoke-Quietly $uv @('tool', 'list', '--show-extras')
        $hadCompanion = [bool]($listed -match ($named + ' '))
        if ($computerUse -eq 'keep') {
            $computerUse = 'no'
            if ($listed -match ($named + ' .*\[extras:.*computer-use')) {
                $computerUse = 'yes'
                Write-Host 'Keeping computer use, which this install already has.'
            }
        }
        $requirement = $spec
        if ($computerUse -eq 'yes' -and ($specExtras -split ',') -cnotcontains 'computer-use') {
            $rest = $spec.Substring($Companion.Length)
            if ($specExtras) {
                $requirement = $Companion + '[computer-use,' + $rest.Substring(1)
            }
            else {
                $requirement = $Companion + '[computer-use]' + $rest
            }
        }

        $binDir = "$(& $uv tool dir --bin)".Trim()
        if ($LASTEXITCODE -ne 0 -or -not $binDir) {
            throw "$Failed uv could not say where it installs commands; its own message is above. Run the command again, or install with pipx instead: $ManualInstall"
        }
        # For this window, and so that uv has no advice to give about PATH.
        $onPathBefore = ($env:Path -split ';' | ForEach-Object { $_.TrimEnd('\') }) -contains $binDir.TrimEnd('\')
        if (-not $onPathBefore) {
            $env:Path = "$binDir;$env:Path"
        }

        Write-Host 'Installing the Local PC executor. This downloads it, its packages and a Python for it, and can take a few minutes.'
        # Copied out of the cache, which goes with the working folder, and
        # resolved as uv does by default. The person's own uv may be set to
        # link into its cache, which would leave an install of dangling links,
        # or to take pre-releases, which the executor's packages have not been
        # run with.
        & $uv tool install --python $CompanionPython --managed-python --force --reinstall --link-mode copy --resolution highest --prerelease if-necessary-or-explicit --exclude-newer $CompanionPackagesAsOf $requirement
        if ($LASTEXITCODE -ne 0) {
            throw "$Failed uv could not install the Local PC executor, and its own message above says why. If it says a file is in use, stop the executor first. If that is something you can put right, run the command again; otherwise install with pipx instead: $ManualInstall"
        }

        $shim = Join-Path $binDir 'autogpt-shim.exe'
        $version = ''
        $starts = $false
        try {
            $version = "$(Invoke-Quietly $shim @('--version'))".Trim()
            $starts = ($LASTEXITCODE -eq 0) -and [bool]$version
        }
        catch {
            $version = $_.Exception.Message
        }
        if (-not $starts) {
            throw "$Failed the Local PC executor was installed but does not start: `"$shim --version`" said `"$version`". Run the command again, or install with pipx instead: $ManualInstall"
        }

        # New windows read PATH from the registry, which uv updates.
        $reason = "$(Invoke-Quietly $uv @('tool', 'update-shell'))".Trim()
        $registered = $false
        foreach ($scope in 'User', 'Machine') {
            $entries = "$([Environment]::GetEnvironmentVariable('Path', $scope))" -split ';' | ForEach-Object { $_.TrimEnd('\') }
            if ($entries -contains $binDir.TrimEnd('\')) {
                $registered = $true
            }
        }

        Write-Host ''
        Write-Host "Installed ${version}:"
        Write-Host "  $shim"
        if ($computerUse -eq 'yes') {
            Write-Host 'It includes the packages computer use needs.'
        }
        if ($hadCompanion) {
            Write-Host 'If the executor is running, restart it to use this install.'
        }
        Write-Host ''
        $found = Get-Command autogpt-shim -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found -and (Split-Path -Parent $found.Source).TrimEnd('\') -ne $binDir.TrimEnd('\')) {
            Write-Host "Another autogpt-shim comes first on your PATH: $($found.Source). Remove that one, or the commands AutoGPT shows will run it and not this install."
        }
        elseif (-not $registered) {
            Write-Host "autogpt-shim works in this window, but $binDir could not be added to your PATH for new ones. Add it under 'Edit environment variables for your account' in Windows Settings."
            Write-Host "(uv's reason: $reason)"
        }
        elseif ($onPathBefore) {
            Write-Host 'autogpt-shim is on your PATH, so no new window is needed.'
        }
        else {
            Write-Host "autogpt-shim works in this window now: $binDir was added to your PATH. Other terminal windows that are already open have to be reopened to find it."
        }
        Write-Host 'Next, go back to AutoGPT and run the sign-in command it shows.'
    }
    finally {
        $env:UV_CACHE_DIR = $cacheBefore
        $env:UV_PYTHON_PREFERENCE = $preferenceBefore
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}
