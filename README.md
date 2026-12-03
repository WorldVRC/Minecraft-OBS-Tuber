# Minecraft Skin Avatar (OBS plugin)

A 3D Minecraft skin avatar source for OBS. Lip-syncs to any OBS audio source, with blink and eye type settings.

## Get the plugin (no compiler needed)

1. Create a new empty repository on GitHub and upload everything in this folder to it
   (or run `git init`, commit, and push).
2. Open the repository's Actions tab. The "Build Windows plugin" workflow runs on every push.
   You can also start it by hand with "Run workflow".
3. When it finishes (about 5 to 10 minutes), open the run and download the artifact
   `skin-avatar-windows-x64`. Unzip it, then unzip the zip inside it.

## Install

Close OBS. Copy the `obs-plugins` and `data` folders from the zip into your OBS folder
(usually `C:\Program Files\obs-studio`) and merge when asked. Or, without admin rights, put the DLL at:

    %ProgramData%\obs-studio\plugins\skin-avatar\bin\64bit\skin-avatar.dll

## Use

In OBS, click + under Sources and choose "Minecraft Skin Avatar (3D)". Pick your skin PNG and your mic
under Audio source. Hotkeys for Blink and Next eye type are in Settings > Hotkeys.

## Build locally instead

    cmake --preset windows-x64
    cmake --build --preset windows-x64 --config RelWithDebInfo

Needs Visual Studio 2022 with the C++ workload and CMake 3.28 or newer.
