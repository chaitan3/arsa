# arsa Android client

Build a debug APK for `arm64-v8a`:

```bash
rustup target add aarch64-linux-android x86_64-linux-android
cd android
ANDROID_HOME="$HOME/.mozbuild/android-sdk-linux" \
ANDROID_NDK_HOME="$HOME/root-my-galaxy/android-ndk-r27d" \
JAVA_HOME=/usr/lib/jvm/java-27-openjdk \
./gradlew :app:assembleDebug --no-daemon
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

`app/build.gradle.kts` builds `crates/client-android` with Cargo and copies
`libarsa_android.so` into the APK. The Kotlin shell is deliberately small; all
network/auth/protocol/media/input logic is Rust in `crates/client-core` and
`crates/client-android`.

The setup screen follows the device orientation; landscape is forced only
while connecting/streaming. **Video scaling** is client-side only: `Stretch`
fills the screen, `Keep aspect ratio` fits and centers the stream with black
bars, and `Centered` displays the stream at its native 1:1 pixel size in the
center of the screen. The choice is stored in the app preferences. Frame pacing
defaults to Balanced/Auto (the lowest-latency option remains selectable); the
client keeps the latest video frame and returns the server credit when
MediaCodec accepts/consumes it (or when a stale frame is dropped), keeping the
server's flow-control window independent of the hardware decoder's 3-frame
output pipeline. Existing installs migrate the old saved pacing pref to Balanced.

For startup/decoder diagnostics, filter logcat to the Rust session logs:

```bash
adb logcat -s arsa-client
```

A healthy stream logs `[media] first H.264 access unit queued`, then
`[media] MediaCodec output format changed` and
`[media] first decoded frame released to surface`. `ExynosC2H264DecComponent`
should not report `output delay(18)` (that means the server sent an old H.264
SPS without bitstream restrictions; rebuild/restart the server). AAudio writes
returning a positive frame count are normal and no longer terminate the audio
loop.

## Branding

The launcher icon and Android TV banner are a gold hand-mirror mark over a
dark navy/teal background. Authoring SVGs live in the shared top-level
`branding/` directory; the adaptive icon vectors live in
`app/src/main/res/drawable/ic_launcher_{background,foreground}.xml`. After
editing the SVGs, regenerate the Android raster mipmaps/banner and the
embedded web icons (`crates/server/assets/`) with (requires `rsvg-convert`):

```bash
../branding/render.sh
```
