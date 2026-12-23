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
`crates/client-android`. The setup UI uses Material 3 components (Material
Components for Android): Material cards, outlined text fields, exposed
dropdowns, slider/switch controls, inline pacing/scaling descriptions, field
validation, a connection progress indicator, and a Material pairing PIN
dialog. The Connection card leads with Connect (disabled until a server
address is entered, and focused on launch when a saved server is available),
with port defaulting to 4791; App comes before Stream. The Stream card includes
a persisted **Show metrics overlay** switch (default on). The card column is
centered and width-capped on tablets/TV, handles system-bar/cutout/IME insets
edge-to-edge, and keeps the connected stream view immersive with no on-stream
controls; the viewport and letterbox bars are black, and the setup screen
covers the last video frame with an opaque black background when a stream ends.

Stream lifecycle: Home, Recents, app switching, and transient activity pauses
pause the stream without disconnecting using the same explicit control-message
mechanism as the web client. The client sends `Message::Pause(true)` on the
control channel, closes its decoder/AAudio and returns any in-flight frame
credits immediately; the server stops sending video, pauses its audio sender
(which discards queued audio), and keeps handling credits/pings/hangups.
Returning to Arsa sends `Pause(false)`, rebinds the new `SurfaceView` surface,
recreates the H.264 decoder from the next IDR, and resumes without reconnecting.
Turning the screen off, Back/predictive back, activity destruction, and
server/connection/decoder failures end the session and return to the black
setup screen. Connection attempts are cancelled when backgrounded or when the
screen turns off.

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

The H.264 decoder is selected the same way Moonlight Android does: the
Java-side `CodecProbe` enumerates `MediaCodecList`, skips software/alias
entries, and prefers a hardware decoder advertising Android 11+'s
`FEATURE_LowLatency` (on Exynos this is commonly `c2.exynos.h264.decoder`,
which advertises the feature, rather than requiring the vendor-key path).
Configuration mirrors Moonlight's low-latency fallback chain: `low-latency=1`,
then `vdec-lowlatency`, realtime priority (`priority=0`;
`operating-rate=Short.MAX_VALUE` for Qualcomm), and vendor keys such as Exynos
`vendor.rtc-ext-dec-low-latency.enable`. While waiting for the next input
frame, the decode loop polls MediaCodec output every 4 ms so decoded buffers
are released promptly.

A healthy stream logs `[media] selected H.264 decoder ...`,
`[media] first H.264 access unit queued`, then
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
