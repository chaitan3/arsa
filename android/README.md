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
