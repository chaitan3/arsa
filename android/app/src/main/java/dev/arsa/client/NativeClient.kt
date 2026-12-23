package dev.arsa.client

import android.view.Surface

interface NativeCallback {
    /** Called from a client-core thread; must block until the user answers. */
    fun requestPin(): String?

    /** Returns "decoderName\n<0|1 low-latency-feature>" for H.264. */
    fun selectAvcDecoder(): String?
}

object NativeClient {
    init {
        System.loadLibrary("arsa_android")
    }

    external fun nativeCreate(storageDir: String, clientName: String, callback: NativeCallback): Long
    external fun nativeDestroy(handle: Long)
    external fun nativeSetSurface(handle: Long, surface: Surface?)
    external fun nativeListApps(handle: Long, host: String, port: Int): String
    external fun nativeConnect(handle: Long, host: String, port: Int, settingsJson: String, app: String)
    external fun nativeStop(handle: Long)
    external fun nativeSetPaused(handle: Long, paused: Boolean)
    external fun nativeGetState(handle: Long): String
    external fun nativeKey(handle: Long, scanCode: Int, keyCode: Int, down: Boolean)
    external fun nativeTouch(handle: Long, action: Int, x: Float, y: Float, viewW: Int, viewH: Int)
    external fun nativeMouseAbs(handle: Long, x: Float, y: Float, viewW: Int, viewH: Int)
    external fun nativeMouseRel(handle: Long, dx: Float, dy: Float)
    external fun nativeButton(handle: Long, button: Int, down: Boolean)
    external fun nativeScroll(handle: Long, dy: Float)
    external fun nativeGamepadKey(handle: Long, deviceId: Int, keyCode: Int, down: Boolean)
    external fun nativeGamepadAxis(handle: Long, deviceId: Int, axis: Int, value: Float)
    external fun nativeReleaseInput(handle: Long)
    external fun nativeSetMuted(handle: Long, muted: Boolean)
}
