package dev.arsa.client

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.SharedPreferences
import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.view.Gravity
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import org.json.JSONObject
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class MainActivity : Activity(), NativeCallback {
    companion object {
        private val RES_LABELS = arrayOf("Server current", "360p", "480p", "720p", "1080p", "1440p", "4K")
        private val RES_SIZES = arrayOf(
            intArrayOf(0, 0),
            intArrayOf(640, 360),
            intArrayOf(854, 480),
            intArrayOf(1280, 720),
            intArrayOf(1920, 1080),
            intArrayOf(2560, 1440),
            intArrayOf(3840, 2160),
        )
        private val FPS_VALUES = intArrayOf(30, 60, 90, 120)
        private val PACING_LABELS = arrayOf("Lowest latency", "Balanced", "Cap FPS", "Smoothest")
        private val PACING_VALUES = arrayOf("latency", "balanced", "cap-fps", "smoothness")
        private val SCALE_LABELS = arrayOf("Stretch", "Keep aspect ratio", "Centered")
        private const val SCALE_STRETCH = 0
        private const val SCALE_KEEP_ASPECT = 1
        private const val SCALE_CENTERED = 2
    }

    private var handle: Long = 0
    private lateinit var prefs: SharedPreferences
    private lateinit var rootView: FrameLayout
    private lateinit var surfaceView: SurfaceView
    private lateinit var setupScroll: ScrollView
    private lateinit var streamBar: LinearLayout
    private lateinit var metricsView: TextView
    private lateinit var hostEdit: EditText
    private lateinit var portEdit: EditText
    private lateinit var statusText: TextView
    private lateinit var resSpinner: Spinner
    private lateinit var fpsSpinner: Spinner
    private lateinit var pacingSpinner: Spinner
    private lateinit var scaleSpinner: Spinner
    private lateinit var appSpinner: Spinner
    private lateinit var bitrateBar: SeekBar
    private lateinit var bitrateText: TextView
    private lateinit var audioCheck: CheckBox
    private lateinit var connectButton: Button
    private lateinit var refreshAppsButton: Button
    private lateinit var endButton: Button
    private lateinit var muteButton: Button
    private var surfaceReady = false
    private var muted = false
    private var lastStatus = "idle"
    private var bitrateUserSet = false
    private var streamWidth = 0
    private var streamHeight = 0
    private var appItems = mutableListOf("Desktop")
    private val handler = Handler(Looper.getMainLooper())

    private val poll = object : Runnable {
        override fun run() {
            if (handle != 0L) {
                val raw = NativeClient.nativeGetState(handle)
                updateFromState(raw)
            }
            handler.postDelayed(this, 250)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = getSharedPreferences("arsa_client", Context.MODE_PRIVATE)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val storage = File(filesDir, "arsa")
        val model = "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifEmpty { "android" }
        handle = NativeClient.nativeCreate(storage.absolutePath, model, this)
        buildUi()
        restorePrefs()
        applyImmersive()
        handler.post(poll)
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun buildUi() {
        val root = FrameLayout(this)
        root.setBackgroundColor(Color.BLACK)
        rootView = root

        surfaceView = SurfaceView(this)
        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                surfaceReady = true
                if (handle != 0L) NativeClient.nativeSetSurface(handle, holder.surface)
            }
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {}
            override fun surfaceDestroyed(holder: SurfaceHolder) {
                surfaceReady = false
                if (handle != 0L) NativeClient.nativeSetSurface(handle, null)
            }
        })
        surfaceView.setOnTouchListener { _, ev ->
            if (lastStatus != "connected" || handle == 0L) return@setOnTouchListener false
            val action = when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> 0
                MotionEvent.ACTION_MOVE -> 1
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> 2
                else -> return@setOnTouchListener true
            }
            NativeClient.nativeTouch(handle, action, ev.x, ev.y, surfaceView.width, surfaceView.height)
            true
        }
        root.addView(surfaceView, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT,
            Gravity.CENTER,
        ))
        root.addOnLayoutChangeListener { _, left, top, right, bottom, oldLeft, oldTop, oldRight, oldBottom ->
            if (right - left != oldRight - oldLeft || bottom - top != oldBottom - oldTop) {
                applyVideoLayout()
            }
        }

        setupScroll = ScrollView(this)
        setupScroll.setBackgroundColor(Color.argb(235, 12, 12, 14))
        val form = LinearLayout(this)
        form.orientation = LinearLayout.VERTICAL
        form.setPadding(dp(24), dp(18), dp(24), dp(18))

        val title = TextView(this)
        title.text = "Arsa"
        title.textSize = 28f
        title.setTextColor(Color.WHITE)
        form.addView(title)

        hostEdit = EditText(this)
        hostEdit.hint = "Server host / IP"
        hostEdit.setSingleLine(true)
        hostEdit.inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
        form.addView(labeled("Server", hostEdit))

        portEdit = EditText(this)
        portEdit.hint = "4791"
        portEdit.setSingleLine(true)
        portEdit.inputType = InputType.TYPE_CLASS_NUMBER
        form.addView(labeled("Port", portEdit))

        resSpinner = spinner(RES_LABELS)
        form.addView(labeled("Resolution", resSpinner))

        fpsSpinner = spinner(Array(FPS_VALUES.size) { FPS_VALUES[it].toString() })
        form.addView(labeled("Frame rate", fpsSpinner))

        bitrateText = TextView(this)
        bitrateText.setTextColor(Color.WHITE)
        bitrateBar = SeekBar(this)
        bitrateBar.max = 150
        bitrateBar.progress = 10
        bitrateBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser) bitrateUserSet = true
                bitrateText.text = "Bitrate: ${progress.coerceAtLeast(1)} Mbps"
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
        val bitrateBox = LinearLayout(this)
        bitrateBox.orientation = LinearLayout.VERTICAL
        bitrateBox.addView(bitrateText)
        bitrateBox.addView(bitrateBar)
        form.addView(labeled("Bitrate", bitrateBox))

        pacingSpinner = spinner(PACING_LABELS)
        form.addView(labeled("Frame pacing", pacingSpinner))

        scaleSpinner = spinner(SCALE_LABELS)
        scaleSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                applyVideoLayout()
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        form.addView(labeled("Video scaling", scaleSpinner))

        audioCheck = CheckBox(this)
        audioCheck.text = "Play audio"
        audioCheck.isChecked = true
        audioCheck.setTextColor(Color.WHITE)
        form.addView(audioCheck)

        val appRow = LinearLayout(this)
        appRow.orientation = LinearLayout.HORIZONTAL
        appSpinner = spinner(appItems)
        val appLp = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        appRow.addView(appSpinner, appLp)
        refreshAppsButton = Button(this)
        refreshAppsButton.text = "Apps"
        appRow.addView(refreshAppsButton)
        form.addView(labeled("Stream", appRow))

        val buttons = LinearLayout(this)
        buttons.orientation = LinearLayout.HORIZONTAL
        connectButton = Button(this)
        connectButton.text = "Connect"
        buttons.addView(connectButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        form.addView(buttons)

        statusText = TextView(this)
        statusText.setTextColor(Color.rgb(200, 200, 200))
        statusText.text = "Idle"
        statusText.setPadding(0, dp(8), 0, 0)
        form.addView(statusText)

        setupScroll.addView(form)
        root.addView(setupScroll, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT,
        ))

        streamBar = LinearLayout(this)
        streamBar.orientation = LinearLayout.HORIZONTAL
        endButton = Button(this)
        endButton.text = "End"
        muteButton = Button(this)
        muteButton.text = "Mute"
        streamBar.addView(endButton)
        streamBar.addView(muteButton)
        val barLp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.START,
        )
        barLp.setMargins(dp(8), dp(8), dp(8), dp(8))
        root.addView(streamBar, barLp)

        metricsView = TextView(this)
        metricsView.setTextColor(Color.rgb(210, 240, 210))
        metricsView.textSize = 11f
        metricsView.setBackgroundColor(Color.argb(150, 0, 0, 0))
        metricsView.setPadding(dp(8), dp(6), dp(8), dp(6))
        metricsView.typeface = android.graphics.Typeface.MONOSPACE
        val mLp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.START,
        )
        mLp.setMargins(dp(8), dp(64), dp(8), dp(8))
        root.addView(metricsView, mLp)

        setContentView(root)

        resSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (!bitrateUserSet) updateDefaultBitrate()
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        fpsSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (!bitrateUserSet) updateDefaultBitrate()
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        connectButton.setOnClickListener { connect() }
        refreshAppsButton.setOnClickListener { refreshApps() }
        endButton.setOnClickListener { endSession() }
        muteButton.setOnClickListener {
            muted = !muted
            muteButton.text = if (muted) "Unmute" else "Mute"
            if (handle != 0L) NativeClient.nativeSetMuted(handle, muted)
        }
        streamBar.visibility = View.GONE
        metricsView.visibility = View.GONE
        updateDefaultBitrate()
    }

    private fun spinner(items: Array<String>): Spinner {
        val s = Spinner(this)
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        s.adapter = adapter
        s.isFocusable = true
        return s
    }

    private fun spinner(items: List<String>): Spinner {
        val s = Spinner(this)
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        s.adapter = adapter
        s.isFocusable = true
        return s
    }

    private fun labeled(label: String, view: View): LinearLayout {
        val box = LinearLayout(this)
        box.orientation = LinearLayout.VERTICAL
        val tv = TextView(this)
        tv.text = label
        tv.setTextColor(Color.rgb(170, 190, 220))
        tv.textSize = 12f
        box.addView(tv)
        box.addView(view)
        val lp = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        )
        lp.topMargin = dp(4)
        box.layoutParams = lp
        return box
    }

    private fun updateDefaultBitrate() {
        if (!::bitrateBar.isInitialized) return
        val res = RES_SIZES.getOrElse(resSpinner.selectedItemPosition) { intArrayOf(1280, 720) }
        val fps = FPS_VALUES.getOrElse(fpsSpinner.selectedItemPosition) { 60 }
        val mbps = defaultBitrateMbps(res[0], res[1], fps)
        bitrateBar.progress = mbps.coerceIn(1, 150)
    }

    // Same Moonlight Android default bitrate table as client-core.
    private fun defaultBitrateMbps(width0: Int, height0: Int, fps: Int): Int {
        val width = if (width0 == 0) 1280 else width0
        val height = if (height0 == 0) 720 else height0
        val pixels = longArrayOf(640L * 360, 854L * 480, 1280L * 720, 1920L * 1080, 2560L * 1440, 3840L * 2160)
        val factors = doubleArrayOf(1.0, 2.0, 5.0, 10.0, 20.0, 40.0)
        val p = width.toLong() * height.toLong()
        var resFactor = factors[5]
        if (p <= pixels[0]) resFactor = factors[0]
        else if (p < pixels[5]) {
            for (i in 1 until pixels.size) {
                if (p <= pixels[i]) {
                    val t = (p - pixels[i - 1]).toDouble() / (pixels[i] - pixels[i - 1]).toDouble()
                    resFactor = factors[i - 1] + t * (factors[i] - factors[i - 1])
                    break
                }
            }
        }
        val fpsF = fps.toDouble().coerceAtLeast(1.0)
        val frameFactor = if (fpsF <= 60.0) fpsF / 30.0 else Math.sqrt(fpsF / 60.0) * 60.0 / 30.0
        return Math.round(resFactor * frameFactor).toInt().coerceAtLeast(1)
    }

    private fun restorePrefs() {
        hostEdit.setText(prefs.getString("host", ""))
        portEdit.setText(prefs.getString("port", "4791"))
        resSpinner.setSelection(prefs.getInt("res", 3).coerceIn(0, RES_LABELS.size - 1))
        fpsSpinner.setSelection(prefs.getInt("fps", 1).coerceIn(0, FPS_VALUES.size - 1))
        pacingSpinner.setSelection(prefs.getInt("pacing", 0).coerceIn(0, PACING_LABELS.size - 1))
        scaleSpinner.setSelection(prefs.getInt("scale", SCALE_KEEP_ASPECT).coerceIn(0, SCALE_LABELS.size - 1))
        bitrateBar.progress = prefs.getInt("bitrate", 10).coerceIn(1, 150)
        bitrateUserSet = prefs.getBoolean("bitrate_user", false)
        audioCheck.isChecked = prefs.getBoolean("audio", true)
    }

    private fun savePrefs() {
        prefs.edit()
            .putString("host", hostEdit.text.toString().trim())
            .putString("port", portEdit.text.toString().trim())
            .putInt("res", resSpinner.selectedItemPosition)
            .putInt("fps", fpsSpinner.selectedItemPosition)
            .putInt("pacing", pacingSpinner.selectedItemPosition)
            .putInt("scale", scaleSpinner.selectedItemPosition)
            .putInt("bitrate", bitrateBar.progress.coerceAtLeast(1))
            .putBoolean("bitrate_user", bitrateUserSet)
            .putBoolean("audio", audioCheck.isChecked)
            .apply()
    }

    private fun connect() {
        val host = hostEdit.text.toString().trim()
        if (host.isEmpty()) {
            statusText.text = "Enter a server host"
            return
        }
        if (!surfaceReady) {
            statusText.text = "Display surface is not ready yet — try again"
            return
        }
        val port = portEdit.text.toString().trim().toIntOrNull() ?: 4791
        val res = RES_SIZES.getOrElse(resSpinner.selectedItemPosition) { intArrayOf(1280, 720) }
        val fps = FPS_VALUES.getOrElse(fpsSpinner.selectedItemPosition) { 60 }
        val pacing = PACING_VALUES.getOrElse(pacingSpinner.selectedItemPosition) { "latency" }
        val bitrate = bitrateBar.progress.coerceAtLeast(1) * 1000
        val settings = JSONObject()
            .put("width", res[0])
            .put("height", res[1])
            .put("refreshMhz", 0)
            .put("fps", fps)
            .put("bitrateKbps", bitrate)
            .put("framePacing", pacing)
            .put("codecPref", 3) // H.264
            .put("audio", audioCheck.isChecked)
            .toString()
        val app = appSpinner.selectedItem?.toString() ?: "Desktop"
        savePrefs()
        statusText.text = "Connecting to $host:$port…"
        if (handle != 0L) NativeClient.nativeSetSurface(handle, surfaceView.holder.surface)
        NativeClient.nativeConnect(handle, host, port, settings, if (app == "Desktop") "" else app)
        lastStatus = "connecting"
        updateModeUi()
    }

    private fun refreshApps() {
        val host = hostEdit.text.toString().trim()
        if (host.isEmpty()) {
            statusText.text = "Enter a server host first"
            return
        }
        val port = portEdit.text.toString().trim().toIntOrNull() ?: 4791
        if (handle == 0L) return
        refreshAppsButton.isEnabled = false
        statusText.text = "Contacting server for apps…"
        Thread {
            val raw = NativeClient.nativeListApps(handle, host, port)
            runOnUiThread {
                refreshAppsButton.isEnabled = true
                try {
                    val obj = JSONObject(raw)
                    if (obj.optBoolean("ok")) {
                        val arr = obj.optJSONArray("apps")
                        val items = mutableListOf("Desktop")
                        if (arr != null) for (i in 0 until arr.length()) items.add(arr.getString(i))
                        appItems = items
                        val current = appSpinner.selectedItem?.toString() ?: "Desktop"
                        val spinner = spinner(items)
                        appSpinner.adapter = spinner.adapter
                        val idx = items.indexOf(current)
                        if (idx >= 0) appSpinner.setSelection(idx)
                        statusText.text = "Loaded ${items.size - 1} app(s)"
                    } else {
                        statusText.text = "Apps: ${obj.optString("error", "unavailable")}"
                    }
                } catch (e: Exception) {
                    statusText.text = "Apps: $raw"
                }
            }
        }.start()
    }

    private fun endSession() {
        if (handle != 0L) NativeClient.nativeStop(handle)
        lastStatus = "idle"
        updateModeUi()
    }

    override fun requestPin(): String? {
        if (isFinishing || isDestroyed) return null
        val latch = CountDownLatch(1)
        val value = AtomicReference<String?>(null)
        runOnUiThread {
            if (isFinishing || isDestroyed) {
                latch.countDown()
                return@runOnUiThread
            }
            val edit = EditText(this)
            edit.inputType = InputType.TYPE_CLASS_NUMBER
            edit.hint = "6-digit PIN"
            val dialog = AlertDialog.Builder(this)
                .setTitle("Pair with server")
                .setMessage("Enter the PIN printed by arsa-server")
                .setView(edit)
                .setPositiveButton("Pair") { _, _ ->
                    value.set(edit.text.toString().trim())
                    latch.countDown()
                }
                .setNegativeButton("Cancel") { _, _ ->
                    latch.countDown()
                }
                .setOnCancelListener { latch.countDown() }
                .create()
            dialog.show()
        }
        latch.await(5, TimeUnit.MINUTES)
        return value.get()
    }

    private fun updateFromState(raw: String) {
        try {
            val o = JSONObject(raw)
            val status = o.optString("status", "idle")
            val message = o.optString("message", "")
            statusText.text = message.ifEmpty { status }
            if (status != lastStatus) {
                val wasActive = lastStatus == "connected" || lastStatus == "connecting" || lastStatus == "pairing"
                lastStatus = status
                updateModeUi()
                if ((status == "ended" || status == "error") && wasActive) {
                    statusText.text = message.ifEmpty { if (status == "ended") "Session ended" else "Connection failed" }
                }
            }
            if (status == "connected") {
                val w = o.optInt("width")
                val h = o.optInt("height")
                if (w > 0 && h > 0) {
                    streamWidth = w
                    streamHeight = h
                }
                applyVideoLayout()
                val sb = StringBuilder()
                sb.append("${o.optInt("width")}x${o.optInt("height")}  H.264\n")
                sb.append("target ${o.optInt("fps")} fps / ${o.optInt("bitrateKbps") / 1000} Mbps\n")
                sb.append("pacing ${o.optString("framePacing")}\n")
                sb.append("decoded ${o.optLong("framesDecoded")}  recv ${o.optLong("framesReceived")}  drop ${o.optLong("framesDropped")}\n")
                sb.append(String.format("decode %.1f ms  fps %.1f\n", o.optDouble("decodeMs", 0.0), o.optDouble("decodeFps", 0.0)))
                sb.append("rx ${o.optLong("bytesReceived") / 1024} KiB")
                metricsView.text = sb.toString()
            }
        } catch (_: Exception) {
        }
    }

    private fun updateModeUi() {
        val connected = lastStatus == "connected"
        val streamActive = connected || lastStatus == "connecting" || lastStatus == "pairing"
        // The setup screen follows the device orientation; only an active
        // connection/stream forces landscape.
        val orientation = if (streamActive) {
            ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
        } else {
            ActivityInfo.SCREEN_ORIENTATION_SENSOR
        }
        if (requestedOrientation != orientation) requestedOrientation = orientation
        setupScroll.visibility = if (connected) View.GONE else View.VISIBLE
        streamBar.visibility = if (connected) View.VISIBLE else View.GONE
        metricsView.visibility = if (connected) View.VISIBLE else View.GONE
        if (!connected) {
            streamWidth = 0
            streamHeight = 0
        }
        applyVideoLayout()
        if (connected) {
            hideKeyboard()
            applyImmersive()
        }
    }

    private fun applyVideoLayout() {
        if (!::surfaceView.isInitialized || !::rootView.isInitialized) return
        val params = surfaceView.layoutParams as? FrameLayout.LayoutParams ?: return
        var targetWidth = FrameLayout.LayoutParams.MATCH_PARENT
        var targetHeight = FrameLayout.LayoutParams.MATCH_PARENT
        val mode = if (::scaleSpinner.isInitialized) scaleSpinner.selectedItemPosition else SCALE_KEEP_ASPECT
        val rw = rootView.width
        val rh = rootView.height
        if (lastStatus == "connected" && streamWidth > 0 && streamHeight > 0 && rw > 0 && rh > 0) {
            when (mode) {
                SCALE_KEEP_ASPECT -> {
                    val scale = minOf(rw.toDouble() / streamWidth, rh.toDouble() / streamHeight)
                    targetWidth = Math.round(streamWidth * scale).toInt().coerceIn(1, rw)
                    targetHeight = Math.round(streamHeight * scale).toInt().coerceIn(1, rh)
                }
                SCALE_CENTERED -> {
                    targetWidth = streamWidth
                    targetHeight = streamHeight
                }
                SCALE_STRETCH -> {}
            }
        }
        if (params.width != targetWidth || params.height != targetHeight || params.gravity != Gravity.CENTER) {
            params.width = targetWidth
            params.height = targetHeight
            params.gravity = Gravity.CENTER
            surfaceView.layoutParams = params
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        applyVideoLayout()
        if (lastStatus == "connected") applyImmersive()
    }

    private fun hideKeyboard() {
        try {
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
            imm.hideSoftInputFromWindow(hostEdit.windowToken, 0)
        } catch (_: Exception) {
        }
    }

    private fun applyImmersive() {
        @Suppress("DEPRECATION")
        window.decorView.systemUiVisibility = (
            View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_FULLSCREEN
                or View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
            )
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) applyImmersive()
    }

    override fun onPause() {
        super.onPause()
        if (handle != 0L) NativeClient.nativeReleaseInput(handle)
    }

    override fun onStop() {
        super.onStop()
        if (!isChangingConfigurations && lastStatus == "connected" && handle != 0L) {
            // Streaming is foreground-oriented; release the server session when
            // the Activity goes away instead of keeping the capture running.
            endSession()
        }
    }

    override fun onDestroy() {
        handler.removeCallbacks(poll)
        if (handle != 0L) {
            NativeClient.nativeReleaseInput(handle)
            NativeClient.nativeStop(handle)
            NativeClient.nativeSetSurface(handle, null)
            NativeClient.nativeDestroy(handle)
            handle = 0
        }
        super.onDestroy()
    }

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        if (event.keyCode == KeyEvent.KEYCODE_BACK) {
            if (lastStatus == "connected") {
                if (event.action == KeyEvent.ACTION_UP) endSession()
                return true
            }
            return super.dispatchKeyEvent(event)
        }
        if (handle != 0L && lastStatus == "connected") {
            val down = event.action == KeyEvent.ACTION_DOWN
            val source = event.source
            val gamepad = (source and InputDevice.SOURCE_GAMEPAD) != 0 ||
                (source and InputDevice.SOURCE_JOYSTICK) != 0
            if (gamepad && ((event.keyCode in 19..22) || (event.keyCode in 96..110))) {
                NativeClient.nativeGamepadKey(handle, event.deviceId, event.keyCode, down)
            } else {
                NativeClient.nativeKey(handle, event.scanCode, event.keyCode, down)
            }
            return true
        }
        return super.dispatchKeyEvent(event)
    }

    override fun dispatchGenericMotionEvent(event: MotionEvent): Boolean {
        if (handle == 0L || lastStatus != "connected") return super.dispatchGenericMotionEvent(event)
        val source = event.source
        val gamepad = (source and InputDevice.SOURCE_GAMEPAD) != 0 ||
            (source and InputDevice.SOURCE_JOYSTICK) != 0
        if (gamepad && event.action == MotionEvent.ACTION_MOVE) {
            val axes = intArrayOf(
                MotionEvent.AXIS_X,
                MotionEvent.AXIS_Y,
                MotionEvent.AXIS_RX,
                MotionEvent.AXIS_RY,
                MotionEvent.AXIS_Z,
                MotionEvent.AXIS_RZ,
                MotionEvent.AXIS_HAT_X,
                MotionEvent.AXIS_HAT_Y,
                MotionEvent.AXIS_BRAKE,
                MotionEvent.AXIS_GAS,
            )
            for (axis in axes) {
                val value = event.getAxisValue(axis)
                if (value != 0f || axis == MotionEvent.AXIS_X || axis == MotionEvent.AXIS_Y ||
                    axis == MotionEvent.AXIS_RX || axis == MotionEvent.AXIS_RY ||
                    axis == MotionEvent.AXIS_HAT_X || axis == MotionEvent.AXIS_HAT_Y
                ) {
                    NativeClient.nativeGamepadAxis(handle, event.deviceId, axis, value)
                }
            }
            return true
        }
        val mouse = (source and InputDevice.SOURCE_MOUSE) != 0 ||
            (source and InputDevice.SOURCE_TRACKBALL) != 0
        if (mouse) {
            when (event.actionMasked) {
                MotionEvent.ACTION_HOVER_MOVE -> {
                    NativeClient.nativeMouseAbs(handle, event.x, event.y, surfaceView.width, surfaceView.height)
                    return true
                }
                MotionEvent.ACTION_SCROLL -> {
                    NativeClient.nativeScroll(handle, event.getAxisValue(MotionEvent.AXIS_VSCROLL))
                    return true
                }
                MotionEvent.ACTION_BUTTON_PRESS -> {
                    NativeClient.nativeButton(handle, event.actionButton, true)
                    return true
                }
                MotionEvent.ACTION_BUTTON_RELEASE -> {
                    NativeClient.nativeButton(handle, event.actionButton, false)
                    return true
                }
            }
        }
        return super.dispatchGenericMotionEvent(event)
    }
}
