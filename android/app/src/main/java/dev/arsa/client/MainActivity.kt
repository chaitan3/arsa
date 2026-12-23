package dev.arsa.client

import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.SharedPreferences
import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.ArrayAdapter
import android.widget.FrameLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.CircularProgressIndicator
import com.google.android.material.slider.Slider
import com.google.android.material.textfield.MaterialAutoCompleteTextView
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import org.json.JSONObject
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class MainActivity : AppCompatActivity(), NativeCallback {
    companion object {
        private val RES_LABELS = arrayOf("Current display", "360p", "480p", "720p", "1080p", "1440p", "4K")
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
        private val PACING_DESCRIPTIONS = arrayOf(
            "Present-paced with a minimal queue. Best on fast links.",
            "Adaptive queue to stay smooth without building latency.",
            "Limit capture to the target FPS while pacing the link.",
            "Buffer further ahead for the smoothest motion; adds latency.",
        )
        private val SCALE_LABELS = arrayOf("Stretch", "Keep aspect ratio", "Centered")
        private val SCALE_DESCRIPTIONS = arrayOf(
            "Fill the screen; may distort the aspect ratio.",
            "Fit the stream with black bars when needed.",
            "Show 1:1 pixels, centered on screen.",
        )
        private const val SCALE_STRETCH = 0
        private const val SCALE_KEEP_ASPECT = 1
        private const val SCALE_CENTERED = 2
    }

    private var handle: Long = 0
    private lateinit var prefs: SharedPreferences
    private lateinit var rootView: FrameLayout
    private lateinit var surfaceView: SurfaceView
    private lateinit var setupScroll: ScrollView
    private lateinit var setupContent: android.widget.LinearLayout
    private lateinit var metricsView: TextView
    private lateinit var hostLayout: TextInputLayout
    private lateinit var portLayout: TextInputLayout
    private lateinit var hostEdit: TextInputEditText
    private lateinit var portEdit: TextInputEditText
    private lateinit var statusText: TextView
    private lateinit var statusProgress: CircularProgressIndicator
    private lateinit var resDropdown: MaterialAutoCompleteTextView
    private lateinit var fpsDropdown: MaterialAutoCompleteTextView
    private lateinit var pacingLayout: TextInputLayout
    private lateinit var pacingDropdown: MaterialAutoCompleteTextView
    private lateinit var scaleLayout: TextInputLayout
    private lateinit var scaleDropdown: MaterialAutoCompleteTextView
    private lateinit var appLayout: TextInputLayout
    private lateinit var appDropdown: MaterialAutoCompleteTextView
    private lateinit var bitrateSlider: Slider
    private lateinit var bitrateText: TextView
    private lateinit var audioSwitch: MaterialSwitch
    private lateinit var metricsSwitch: MaterialSwitch
    private lateinit var connectButton: MaterialButton
    private lateinit var refreshAppsButton: MaterialButton
    private var surfaceReady = false
    private var lastStatus = "idle"
    private var lastMessage = ""
    private var bitrateUserSet = false
    private var streamWidth = 0
    private var streamHeight = 0
    private var resIndex = 3
    private var fpsIndex = 1
    private var pacingIndex = 1
    private var scaleIndex = SCALE_KEEP_ASPECT
    private var showMetrics = true
    private var refreshingApps = false
    private var activityResumed = false
    private var pausedByLifecycle = false
    private var screenOff = false
    private var screenOffReceiver: BroadcastReceiver? = null
    private var pairingDialog: AlertDialog? = null
    private var normalStatusColor = 0
    private var errorStatusColor = 0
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
        WindowCompat.setDecorFitsSystemWindows(window, false)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val attrs = window.attributes
            attrs.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            window.attributes = attrs
        }
        val storage = File(filesDir, "arsa")
        val model = "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifEmpty { "android" }
        handle = NativeClient.nativeCreate(storage.absolutePath, model, this)
        buildUi()
        restorePrefs()
        registerScreenOffReceiver()
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (lastStatus == "connected") {
                    endSession()
                } else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })
        updateConnectState()
        focusConnectIfReady()
        applySystemUi()
        updateStatusUi()
        handler.post(poll)
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun buildUi() {
        setContentView(R.layout.activity_main)

        rootView = findViewById(R.id.root)
        surfaceView = findViewById(R.id.videoSurface)
        setupScroll = findViewById(R.id.setupScroll)
        setupContent = findViewById(R.id.setupContent)
        metricsView = findViewById(R.id.metricsView)
        hostLayout = findViewById(R.id.hostLayout)
        portLayout = findViewById(R.id.portLayout)
        hostEdit = findViewById(R.id.hostEdit)
        portEdit = findViewById(R.id.portEdit)
        statusText = findViewById(R.id.statusText)
        statusProgress = findViewById(R.id.statusProgress)
        resDropdown = findViewById(R.id.resDropdown)
        fpsDropdown = findViewById(R.id.fpsDropdown)
        pacingLayout = findViewById(R.id.pacingLayout)
        pacingDropdown = findViewById(R.id.pacingDropdown)
        scaleLayout = findViewById(R.id.scaleLayout)
        scaleDropdown = findViewById(R.id.scaleDropdown)
        appLayout = findViewById(R.id.appLayout)
        appDropdown = findViewById(R.id.appDropdown)
        bitrateSlider = findViewById(R.id.bitrateSlider)
        bitrateText = findViewById(R.id.bitrateText)
        audioSwitch = findViewById(R.id.audioSwitch)
        metricsSwitch = findViewById(R.id.metricsSwitch)
        connectButton = findViewById(R.id.connectButton)
        refreshAppsButton = findViewById(R.id.refreshAppsButton)

        normalStatusColor = statusText.currentTextColor
        errorStatusColor = getColor(R.color.arsa_error)

        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                surfaceReady = true
                if (handle != 0L) NativeClient.nativeSetSurface(handle, holder.surface)
                maybeResumeStream()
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
        rootView.addOnLayoutChangeListener { _, left, top, right, bottom, oldLeft, oldTop, oldRight, oldBottom ->
            if (right - left != oldRight - oldLeft || bottom - top != oldBottom - oldTop) {
                applyVideoLayout()
            }
        }

        setupDropdown(resDropdown, RES_LABELS) { position ->
            resIndex = position
            if (!bitrateUserSet) updateDefaultBitrate()
        }
        setupDropdown(fpsDropdown, Array(FPS_VALUES.size) { "${FPS_VALUES[it]} fps" }) { position ->
            fpsIndex = position
            if (!bitrateUserSet) updateDefaultBitrate()
        }
        setupDropdown(pacingDropdown, PACING_LABELS) { position ->
            pacingIndex = position
            updatePacingHelper()
        }
        setupDropdown(scaleDropdown, SCALE_LABELS) { position ->
            scaleIndex = position
            updateScaleHelper()
            applyVideoLayout()
        }
        updateAppAdapter("Desktop")

        bitrateSlider.addOnChangeListener { _, value, fromUser ->
            if (fromUser) bitrateUserSet = true
            updateBitrateLabel(value.toInt())
        }
        updateBitrateLabel(10)

        hostEdit.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) {
                if (hostLayout.error != null) hostLayout.error = null
                clearValidationStatus("Enter a server host")
                clearValidationStatus("Enter a server host first")
                updateConnectState()
            }
        })
        portEdit.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) {
                if (portLayout.error != null) portLayout.error = null
                clearValidationStatus("Enter a valid port (1–65535)")
            }
        })

        connectButton.setOnClickListener { connect() }
        refreshAppsButton.setOnClickListener { refreshApps() }
        metricsSwitch.setOnCheckedChangeListener { _, checked ->
            showMetrics = checked
            prefs.edit().putBoolean("show_metrics", checked).apply()
            updateMetricsVisibility()
        }
        metricsView.visibility = View.GONE
        setupInsets()
    }

    private fun setupDropdown(
        view: MaterialAutoCompleteTextView,
        items: Array<String>,
        onSelected: (Int) -> Unit,
    ) {
        view.threshold = 0
        ContextCompat.getDrawable(this, R.drawable.bg_dropdown_menu)?.let { background ->
            view.setDropDownBackgroundDrawable(background.mutate())
        }
        view.setAdapter(ArrayAdapter(this, R.layout.item_dropdown, items.toList()))
        view.setOnItemClickListener { _, _, position, _ ->
            if (position in items.indices) onSelected(position)
        }
    }

    private fun updateAppAdapter(selected: String) {
        val adapter = ArrayAdapter(this, R.layout.item_dropdown, appItems)
        appDropdown.setAdapter(adapter)
        val choice = if (selected in appItems) selected else "Desktop"
        appDropdown.setText(choice, false)
    }

    private fun updatePacingHelper() {
        pacingLayout.helperText = PACING_DESCRIPTIONS.getOrElse(pacingIndex) { PACING_DESCRIPTIONS[1] }
    }

    private fun updateScaleHelper() {
        scaleLayout.helperText = SCALE_DESCRIPTIONS.getOrElse(scaleIndex) { SCALE_DESCRIPTIONS[SCALE_KEEP_ASPECT] }
    }

    private fun updateBitrateLabel(mbps: Int) {
        bitrateText.text = "$mbps Mbps"
    }

    private fun updateDefaultBitrate() {
        if (!::bitrateSlider.isInitialized) return
        val res = RES_SIZES.getOrElse(resIndex) { intArrayOf(1280, 720) }
        val fps = FPS_VALUES.getOrElse(fpsIndex) { 60 }
        val mbps = defaultBitrateMbps(res[0], res[1], fps).coerceIn(1, 150)
        bitrateSlider.value = mbps.toFloat()
        updateBitrateLabel(mbps)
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
        val savedPort = prefs.getString("port", "4791")?.trim().orEmpty()
        portEdit.setText(savedPort.ifEmpty { "4791" })
        resIndex = prefs.getInt("res", 3).coerceIn(0, RES_LABELS.size - 1)
        fpsIndex = prefs.getInt("fps", 1).coerceIn(0, FPS_VALUES.size - 1)
        pacingIndex = prefs.getInt("pacing_v2", 1).coerceIn(0, PACING_LABELS.size - 1)
        scaleIndex = prefs.getInt("scale", SCALE_KEEP_ASPECT).coerceIn(0, SCALE_LABELS.size - 1)
        resDropdown.setText(RES_LABELS[resIndex], false)
        fpsDropdown.setText("${FPS_VALUES[fpsIndex]} fps", false)
        pacingDropdown.setText(PACING_LABELS[pacingIndex], false)
        scaleDropdown.setText(SCALE_LABELS[scaleIndex], false)
        updatePacingHelper()
        updateScaleHelper()
        val savedBitrate = prefs.getInt("bitrate", 10).coerceIn(1, 150)
        bitrateSlider.value = savedBitrate.toFloat()
        updateBitrateLabel(savedBitrate)
        bitrateUserSet = prefs.getBoolean("bitrate_user", false)
        if (!bitrateUserSet) updateDefaultBitrate()
        audioSwitch.isChecked = prefs.getBoolean("audio", true)
        showMetrics = prefs.getBoolean("show_metrics", true)
        metricsSwitch.isChecked = showMetrics
    }

    private fun savePrefs() {
        prefs.edit()
            .putString("host", hostEdit.text?.toString()?.trim().orEmpty())
            .putString("port", portEdit.text?.toString()?.trim().orEmpty().ifEmpty { "4791" })
            .putInt("res", resIndex)
            .putInt("fps", fpsIndex)
            .putInt("pacing_v2", pacingIndex)
            .putInt("scale", scaleIndex)
            .putInt("bitrate", bitrateSlider.value.toInt().coerceIn(1, 150))
            .putBoolean("bitrate_user", bitrateUserSet)
            .putBoolean("audio", audioSwitch.isChecked)
            .putBoolean("show_metrics", showMetrics)
            .apply()
    }

    private fun parsePort(): Int? {
        val text = portEdit.text?.toString()?.trim().orEmpty()
        if (text.isEmpty()) return 4791
        val port = text.toIntOrNull() ?: return null
        return if (port in 1..65535) port else null
    }

    private fun connect() {
        val host = hostEdit.text?.toString()?.trim().orEmpty()
        if (host.isEmpty()) {
            hostLayout.error = "Enter a server address"
            hostEdit.requestFocus()
            showStatus("Enter a server host", error = true)
            return
        }
        hostLayout.error = null
        val port = parsePort()
        if (port == null) {
            portLayout.error = "Use 1–65535"
            portEdit.requestFocus()
            showStatus("Enter a valid port (1–65535)", error = true)
            return
        }
        portLayout.error = null
        if (!surfaceReady) {
            showStatus("Display surface is not ready yet — try again", error = true)
            return
        }
        val res = RES_SIZES.getOrElse(resIndex) { intArrayOf(1280, 720) }
        val fps = FPS_VALUES.getOrElse(fpsIndex) { 60 }
        val pacing = PACING_VALUES.getOrElse(pacingIndex) { "balanced" }
        val bitrate = bitrateSlider.value.toInt().coerceAtLeast(1) * 1000
        val settings = JSONObject()
            .put("width", res[0])
            .put("height", res[1])
            .put("refreshMhz", 0)
            .put("fps", fps)
            .put("bitrateKbps", bitrate)
            .put("framePacing", pacing)
            .put("codecPref", 3) // H.264
            .put("audio", audioSwitch.isChecked)
            .toString()
        val app = appDropdown.text?.toString()?.takeIf { it.isNotBlank() } ?: "Desktop"
        savePrefs()
        val message = "Connecting to $host:$port"
        lastStatus = "connecting"
        lastMessage = message
        showStatus(message)
        if (handle != 0L) NativeClient.nativeSetSurface(handle, surfaceView.holder.surface)
        NativeClient.nativeConnect(handle, host, port, settings, if (app == "Desktop") "" else app)
        updateModeUi()
        updateStatusUi()
    }

    private fun refreshApps() {
        val host = hostEdit.text?.toString()?.trim().orEmpty()
        if (host.isEmpty()) {
            hostLayout.error = "Enter a server address"
            hostEdit.requestFocus()
            showStatus("Enter a server host first", error = true)
            return
        }
        hostLayout.error = null
        val port = parsePort()
        if (port == null) {
            portLayout.error = "Use 1–65535"
            portEdit.requestFocus()
            showStatus("Enter a valid port (1–65535)", error = true)
            return
        }
        portLayout.error = null
        if (handle == 0L || refreshingApps) return
        refreshingApps = true
        refreshAppsButton.isEnabled = false
        appLayout.helperText = "Contacting server…"
        Thread {
            val raw = NativeClient.nativeListApps(handle, host, port)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                refreshingApps = false
                refreshAppsButton.isEnabled = true
                try {
                    val obj = JSONObject(raw)
                    if (obj.optBoolean("ok")) {
                        val arr = obj.optJSONArray("apps")
                        val items = mutableListOf("Desktop")
                        if (arr != null) for (i in 0 until arr.length()) items.add(arr.getString(i))
                        val current = appDropdown.text?.toString() ?: "Desktop"
                        appItems = items
                        updateAppAdapter(current)
                        appLayout.helperText = if (items.size > 1) {
                            "Loaded ${items.size - 1} app(s)."
                        } else {
                            "No additional apps advertised by the server."
                        }
                    } else {
                        appLayout.helperText = "Could not load apps: ${obj.optString("error", "unavailable")}"
                    }
                } catch (e: Exception) {
                    appLayout.helperText = "Could not load apps: $raw"
                }
            }
        }.start()
    }

    private fun endSession() {
        pairingDialog?.dismiss()
        pairingDialog = null
        pausedByLifecycle = false
        if (handle != 0L) NativeClient.nativeStop(handle)
        lastStatus = "idle"
        lastMessage = "Disconnected"
        streamWidth = 0
        streamHeight = 0
        showStatus("Disconnected")
        updateModeUi()
        updateStatusUi()
        updateConnectState()
        focusConnectIfReady()
    }

    override fun selectAvcDecoder(): String? = CodecProbe.selectAvcDecoder()

    override fun requestPin(): String? {
        if (isFinishing || isDestroyed) return null
        val latch = CountDownLatch(1)
        val value = AtomicReference<String?>(null)
        runOnUiThread {
            if (isFinishing || isDestroyed) {
                latch.countDown()
                return@runOnUiThread
            }
            val dialogView = layoutInflater.inflate(R.layout.dialog_pairing, null)
            val pinLayout = dialogView.findViewById<TextInputLayout>(R.id.pinLayout)
            val pinEdit = dialogView.findViewById<TextInputEditText>(R.id.pinEdit)
            val dialog = MaterialAlertDialogBuilder(this)
                .setTitle("Pair with server")
                .setMessage("Enter the PIN printed by arsa-server.")
                .setView(dialogView)
                .setPositiveButton("Pair", null)
                .setNegativeButton("Cancel") { _, _ -> latch.countDown() }
                .create()
            pairingDialog = dialog
            dialog.setOnDismissListener {
                if (pairingDialog === dialog) pairingDialog = null
                latch.countDown()
            }
            dialog.setOnShowListener {
                dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                    val pin = pinEdit.text?.toString()?.trim().orEmpty()
                    if (pin.isEmpty()) {
                        pinLayout.error = "Enter the PIN shown on the server"
                    } else {
                        pinLayout.error = null
                        value.set(pin)
                        dialog.dismiss()
                    }
                }
            }
            dialog.show()
            pinEdit.requestFocus()
        }
        latch.await(5, TimeUnit.MINUTES)
        return value.get()
    }

    private fun showStatus(message: String, error: Boolean = false) {
        if (!::statusText.isInitialized) return
        statusText.text = message
        statusText.setTextColor(if (error) errorStatusColor else normalStatusColor)
    }

    private fun clearValidationStatus(message: String) {
        if (lastStatus == "idle" && statusText.text?.toString() == message) {
            showStatus("Ready to connect")
        }
    }

    private fun updateConnectState() {
        if (!::connectButton.isInitialized || !::hostEdit.isInitialized) return
        val hasHost = !hostEdit.text?.toString().isNullOrBlank()
        if (connectButton.isEnabled != hasHost) connectButton.isEnabled = hasHost
        if (lastStatus != "idle") return
        val current = statusText.text?.toString().orEmpty()
        val prompt = "Enter a server address to connect"
        if (!hasHost) {
            if (current != prompt) showStatus(prompt)
        } else if (current == prompt) {
            showStatus("Ready to connect")
        }
    }

    private fun focusConnectIfReady() {
        if (!connectButton.isEnabled || lastStatus != "idle") return
        connectButton.post {
            if (connectButton.isEnabled && lastStatus == "idle") connectButton.requestFocus()
        }
    }

    private fun updateStatusUi() {
        if (!::statusProgress.isInitialized) return
        val busy = lastStatus == "connecting" || lastStatus == "pairing"
        statusProgress.visibility = if (busy) View.VISIBLE else View.GONE
    }

    private fun updateMetricsVisibility() {
        if (!::metricsView.isInitialized) return
        metricsView.visibility = if (lastStatus == "connected" && showMetrics) View.VISIBLE else View.GONE
    }

    private fun updateFromState(raw: String) {
        try {
            val o = JSONObject(raw)
            val status = o.optString("status", "idle")
            val message = o.optString("message", "")
            if (status != lastStatus || message != lastMessage) {
                lastStatus = status
                lastMessage = message
                if (status != "connected") pausedByLifecycle = false
                val text = when {
                    message.isNotEmpty() -> message
                    status == "idle" -> "Ready to connect"
                    status == "connecting" -> "Connecting…"
                    status == "pairing" -> "Enter the PIN shown on the server"
                    status == "ended" -> "Session ended"
                    status == "error" -> "Connection failed"
                    else -> status.replaceFirstChar { it.uppercase() }
                }
                showStatus(text, error = status == "error")
                updateModeUi()
                updateStatusUi()
                updateConnectState()
            }
            if (status == "connected") {
                val w = o.optInt("width")
                val h = o.optInt("height")
                if (w > 0 && h > 0) {
                    streamWidth = w
                    streamHeight = h
                }
                applyVideoLayout()
                val metricsText = o.optString("metricsText", "")
                if (metricsText.isNotEmpty()) metricsView.text = metricsText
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
        updateMetricsVisibility()
        if (!connected) {
            streamWidth = 0
            streamHeight = 0
        }
        applyVideoLayout()
        applySystemUi()
        if (connected) hideKeyboard()
    }

    private fun applySystemUi() {
        if (!::rootView.isInitialized) return
        val streamActive = lastStatus == "connected" || lastStatus == "connecting" || lastStatus == "pairing"
        val controller = WindowCompat.getInsetsController(window, window.decorView)
        controller.isAppearanceLightStatusBars = false
        controller.isAppearanceLightNavigationBars = false
        if (streamActive) {
            controller.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            controller.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            controller.show(WindowInsetsCompat.Type.systemBars())
        }
    }

    private fun setupInsets() {
        ViewCompat.setOnApplyWindowInsetsListener(rootView) { _, insets ->
            val cutout = insets.getInsets(WindowInsetsCompat.Type.displayCutout())
            val lp = metricsView.layoutParams as? FrameLayout.LayoutParams
            if (lp != null) {
                val left = dp(12) + cutout.left
                val top = dp(12) + cutout.top
                if (lp.leftMargin != left || lp.topMargin != top) {
                    lp.leftMargin = left
                    lp.topMargin = top
                    metricsView.layoutParams = lp
                }
            }
            insets
        }
        ViewCompat.setOnApplyWindowInsetsListener(setupScroll) { view, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or
                    WindowInsetsCompat.Type.displayCutout() or
                    WindowInsetsCompat.Type.ime()
            )
            if (view.paddingLeft != bars.left || view.paddingTop != bars.top ||
                view.paddingRight != bars.right || view.paddingBottom != bars.bottom
            ) {
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            }
            insets
        }
        setupScroll.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            val avail = setupScroll.width - setupScroll.paddingLeft - setupScroll.paddingRight
            if (avail <= 0) return@addOnLayoutChangeListener
            val target = minOf(avail, dp(640))
            val lp = setupContent.layoutParams as? FrameLayout.LayoutParams ?: return@addOnLayoutChangeListener
            if (lp.width != target) {
                lp.width = target
                lp.gravity = Gravity.CENTER_HORIZONTAL
                setupContent.layoutParams = lp
            }
        }
        ViewCompat.requestApplyInsets(rootView)
    }

    private fun applyVideoLayout() {
        if (!::surfaceView.isInitialized || !::rootView.isInitialized) return
        val params = surfaceView.layoutParams as? FrameLayout.LayoutParams ?: return
        var targetWidth = FrameLayout.LayoutParams.MATCH_PARENT
        var targetHeight = FrameLayout.LayoutParams.MATCH_PARENT
        val rw = rootView.width
        val rh = rootView.height
        if (lastStatus == "connected" && streamWidth > 0 && streamHeight > 0 && rw > 0 && rh > 0) {
            when (scaleIndex) {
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
        applySystemUi()
    }

    private fun hideKeyboard() {
        try {
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
            imm.hideSoftInputFromWindow(hostEdit.windowToken, 0)
        } catch (_: Exception) {
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) applySystemUi()
    }

    private fun registerScreenOffReceiver() {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context?, intent: Intent?) {
                when (intent?.action) {
                    Intent.ACTION_SCREEN_OFF -> {
                        screenOff = true
                        if (lastStatus == "connected" ||
                            lastStatus == "connecting" ||
                            lastStatus == "pairing"
                        ) {
                            endSession()
                        }
                    }
                    Intent.ACTION_SCREEN_ON -> screenOff = false
                }
            }
        }
        screenOffReceiver = receiver
        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_SCREEN_ON)
        }
        ContextCompat.registerReceiver(this, receiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
    }

    private fun maybeResumeStream() {
        if (!activityResumed || !pausedByLifecycle) return
        if (lastStatus != "connected" || !surfaceReady || handle == 0L) return
        pausedByLifecycle = false
        NativeClient.nativeSetPaused(handle, false)
    }

    override fun onResume() {
        super.onResume()
        activityResumed = true
        screenOff = false
        applySystemUi()
        maybeResumeStream()
    }

    override fun onPause() {
        super.onPause()
        activityResumed = false
        if (handle != 0L) NativeClient.nativeReleaseInput(handle)
        if (lastStatus == "connected" && handle != 0L) {
            // Transient overlays and app switches pause rendering/audio and
            // apply full server backpressure; the session stays alive.
            pausedByLifecycle = true
            NativeClient.nativeSetPaused(handle, true)
        }
    }

    override fun onStop() {
        super.onStop()
        if (isChangingConfigurations || handle == 0L) return
        val powerManager = getSystemService(Context.POWER_SERVICE) as? PowerManager
        val interactive = powerManager?.isInteractive ?: true
        if (screenOff || !interactive) {
            // Turning the screen off kills the session.
            if (lastStatus == "connected" ||
                lastStatus == "connecting" ||
                lastStatus == "pairing"
            ) {
                endSession()
            }
        } else if (lastStatus == "connected") {
            // Home/Recents/app switch: onPause already paused the stream; keep
            // the session paused so returning resumes without reconnecting.
            if (!pausedByLifecycle) {
                pausedByLifecycle = true
                NativeClient.nativeSetPaused(handle, true)
            }
        } else if (lastStatus == "connecting" || lastStatus == "pairing") {
            // Connection attempts are not pausable; cancel when backgrounded.
            endSession()
        }
    }

    override fun onDestroy() {
        handler.removeCallbacks(poll)
        screenOffReceiver?.let { runCatching { unregisterReceiver(it) } }
        screenOffReceiver = null
        pairingDialog?.dismiss()
        pairingDialog = null
        pausedByLifecycle = false
        if (handle != 0L) {
            NativeClient.nativeReleaseInput(handle)
            NativeClient.nativeStop(handle)
            NativeClient.nativeSetSurface(handle, null)
            NativeClient.nativeDestroy(handle)
            handle = 0
        }
        super.onDestroy()
    }

    @SuppressLint("GestureBackNavigation")
    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        // Back is handled by OnBackPressedCallback (also for predictive back);
        // never forward it to the remote session.
        if (event.keyCode == KeyEvent.KEYCODE_BACK) return super.dispatchKeyEvent(event)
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
