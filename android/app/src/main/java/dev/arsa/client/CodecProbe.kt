package dev.arsa.client

import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.os.Build

/**
 * Minimal Java-side MediaCodec capability probe (mirrors Moonlight Android's
 * decoder selection): prefer a hardware H.264 decoder that advertises
 * FEATURE_LowLatency. On Exynos the low-latency decoder (OMX.Exynos.avc.dec)
 * can be listed after the C2 decoder that lacks the feature.
 */
object CodecProbe {
    @JvmStatic
    fun selectAvcDecoder(): String? {
        val infos = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
        fun isAlias(info: MediaCodecInfo): Boolean =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && info.isAlias
        fun isSoftware(info: MediaCodecInfo): Boolean {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                return info.isSoftwareOnly
            }
            val name = info.name.lowercase()
            return name.startsWith("omx.google") || name.contains("avcdecoder") || name.contains("ffmpeg")
        }
        fun supportsAvc(info: MediaCodecInfo): Boolean =
            info.supportedTypes.any { it.equals("video/avc", ignoreCase = true) }
        fun hasLowLatency(info: MediaCodecInfo): Boolean {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
            return try {
                info.getCapabilitiesForType("video/avc")
                    .isFeatureSupported("low-latency")
            } catch (_: Exception) {
                false
            }
        }

        val allAvc = infos.filter {
            !it.isEncoder && !isAlias(it) && supportsAvc(it)
        }
        val hardware = allAvc.filter { !isSoftware(it) }
        val pool = if (hardware.isNotEmpty()) hardware else allAvc
        val selected = pool.firstOrNull { hasLowLatency(it) } ?: pool.firstOrNull()
            ?: return null
        return selected.name + "\n" + (if (hasLowLatency(selected)) "1" else "0")
    }
}
