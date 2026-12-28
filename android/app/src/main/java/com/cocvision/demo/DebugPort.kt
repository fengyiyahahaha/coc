package com.cocvision.demo

import android.content.pm.ApplicationInfo
import android.graphics.Bitmap
import android.net.LocalServerSocket
import android.net.LocalSocket
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.nio.ByteBuffer
import kotlin.concurrent.thread

class DebugPort(private val service: PlaceService) {
    private var server: LocalServerSocket? = null

    fun open() {
        if (service.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        thread(isDaemon = true) {
            try {
                val s = LocalServerSocket("cocplace").also { server = it }

                while (true) s.accept().let { client -> thread(isDaemon = true) { client.use { if (it.peerCredentials.uid == 2000) try { serve(it) } catch (e: Exception) { } } } }
            } catch (e: Exception) { }
        }
    }

    fun close() { try { server?.close() } catch (e: Exception) { } }

    private fun python() = run { if (!Python.isStarted()) Python.start(AndroidPlatform(service.applicationContext)); Python.getInstance().getModule("autoplace.phone") }

    private fun serve(client: LocalSocket) {
        val input = client.inputStream.bufferedReader()
        val out = DataOutputStream(BufferedOutputStream(client.outputStream, 1 shl 16))
        fun reply(b: ByteArray) { out.writeInt(b.size); out.write(b) }
        service.ready()
        while (true) {
            val line = input.readLine() ?: return
            val word = line.split(" ")
            when (word[0]) {
                "s" -> {
                    val full = word[1].toInt() == 2800
                    val raw = service.shot(full)
                    reply(if (raw.size < 100) raw else ByteArrayOutputStream().also {
                        val w = if (full) 2800 else 1400
                        val image = Bitmap.createBitmap(w, raw.size / 4 / w, Bitmap.Config.ARGB_8888).apply { copyPixelsFromBuffer(ByteBuffer.wrap(raw)) }
                        image.compress(Bitmap.CompressFormat.JPEG, word[2].toInt(), it); image.recycle()
                    }.toByteArray())
                }
                "g" -> out.writeInt(service.play(line.substring(2)))
                "p" -> out.writeInt(service.paced(line.substring(2)))
                "f" -> out.writeInt(service.flow(line.substring(2)))
                "h" -> out.writeInt(service.hold(line.substring(4), word[1] == "1"))
                "r", "R" -> {
                    val done = java.util.concurrent.CompletableFuture<String>()
                    val at = if (word[0] == "R") 2 else 1
                    service.always = word.getOrNull(at + 3)?.toInt() ?: 0
                    val game = "com.tencent.tmgp.supercell.clashofclans"
                    val ok = service.start({
                        (if (at == 2) python().callAttr("run_from", word[1], service, word[2], word[3], word[4].toInt(), game)
                        else python().callAttr("run", service, word[1], word[2], word[3].toInt(), game)).toString()
                    }) { service.finishBar(org.json.JSONObject(it).optString("text", it)); done.complete(it) }
                    val said = if (ok) done.get() else "正在忙"
                    service.always = 0
                    reply(said.toByteArray())
                }
                "b" -> reply(python().callAttr("bench", word[1], word[2]).toString().toByteArray())
            }
            out.flush()
        }
    }
}
