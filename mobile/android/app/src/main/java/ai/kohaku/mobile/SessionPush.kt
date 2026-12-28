package ai.kohaku.mobile

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.os.Build
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import androidx.core.app.NotificationCompat
import com.google.firebase.messaging.FirebaseMessagingService
import com.google.firebase.messaging.RemoteMessage
import org.json.JSONObject
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.spec.MGF1ParameterSpec
import java.util.UUID
import javax.crypto.Cipher
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.OAEPParameterSpec
import javax.crypto.spec.PSource
import javax.crypto.spec.SecretKeySpec

class SessionMessagingService : FirebaseMessagingService() {
    override fun onNewToken(token: String) {
        SessionPush.resetVerification(this)
        SessionPush.tokenChanged?.invoke()
    }

    override fun onMessageReceived(message: RemoteMessage) {
        val data = message.data["v1"] ?: return
        runCatching { SessionPush.receive(this, data) }
    }
}

object SessionPush {
    private const val ALIAS = "kohaku.session.push.v1"
    private const val TAP = "ai.kohaku.mobile.PUSH_TAP"
    @Volatile var resumed = false
    @Volatile var tokenChanged: (() -> Unit)? = null

    private fun prefs(context: Context) = context.getSharedPreferences(ALIAS, Context.MODE_PRIVATE)
    private fun store() = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
    private fun decode(value: String) = Base64.decode(value, Base64.NO_WRAP)

    @Synchronized
    fun publicKey(): String {
        val key = store().getCertificate(ALIAS)?.publicKey ?: run {
            val generator = KeyPairGenerator.getInstance("RSA", "AndroidKeyStore")
            generator.initialize(
                KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_DECRYPT)
                    .setKeySize(2048)
                    .setDigests(KeyProperties.DIGEST_SHA256, KeyProperties.DIGEST_SHA1)
                    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_RSA_OAEP)
                    .build()
            )
            generator.generateKeyPair().public
        }
        return Base64.encodeToString(key.encoded, Base64.NO_WRAP)
    }

    private fun unwrap(value: String): SecretKeySpec {
        val cipher = Cipher.getInstance("RSA/ECB/OAEPPadding")
        // Android Keystore uses SHA-1 for the OAEP mask on older Android releases.
        val params = OAEPParameterSpec("SHA-256", "MGF1", MGF1ParameterSpec.SHA1, PSource.PSpecified.DEFAULT)
        cipher.init(Cipher.DECRYPT_MODE, store().getKey(ALIAS, null), params)
        return SecretKeySpec(cipher.doFinal(decode(value)), "AES")
    }

    @Synchronized
    fun install(context: Context, wrapped: String, sound: Boolean, categories: String) {
        unwrap(wrapped)
        check(prefs(context).edit().putString("wrapped", wrapped).putBoolean("sound", sound)
            .putString("categories", categories).commit())
    }

    @Synchronized
    fun clear(context: Context) {
        val settings = prefs(context)
        if (settings.all.isEmpty() && !store().containsAlias(ALIAS)) return
        val manager = context.getSystemService(NotificationManager::class.java)
        settings.all.keys.filter { it.startsWith("chat:") }.forEach { manager.cancel(it, 1) }
        settings.edit().clear().commit()
        runCatching { store().deleteEntry(ALIAS) }
    }

    @Synchronized
    fun receive(context: Context, encoded: String) {
        val settings = prefs(context)
        val key = unwrap(settings.getString("wrapped", null) ?: return)
        val packet = decode(encoded)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, packet, 0, 12))
        cipher.updateAAD("kohaku-push-v1".toByteArray())
        val event = JSONObject(String(cipher.doFinal(packet, 12, packet.size - 12), Charsets.UTF_8))
        display(context, event, fromPush = true)
    }

    fun resetVerification(context: Context) {
        prefs(context).edit().remove("verified").apply()
    }

    fun verified(context: Context): Boolean = prefs(context).getBoolean("verified", false) &&
        context.getSystemService(NotificationManager::class.java).areNotificationsEnabled()

    @Synchronized
    fun live(context: Context, id: String, chat: String, kind: String): Boolean {
        if (!prefs(context).contains("wrapped")) return false
        val now = System.currentTimeMillis()
        display(context, JSONObject().put("id", id).put("chatId", chat).put("kind", kind)
            .put("created", now).put("expires", now + 900_000), fromPush = false)
        return true
    }

    private fun display(context: Context, event: JSONObject, fromPush: Boolean) {
        val settings = prefs(context)
        val now = System.currentTimeMillis()
        if (event.getLong("expires") <= now) return
        val chat = event.getString("chatId")
        val kind = event.getString("kind")
        val stamp = event.getLong("created")
        val tag = "chat:$chat"
        if (fromPush && stamp < settings.getLong("push:$chat", 0L)) return
        if (!claim(context, event.getString("id"))) return
        val update = settings.edit().putLong("latest:$chat", now)
        if (fromPush) update.putLong("push:$chat", stamp)
        update.apply()
        if (kind != "test") {
            if (kind != "attention") {
                RunKeepAliveRegistry.remove(chat)
                if (RunKeepAliveRegistry.isEmpty()) RunKeepAliveService.stop(context)
            }
            if (resumed) {
                context.getSystemService(NotificationManager::class.java).cancel(tag, 1)
                return
            }
            if (kind !in settings.getString("categories", "").orEmpty().split(",")) return
        }
        val text = when (kind) {
            "completed" -> R.string.push_completed
            "failed" -> R.string.push_failed
            "attention" -> R.string.push_attention
            "test" -> R.string.push_test
            else -> return
        }
        val sound = settings.getBoolean("sound", true)
        val channel = if (sound) "kohaku_task_alerts" else "kohaku_task_alerts_silent"
        val manager = context.getSystemService(NotificationManager::class.java)
        if (!manager.areNotificationsEnabled()) return
        if (Build.VERSION.SDK_INT >= 26) {
            manager.createNotificationChannel(NotificationChannel(
                channel, if (sound) "Task updates" else "Task updates (silent)",
                if (sound) NotificationManager.IMPORTANCE_HIGH else NotificationManager.IMPORTANCE_DEFAULT
            ).apply { if (!sound) { setSound(null, null); enableVibration(false) } })
        }
        val ticket = UUID.randomUUID().toString()
        settings.edit().putString(tag, ticket).commit()
        val intent = Intent(context, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            .setAction(ticket).putExtra(TAP, ticket)
        val pending = PendingIntent.getActivity(context, 0, intent,
            PendingIntent.FLAG_ONE_SHOT or PendingIntent.FLAG_IMMUTABLE)
        val builder = NotificationCompat.Builder(context, channel)
            .setSmallIcon(R.drawable.ic_stat_kohaku).setContentTitle("Kohaku")
            .setContentText(context.getString(text)).setContentIntent(pending)
            .setAutoCancel(true).setTimeoutAfter(event.getLong("expires") - now)
        if (!sound) builder.setSilent(true)
        manager.notify(tag, 1, builder.build())
        if (kind == "test" && (Build.VERSION.SDK_INT < 26 ||
                manager.getNotificationChannel(channel)?.importance != NotificationManager.IMPORTANCE_NONE)) {
            settings.edit().putBoolean("verified", true).apply()
        }
    }

    private fun claim(context: Context, id: String): Boolean {
        val settings = prefs(context)
        val key = "seen:$id"
        if (settings.contains(key)) return false
        val cutoff = System.currentTimeMillis() - 1800000
        val edit = settings.edit()
        for ((name, value) in settings.all) {
            if (value is Long && value < cutoff) {
                edit.remove(name)
                if (name.startsWith("latest:")) edit.remove("chat:" + name.removePrefix("latest:"))
            }
        }
        return edit.putLong(key, System.currentTimeMillis()).commit()
    }

    @Synchronized
    fun consume(context: Context, intent: Intent): String? {
        val ticket = intent.getStringExtra(TAP) ?: return null
        intent.removeExtra(TAP)
        val settings = prefs(context)
        val tag = settings.all.entries.firstOrNull {
            it.key.startsWith("chat:") && it.value == ticket
        }?.key ?: return null
        settings.edit().remove(tag).apply()
        return tag.removePrefix("chat:").ifEmpty { null }
    }
}
