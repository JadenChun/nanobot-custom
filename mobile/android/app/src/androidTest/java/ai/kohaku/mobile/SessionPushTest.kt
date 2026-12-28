package ai.kohaku.mobile

import android.app.Notification
import android.app.NotificationManager
import android.os.SystemClock
import android.service.notification.StatusBarNotification
import android.util.Base64
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.security.KeyFactory
import java.security.SecureRandom
import java.security.interfaces.RSAPublicKey
import java.security.spec.MGF1ParameterSpec
import java.security.spec.X509EncodedKeySpec
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.OAEPParameterSpec
import javax.crypto.spec.PSource

class SessionPushTest {
    private fun awaitNotifications(
        manager: NotificationManager,
        count: Int,
    ): Array<StatusBarNotification> {
        val deadline = SystemClock.elapsedRealtime() + 5_000
        var active = manager.activeNotifications
        while (active.size != count && SystemClock.elapsedRealtime() < deadline) {
            SystemClock.sleep(50)
            active = manager.activeNotifications
        }
        assertEquals(count, active.size)
        return active
    }

    @Test
    fun deliversOneGenericNotificationAndClearsIt() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val manager = context.getSystemService(NotificationManager::class.java)

        SessionPush.clear(context)
        try {
            val publicKey = KeyFactory.getInstance("RSA").generatePublic(
                X509EncodedKeySpec(Base64.decode(SessionPush.publicKey(), Base64.DEFAULT))
            ) as RSAPublicKey
            assertEquals(2048, publicKey.modulus.bitLength())

            val secret = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
            val wrapper = Cipher.getInstance("RSA/ECB/OAEPWithSHA-256AndMGF1Padding")
            wrapper.init(
                Cipher.ENCRYPT_MODE,
                publicKey,
                OAEPParameterSpec(
                    "SHA-256", "MGF1", MGF1ParameterSpec.SHA1, PSource.PSpecified.DEFAULT
                ),
            )
            val wrapped = Base64.encodeToString(wrapper.doFinal(secret.encoded), Base64.NO_WRAP)
            SessionPush.install(context, wrapped, false, "completed,other")

            val now = System.currentTimeMillis()
            val payload = JSONObject()
                .put("id", "a".repeat(64))
                .put("chatId", "sample")
                .put("kind", "completed")
                .put("created", now)
                .put("expires", now + 60_000)
                .toString()
                .toByteArray(Charsets.UTF_8)

            val nonce = ByteArray(12).also { SecureRandom().nextBytes(it) }
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.ENCRYPT_MODE, secret, GCMParameterSpec(128, nonce))
            cipher.updateAAD("kohaku-push-v1".toByteArray(Charsets.UTF_8))
            val encoded = Base64.encodeToString(nonce + cipher.doFinal(payload), Base64.NO_WRAP)

            SessionPush.receive(context, encoded)
            awaitNotifications(manager, 1)
            SessionPush.receive(context, encoded)
            SystemClock.sleep(500)
            val notification = awaitNotifications(manager, 1).single().notification

            val extras = notification.extras
            val fields = listOfNotNull(
                extras.getCharSequence(Notification.EXTRA_TITLE),
                extras.getCharSequence(Notification.EXTRA_TEXT),
                extras.getCharSequence(Notification.EXTRA_BIG_TEXT),
                extras.getCharSequence(Notification.EXTRA_SUB_TEXT),
                extras.getCharSequence(Notification.EXTRA_SUMMARY_TEXT),
                notification.tickerText,
            ).toMutableList()
            extras.getCharSequenceArray(Notification.EXTRA_TEXT_LINES)?.let { fields.addAll(it) }
            val visibleText = fields.joinToString(" ")
            assertTrue(visibleText.contains("Task completed"))
            assertFalse(visibleText.contains("sample", ignoreCase = true))

            SessionPush.clear(context)
            awaitNotifications(manager, 0)
        } finally {
            SessionPush.clear(context)
        }
    }
}
