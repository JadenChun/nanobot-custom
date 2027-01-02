package ai.kohaku.mobile

/**
 * Chats whose run should keep the Android process alive while the app is in
 * the background. The registry is process-local: if the process dies, the
 * foreground service dies with it and there is nothing left to notify.
 */
object RunKeepAliveRegistry {
    private val titles = mutableMapOf<String, String>()
    @Volatile var onChange: (() -> Unit)? = null
    @Volatile var onDisconnect: (() -> Unit)? = null

    @Synchronized
    fun add(chatId: String, title: String) {
        titles[chatId] = title
    }

    @Synchronized
    fun update(chatId: String, title: String) {
        if (titles.replace(chatId, title) != null) onChange?.invoke()
    }

    @Synchronized
    fun snapshot(): List<String> = titles.values.toList()

    @Synchronized
    fun remove(chatId: String) {
        if (titles.remove(chatId) != null && titles.isNotEmpty()) onChange?.invoke()
    }

    @Synchronized
    fun clear() {
        titles.clear()
    }

    @Synchronized
    fun isEmpty(): Boolean = titles.isEmpty()
}
