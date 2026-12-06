package lightrag.utils

import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING

internal fun File.writeSnapshot(content: String) {
    val target = absoluteFile.toPath()
    Files.createDirectories(target.parent)
    val temporary = Files.createTempFile(target.parent, ".lightrag-", ".tmp")
    try {
        Files.writeString(temporary, content)
        Files.move(temporary, target, ATOMIC_MOVE, REPLACE_EXISTING)
    } finally {
        Files.deleteIfExists(temporary)
    }
}
