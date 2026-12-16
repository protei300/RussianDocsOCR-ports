package net.russiandocs.docproc.config

import net.russiandocs.android.engine.AndroidRuntimeConfig
import java.io.File

/**
 * Android implementation of [ModelPaths].
 *
 * Resolves `root()` from [AndroidRuntimeConfig.modelsRoot] populated by `AndroidAssetsSetup.prepare`,
 * keeping the exact `load`/`resolve`/`normaliseSeparators` contract expected by shared `:docproc` code.
 */
public object ModelPaths {

    public const val UTF8_BOM: Char = '\uFEFF'

    public fun root(): String {
        val configured = AndroidRuntimeConfig.modelsRoot
        require(configured.isNotEmpty() && File(configured, "document_processing/models").isDirectory) {
            "AndroidRuntimeConfig.modelsRoot is not prepared: \"$configured\""
        }
        return configured
    }

    public fun load(root: String): Map<String, String> {
        val path = File(root, "document_processing/config/models_path.yaml")
        val result = LinkedHashMap<String, String>()

        path.readLines(Charsets.UTF_8).forEachIndexed { index, raw ->
            var line = raw
            if (index == 0 && line.isNotEmpty() && line[0] == UTF8_BOM) {
                line = line.substring(1)
            }
            line = line.trim()
            if (line.isEmpty() || line.startsWith("#")) {
                return@forEachIndexed
            }

            val colon = line.indexOf(':')
            require(colon > 0) { "config: $path:${index + 1}: cannot parse \"$line\"" }

            result[line.substring(0, colon).trim()] =
                normaliseSeparators(line.substring(colon + 1).trim())
        }
        return result
    }

    public fun resolve(root: String, paths: Map<String, String>, module: String): String {
        val relative = paths[module]
            ?: throw NoSuchElementException("config: models_path.yaml has no entry for \"$module\"")
        return File(File(root, "document_processing"), relative).path
    }

    public fun normaliseSeparators(path: String): String =
        path.replace('\\', File.separatorChar).replace('/', File.separatorChar)
}
