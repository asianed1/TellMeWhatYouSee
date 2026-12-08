package com.example.safety

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.File
import java.io.FileOutputStream

private const val TAG = "LiteRtModelLoader"

/**
 * Loads a LiteRT [CompiledModel] directly from APK assets when stored uncompressed,
 * and automatically falls back to extracting via AssetManager stream into noBackupFilesDir
 * if `CompiledModel.create(assets, ...)` cannot open/mmap the asset (e.g. compressed AAB splits).
 */
internal object LiteRtModelLoader {

    fun loadModel(
        context: Context,
        assetName: String,
        threads: Int
    ): CompiledModel {
        val options = runCatching {
            CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(numThreads = threads)
            }
        }.getOrNull()

        // 1. Fast path: zero-copy asset descriptor
        try {
            return if (options != null) {
                CompiledModel.create(context.assets, assetName, options)
            } else {
                CompiledModel.create(context.assets, assetName)
            }
        } catch (assetOptionsErr: Throwable) {
            Log.w(TAG, "Asset create with options failed for $assetName: ${assetOptionsErr.message}")
        }

        try {
            return CompiledModel.create(context.assets, assetName)
        } catch (assetDefaultErr: Throwable) {
            Log.w(TAG, "Direct asset create failed for $assetName, trying stream extraction", assetDefaultErr)
        }

        // 2. Fallback: extract asset stream to private storage and open by file path
        val modelFile = ensureExtractedAssetFile(context, assetName)
        return try {
            if (options != null) {
                CompiledModel.create(modelFile.absolutePath, options)
            } else {
                CompiledModel.create(modelFile.absolutePath)
            }
        } catch (fileOptionsErr: Throwable) {
            Log.w(TAG, "File create with options failed for $assetName, retrying default options", fileOptionsErr)
            CompiledModel.create(modelFile.absolutePath)
        }
    }

    private fun ensureExtractedAssetFile(context: Context, assetName: String): File {
        val dir = File(context.noBackupFilesDir, "litert_models").apply { mkdirs() }
        val target = File(dir, assetName)
        val tmp = File(dir, "$assetName.tmp")
        val apkUpdateTime = runCatching {
            @Suppress("DEPRECATION")
            context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        }.getOrDefault(0L)

        // Verify asset exists first before touching cached file
        context.assets.open(assetName).use { input ->
            if (target.exists() && target.length() > 1024L && target.lastModified() >= apkUpdateTime) {
                return target
            }
            FileOutputStream(tmp).use { output ->
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    output.write(buffer, 0, read)
                }
                output.fd.sync()
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        return target
    }
}
