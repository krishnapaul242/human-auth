package com.humanauth

import android.graphics.BitmapFactory
import android.graphics.Bitmap
import android.net.Uri
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.module.annotations.ReactModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import com.facebook.react.bridge.WritableNativeArray
import com.facebook.react.bridge.Promise
import org.pytorch.Module
import org.pytorch.Tensor
import org.pytorch.IValue
import org.pytorch.torchvision.TensorImageUtils
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream

@ReactModule(name = HumanAuthModule.NAME)
class HumanAuthModule(reactContext: ReactApplicationContext) :
  NativeHumanAuthSpec(reactContext) {

  private var module: Module? = null

  override fun getName(): String {
    return NAME
  }

  // Example method
  // See https://reactnative.dev/docs/native-modules-android
  override fun multiply(a: Double, b: Double): Double {
    return a * b
  }

  @ReactMethod
  fun runModel(input: ReadableArray, promise: Promise) {
    try {
      if (module == null) {
        val modelPath = assetFilePath("mobilefacenet_scripted.pt")
        module = Module.load(modelPath)
      }
      // Convert ReadableArray to FloatArray
      val inputList = FloatArray(input.size()) { i -> input.getDouble(i).toFloat() }
      // Example: assuming input shape is [1, input.size]
      val inputTensor = Tensor.fromBlob(inputList, longArrayOf(1, inputList.size.toLong()))
      val outputTensor = module!!.forward(IValue.from(inputTensor)).toTensor()
      val outputArray = outputTensor.dataAsFloatArray
      val result = WritableNativeArray()
      for (v in outputArray) result.pushDouble(v.toDouble())
      promise.resolve(result)
    } catch (e: Exception) {
      promise.reject("MODEL_ERROR", e)
    }
  }

  @ReactMethod
  fun runModelOnImage(fileUri: String, promise: Promise) {
    try {
      if (module == null) {
        val modelPath = assetFilePath("mobilefacenet_scripted.pt")
        module = Module.load(modelPath)
      }
      // Load image from fileUri
      val uri = Uri.parse(fileUri)
      val inputStream = reactApplicationContext.contentResolver.openInputStream(uri)
      val bitmap = BitmapFactory.decodeStream(inputStream)
      inputStream?.close()
      // Preprocess: resize to 112x112 (MobileFaceNet default), normalize
      val inputSize = 112
      val resized = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
      val mean = floatArrayOf(0.5f, 0.5f, 0.5f)
      val std = floatArrayOf(0.5f, 0.5f, 0.5f)
      val inputTensor = TensorImageUtils.bitmapToFloat32Tensor(resized, mean, std)
      val outputTensor = module!!.forward(IValue.from(inputTensor)).toTensor()
      val outputArray = outputTensor.dataAsFloatArray
      val result = WritableNativeArray()
      for (v in outputArray) result.pushDouble(v.toDouble())
      promise.resolve(result)
    } catch (e: Exception) {
      promise.reject("MODEL_IMAGE_ERROR", e)
    }
  }

  // Helper to copy model from assets to a file path
  private fun assetFilePath(assetName: String): String {
    val file = File(reactApplicationContext.filesDir, assetName)
    if (file.exists() && file.length() > 0) {
      return file.absolutePath
    }
    reactApplicationContext.assets.open(assetName).use { inputStream ->
      FileOutputStream(file).use { outputStream ->
        val buffer = ByteArray(4 * 1024)
        var read: Int
        while (inputStream.read(buffer).also { read = it } != -1) {
          outputStream.write(buffer, 0, read)
        }
        outputStream.flush()
      }
    }
    return file.absolutePath
  }

  companion object {
    const val NAME = "HumanAuth"
  }
}
