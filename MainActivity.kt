package com.example.gesturecontrol

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.gesturecontrol.ui.theme.GestureControlTheme
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.sqrt

class MainActivity : ComponentActivity() {

    private var hasCameraPermission = mutableStateOf(false)

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPermission.value = granted }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        hasCameraPermission.value = ContextCompat.checkSelfPermission(
            this, Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

        if (!hasCameraPermission.value) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            GestureControlTheme {
                if (hasCameraPermission.value) {
                    CameraPreviewScreen()
                } else {
                    Text("Camera permission required")
                }
            }
        }
    }
}

class MotionGate(private val threshold: Float = 3.0f) {
    private var lastAvg: Float? = null
    var motionDetected: Boolean = false
        private set

    fun process(image: ImageProxy) {
        val buffer = image.planes[0].buffer
        val data = ByteArray(buffer.remaining())
        buffer.get(data)

        val width = image.width
        val height = image.height
        val rowStride = image.planes[0].rowStride

        val gridX = 20
        val gridY = 15
        var sum = 0L
        var count = 0
        for (gy in 0 until gridY) {
            val y = gy * height / gridY
            for (gx in 0 until gridX) {
                val x = gx * width / gridX
                val idx = y * rowStride + x
                if (idx < data.size) {
                    sum += (data[idx].toInt() and 0xFF)
                    count++
                }
            }
        }
        val avg = if (count > 0) sum.toFloat() / count else 0f
        val prev = lastAvg
        motionDetected = if (prev != null) abs(avg - prev) > threshold else false
        lastAvg = avg
    }
}

fun copyAssetToInternalStorage(context: Context, assetName: String): String {
    val file = File(context.filesDir, assetName)
    if (!file.exists()) {
        context.assets.open(assetName).use { input ->
            FileOutputStream(file).use { output -> input.copyTo(output) }
        }
    }
    return file.absolutePath
}

val STATIC_CLASSES = listOf("fist", "no_gesture", "palm", "pinch", "thumbs_up")
val DYNAMIC_CLASSES = listOf("no_gesture", "swipe_left", "swipe_right", "wave")

// Kotlin port of utils.py normalize_landmarks()
fun computeFeatures(landmarks: List<Triple<Float, Float, Float>>): FloatArray {
    val wrist = landmarks[0]
    val translated = landmarks.map { Triple(it.first - wrist.first, it.second - wrist.second, it.third - wrist.third) }

    val mid9 = translated[9]
    var scale = sqrt(mid9.first * mid9.first + mid9.second * mid9.second + mid9.third * mid9.third)
    if (scale < 1e-6f) scale = 1f

    val scaled = translated.map { Triple(it.first / scale, it.second / scale, it.third / scale) }

    val flat = FloatArray(63)
    for (i in 0 until 21) {
        flat[i * 3] = scaled[i].first
        flat[i * 3 + 1] = scaled[i].second
        flat[i * 3 + 2] = scaled[i].third
    }

    fun dist(a: Triple<Float, Float, Float>, b: Triple<Float, Float, Float>): Float {
        val dx = a.first - b.first; val dy = a.second - b.second; val dz = a.third - b.third
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    val thumbTip = scaled[4]; val indexTip = scaled[8]; val middleTip = scaled[12]
    val ringTip = scaled[16]; val pinkyTip = scaled[20]

    val extra = floatArrayOf(
        dist(thumbTip, indexTip),
        dist(thumbTip, middleTip),
        dist(indexTip, scaled[5]),
        dist(middleTip, scaled[9]),
        dist(ringTip, scaled[13]),
        dist(pinkyTip, scaled[17])
    )

    return flat + extra // 69-dim
}

fun classifyStatic(module: Module, features: FloatArray): Pair<String, Float> {
    val inputTensor = Tensor.fromBlob(features, longArrayOf(1, 69))
    val output = module.forward(EValue.from(inputTensor))
    val scores = output[0].toTensor().dataAsFloatArray
    val predictedIdx = scores.indices.maxByOrNull { scores[it] } ?: -1
    val label = if (predictedIdx >= 0) STATIC_CLASSES[predictedIdx] else "unknown"
    return Pair(label, scores.getOrElse(predictedIdx) { 0f })
}

fun classifyDynamic(module: Module, windowFeatures: List<FloatArray>): Pair<String, Float> {
    val flat = FloatArray(20 * 69)
    for (t in 0 until 20) {
        for (f in 0 until 69) {
            flat[t * 69 + f] = windowFeatures[t][f]
        }
    }
    val inputTensor = Tensor.fromBlob(flat, longArrayOf(1, 20, 69))
    val output = module.forward(EValue.from(inputTensor))
    val scores = output[0].toTensor().dataAsFloatArray
    val predictedIdx = scores.indices.maxByOrNull { scores[it] } ?: -1
    val label = if (predictedIdx >= 0) DYNAMIC_CLASSES[predictedIdx] else "unknown"
    return Pair(label, scores.getOrElse(predictedIdx) { 0f })
}

@Composable
fun CameraPreviewScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var previewView by remember { mutableStateOf<PreviewView?>(null) }
    var motionText by remember { mutableStateOf("Motion: --") }
    var gestureText by remember { mutableStateOf("Gesture: --") }
    var dynamicGestureText by remember { mutableStateOf("Dynamic: --") }
    var gateLatencyMs by remember { mutableFloatStateOf(0f) }
    var landmarkLatencyMs by remember { mutableFloatStateOf(0f) }
    var classifyLatencyMs by remember { mutableFloatStateOf(0f) }
    var landmarkPoints by remember { mutableStateOf<List<Offset>>(emptyList()) }

    Box(modifier = Modifier.fillMaxSize()) {
        AndroidView(
            factory = { ctx -> PreviewView(ctx).also { previewView = it } },
            modifier = Modifier.fillMaxSize()
        )
        Canvas(modifier = Modifier.fillMaxSize()) {
            landmarkPoints.forEach { pt -> drawCircle(color = Color.Yellow, radius = 8f, center = pt) }
        }
        Text(
            text = "$motionText | $gestureText | $dynamicGestureText\ngate:%.1fms lm:%.1fms clf:%.1fms".format(
                gateLatencyMs, landmarkLatencyMs, classifyLatencyMs
            ),
            color = Color.Green,
            fontSize = 16.sp,
            modifier = Modifier.align(Alignment.TopStart).padding(24.dp)
        )
    }

    LaunchedEffect(previewView) {
        val view = previewView ?: return@LaunchedEffect

        val baseOptions = BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build()
        val handLandmarkerOptions = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setNumHands(1)
            .build()
        val handLandmarker = HandLandmarker.createFromOptions(context, handLandmarkerOptions)

        val staticModelPath = copyAssetToInternalStorage(context, "static_mlp_xnnpack.pte")
        val staticModule = Module.load(staticModelPath)

        val dynamicModelPath = copyAssetToInternalStorage(context, "dynamic_tcn_xnnpack.pte")
        val dynamicModule = Module.load(dynamicModelPath)
        val dynamicBuffer = ArrayDeque<FloatArray>()

        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also { it.setSurfaceProvider(view.surfaceProvider) }

            val motionGate = MotionGate()
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { analysisUseCase ->
                    analysisUseCase.setAnalyzer(ContextCompat.getMainExecutor(context)) { imageProxy ->
                        val t0 = System.nanoTime()
                        motionGate.process(imageProxy)
                        gateLatencyMs = (System.nanoTime() - t0) / 1_000_000f
                        motionText = "Motion: ${if (motionGate.motionDetected) "YES" else "NO"}"

                        if (motionGate.motionDetected) {
                            val bitmap = imageProxy.toBitmap()
                            if (bitmap != null) {
                                val mpImage = BitmapImageBuilder(bitmap).build()
                                val lt0 = System.nanoTime()
                                val result: HandLandmarkerResult = handLandmarker.detect(mpImage)
                                landmarkLatencyMs = (System.nanoTime() - lt0) / 1_000_000f

                                if (result.landmarks().isNotEmpty()) {
                                    val handLm = result.landmarks()[0]
                                    val bw = bitmap.width.toFloat(); val bh = bitmap.height.toFloat()
                                    val viewW = view.width.toFloat(); val viewH = view.height.toFloat()
                                    val scale = maxOf(viewW / bw, viewH / bh)
                                    val offsetX = (viewW - bw * scale) / 2f
                                    val offsetY = (viewH - bh * scale) / 2f
                                    landmarkPoints = handLm.map { lm ->
                                        Offset(lm.x() * bw * scale + offsetX, lm.y() * bh * scale + offsetY)
                                    }

                                    val triples = handLm.map { Triple(it.x(), it.y(), it.z()) }
                                    val features = computeFeatures(triples)

                                    val ct0 = System.nanoTime()
                                    val (label, confidence) = classifyStatic(staticModule, features)
                                    classifyLatencyMs = (System.nanoTime() - ct0) / 1_000_000f
                                    gestureText = "Gesture: $label (%.2f)".format(confidence)

                                    dynamicBuffer.addLast(features)
                                    if (dynamicBuffer.size > 20) dynamicBuffer.removeFirst()
                                    if (dynamicBuffer.size == 20) {
                                        val dt0 = System.nanoTime()
                                        val (dLabel, dConf) = classifyDynamic(dynamicModule, dynamicBuffer.toList())
                                        val dLatency = (System.nanoTime() - dt0) / 1_000_000f
                                        if (dConf > 0.6f && dLabel != "no_gesture") {
                                            dynamicGestureText = "Dynamic: $dLabel (%.2f, %.1fms)".format(dConf, dLatency)
                                            dynamicBuffer.clear()
                                        } else {
                                            dynamicGestureText = "Dynamic: -- (%.1fms)".format(dLatency)
                                        }
                                    }
                                } else {
                                    landmarkPoints = emptyList()
                                    gestureText = "Gesture: --"
                                }
                            }
                        } else {
                            landmarkPoints = emptyList()
                        }
                        imageProxy.close()
                    }
                }

            val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(lifecycleOwner, cameraSelector, preview, analysis)
        }, ContextCompat.getMainExecutor(context))
    }
}

fun ImageProxy.toBitmap(): Bitmap? {
    return try {
        val planeProxy = planes[0]
        val buffer = planeProxy.buffer
        val pixelStride = planeProxy.pixelStride
        val rowStride = planeProxy.rowStride
        val rowPadding = rowStride - pixelStride * width

        val paddedBitmap = Bitmap.createBitmap(width + rowPadding / pixelStride, height, Bitmap.Config.ARGB_8888)
        paddedBitmap.copyPixelsFromBuffer(buffer)

        val cropped = if (rowPadding == 0) paddedBitmap
        else Bitmap.createBitmap(paddedBitmap, 0, 0, width, height)

        val matrix = Matrix().apply {
            postRotate(imageInfo.rotationDegrees.toFloat())
            postScale(-1f, -1f)
        }
        Bitmap.createBitmap(cropped, 0, 0, cropped.width, cropped.height, matrix, true)
    } catch (e: Exception) {
        null
    }
}