import numpy as np


class OpenVINODeepCalib:
    """Run DeepCalib on CPU and return focal length and distortion in Keras order."""

    def __init__(self, model, precision, inference_threads):
        try:
            import openvino as ov
        except ImportError as exc:
            raise ImportError("Install openvino to use the DeepCalib OpenVINO backend.") from exc
        import tensorflow as tf

        @tf.function(input_signature=[tf.TensorSpec([None, 299, 299, 3], tf.float32)])
        def inference(images):
            return tf.concat(model(images, training=False), axis=1)

        converted = ov.convert_model(inference.get_concrete_function())
        config = {
            "INFERENCE_PRECISION_HINT": precision,
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "ENABLE_CPU_PINNING": False,
        }
        if inference_threads is not None:
            config["INFERENCE_NUM_THREADS"] = inference_threads
        compiled = ov.Core().compile_model(converted, "CPU", config)
        self.request = compiled.create_infer_request()

    def predict(self, images):
        prediction = self.request.infer({0: np.asarray(images, dtype=np.float32)})[0]
        if prediction.shape != (len(images), 2):
            raise RuntimeError(f"Unexpected DeepCalib OpenVINO output shape: {prediction.shape}")
        return [prediction[:, :1].copy(), prediction[:, 1:].copy()]