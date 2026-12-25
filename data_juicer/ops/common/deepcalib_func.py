import numpy as np


class OpenVINODeepCalib:
    """Expose the original two-head predict interface using OpenVINO CPU."""

    def __init__(self, model, precision, inference_threads, profile=False):
        import openvino as ov
        import tensorflow as tf

        @tf.function(input_signature=[tf.TensorSpec([None, 299, 299, 3], tf.float32)])
        def inference(images):
            # One tensor preserves focal/distortion order across conversion.
            return tf.concat(model(images, training=False), axis=1)

        converted = ov.convert_model(inference.get_concrete_function())
        config = {
            "INFERENCE_PRECISION_HINT": precision,
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "ENABLE_CPU_PINNING": False,
            "PERF_COUNT": profile,
        }
        if inference_threads is not None:
            config["INFERENCE_NUM_THREADS"] = inference_threads
        self.compiled = ov.Core().compile_model(converted, "CPU", config)
        self.request = self.compiled.create_infer_request()

    def predict(self, images):
        result = self.request.infer({0: np.asarray(images, dtype=np.float32)})
        prediction = result[self.compiled.output(0)]
        if prediction.ndim != 2 or prediction.shape != (len(images), 2):
            raise RuntimeError(f"Unexpected DeepCalib OpenVINO output shape: {prediction.shape}")
        return [prediction[:, :1].copy(), prediction[:, 1:2].copy()]

    def execution_profile(self):
        return [
            {"node": item.node_name, "type": item.node_type, "kernel": item.exec_type,
             "status": str(item.status)}
            for item in self.request.profiling_info
        ]
