YOLO was exported as TensorFlow SavedModel, not as best.keras.
Load with tf.saved_model.load(path) or keras.layers.TFSMLayer(path, call_endpoint='serving_default').
Input: float32 RGB, Ultralytics letterbox preprocessing, normalized to [0,1].
Apply NMS after raw model output.
