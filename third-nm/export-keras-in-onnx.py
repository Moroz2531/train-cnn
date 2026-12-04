import tensorflow as tf
from keras.mixed_precision import set_global_policy
from keras.models import load_model
import onnx
import numpy as np
import sys

set_global_policy('float32')
model = load_model(sys.argv[1], compile=False)

# Обязательный вызов для построения графа
_ = model(np.zeros((1, 224, 224, 3), dtype=np.float32))

input_signature = [tf.TensorSpec(shape=(None, 224, 224, 3), dtype=tf.float32, name="input")]

model.export(
    "cnn_model.onnx",
    format="onnx",
    input_signature=input_signature
)

model = onnx.load('cnn_model.onnx')

try:
    converted_model = onnx.version_converter.convert_version(model, 9)
    onnx.save(converted_model, 'cnn_model_opset9.onnx')
    print("Успешно конвертировано в OpSet 9! Файл: cnn_model_opset9.onnx")
except Exception as e:
    print(f"Ошибка при конвертации: {e}")

print("Экспорт через model.export() завершен.")
