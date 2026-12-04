import tensorflow as tf
import tf2onnx
import onnx  # <-- Добавлен импорт onnx
from keras.models import Sequential
from keras.layers import Conv2D, Input
import numpy as np

model = Sequential([
    Input(shape=(224, 224, 3)),
    Conv2D(32, (3, 3), activation='relu', padding='valid')
])

# Обязательный вызов для построения графа
_ = model(np.zeros((1, 224, 224, 3), dtype=np.float32))

# Ключевая строка для обхода KeyError в tf2onnx:
model.output_names = ['output'] 

input_signature = [tf.TensorSpec(shape=(None, 224, 224, 3), dtype=tf.float32, name="input")]

# Конвертация
onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=input_signature, opset=9)

# Сохранение с помощью стандартного API onnx
onnx.save(onnx_model, "minimal_conv.onnx")

print("Модель успешно сохранена в minimal_conv.onnx")
