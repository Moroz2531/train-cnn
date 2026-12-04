import keras
import torch
import torch.onnx

# 1. Загружаем вашу модель
model = keras.models.load_model('cnn_model.keras', compile=False)
# Важно: модель должна быть вызвана хотя бы раз перед экспортом
_ = model(tf.zeros((1, 224, 224, 3)))

# 2. Экспортируем в нативный PyTorch-формат (.pt2)
# Это создаст файл, который можно загрузить как torch.nn.Module
model.export("cnn_model.pt2", format="torch")

# 3. Загружаем полученный PyTorch-модуль
# Для загрузки .pt2 может потребоваться torch.export.load, но часто работает и torch.load
# В зависимости от версии PyTorch синтаксис может немного отличаться.
try:
    pytorch_model = torch.export.load("cnn_model.pt2").module()
except Exception:
    # Альтернативный вариант загрузки
    pytorch_model = torch.load("cnn_model.pt2")

pytorch_model.eval()

# 4. Экспортируем в ONNX (код общий для всех вариантов)
dummy_input = torch.randn(1, 3, 224, 224) # PyTorch использует NCHW!
torch.onnx.export(
    pytorch_model,
    dummy_input,
    "cnn_model_pytorch.onnx",
    opset_version=11, # Попробуйте 11 или 9, если NMDL+ требует старую версию
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)
print("Модель успешно экспортирована в cnn_model_pytorch.onnx")
